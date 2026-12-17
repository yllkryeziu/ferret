use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};

use ferret_proto::{BlobId, WorktreeId};
use ignore::gitignore::{Gitignore, GitignoreBuilder};
use ignore::{Match, WalkBuilder, WalkState};
use rayon::prelude::*;

use crate::error::{GitError, Result};
use crate::index::{parse_git_index, IndexEntry};
use crate::objects::ObjectStore;
use crate::repo::{extract_stat, GitMetaStamp, RepoPaths};

/// Number of leading bytes scanned for NUL (`0x00`) to classify binary files
/// (matches Git's `buffer_is_binary` and `ripgrep`'s default heuristic).
pub const BINARY_CHECK_BYTES: usize = 8192;

/// Maximum bytes retained in the in-memory dirty/untracked blob cache per `RepoLoader`.
const DIRTY_CACHE_MAX_BYTES: usize = 64 * 1024 * 1024;
/// Maximum single blob size eligible for the in-memory dirty cache.
const DIRTY_CACHE_MAX_ENTRY_BYTES: usize = 8 * 1024 * 1024;
/// Entry count threshold above which `load_worktree` parallelizes stat/peek across CPU cores.
const PARALLEL_STAT_THRESHOLD: usize = 256;

/// Returns `true` if `bytes` appears to be binary (contains a NUL byte in the first 8 KiB).
#[inline]
pub fn is_binary_content(bytes: &[u8]) -> bool {
    let probe = &bytes[..bytes.len().min(BINARY_CHECK_BYTES)];
    memchr::memchr(0, probe).is_some()
}

/// Metadata for a single non-binary file in a working tree snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileMeta {
    /// Content-addressed Git blob SHA-1 (`blob <len>\0<bytes>`).
    pub blob_id: BlobId,
    /// Last modification timestamp (seconds since Unix epoch).
    pub mtime_sec: i64,
    /// Last modification timestamp nanoseconds (`0..=999_999_999`).
    pub mtime_nsec: u32,
    /// File size in bytes.
    pub size: u64,
    /// `true` if the on-disk content differs from `.git/index` (modified tracked or untracked).
    pub is_dirty: bool,
    /// `true` if the file is not tracked in `.git/index`.
    pub is_untracked: bool,
}

/// Point-in-time snapshot of all searchable (non-binary, non-ignored) files in a worktree.
#[derive(Debug, Clone)]
pub struct WorktreeState {
    /// Resolved paths for this worktree.
    pub repo: RepoPaths,
    /// Map of git-style `/`-separated relative path -> [`FileMeta`].
    pub files: BTreeMap<String, FileMeta>,
    /// Stat stamp of `<git_dir>/index` and `<git_dir>/HEAD` at snapshot time.
    pub git_stamp: GitMetaStamp,
    /// Tracked index entries captured during the last `.git/index` parse.
    index_entries: Arc<HashMap<String, IndexEntry>>,
}

/// Convenience alias for [`WorktreeState`].
pub type WorktreeSnapshot = WorktreeState;

impl WorktreeState {
    #[inline]
    pub fn worktree_root(&self) -> &Path {
        &self.repo.worktree_root
    }

    #[inline]
    pub fn worktree_id(&self) -> WorktreeId {
        self.repo.worktree_id()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.files.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    #[inline]
    pub fn get(&self, rel_path: &str) -> Option<&FileMeta> {
        self.files.get(rel_path)
    }

    /// Return the deduplicated set of `BlobId`s referenced by this worktree.
    pub fn unique_blob_ids(&self) -> HashSet<BlobId> {
        self.files.values().map(|m| m.blob_id).collect()
    }

    /// Check in ~2 microseconds whether `<git_dir>/index` or `<git_dir>/HEAD`
    /// has changed since this snapshot was taken.
    pub fn has_git_state_changed(&self) -> bool {
        self.repo.git_meta_stamp() != self.git_stamp
    }
}

/// Incremental file change produced by [`RepoLoader::refresh_paths`] or [`diff_worktree_states`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PathDelta {
    /// File was added or its content `BlobId` changed.
    Upserted {
        path: String,
        meta: FileMeta,
        old_blob_id: Option<BlobId>,
    },
    /// File was removed, became ignored, or became binary.
    Removed {
        path: String,
        old_blob_id: BlobId,
    },
}

impl PathDelta {
    #[inline]
    pub fn path(&self) -> &str {
        match self {
            Self::Upserted { path, .. } | Self::Removed { path, .. } => path,
        }
    }

    #[inline]
    pub fn new_blob_id(&self) -> Option<BlobId> {
        match self {
            Self::Upserted { meta, .. } => Some(meta.blob_id),
            Self::Removed { .. } => None,
        }
    }

    #[inline]
    pub fn old_blob_id(&self) -> Option<BlobId> {
        match self {
            Self::Upserted { old_blob_id, .. } => *old_blob_id,
            Self::Removed { old_blob_id, .. } => Some(*old_blob_id),
        }
    }
}

/// Compute exact content deltas between two [`WorktreeState`] snapshots.
pub fn diff_worktree_states(old: &WorktreeState, new: &WorktreeState) -> Vec<PathDelta> {
    let mut deltas = Vec::new();
    for (path, old_meta) in &old.files {
        if !new.files.contains_key(path) {
            deltas.push(PathDelta::Removed {
                path: path.clone(),
                old_blob_id: old_meta.blob_id,
            });
        }
    }
    for (path, new_meta) in &new.files {
        match old.files.get(path) {
            None => deltas.push(PathDelta::Upserted {
                path: path.clone(),
                meta: new_meta.clone(),
                old_blob_id: None,
            }),
            Some(old_meta) if old_meta.blob_id != new_meta.blob_id => {
                deltas.push(PathDelta::Upserted {
                    path: path.clone(),
                    meta: new_meta.clone(),
                    old_blob_id: Some(old_meta.blob_id),
                });
            }
            Some(_) => {}
        }
    }
    deltas
}

/// Shared repository loader serving one `git_common_dir` and all of its linked worktrees.
///
/// Thread-safe (`Send + Sync`): caches binary classification across worktrees so
/// registering worktree #2/#3/#4 skips opening unchanged shared blobs completely.
pub struct RepoLoader {
    git_common_dir: PathBuf,
    objects: ObjectStore,
    worktrees: RwLock<HashMap<PathBuf, WorktreeState>>,
    /// Content-addressed binary classification cache shared across all worktrees (`blob_id -> is_binary`).
    blob_binary_cache: RwLock<HashMap<BlobId, bool>>,
    /// Bounded cache of recently hashed dirty/untracked blob contents for instant `read_blob`.
    dirty_blobs: RwLock<DirtyBlobCache>,
}

impl RepoLoader {
    /// Open a [`RepoLoader`] from any path inside a repository or linked worktree.
    pub fn new(path_in_repo: impl AsRef<Path>) -> Result<Self> {
        let repo = RepoPaths::resolve(path_in_repo)?;
        Self::from_common_dir(repo.git_common_dir)
    }

    /// Open a [`RepoLoader`] directly from a repository's shared `git_common_dir` (`.git`).
    pub fn from_common_dir(git_common_dir: impl AsRef<Path>) -> Result<Self> {
        let raw = git_common_dir.as_ref();
        let canonical = fs::canonicalize(raw).map_err(|e| GitError::io(raw, e))?;
        let objects = ObjectStore::open(&canonical);
        Ok(Self {
            git_common_dir: canonical,
            objects,
            worktrees: RwLock::new(HashMap::new()),
            blob_binary_cache: RwLock::new(HashMap::new()),
            dirty_blobs: RwLock::new(DirtyBlobCache::new(DIRTY_CACHE_MAX_BYTES)),
        })
    }

    /// Canonical path to the shared `.git` common directory.
    #[inline]
    pub fn git_common_dir(&self) -> &Path {
        &self.git_common_dir
    }

    /// Return the currently cached [`WorktreeState`] for `root`, if previously loaded.
    pub fn worktree_state(&self, root: impl AsRef<Path>) -> Option<WorktreeState> {
        let root_path = root.as_ref();
        {
            let guard = self.worktrees.read().unwrap_or_else(|e| e.into_inner());
            if let Some(state) = guard.get(root_path) {
                return Some(state.clone());
            }
        }
        let repo = RepoPaths::resolve(root_path).ok()?;
        let guard = self.worktrees.read().unwrap_or_else(|e| e.into_inner());
        guard.get(&repo.worktree_root).cloned()
    }

    /// Fast ~2 µs check for whether `<git_dir>/index` or `<git_dir>/HEAD` changed
    /// since the worktree was last loaded or refreshed.
    pub fn has_git_state_changed(&self, root: impl AsRef<Path>) -> Result<bool> {
        let root_path = root.as_ref();
        {
            let guard = self.worktrees.read().unwrap_or_else(|e| e.into_inner());
            if let Some(state) = guard.get(root_path) {
                return Ok(state.has_git_state_changed());
            }
        }
        let repo = self.resolve_checked(root_path)?;
        let guard = self.worktrees.read().unwrap_or_else(|e| e.into_inner());
        match guard.get(&repo.worktree_root) {
            Some(state) => Ok(state.has_git_state_changed()),
            None => Ok(true),
        }
    }

    /// Load a full working-tree snapshot for `root` (normal repo or linked worktree).
    ///
    /// - Parses `.git/index` natively (v2/v3/v4).
    /// - Stats tracked files (hashing only modified / racily-clean files).
    /// - Discovers untracked non-ignored files via `ignore::WalkBuilder`.
    /// - Skips binary files cleanly, caching `BlobId -> is_binary` across worktrees.
    pub fn load_worktree(&self, root: impl AsRef<Path>) -> Result<WorktreeState> {
        let repo = self.resolve_checked(root)?;
        let state = self.build_worktree_state(repo)?;
        {
            let mut guard = self.worktrees.write().unwrap_or_else(|e| e.into_inner());
            guard.insert(state.repo.worktree_root.clone(), state.clone());
        }
        Ok(state)
    }

    /// Full `.git/index` + stat rescan of `root`, returning the new [`WorktreeState`]
    /// and the exact [`PathDelta`] diff against the previously cached snapshot.
    pub fn rescan_worktree(&self, root: impl AsRef<Path>) -> Result<(WorktreeState, Vec<PathDelta>)> {
        let repo = self.resolve_checked(root)?;
        let new_state = self.build_worktree_state(repo)?;
        let old_state = {
            let mut guard = self.worktrees.write().unwrap_or_else(|e| e.into_inner());
            guard.insert(new_state.repo.worktree_root.clone(), new_state.clone())
        };
        let deltas = match old_state {
            Some(old) => diff_worktree_states(&old, &new_state),
            None => new_state
                .files
                .iter()
                .map(|(path, meta)| PathDelta::Upserted {
                    path: path.clone(),
                    meta: meta.clone(),
                    old_blob_id: None,
                })
                .collect(),
        };
        Ok((new_state, deltas))
    }

    /// Incrementally refresh a set of dirty paths in `root`, returning exact [`PathDelta`]s.
    ///
    /// - If `<git_dir>/index` or `<git_dir>/HEAD` changed (e.g. `git checkout` / `git reset` /
    ///   `git add`), or if any dirty path is a git state file or `.gitignore`/`.ignore` file,
    ///   automatically falls back to a fast full [`Self::rescan_worktree`].
    /// - Otherwise re-stats and re-hashes ONLY the specified `dirty_paths`.
    pub fn refresh_paths<P: AsRef<Path>>(
        &self,
        root: impl AsRef<Path>,
        dirty_paths: &[P],
    ) -> Result<Vec<PathDelta>> {
        let repo = self.resolve_checked(root)?;

        // Check if we already have a baseline snapshot and whether git metadata changed.
        let baseline = {
            let guard = self.worktrees.read().unwrap_or_else(|e| e.into_inner());
            guard.get(&repo.worktree_root).cloned()
        };

        let Some(mut state) = baseline else {
            let (_, deltas) = self.rescan_worktree(&repo.worktree_root)?;
            return Ok(deltas);
        };

        let needs_full_rescan = state.has_git_state_changed()
            || dirty_paths.iter().any(|p| {
                let p = p.as_ref();
                repo.is_git_state_file(p)
                    || repo
                        .relative_path(p)
                        .as_deref()
                        .is_some_and(is_ignore_config_path)
            });

        if needs_full_rescan {
            let (_, deltas) = self.rescan_worktree(&repo.worktree_root)?;
            return Ok(deltas);
        }

        if dirty_paths.is_empty() {
            return Ok(Vec::new());
        }

        // Normalize and deduplicate dirty paths relative to worktree_root.
        let mut unique_rel: Vec<String> = Vec::with_capacity(dirty_paths.len());
        let mut seen: HashSet<String> = HashSet::with_capacity(dirty_paths.len());
        for p in dirty_paths {
            if let Some(rel) = repo.relative_path(p.as_ref()) {
                if seen.insert(rel.clone()) {
                    unique_rel.push(rel);
                }
            }
        }

        if unique_rel.is_empty() {
            return Ok(Vec::new());
        }

        // Lazily initialize ignore matcher only if we touch an untracked path.
        let mut ignore_matcher: Option<RepoIgnoreMatcher> = None;
        let mut deltas: Vec<PathDelta> = Vec::new();
        let mut processed: HashSet<String> = HashSet::new();

        for rel in unique_rel {
            let abs = repo.worktree_root.join(&rel);
            match fs::symlink_metadata(&abs) {
                Ok(meta) if meta.file_type().is_file() => {
                    if !processed.insert(rel.clone()) {
                        continue;
                    }
                    self.refresh_single_file(
                        &repo,
                        &mut state,
                        &rel,
                        &abs,
                        &meta,
                        &mut ignore_matcher,
                        &mut deltas,
                    )?;
                }
                Ok(meta) if meta.file_type().is_dir() => {
                    self.refresh_directory(
                        &repo,
                        &mut state,
                        &rel,
                        &abs,
                        &mut ignore_matcher,
                        &mut processed,
                        &mut deltas,
                    )?;
                }
                Ok(_) => {
                    // Symlink or special file: remove if previously indexed.
                    if processed.insert(rel.clone()) {
                        if let Some(old) = state.files.remove(&rel) {
                            deltas.push(PathDelta::Removed {
                                path: rel,
                                old_blob_id: old.blob_id,
                            });
                        }
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    // File or entire directory deleted.
                    if processed.insert(rel.clone()) {
                        if let Some(old) = state.files.remove(&rel) {
                            deltas.push(PathDelta::Removed {
                                path: rel.clone(),
                                old_blob_id: old.blob_id,
                            });
                        }
                    }
                    let prefix = format!("{rel}/");
                    let to_remove: Vec<String> = state
                        .files
                        .range(prefix.clone()..)
                        .take_while(|(k, _)| k.starts_with(&prefix))
                        .map(|(k, _)| k.clone())
                        .collect();
                    for child in to_remove {
                        if processed.insert(child.clone()) {
                            if let Some(old) = state.files.remove(&child) {
                                deltas.push(PathDelta::Removed {
                                    path: child,
                                    old_blob_id: old.blob_id,
                                });
                            }
                        }
                    }
                }
                Err(e) => return Err(GitError::io(abs, e)),
            }
        }

        // Persist updated snapshot.
        {
            let mut guard = self.worktrees.write().unwrap_or_else(|e| e.into_inner());
            guard.insert(state.repo.worktree_root.clone(), state);
        }

        Ok(deltas)
    }

    /// Read the raw bytes of a blob by `blob_id`, optionally using `path_hint` to read
    /// directly from disk when the working-tree file matches `blob_id`.
    ///
    /// Lookup order:
    /// 1. In-memory dirty/untracked blob cache (instant hit for recently hashed edits).
    /// 2. Direct disk read at `path_hint` if provided and its Git blob SHA-1 equals `blob_id`.
    /// 3. Shared `.git/objects` store (loose zlib -> native pack/idx v2 -> `git cat-file --batch`).
    pub fn read_blob(&self, blob_id: BlobId, path_hint: Option<&Path>) -> Result<Vec<u8>> {
        // 1. Check in-memory dirty blob cache first.
        {
            let cache = self.dirty_blobs.read().unwrap_or_else(|e| e.into_inner());
            if let Some(arc) = cache.get(&blob_id) {
                return Ok((*arc).clone());
            }
        }

        // 2. Try direct disk read at `path_hint` with cryptographic SHA-1 verification.
        if let Some(hint) = path_hint {
            if let Some(bytes) = self.try_read_verified_path(blob_id, hint) {
                return Ok(bytes);
            }
        }

        // 3. Read from shared `.git/objects` (loose, native pack/idx, or cat-file fallback).
        self.objects.read_blob(blob_id)
    }

    /// Expose the underlying [`ObjectStore`] for direct object lookups or diagnostics.
    #[inline]
    pub fn object_store(&self) -> &ObjectStore {
        &self.objects
    }

    fn resolve_checked(&self, root: impl AsRef<Path>) -> Result<RepoPaths> {
        let repo = RepoPaths::resolve(root)?;
        if repo.git_common_dir != self.git_common_dir {
            return Err(GitError::RepoMismatch {
                worktree: repo.worktree_root,
                expected: self.git_common_dir.clone(),
                actual: repo.git_common_dir,
            });
        }
        Ok(repo)
    }

    fn build_worktree_state(&self, repo: RepoPaths) -> Result<WorktreeState> {
        let git_stamp = repo.git_meta_stamp();
        let git_index = parse_git_index(&repo.index_path())?;
        let index_mtime_sec = git_index.index_mtime_sec;
        let index_mtime_nsec = git_index.index_mtime_nsec;

        // Deduplicate tracked regular-file entries (handling merge conflict stages cleanly).
        let mut tracked_map: HashMap<String, IndexEntry> =
            HashMap::with_capacity(git_index.entries.len());
        for entry in git_index.entries {
            if !entry.is_regular_file() {
                continue;
            }
            match tracked_map.get_mut(&entry.rel_path) {
                None => {
                    tracked_map.insert(entry.rel_path.clone(), entry);
                }
                Some(existing) => {
                    // If any non-zero stage exists, preserve stage != 0 so we hash from disk.
                    if entry.stage != 0 {
                        existing.stage = entry.stage;
                    }
                }
            }
        }

        let tracked_list: Vec<&IndexEntry> = tracked_map.values().collect();
        let binary_snapshot: HashMap<BlobId, bool> = {
            let guard = self
                .blob_binary_cache
                .read()
                .unwrap_or_else(|e| e.into_inner());
            guard.clone()
        };

        let eval_tracked = |entry: &IndexEntry| -> Result<Option<TrackedEval>> {
            let abs = repo.worktree_root.join(&entry.rel_path);
            let meta = match fs::symlink_metadata(&abs) {
                Ok(m) => m,
                Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
                Err(e) => return Err(GitError::io(abs, e)),
            };
            if !meta.file_type().is_file() {
                return Ok(None);
            }
            let (mtime_sec, mtime_nsec, size, _) = extract_stat(&meta);

            if is_stat_clean(entry, mtime_sec, mtime_nsec, size, index_mtime_sec, index_mtime_nsec) {
                let is_bin = match binary_snapshot.get(&entry.blob_id).copied() {
                    Some(b) => b,
                    None => match is_file_binary_peek(&abs) {
                        Ok(b) => b,
                        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
                        Err(e) => return Err(GitError::io(abs, e)),
                    },
                };
                if is_bin {
                    return Ok(Some(TrackedEval {
                        path: entry.rel_path.clone(),
                        file_meta: None,
                        binary_update: Some((entry.blob_id, true)),
                        dirty_bytes: None,
                    }));
                }
                return Ok(Some(TrackedEval {
                    path: entry.rel_path.clone(),
                    file_meta: Some(FileMeta {
                        blob_id: entry.blob_id,
                        mtime_sec,
                        mtime_nsec,
                        size,
                        is_dirty: false,
                        is_untracked: false,
                    }),
                    binary_update: if binary_snapshot.contains_key(&entry.blob_id) {
                        None
                    } else {
                        Some((entry.blob_id, false))
                    },
                    dirty_bytes: None,
                }));
            }

            // Stat mismatch or racily clean: read & hash from disk.
            let bytes = match fs::read(&abs) {
                Ok(b) => b,
                Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
                Err(e) => return Err(GitError::io(abs, e)),
            };
            let actual_blob_id = BlobId::hash_git_blob(&bytes);
            if is_binary_content(&bytes) {
                return Ok(Some(TrackedEval {
                    path: entry.rel_path.clone(),
                    file_meta: None,
                    binary_update: Some((actual_blob_id, true)),
                    dirty_bytes: None,
                }));
            }
            let is_dirty = actual_blob_id != entry.blob_id;
            let dirty_bytes = if is_dirty && bytes.len() <= DIRTY_CACHE_MAX_ENTRY_BYTES {
                Some((actual_blob_id, bytes))
            } else {
                None
            };
            Ok(Some(TrackedEval {
                path: entry.rel_path.clone(),
                file_meta: Some(FileMeta {
                    blob_id: actual_blob_id,
                    mtime_sec,
                    mtime_nsec,
                    size,
                    is_dirty,
                    is_untracked: false,
                }),
                binary_update: Some((actual_blob_id, false)),
                dirty_bytes,
            }))
        };

        let tracked_results: Vec<TrackedEval> = if tracked_list.len() >= PARALLEL_STAT_THRESHOLD {
            tracked_list
                .par_iter()
                .map(|entry| eval_tracked(entry))
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .flatten()
                .collect()
        } else {
            tracked_list
                .iter()
                .map(|entry| eval_tracked(entry))
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .flatten()
                .collect()
        };

        let mut files: BTreeMap<String, FileMeta> = BTreeMap::new();
        let mut binary_updates: Vec<(BlobId, bool)> = Vec::new();
        let mut dirty_updates: Vec<(BlobId, Vec<u8>)> = Vec::new();

        for res in tracked_results {
            if let Some(upd) = res.binary_update {
                binary_updates.push(upd);
            }
            if let Some(d) = res.dirty_bytes {
                dirty_updates.push(d);
            }
            if let Some(meta) = res.file_meta {
                files.insert(res.path, meta);
            }
        }

        // Discover untracked non-ignored files respecting .gitignore and .git/info/exclude.
        let untracked_candidates = discover_untracked_files(&repo, &tracked_map)?;
        let eval_untracked = |(rel, abs): &(String, PathBuf)| -> Result<Option<TrackedEval>> {
            let meta = match fs::symlink_metadata(abs) {
                Ok(m) => m,
                Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
                Err(e) => return Err(GitError::io(abs, e)),
            };
            if !meta.file_type().is_file() {
                return Ok(None);
            }
            let (mtime_sec, mtime_nsec, size, _) = extract_stat(&meta);
            let bytes = match fs::read(abs) {
                Ok(b) => b,
                Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
                Err(e) => return Err(GitError::io(abs, e)),
            };
            if is_binary_content(&bytes) {
                return Ok(None);
            }
            let blob_id = BlobId::hash_git_blob(&bytes);
            let dirty_bytes = if bytes.len() <= DIRTY_CACHE_MAX_ENTRY_BYTES {
                Some((blob_id, bytes))
            } else {
                None
            };
            Ok(Some(TrackedEval {
                path: rel.clone(),
                file_meta: Some(FileMeta {
                    blob_id,
                    mtime_sec,
                    mtime_nsec,
                    size,
                    is_dirty: true,
                    is_untracked: true,
                }),
                binary_update: Some((blob_id, false)),
                dirty_bytes,
            }))
        };

        let untracked_results: Vec<TrackedEval> = if untracked_candidates.len() >= 32 {
            untracked_candidates
                .par_iter()
                .map(eval_untracked)
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .flatten()
                .collect()
        } else {
            untracked_candidates
                .iter()
                .map(eval_untracked)
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .flatten()
                .collect()
        };

        for res in untracked_results {
            if let Some(upd) = res.binary_update {
                binary_updates.push(upd);
            }
            if let Some(d) = res.dirty_bytes {
                dirty_updates.push(d);
            }
            if let Some(meta) = res.file_meta {
                files.insert(res.path, meta);
            }
        }

        // Batch-apply cache updates under single lock acquisitions.
        if !binary_updates.is_empty() {
            let mut guard = self
                .blob_binary_cache
                .write()
                .unwrap_or_else(|e| e.into_inner());
            for (id, is_bin) in binary_updates {
                guard.insert(id, is_bin);
            }
        }
        if !dirty_updates.is_empty() {
            let mut guard = self.dirty_blobs.write().unwrap_or_else(|e| e.into_inner());
            for (id, bytes) in dirty_updates {
                guard.insert(id, bytes);
            }
        }

        Ok(WorktreeState {
            repo,
            files,
            git_stamp,
            index_entries: Arc::new(tracked_map),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn refresh_single_file(
        &self,
        repo: &RepoPaths,
        state: &mut WorktreeState,
        rel: &str,
        abs: &Path,
        meta: &fs::Metadata,
        ignore_matcher: &mut Option<RepoIgnoreMatcher>,
        deltas: &mut Vec<PathDelta>,
    ) -> Result<()> {
        let index_entry = state.index_entries.get(rel);
        if index_entry.is_none() {
            let matcher = ignore_matcher
                .get_or_insert_with(|| RepoIgnoreMatcher::new(repo));
            if matcher.is_ignored(rel, false) {
                if let Some(old) = state.files.remove(rel) {
                    deltas.push(PathDelta::Removed {
                        path: rel.to_string(),
                        old_blob_id: old.blob_id,
                    });
                }
                return Ok(());
            }
        }

        let bytes = match fs::read(abs) {
            Ok(b) => b,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                if let Some(old) = state.files.remove(rel) {
                    deltas.push(PathDelta::Removed {
                        path: rel.to_string(),
                        old_blob_id: old.blob_id,
                    });
                }
                return Ok(());
            }
            Err(e) => return Err(GitError::io(abs, e)),
        };

        if is_binary_content(&bytes) {
            if let Some(old) = state.files.remove(rel) {
                deltas.push(PathDelta::Removed {
                    path: rel.to_string(),
                    old_blob_id: old.blob_id,
                });
            }
            return Ok(());
        }

        let blob_id = BlobId::hash_git_blob(&bytes);
        let (mtime_sec, mtime_nsec, size, _) = extract_stat(meta);
        let is_untracked = index_entry.is_none();
        let is_dirty = match index_entry {
            Some(e) => e.blob_id != blob_id,
            None => true,
        };

        {
            let mut guard = self
                .blob_binary_cache
                .write()
                .unwrap_or_else(|e| e.into_inner());
            guard.insert(blob_id, false);
        }
        if is_dirty && bytes.len() <= DIRTY_CACHE_MAX_ENTRY_BYTES {
            let mut guard = self.dirty_blobs.write().unwrap_or_else(|e| e.into_inner());
            guard.insert(blob_id, bytes);
        }

        let new_meta = FileMeta {
            blob_id,
            mtime_sec,
            mtime_nsec,
            size,
            is_dirty,
            is_untracked,
        };

        let old_blob_id = state.files.get(rel).map(|m| m.blob_id);
        state.files.insert(rel.to_string(), new_meta.clone());
        if old_blob_id != Some(blob_id) {
            deltas.push(PathDelta::Upserted {
                path: rel.to_string(),
                meta: new_meta,
                old_blob_id,
            });
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn refresh_directory(
        &self,
        repo: &RepoPaths,
        state: &mut WorktreeState,
        rel_dir: &str,
        abs_dir: &Path,
        ignore_matcher: &mut Option<RepoIgnoreMatcher>,
        processed: &mut HashSet<String>,
        deltas: &mut Vec<PathDelta>,
    ) -> Result<()> {
        let prefix = format!("{rel_dir}/");

        // Remove any previously indexed entries under `rel_dir/` that vanished on disk.
        let existing_children: Vec<String> = state
            .files
            .range(prefix.clone()..)
            .take_while(|(k, _)| k.starts_with(&prefix))
            .map(|(k, _)| k.clone())
            .collect();
        for child in existing_children {
            let child_abs = repo.worktree_root.join(&child);
            if !child_abs.is_file() && processed.insert(child.clone()) {
                if let Some(old) = state.files.remove(&child) {
                    deltas.push(PathDelta::Removed {
                        path: child,
                        old_blob_id: old.blob_id,
                    });
                }
            }
        }

        // Check whether the directory itself is ignored for untracked files.
        let matcher = ignore_matcher.get_or_insert_with(|| RepoIgnoreMatcher::new(repo));
        let dir_ignored = matcher.is_ignored(rel_dir, true);

        let mut builder = WalkBuilder::new(abs_dir);
        configure_walk_builder(&mut builder, repo);
        for entry in builder.build().flatten() {
            let Some(ft) = entry.file_type() else {
                continue;
            };
            if !ft.is_file() {
                continue;
            }
            let p = entry.path();
            let Some(child_rel) = repo.relative_path(p) else {
                continue;
            };
            if dir_ignored && !state.index_entries.contains_key(&child_rel) {
                continue;
            }
            if !processed.insert(child_rel.clone()) {
                continue;
            }
            if let Ok(meta) = fs::symlink_metadata(p) {
                if meta.file_type().is_file() {
                    self.refresh_single_file(
                        repo,
                        state,
                        &child_rel,
                        p,
                        &meta,
                        ignore_matcher,
                        deltas,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn try_read_verified_path(&self, blob_id: BlobId, hint: &Path) -> Option<Vec<u8>> {
        if hint.is_absolute() {
            if let Ok(bytes) = fs::read(hint) {
                if BlobId::hash_git_blob(&bytes) == blob_id {
                    return Some(bytes);
                }
            }
            return None;
        }

        // Relative hint: check loaded worktrees.
        let roots: Vec<PathBuf> = {
            let guard = self.worktrees.read().unwrap_or_else(|e| e.into_inner());
            guard.keys().cloned().collect()
        };
        for root in roots {
            let candidate = root.join(hint);
            if let Ok(bytes) = fs::read(&candidate) {
                if BlobId::hash_git_blob(&bytes) == blob_id {
                    return Some(bytes);
                }
            }
        }
        None
    }
}

struct TrackedEval {
    path: String,
    file_meta: Option<FileMeta>,
    binary_update: Option<(BlobId, bool)>,
    dirty_bytes: Option<(BlobId, Vec<u8>)>,
}

fn is_stat_clean(
    entry: &IndexEntry,
    mtime_sec: i64,
    mtime_nsec: u32,
    size: u64,
    index_mtime_sec: i64,
    index_mtime_nsec: u32,
) -> bool {
    if entry.stage != 0 || entry.is_intent_to_add() || entry.is_skip_worktree() {
        return false;
    }
    if size > u32::MAX as u64 || size as u32 != entry.file_size {
        return false;
    }
    let entry_sec = entry.mtime_sec as i64;
    if mtime_sec != entry_sec {
        return false;
    }
    if entry.mtime_nsec != 0 && mtime_nsec != entry.mtime_nsec {
        return false;
    }

    // Racy-git check: if the index entry's mtime is >= the index file's mtime
    // (or has zero nanosecond precision in the same second as the index),
    // verify by reading and hashing from disk.
    let is_racy = if entry_sec > index_mtime_sec {
        true
    } else if entry_sec == index_mtime_sec {
        entry.mtime_nsec == 0 || entry.mtime_nsec >= index_mtime_nsec
    } else {
        false
    };
    !is_racy
}

fn is_file_binary_peek(path: &Path) -> io::Result<bool> {
    let mut file = File::open(path)?;
    let mut buf = [0u8; BINARY_CHECK_BYTES];
    let mut filled = 0;
    while filled < buf.len() {
        let n = file.read(&mut buf[filled..])?;
        if n == 0 {
            break;
        }
        filled += n;
    }
    Ok(is_binary_content(&buf[..filled]))
}

fn is_ignore_config_path(rel_path: &str) -> bool {
    let file_name = rel_path.rsplit('/').next().unwrap_or(rel_path);
    matches!(file_name, ".gitignore" | ".ignore" | ".rgignore")
}

fn configure_walk_builder(builder: &mut WalkBuilder, repo: &RepoPaths) {
    builder
        .hidden(false)
        .git_ignore(true)
        .git_global(true)
        .git_exclude(true)
        .ignore(true)
        .parents(true)
        .follow_links(false)
        .require_git(false)
        .filter_entry(|entry| entry.file_name() != ".git");

    let exclude = repo.info_exclude_path();
    if exclude.is_file() {
        builder.add_ignore(&exclude);
    }
}

fn discover_untracked_files(
    repo: &RepoPaths,
    tracked: &HashMap<String, IndexEntry>,
) -> Result<Vec<(String, PathBuf)>> {
    struct FlushGuard<'a> {
        local: Vec<(String, PathBuf)>,
        shared: &'a Mutex<Vec<(String, PathBuf)>>,
    }
    impl Drop for FlushGuard<'_> {
        fn drop(&mut self) {
            if !self.local.is_empty() {
                let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                guard.append(&mut self.local);
            }
        }
    }

    let mut builder = WalkBuilder::new(&repo.worktree_root);
    configure_walk_builder(&mut builder, repo);

    let root = repo.worktree_root.clone();
    let collected: Mutex<Vec<(String, PathBuf)>> = Mutex::new(Vec::new());

    builder.build_parallel().run(|| {
        let root = root.clone();
        let mut flusher = FlushGuard {
            local: Vec::new(),
            shared: &collected,
        };
        Box::new(move |res| {
            let Ok(entry) = res else {
                return WalkState::Continue;
            };
            let Some(ft) = entry.file_type() else {
                return WalkState::Continue;
            };
            if !ft.is_file() {
                return WalkState::Continue;
            }
            let path = entry.path();
            if let Ok(rel_path) = path.strip_prefix(&root) {
                if let Some(rel) = crate::repo::normalize_rel_path(rel_path) {
                    if !tracked.contains_key(&rel) {
                        flusher.local.push((rel, path.to_path_buf()));
                    }
                }
            }
            WalkState::Continue
        })
    });

    Ok(collected.into_inner().unwrap_or_else(|e| e.into_inner()))
}

/// Hierarchical `.gitignore` / `.git/info/exclude` / `.ignore` / global ignore matcher
/// used during incremental `refresh_paths` so ignored untracked files are never indexed.
struct RepoIgnoreMatcher {
    worktree_root: PathBuf,
    /// Base matchers (global gitignore + `<git_common_dir>/info/exclude` + ancestor `.gitignore`s).
    base_matchers: Vec<Gitignore>,
    /// Lazily loaded per-directory matchers (`""` = worktree_root, `"a/b"` = subdir).
    dir_matchers: HashMap<String, Option<Gitignore>>,
}

impl RepoIgnoreMatcher {
    fn new(repo: &RepoPaths) -> Self {
        let mut base_matchers = Vec::new();

        // Global gitignore.
        let (global_gi, _) = Gitignore::global();
        if !global_gi.is_empty() {
            base_matchers.push(global_gi);
        }

        // Repository `<git_common_dir>/info/exclude`.
        let exclude_path = repo.info_exclude_path();
        if exclude_path.is_file() {
            let mut b = GitignoreBuilder::new(&repo.worktree_root);
            let _ = b.add(&exclude_path);
            if let Ok(gi) = b.build() {
                if !gi.is_empty() {
                    base_matchers.push(gi);
                }
            }
        }

        // Parent `.gitignore` files above `worktree_root` (matches `ignore::WalkBuilder::parents(true)`).
        let mut ancestors: Vec<&Path> = repo.worktree_root.ancestors().skip(1).collect();
        ancestors.reverse();
        for anc in ancestors {
            let p = anc.join(".gitignore");
            if p.is_file() {
                let mut b = GitignoreBuilder::new(anc);
                let _ = b.add(&p);
                if let Ok(gi) = b.build() {
                    if !gi.is_empty() {
                        base_matchers.push(gi);
                    }
                }
            }
        }

        Self {
            worktree_root: repo.worktree_root.clone(),
            base_matchers,
            dir_matchers: HashMap::new(),
        }
    }

    fn is_ignored(&mut self, rel_path: &str, is_dir: bool) -> bool {
        let segments: Vec<&str> = rel_path.split('/').collect();
        if segments.is_empty() {
            return false;
        }

        // 1. Check parent directories top-down: if any ancestor directory is ignored,
        //    everything inside it is ignored (matching Git's traversal semantics).
        let mut dir_rel = String::new();
        for seg in segments.iter().take(segments.len().saturating_sub(1)) {
            if !dir_rel.is_empty() {
                dir_rel.push('/');
            }
            dir_rel.push_str(seg);
            if self.match_path(&dir_rel, true) {
                return true;
            }
        }

        // 2. Check the target path itself.
        self.match_path(rel_path, is_dir)
    }

    fn match_path(&mut self, rel_path: &str, is_dir: bool) -> bool {
        let abs = self.worktree_root.join(rel_path);

        // Collect directory prefixes from root down to `rel_path`'s parent directory.
        let mut dir_keys: Vec<String> = vec![String::new()];
        let parts: Vec<&str> = rel_path.split('/').collect();
        let mut cur = String::new();
        for seg in parts.iter().take(parts.len().saturating_sub(1)) {
            if !cur.is_empty() {
                cur.push('/');
            }
            cur.push_str(seg);
            dir_keys.push(cur.clone());
        }

        // Ensure per-directory matchers are loaded.
        for key in &dir_keys {
            self.ensure_dir_matcher(key);
        }

        // Evaluate from deepest directory up to root (higher precedence first).
        for key in dir_keys.iter().rev() {
            if let Some(Some(gi)) = self.dir_matchers.get(key) {
                match gi.matched(&abs, is_dir) {
                    Match::Ignore(_) => return true,
                    Match::Whitelist(_) => return false,
                    Match::None => {}
                }
            }
        }

        // Finally evaluate base matchers (info/exclude overrides global, deepest ancestor first).
        for gi in self.base_matchers.iter().rev() {
            match gi.matched(&abs, is_dir) {
                Match::Ignore(_) => return true,
                Match::Whitelist(_) => return false,
                Match::None => {}
            }
        }

        false
    }

    fn ensure_dir_matcher(&mut self, dir_key: &str) {
        if self.dir_matchers.contains_key(dir_key) {
            return;
        }
        let dir_abs = if dir_key.is_empty() {
            self.worktree_root.clone()
        } else {
            self.worktree_root.join(dir_key)
        };

        let mut b = GitignoreBuilder::new(&dir_abs);
        let mut added = false;
        // Order matches ripgrep/ignore precedence: .gitignore < .ignore < .rgignore
        for fname in [".gitignore", ".ignore", ".rgignore"] {
            let f = dir_abs.join(fname);
            if f.is_file() {
                let _ = b.add(&f);
                added = true;
            }
        }
        let built = if added {
            b.build().ok().filter(|gi| !gi.is_empty())
        } else {
            None
        };
        self.dir_matchers.insert(dir_key.to_string(), built);
    }
}

/// Simple bounded FIFO cache of dirty/untracked blob bytes.
struct DirtyBlobCache {
    map: HashMap<BlobId, Arc<Vec<u8>>>,
    order: VecDeque<BlobId>,
    total_bytes: usize,
    max_bytes: usize,
}

impl DirtyBlobCache {
    fn new(max_bytes: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            total_bytes: 0,
            max_bytes,
        }
    }

    fn get(&self, id: &BlobId) -> Option<Arc<Vec<u8>>> {
        self.map.get(id).cloned()
    }

    fn insert(&mut self, id: BlobId, bytes: Vec<u8>) {
        if self.map.contains_key(&id) {
            return;
        }
        let len = bytes.len();
        if len > self.max_bytes {
            return;
        }
        while self.total_bytes + len > self.max_bytes {
            let Some(evict) = self.order.pop_front() else {
                break;
            };
            if let Some(old) = self.map.remove(&evict) {
                self.total_bytes = self.total_bytes.saturating_sub(old.len());
            }
        }
        self.total_bytes += len;
        self.map.insert(id, Arc::new(bytes));
        self.order.push_back(id);
    }
}
