use std::collections::{HashMap, HashSet};
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use ferret_git::{
    resolve_repo as git_resolve_repo, DirtyTracker, GitError, PathDelta as GitPathDelta,
    RepoLoader, RepoPaths, WorktreeWatcher,
};
use ferret_index::{
    plan_query, FileFilter, GcStats, IndexError, PathDelta as IndexPathDelta, TrigramIndex,
    WorktreeSnapshot as IndexWorktreeSnapshot, WorktreeView as IndexWorktreeView,
};
use ferret_proto::{
    repo_cache_dir, BlobId, NotifyRequest, NotifyResponse, RegisterRequest, RegisterResponse,
    SearchFlags, SearchRequest, StatusRequest, StatusResponse, SymbolRequest,
    SymbolResponse, WorktreeId, WorktreeStatus, PROTOCOL_VERSION,
};
use ferret_sym::{SymbolIndex, SymbolStore, WorktreeFiles};
use rayon::prelude::*;

use crate::error::DaemonError;
use crate::server::{RequestHandler, SearchSink};

/// Minimum number of missing blobs before parallelizing disk/object reads with Rayon.
const PARALLEL_READ_THRESHOLD: usize = 8;
/// Minimum worktree file count to engage trigram prefiltering before Tree-sitter symbol queries.
const SYMBOL_TRIGRAM_PREFILTER_MIN_FILES: usize = 128;

/// Per-worktree state inside [`DaemonState`].
struct WorktreeSlot {
    repo: RepoPaths,
    worktree_id: WorktreeId,
    view: RwLock<IndexWorktreeView>,
    /// Serializes dirty-path refreshes / git rescans on this worktree only.
    /// Clean queries never acquire this lock (0 ms fast path).
    sync_lock: Mutex<()>,
}

/// Shared multi-worktree daemon backend keyed by one repository's canonical `git_common_dir`.
///
/// Holds:
/// - One shared content-addressed [`TrigramIndex`] (with on-disk segment cache)
/// - One shared content-addressed [`SymbolIndex`] / [`SymbolStore`]
/// - One shared [`RepoLoader`] (loose + packed git object store & binary classification cache)
/// - One shared [`DirtyTracker`] + [`WorktreeWatcher`] (FSEvents / inotify)
/// - Per-worktree CoW [`IndexWorktreeView`]s so every linked worktree shares identical blobs
///   with zero duplicate indexing and serves concurrent queries lock-free.
pub struct DaemonState {
    git_common_dir: PathBuf,
    socket_path: PathBuf,
    cache_dir: PathBuf,
    started_at: Instant,
    loader: Arc<RepoLoader>,
    index: Arc<TrigramIndex>,
    symbols: Arc<SymbolIndex>,
    dirty_tracker: Arc<DirtyTracker>,
    watcher: Mutex<Option<WorktreeWatcher>>,
    worktrees: RwLock<HashMap<WorktreeId, Arc<WorktreeSlot>>>,
    register_locks: Mutex<HashMap<WorktreeId, Arc<Mutex<()>>>>,
    cache_dirty: AtomicBool,
    persist_lock: Mutex<()>,
}

impl DaemonState {
    /// Opens or initializes shared daemon state for `git_common_dir`.
    ///
    /// Automatically loads warm persisted trigram segments and symbol caches from `cache_dir`
    /// (defaulting to [`ferret_proto::repo_cache_dir`] when `cache_dir` is `None`).
    pub fn open(
        git_common_dir: impl AsRef<Path>,
        socket_path: PathBuf,
        cache_dir: Option<PathBuf>,
    ) -> Result<Self, DaemonError> {
        let loader = Arc::new(
            RepoLoader::from_common_dir(git_common_dir.as_ref()).map_err(map_git_error)?,
        );
        let canonical_common = loader.git_common_dir().to_path_buf();
        let cache_dir = cache_dir.unwrap_or_else(|| repo_cache_dir(&canonical_common));

        // Attempt warm startup from persisted trigram index; fall back cleanly if absent/corrupt.
        let index = match TrigramIndex::load(&cache_dir) {
            Ok(loaded) => Arc::new(loaded),
            Err(_) => Arc::new(TrigramIndex::new()),
        };

        // Load persisted symbol cache if present (silently ignores missing/corrupt files).
        let sym_store = Arc::new(SymbolStore::in_cache_dir(&cache_dir));
        let symbols = Arc::new(SymbolIndex::with_store(sym_store));

        let dirty_tracker = Arc::new(DirtyTracker::new());
        let watcher = WorktreeWatcher::new(Arc::clone(&dirty_tracker)).ok();

        Ok(Self {
            git_common_dir: canonical_common,
            socket_path,
            cache_dir,
            started_at: Instant::now(),
            loader,
            index,
            symbols,
            dirty_tracker,
            watcher: Mutex::new(watcher),
            worktrees: RwLock::new(HashMap::new()),
            register_locks: Mutex::new(HashMap::new()),
            cache_dirty: AtomicBool::new(false),
            persist_lock: Mutex::new(()),
        })
    }

    /// Canonical path to the shared `.git` common directory.
    pub fn git_common_dir(&self) -> &Path {
        &self.git_common_dir
    }

    /// Persistent on-disk cache directory for index segments and symbol caches.
    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// Access to the shared [`TrigramIndex`] (useful for diagnostics and tests).
    pub fn trigram_index(&self) -> &Arc<TrigramIndex> {
        &self.index
    }

    /// Access to the shared [`SymbolIndex`].
    pub fn symbol_index(&self) -> &Arc<SymbolIndex> {
        &self.symbols
    }

    /// Access to the shared [`DirtyTracker`].
    pub fn dirty_tracker(&self) -> &Arc<DirtyTracker> {
        &self.dirty_tracker
    }

    /// Persists the shared trigram index segments and symbol cache atomically to `cache_dir`.
    pub fn save_caches(&self) -> Result<(), DaemonError> {
        let _guard = self.persist_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.index.save(&self.cache_dir).map_err(map_index_error)?;
        let _ = self.symbols.store().flush_disk_cache();
        self.cache_dirty.store(false, Ordering::Release);
        Ok(())
    }

    /// Reclaims unreferenced blobs (past `grace_period`) from both the trigram store and symbol store.
    pub fn gc_unreferenced(&self, grace_period: Duration) -> GcStats {
        let gc = self.index.gc_unreferenced(grace_period);
        let live_blobs = self.collect_all_referenced_blobs();
        let _ = self.symbols.gc_unreferenced(&live_blobs);
        gc
    }

    fn collect_all_referenced_blobs(&self) -> HashSet<BlobId> {
        let slots: Vec<Arc<WorktreeSlot>> = {
            let guard = self.worktrees.read().unwrap_or_else(|e| e.into_inner());
            guard.values().cloned().collect()
        };
        let mut live = HashSet::new();
        for slot in slots {
            let snap = slot.view.read().unwrap_or_else(|e| e.into_inner()).snapshot();
            for file in snap.iter() {
                live.insert(file.blob_id);
            }
        }
        live
    }

    fn resolve_worktree(&self, raw_path: &str) -> Result<RepoPaths, DaemonError> {
        let repo = git_resolve_repo(raw_path).map_err(map_git_error)?;
        if repo.git_common_dir != self.git_common_dir {
            return Err(DaemonError::WorktreeNotFound(format!(
                "{raw_path} belongs to {}, not {}",
                repo.git_common_dir.display(),
                self.git_common_dir.display()
            )));
        }
        Ok(repo)
    }

    fn per_worktree_register_lock(&self, wt_id: &WorktreeId) -> Arc<Mutex<()>> {
        let mut guard = self.register_locks.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .entry(wt_id.clone())
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone()
    }

    fn start_watching(&self, repo: &RepoPaths) {
        self.dirty_tracker.register_worktree(repo);
        let mut watcher_guard = self.watcher.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut watcher) = *watcher_guard {
            let _ = watcher.watch_worktree(repo);
        }
    }

    /// Registers or refreshes a worktree, indexing ONLY blobs not already present in the shared
    /// [`TrigramIndex`]. Saves index segments to disk cache when new blobs were indexed.
    fn register_worktree_inner(
        &self,
        repo: RepoPaths,
        skip_if_registered: bool,
    ) -> Result<(Arc<WorktreeSlot>, RegisterResponse), DaemonError> {
        let start = Instant::now();
        let wt_id = repo.worktree_id();
        let reg_lock = self.per_worktree_register_lock(&wt_id);
        let _reg_guard = reg_lock.lock().unwrap_or_else(|e| e.into_inner());

        if skip_if_registered {
            let guard = self.worktrees.read().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = guard.get(&wt_id) {
                let total_files = existing.view.read().unwrap_or_else(|e| e.into_inner()).len();
                let resp = RegisterResponse {
                    worktree_id: wt_id,
                    total_files,
                    newly_indexed_blobs: 0,
                    reused_blobs: total_files,
                    dirty_files: 0,
                    elapsed_ms: start.elapsed().as_millis() as u64,
                };
                return Ok((Arc::clone(existing), resp));
            }
        }

        // Start watching BEFORE loading `.git/index` and clear pre-load dirty queue so any
        // edit occurring concurrently with `load_worktree` is captured by `DirtyTracker`.
        self.start_watching(&repo);
        let _ = self.dirty_tracker.take_dirty(&repo.worktree_root);

        let wt_state = self
            .loader
            .load_worktree(&repo.worktree_root)
            .map_err(map_git_error)?;

        let total_files = wt_state.len();
        let dirty_files = wt_state.files.values().filter(|m| m.is_dirty).count();

        // Partition unique blobs in this worktree into already-indexed vs missing.
        let mut already_indexed = 0usize;
        let mut missing: Vec<(BlobId, PathBuf)> = Vec::new();
        let mut seen: HashSet<BlobId> = HashSet::with_capacity(wt_state.len());

        for (rel_path, meta) in &wt_state.files {
            if !seen.insert(meta.blob_id) {
                continue;
            }
            if self.index.contains_blob(&meta.blob_id) {
                already_indexed += 1;
            } else {
                missing.push((meta.blob_id, repo.worktree_root.join(rel_path)));
            }
        }

        let batch_stats = self.load_and_index_missing_blobs(&missing);
        let newly_indexed_blobs = batch_stats.newly_indexed_blobs;
        let reused_blobs = already_indexed + batch_stats.reused_blobs;

        // Build CoW `WorktreeView` containing only files whose blobs exist in the shared store.
        let entries = wt_state.files.iter().filter_map(|(rel_path, meta)| {
            if self.index.contains_blob(&meta.blob_id) {
                Some((rel_path.clone(), meta.blob_id, meta.size as usize))
            } else {
                None
            }
        });
        let new_view = IndexWorktreeView::from_entries(wt_id.clone(), entries);

        let existing_slot = {
            let guard = self.worktrees.read().unwrap_or_else(|e| e.into_inner());
            guard.get(&wt_id).cloned()
        };

        let slot = match existing_slot {
            Some(slot) => {
                {
                    let _sync = slot.sync_lock.lock().unwrap_or_else(|e| e.into_inner());
                    // Attach new view BEFORE detaching old view so shared blob refcounts never dip to 0.
                    self.index.attach_worktree(&new_view);
                    let old_view = {
                        let mut view_guard = slot.view.write().unwrap_or_else(|e| e.into_inner());
                        std::mem::replace(&mut *view_guard, new_view)
                    };
                    self.index.detach_worktree(&old_view);
                }
                slot
            }
            None => {
                self.index.attach_worktree(&new_view);
                let slot = Arc::new(WorktreeSlot {
                    repo,
                    worktree_id: wt_id.clone(),
                    view: RwLock::new(new_view),
                    sync_lock: Mutex::new(()),
                });
                let mut guard = self.worktrees.write().unwrap_or_else(|e| e.into_inner());
                guard.insert(wt_id.clone(), Arc::clone(&slot));
                slot
            }
        };

        // Persist segments to disk cache when new blobs were indexed so daemon restarts stay warm.
        // 2nd/3rd worktrees with 0 new blobs skip disk save completely for millisecond registration!
        if newly_indexed_blobs > 0 {
            self.cache_dirty.store(true, Ordering::Release);
            let _ = self.save_caches();
        }

        let resp = RegisterResponse {
            worktree_id: wt_id,
            total_files,
            newly_indexed_blobs,
            reused_blobs,
            dirty_files,
            elapsed_ms: start.elapsed().as_millis() as u64,
        };
        Ok((slot, resp))
    }

    fn load_and_index_missing_blobs(
        &self,
        missing: &[(BlobId, PathBuf)],
    ) -> ferret_index::BatchIndexStats {
        if missing.is_empty() {
            return ferret_index::BatchIndexStats::default();
        }

        if missing.len() == 1 {
            let (blob_id, hint) = &missing[0];
            if let Ok(bytes) = self.loader.read_blob(*blob_id, Some(hint.as_path())) {
                let inserted = self.index.index_blob(*blob_id, bytes);
                return ferret_index::BatchIndexStats {
                    newly_indexed_blobs: usize::from(inserted),
                    reused_blobs: usize::from(!inserted),
                    newly_indexed_chunks: 0,
                };
            }
            return ferret_index::BatchIndexStats::default();
        }

        let loaded: Vec<(BlobId, Arc<[u8]>)> = if missing.len() >= PARALLEL_READ_THRESHOLD {
            missing
                .par_iter()
                .filter_map(|(blob_id, hint)| {
                    self.loader
                        .read_blob(*blob_id, Some(hint.as_path()))
                        .ok()
                        .map(|bytes| (*blob_id, Arc::from(bytes)))
                })
                .collect()
        } else {
            missing
                .iter()
                .filter_map(|(blob_id, hint)| {
                    self.loader
                        .read_blob(*blob_id, Some(hint.as_path()))
                        .ok()
                        .map(|bytes| (*blob_id, Arc::from(bytes)))
                })
                .collect()
        };

        self.index.index_blobs_parallel(loaded)
    }

    /// Finds an already-registered worktree slot quickly, auto-registering it if it belongs to
    /// this repository's `git_common_dir`.
    fn get_or_register_slot(&self, raw_worktree_root: &str) -> Result<Arc<WorktreeSlot>, DaemonError> {
        // Fast path: direct lookup using the caller-provided worktree key (zero syscalls!).
        {
            let guard = self.worktrees.read().unwrap_or_else(|e| e.into_inner());
            if let Some(slot) = guard.get(&WorktreeId::new(raw_worktree_root)) {
                return Ok(Arc::clone(slot));
            }
        }

        // Canonicalize & verify repo membership.
        let repo = self.resolve_worktree(raw_worktree_root)?;
        let wt_id = repo.worktree_id();
        {
            let guard = self.worktrees.read().unwrap_or_else(|e| e.into_inner());
            if let Some(slot) = guard.get(&wt_id) {
                return Ok(Arc::clone(slot));
            }
        }

        let (slot, _) = self.register_worktree_inner(repo, true)?;
        Ok(slot)
    }

    /// Freshness synchronization executed before every `SearchRequest` and `SymbolRequest`.
    ///
    /// - **0 ms fast path**: when `DirtyTracker::is_clean` is true AND `<git_dir>/HEAD` +
    ///   `<git_dir>/index` stat fingerprints are unchanged (~2–5 µs), immediately returns an
    ///   O(1) immutable [`IndexWorktreeSnapshot`] with zero write locks and zero barrier wait!
    /// - **Dirty path**: drains dirty paths atomically (before re-stating, so concurrent edits
    ///   re-queue cleanly), re-stats/re-hashes ONLY those paths (or rescans `.git/index` if
    ///   `HEAD`/`index`/rescan fired), indexes only missing blobs, and updates the CoW
    ///   `WorktreeView` + refcounts atomically.
    fn ensure_fresh_snapshot(
        &self,
        raw_worktree_root: &str,
    ) -> Result<(Arc<WorktreeSlot>, IndexWorktreeSnapshot), DaemonError> {
        let slot = self.get_or_register_slot(raw_worktree_root)?;

        // 0 ms fast path: single atomic dirty check + 2-stat HEAD/index check.
        let is_clean = self.dirty_tracker.is_clean(&slot.repo.worktree_root);
        let git_changed = self
            .loader
            .has_git_state_changed(&slot.repo.worktree_root)
            .map_err(map_git_error)?;

        if is_clean && !git_changed {
            let snap = slot.view.read().unwrap_or_else(|e| e.into_inner()).snapshot();
            return Ok((slot, snap));
        }

        // Serialize freshness synchronization on this worktree only.
        let snap = {
            let _sync_guard = slot.sync_lock.lock().unwrap_or_else(|e| e.into_inner());

            // Drain dirty paths BEFORE re-stating so concurrent edits occurring during refresh
            // re-insert into DirtyTracker and are never lost.
            let dirty = self.dirty_tracker.take_dirty(&slot.repo.worktree_root);
            let git_changed = self
                .loader
                .has_git_state_changed(&slot.repo.worktree_root)
                .map_err(map_git_error)?;

            if !dirty.is_empty() || git_changed {
                let git_deltas = if dirty.needs_rescan || git_changed {
                    self.loader
                        .rescan_worktree(&slot.repo.worktree_root)
                        .map_err(map_git_error)?
                        .1
                } else {
                    self.loader
                        .refresh_paths(&slot.repo.worktree_root, &dirty.paths)
                        .map_err(map_git_error)?
                };

                if !git_deltas.is_empty() {
                    self.apply_git_deltas(&slot, &git_deltas);
                }
            }

            slot.view.read().unwrap_or_else(|e| e.into_inner()).snapshot()
        };

        Ok((slot, snap))
    }

    fn apply_git_deltas(&self, slot: &WorktreeSlot, git_deltas: &[GitPathDelta]) {
        // 1. Collect any newly introduced blobs not yet present in the shared BlobStore.
        let mut missing: Vec<(BlobId, PathBuf)> = Vec::new();
        let mut seen: HashSet<BlobId> = HashSet::new();
        for delta in git_deltas {
            if let GitPathDelta::Upserted { path, meta, .. } = delta {
                if seen.insert(meta.blob_id) && !self.index.contains_blob(&meta.blob_id) {
                    missing.push((meta.blob_id, slot.repo.worktree_root.join(path)));
                }
            }
        }

        if !missing.is_empty() {
            let stats = self.load_and_index_missing_blobs(&missing);
            if stats.newly_indexed_blobs > 0 {
                self.cache_dirty.store(true, Ordering::Release);
            }
        }

        // 2. Convert git deltas into index deltas (skipping any transiently unreadable file
        //    and re-queuing it as dirty so the view never references an unindexed BlobId).
        let mut idx_deltas: Vec<IndexPathDelta> = Vec::with_capacity(git_deltas.len());
        let mut retry_dirty: Vec<String> = Vec::new();

        for delta in git_deltas {
            match delta {
                GitPathDelta::Upserted { path, meta, .. } => {
                    if self.index.contains_blob(&meta.blob_id) {
                        idx_deltas.push(IndexPathDelta::upsert(
                            path.clone(),
                            meta.blob_id,
                            meta.size as usize,
                        ));
                    } else {
                        retry_dirty.push(path.clone());
                    }
                }
                GitPathDelta::Removed { path, .. } => {
                    idx_deltas.push(IndexPathDelta::remove(path.clone()));
                }
            }
        }

        if !idx_deltas.is_empty() {
            let mut view_guard = slot.view.write().unwrap_or_else(|e| e.into_inner());
            self.index.apply_worktree_deltas(&mut view_guard, &idx_deltas);
        }

        if !retry_dirty.is_empty() {
            self.dirty_tracker
                .mark_dirty(&slot.repo.worktree_root, retry_dirty);
        }
    }
}

/// Zero-copy adapter exposing a lock-free `ferret_index::WorktreeSnapshot` to `ferret_sym`.
struct IndexWorktreeAdapter<'a>(&'a IndexWorktreeSnapshot);

impl WorktreeFiles for IndexWorktreeAdapter<'_> {
    fn for_each_file(&self, f: &mut dyn FnMut(&str, BlobId)) {
        for file in self.0.iter() {
            f(file.path.as_ref(), file.blob_id);
        }
    }

    fn len_hint(&self) -> usize {
        self.0.len()
    }
}

impl RequestHandler for DaemonState {
    fn register(&self, req: RegisterRequest) -> Result<RegisterResponse, DaemonError> {
        let repo = self.resolve_worktree(&req.worktree_root)?;
        let (_, resp) = self.register_worktree_inner(repo, false)?;
        Ok(resp)
    }

    fn search(&self, mut req: SearchRequest, sink: &mut dyn SearchSink) -> Result<(), DaemonError> {
        let (slot, wt_snap) = self.ensure_fresh_snapshot(&req.worktree_root)?;

        // Normalize any absolute paths inside `flags.paths` to worktree-relative paths.
        if !req.flags.paths.is_empty() {
            let mut norm_paths = Vec::with_capacity(req.flags.paths.len());
            for p in &req.flags.paths {
                let path_obj = Path::new(p);
                if path_obj.is_absolute() {
                    if let Some(rel) = slot.repo.relative_path(path_obj) {
                        norm_paths.push(rel);
                    } else if path_obj == slot.repo.worktree_root
                        || std::fs::canonicalize(path_obj)
                            .is_ok_and(|c| c == slot.repo.worktree_root)
                    {
                        norm_paths.push(".".into());
                    } else {
                        // Path outside this worktree cannot match anything inside it.
                        norm_paths.push(p.clone());
                    }
                } else {
                    norm_paths.push(p.clone());
                }
            }
            req.flags.paths = norm_paths;
        }

        if let Some(k) = req.top_k {
            let threads = std::thread::available_parallelism()
                .map(|n| n.get().clamp(1, 4))
                .unwrap_or(2);
            let res = self
                .index
                .search_top_k(
                    &wt_snap,
                    &req.pattern,
                    &req.extra_patterns,
                    &req.flags,
                    k,
                    threads,
                )
                .map_err(map_index_error)?;
            for ev in res.to_search_events(&req.flags) {
                if !sink.emit(ev) {
                    break;
                }
            }
            return Ok(());
        }

        let cancel = sink.cancel_flag();
        self.index
            .search_streaming(
                &wt_snap,
                &req.pattern,
                &req.extra_patterns,
                &req.flags,
                &cancel,
                |ev| {
                    if sink.emit(ev) {
                        ControlFlow::Continue(())
                    } else {
                        ControlFlow::Break(())
                    }
                },
            )
            .map_err(map_index_error)?;

        Ok(())
    }

    fn symbol(&self, mut req: SymbolRequest) -> Result<SymbolResponse, DaemonError> {
        let (slot, wt_snap) = self.ensure_fresh_snapshot(&req.worktree_root)?;

        // Normalize absolute `path_prefix` to worktree-relative if provided.
        if let Some(ref prefix) = req.path_prefix {
            let p = Path::new(prefix);
            if p.is_absolute() {
                if let Some(rel) = slot.repo.relative_path(p) {
                    req.path_prefix = Some(rel);
                } else if p == slot.repo.worktree_root
                    || std::fs::canonicalize(p).is_ok_and(|c| c == slot.repo.worktree_root)
                {
                    req.path_prefix = None;
                }
            }
        }

        let idx_snap = self.index.snapshot();
        let before_parses = self.symbols.stats().parse_count;

        let read_blob = |blob_id: BlobId, rel_path: &str| -> Option<Arc<[u8]>> {
            if let Some(view) = idx_snap.get_blob(&blob_id) {
                return Some(Arc::clone(&view.data));
            }
            let abs = slot.repo.worktree_root.join(rel_path);
            self.loader
                .read_blob(blob_id, Some(&abs))
                .ok()
                .map(Arc::from)
        };

        // On larger worktrees, use the shared trigram index to narrow candidate files in sub-ms
        // before handing off to Tree-sitter symbol extraction (zero false negatives because
        // `TrigramIndex` folds case identically to `SymbolIndex`'s ASCII case-insensitive scan).
        let resp = if let Some(candidates) =
            trigram_prefilter_for_symbol(&idx_snap, &wt_snap, &req)
        {
            self.symbols.query(&candidates, &req, read_blob)
        } else {
            let adapter = IndexWorktreeAdapter(&wt_snap);
            self.symbols.query(&adapter, &req, read_blob)
        };

        if self.symbols.stats().parse_count > before_parses {
            self.cache_dirty.store(true, Ordering::Release);
        }

        Ok(resp)
    }

    fn notify(&self, req: NotifyRequest) -> Result<NotifyResponse, DaemonError> {
        let repo = self.resolve_worktree(&req.worktree_root)?;
        let wt_id = repo.worktree_id();

        // Ensure worktree is registered in the dirty tracker (and auto-register if unseen).
        let is_registered = {
            let guard = self.worktrees.read().unwrap_or_else(|e| e.into_inner());
            guard.contains_key(&wt_id)
        };
        if !is_registered {
            let _ = self.register_worktree_inner(repo.clone(), true)?;
        }

        if req.paths.is_empty() {
            self.dirty_tracker.mark_rescan(&repo.worktree_root);
            return Ok(NotifyResponse {
                accepted_paths: 0,
                dirty_count: self.dirty_tracker.dirty_count(&repo.worktree_root),
            });
        }

        let accepted_paths = req
            .paths
            .iter()
            .filter(|p| {
                let path = Path::new(p.as_str());
                repo.relative_path(path).is_some() || repo.is_git_state_file(path)
            })
            .count();

        self.dirty_tracker.mark_dirty(&repo.worktree_root, &req.paths);
        let dirty_count = self.dirty_tracker.dirty_count(&repo.worktree_root);

        Ok(NotifyResponse {
            accepted_paths,
            dirty_count,
        })
    }

    fn status(&self, _req: StatusRequest) -> Result<StatusResponse, DaemonError> {
        let idx_stats = self.index.stats();
        let cached_symbol_blobs = self.symbols.cached_blob_count();

        let slots: Vec<Arc<WorktreeSlot>> = {
            let guard = self.worktrees.read().unwrap_or_else(|e| e.into_inner());
            guard.values().cloned().collect()
        };

        let mut worktrees: Vec<WorktreeStatus> = slots
            .into_iter()
            .map(|slot| {
                let (file_count, view_gen) = {
                    let v = slot.view.read().unwrap_or_else(|e| e.into_inner());
                    (v.len(), v.generation())
                };
                let dirty_count = self.dirty_tracker.dirty_count(&slot.repo.worktree_root);
                let dirty_gen = self.dirty_tracker.generation(&slot.repo.worktree_root);
                WorktreeStatus {
                    worktree_id: slot.worktree_id.clone(),
                    file_count,
                    dirty_count,
                    generation: view_gen.max(dirty_gen),
                }
            })
            .collect();

        worktrees.sort_by(|a, b| a.worktree_id.cmp(&b.worktree_id));

        Ok(StatusResponse {
            pid: std::process::id(),
            protocol_version: PROTOCOL_VERSION,
            git_common_dir: self.git_common_dir.display().to_string(),
            socket_path: self.socket_path.display().to_string(),
            uptime_secs: self.started_at.elapsed().as_secs(),
            unique_blobs: idx_stats.unique_blobs,
            total_chunks: idx_stats.total_chunks,
            index_bytes: idx_stats.index_bytes,
            cached_symbol_blobs,
            worktrees,
        })
    }

    fn on_shutdown(&self) {
        if self.cache_dirty.load(Ordering::Acquire) {
            let _ = self.save_caches();
        }
    }
}

/// Uses the trigram index to narrow symbol query candidates when the worktree is large and
/// the requested identifier is an ASCII token of at least 3 bytes.
fn trigram_prefilter_for_symbol(
    idx_snap: &ferret_index::IndexSnapshot,
    wt_snap: &IndexWorktreeSnapshot,
    req: &SymbolRequest,
) -> Option<Vec<(String, BlobId)>> {
    if wt_snap.len() < SYMBOL_TRIGRAM_PREFILTER_MIN_FILES {
        return None;
    }

    let trimmed = req.name.trim();
    let ident = trimmed
        .rsplit_once("::")
        .map(|(_, id)| id.trim())
        .or_else(|| trimmed.rsplit_once('.').map(|(_, id)| id.trim()))
        .unwrap_or(trimmed);

    if ident.len() < 3 || !ident.is_ascii() {
        return None;
    }

    let mut flags = SearchFlags {
        case_insensitive: true,
        fixed_strings: true,
        include_hidden: true,
        ..Default::default()
    };
    if let Some(ref prefix) = req.path_prefix {
        flags.paths.push(prefix.clone());
    }

    let plan = plan_query(ident, &[], &flags).ok()?;
    let filter = FileFilter::from_flags(&flags).ok()?;
    let candidates = idx_snap.candidate_files(wt_snap, &plan, &filter);
    Some(
        candidates
            .into_iter()
            .map(|c| (c.file.path.as_ref().to_owned(), c.file.blob_id))
            .collect(),
    )
}

fn map_git_error(err: GitError) -> DaemonError {
    match err {
        GitError::NotAGitRepo(p) => DaemonError::NotAGitRepo(p.display().to_string()),
        GitError::RepoMismatch {
            worktree,
            expected,
            actual,
        } => DaemonError::WorktreeNotFound(format!(
            "worktree {} belongs to {}, expected {}",
            worktree.display(),
            actual.display(),
            expected.display()
        )),
        other => DaemonError::Internal(other.to_string()),
    }
}

fn map_index_error(err: IndexError) -> DaemonError {
    match err {
        IndexError::InvalidRegex(msg) => DaemonError::InvalidRegex(msg),
        IndexError::UnknownFileType(msg) | IndexError::InvalidGlob(msg) => {
            DaemonError::InvalidRequest(msg)
        }
        IndexError::Io(e) => DaemonError::Io(e),
        other => DaemonError::Internal(other.to_string()),
    }
}
