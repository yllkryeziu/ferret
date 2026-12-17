use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use notify::event::{EventKind, ModifyKind};
use notify::{Config, Event, RecommendedWatcher, RecursiveMode, Watcher};

use crate::error::{GitError, Result};
use crate::repo::{canonicalize_best_effort, normalize_rel_path, RepoPaths};

/// Snapshot of dirty state for a single worktree returned by [`DirtyTracker::take_dirty`]
/// or [`DirtyTracker::peek_dirty`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirtySnapshot {
    /// Git-style `/`-separated relative paths that were modified since the last drain.
    pub paths: Vec<String>,
    /// `true` if a watcher overflow, `.git/index`/`HEAD` change, or `.gitignore` edit
    /// requires a fast `.git/index` + stat rescan.
    pub needs_rescan: bool,
    /// Monotonic generation counter for this worktree at the moment of the snapshot.
    pub generation: u64,
}

impl DirtySnapshot {
    /// Returns `true` when zero dirty paths and no rescan are pending (0 ms fast path).
    #[inline]
    pub fn is_empty(&self) -> bool {
        !self.needs_rescan && self.paths.is_empty()
    }
}

struct DirtyInner {
    paths: HashSet<String>,
    needs_rescan: bool,
}

struct WorktreeSlot {
    worktree_root: PathBuf,
    git_dir: Option<PathBuf>,
    has_dirty: AtomicBool,
    generation: AtomicU64,
    dirty_count: AtomicUsize,
    inner: Mutex<DirtyInner>,
}

impl WorktreeSlot {
    fn new(worktree_root: PathBuf, git_dir: Option<PathBuf>) -> Self {
        Self {
            worktree_root,
            git_dir,
            has_dirty: AtomicBool::new(false),
            generation: AtomicU64::new(0),
            dirty_count: AtomicUsize::new(0),
            inner: Mutex::new(DirtyInner {
                paths: HashSet::new(),
                needs_rescan: false,
            }),
        }
    }

    #[inline]
    fn is_clean(&self) -> bool {
        !self.has_dirty.load(Ordering::Acquire)
    }

    #[inline]
    fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    #[inline]
    fn dirty_count(&self) -> usize {
        self.dirty_count.load(Ordering::Acquire)
    }

    fn mark_paths(&self, rel_paths: Vec<String>, trigger_rescan: bool) -> u64 {
        if rel_paths.is_empty() && !trigger_rescan {
            return self.generation();
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        for p in rel_paths {
            guard.paths.insert(p);
        }
        if trigger_rescan {
            guard.needs_rescan = true;
        }
        let count = guard.paths.len();
        self.dirty_count.store(count, Ordering::Release);
        let gen = self.generation.fetch_add(1, Ordering::AcqRel) + 1;
        self.has_dirty.store(true, Ordering::Release);
        gen
    }

    fn mark_rescan(&self) -> u64 {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.needs_rescan = true;
        let gen = self.generation.fetch_add(1, Ordering::AcqRel) + 1;
        self.has_dirty.store(true, Ordering::Release);
        gen
    }

    fn peek(&self) -> DirtySnapshot {
        // Zero-cost fast path: single atomic load, no mutex acquisition, no allocation.
        if !self.has_dirty.load(Ordering::Acquire) {
            return DirtySnapshot {
                paths: Vec::new(),
                needs_rescan: false,
                generation: self.generation.load(Ordering::Acquire),
            };
        }
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut paths: Vec<String> = guard.paths.iter().cloned().collect();
        paths.sort();
        DirtySnapshot {
            paths,
            needs_rescan: guard.needs_rescan,
            generation: self.generation.load(Ordering::Acquire),
        }
    }

    fn take(&self) -> DirtySnapshot {
        // Zero-cost fast path: single atomic load, no mutex acquisition, no allocation.
        if !self.has_dirty.load(Ordering::Acquire) {
            return DirtySnapshot {
                paths: Vec::new(),
                needs_rescan: false,
                generation: self.generation.load(Ordering::Acquire),
            };
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut paths: Vec<String> = guard.paths.drain().collect();
        paths.sort();
        let needs_rescan = std::mem::replace(&mut guard.needs_rescan, false);
        self.dirty_count.store(0, Ordering::Release);
        self.has_dirty.store(false, Ordering::Release);
        let generation = self.generation.load(Ordering::Acquire);
        DirtySnapshot {
            paths,
            needs_rescan,
            generation,
        }
    }
}

/// Thread-safe dirty-path tracker shared across one repository's worktrees.
///
/// Designed for a zero-cost read fast path: when `dirty_paths` is empty and no rescan
/// is pending, [`Self::is_clean`] and [`Self::take_dirty`] execute a single atomic load
/// without locking any mutex or waiting on a filesystem cookie barrier.
pub struct DirtyTracker {
    slots: RwLock<HashMap<PathBuf, Arc<WorktreeSlot>>>,
    /// Cache mapping uncanonicalized worktree paths (e.g. `/var/...` on macOS) to canonical roots.
    aliases: RwLock<HashMap<PathBuf, PathBuf>>,
}

impl Default for DirtyTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl DirtyTracker {
    /// Create a new empty [`DirtyTracker`].
    pub fn new() -> Self {
        Self {
            slots: RwLock::new(HashMap::new()),
            aliases: RwLock::new(HashMap::new()),
        }
    }

    /// Register a worktree with its resolved [`RepoPaths`] so filesystem events on both
    /// `worktree_root` and `git_dir` (for linked worktrees) route to this slot.
    pub fn register_worktree(&self, repo: &RepoPaths) {
        let mut guard = self.slots.write().unwrap_or_else(|e| e.into_inner());
        guard
            .entry(repo.worktree_root.clone())
            .and_modify(|slot| {
                // If previously auto-created without git_dir, replace with full metadata while preserving dirty state.
                if slot.git_dir.is_none() {
                    let prev = slot.peek();
                    let new_slot = Arc::new(WorktreeSlot::new(
                        repo.worktree_root.clone(),
                        Some(repo.git_dir.clone()),
                    ));
                    new_slot
                        .generation
                        .store(prev.generation, Ordering::Release);
                    if !prev.is_empty() {
                        let mut inner = new_slot.inner.lock().unwrap_or_else(|e| e.into_inner());
                        for p in prev.paths {
                            inner.paths.insert(p);
                        }
                        inner.needs_rescan = prev.needs_rescan;
                        new_slot
                            .dirty_count
                            .store(inner.paths.len(), Ordering::Release);
                        new_slot.has_dirty.store(true, Ordering::Release);
                    }
                    *slot = new_slot;
                }
            })
            .or_insert_with(|| {
                Arc::new(WorktreeSlot::new(
                    repo.worktree_root.clone(),
                    Some(repo.git_dir.clone()),
                ))
            });
    }

    /// Unregister a worktree from tracking.
    pub fn unregister_worktree(&self, worktree_root: impl AsRef<Path>) {
        let key = self.canonical_key(worktree_root.as_ref());
        let mut guard = self.slots.write().unwrap_or_else(|e| e.into_inner());
        guard.remove(&key);
    }

    /// Explicitly mark `paths` dirty in `worktree_root` (used by `ferret notify` edit hooks
    /// and the OS filesystem watcher).
    ///
    /// Accepts either worktree-relative paths (`"src/lib.rs"`) or absolute paths inside
    /// `worktree_root`. Returns the updated worktree generation counter.
    pub fn mark_dirty<I, P>(&self, worktree_root: impl AsRef<Path>, paths: I) -> u64
    where
        I: IntoIterator<Item = P>,
        P: AsRef<Path>,
    {
        let slot = self.get_or_create_slot(worktree_root.as_ref());
        let mut rel_paths = Vec::new();
        let mut trigger_rescan = false;

        for p in paths {
            match classify_path_for_slot(&slot, p.as_ref()) {
                PathClass::File(rel) => {
                    if is_ignore_config_rel(&rel) {
                        trigger_rescan = true;
                    }
                    rel_paths.push(rel);
                }
                PathClass::GitState => {
                    trigger_rescan = true;
                }
                PathClass::Ignore => {}
            }
        }

        slot.mark_paths(rel_paths, trigger_rescan)
    }

    /// Mark `worktree_root` as requiring a fast `.git/index` + stat rescan
    /// (e.g. after watcher overflow or `.git/index` / `.git/HEAD` change).
    pub fn mark_rescan(&self, worktree_root: impl AsRef<Path>) -> u64 {
        let slot = self.get_or_create_slot(worktree_root.as_ref());
        slot.mark_rescan()
    }

    /// Mark every registered worktree as needing a rescan (used on global watcher errors/overflow).
    pub fn mark_all_rescan(&self) {
        let slots: Vec<Arc<WorktreeSlot>> = {
            let guard = self.slots.read().unwrap_or_else(|e| e.into_inner());
            guard.values().cloned().collect()
        };
        for slot in slots {
            slot.mark_rescan();
        }
    }

    /// Zero-cost check: returns `true` if `worktree_root` has no dirty paths and no pending rescan.
    pub fn is_clean(&self, worktree_root: impl AsRef<Path>) -> bool {
        match self.find_slot(worktree_root.as_ref()) {
            Some(slot) => slot.is_clean(),
            None => true,
        }
    }

    /// Number of currently queued dirty paths for `worktree_root` (lock-free).
    pub fn dirty_count(&self, worktree_root: impl AsRef<Path>) -> usize {
        match self.find_slot(worktree_root.as_ref()) {
            Some(slot) => slot.dirty_count(),
            None => 0,
        }
    }

    /// Current monotonic generation counter for `worktree_root` (lock-free).
    pub fn generation(&self, worktree_root: impl AsRef<Path>) -> u64 {
        match self.find_slot(worktree_root.as_ref()) {
            Some(slot) => slot.generation(),
            None => 0,
        }
    }

    /// Non-destructively inspect the current dirty paths and rescan flag for `worktree_root`.
    pub fn peek_dirty(&self, worktree_root: impl AsRef<Path>) -> DirtySnapshot {
        match self.find_slot(worktree_root.as_ref()) {
            Some(slot) => slot.peek(),
            None => DirtySnapshot {
                paths: Vec::new(),
                needs_rescan: false,
                generation: 0,
            },
        }
    }

    /// Atomically drain and clear all dirty paths and the rescan flag for `worktree_root`.
    ///
    /// Fast path: when clean, executes an atomic load with zero mutex contention or allocation.
    pub fn take_dirty(&self, worktree_root: impl AsRef<Path>) -> DirtySnapshot {
        match self.find_slot(worktree_root.as_ref()) {
            Some(slot) => slot.take(),
            None => DirtySnapshot {
                paths: Vec::new(),
                needs_rescan: false,
                generation: 0,
            },
        }
    }

    /// Process a raw `notify` event (exposed for integration and deterministic unit tests).
    pub fn handle_notify_event(&self, res: std::result::Result<Event, notify::Error>) {
        let event = match res {
            Ok(ev) => ev,
            Err(_) => {
                self.mark_all_rescan();
                return;
            }
        };

        // Never dirty files on read-only access events.
        if matches!(event.kind, EventKind::Access(_)) {
            return;
        }

        let slots: Vec<Arc<WorktreeSlot>> = {
            let guard = self.slots.read().unwrap_or_else(|e| e.into_inner());
            guard.values().cloned().collect()
        };
        if slots.is_empty() {
            return;
        }

        // Watcher overflow / dropped events / OS rescan hint.
        if event.need_rescan() {
            if event.paths.is_empty() {
                for slot in &slots {
                    slot.mark_rescan();
                }
            } else {
                let mut matched_any = false;
                for path in &event.paths {
                    if let Some(slot) = find_best_slot_for_event_path(&slots, path) {
                        slot.mark_rescan();
                        matched_any = true;
                    }
                }
                if !matched_any {
                    for slot in &slots {
                        slot.mark_rescan();
                    }
                }
            }
            return;
        }

        // Group paths by affected worktree so each worktree gets a single batch update.
        let mut per_slot: HashMap<PathBuf, (Arc<WorktreeSlot>, Vec<String>, bool)> = HashMap::new();

        for path in &event.paths {
            let Some(slot) = find_best_slot_for_event_path(&slots, path) else {
                continue;
            };

            // Check if the event targeted the worktree root directory itself.
            if path == &slot.worktree_root {
                if !matches!(event.kind, EventKind::Modify(ModifyKind::Metadata(_))) {
                    let entry = per_slot
                        .entry(slot.worktree_root.clone())
                        .or_insert_with(|| (slot.clone(), Vec::new(), false));
                    entry.2 = true;
                }
                continue;
            }

            match classify_path_for_slot(&slot, path) {
                PathClass::File(rel) => {
                    let trigger_rescan = is_ignore_config_rel(&rel);
                    let entry = per_slot
                        .entry(slot.worktree_root.clone())
                        .or_insert_with(|| (slot.clone(), Vec::new(), false));
                    entry.1.push(rel);
                    if trigger_rescan {
                        entry.2 = true;
                    }
                }
                PathClass::GitState => {
                    let entry = per_slot
                        .entry(slot.worktree_root.clone())
                        .or_insert_with(|| (slot.clone(), Vec::new(), false));
                    entry.2 = true;
                }
                PathClass::Ignore => {}
            }
        }

        for (_, (slot, paths, trigger_rescan)) in per_slot {
            slot.mark_paths(paths, trigger_rescan);
        }
    }

    fn find_slot(&self, worktree_root: &Path) -> Option<Arc<WorktreeSlot>> {
        // Fast path: caller passed the exact canonical key already stored in `slots`.
        {
            let guard = self.slots.read().unwrap_or_else(|e| e.into_inner());
            if let Some(slot) = guard.get(worktree_root) {
                return Some(slot.clone());
            }
        }
        // Alias cache lookup (handles `/var/...` -> `/private/var/...` on macOS without syscalls).
        let aliased = {
            let aliases = self.aliases.read().unwrap_or_else(|e| e.into_inner());
            aliases.get(worktree_root).cloned()
        };
        if let Some(canon) = aliased {
            let guard = self.slots.read().unwrap_or_else(|e| e.into_inner());
            return guard.get(&canon).cloned();
        }

        // Slow path: canonicalize once and remember alias.
        let canon = self.canonical_key(worktree_root);
        let guard = self.slots.read().unwrap_or_else(|e| e.into_inner());
        guard.get(&canon).cloned()
    }

    fn get_or_create_slot(&self, worktree_root: &Path) -> Arc<WorktreeSlot> {
        if let Some(slot) = self.find_slot(worktree_root) {
            return slot;
        }
        let canon = self.canonical_key(worktree_root);
        let mut guard = self.slots.write().unwrap_or_else(|e| e.into_inner());
        guard
            .entry(canon.clone())
            .or_insert_with(|| Arc::new(WorktreeSlot::new(canon, None)))
            .clone()
    }

    fn canonical_key(&self, path: &Path) -> PathBuf {
        let canon = canonicalize_best_effort(path).unwrap_or_else(|| path.to_path_buf());
        if canon != path {
            let mut aliases = self.aliases.write().unwrap_or_else(|e| e.into_inner());
            aliases.insert(path.to_path_buf(), canon.clone());
        }
        canon
    }
}

/// Cross-platform filesystem watcher (FSEvents on macOS, inotify on Linux) feeding a [`DirtyTracker`].
pub struct WorktreeWatcher {
    watcher: RecommendedWatcher,
    tracker: Arc<DirtyTracker>,
    watched: HashMap<PathBuf, RepoPaths>,
}

impl WorktreeWatcher {
    /// Create a new [`WorktreeWatcher`] backed by the platform's recommended native backend.
    pub fn new(tracker: Arc<DirtyTracker>) -> Result<Self> {
        let cb_tracker = Arc::clone(&tracker);
        let watcher = RecommendedWatcher::new(
            move |res| {
                cb_tracker.handle_notify_event(res);
            },
            Config::default(),
        )
        .map_err(|e| GitError::Watcher(e.to_string()))?;

        Ok(Self {
            watcher,
            tracker,
            watched: HashMap::new(),
        })
    }

    /// Start watching a worktree (and its linked `git_dir` when `git_dir` lies outside
    /// `worktree_root`, so `git checkout` / `git add` in linked worktrees is captured).
    pub fn watch_worktree(&mut self, repo: &RepoPaths) -> Result<()> {
        self.tracker.register_worktree(repo);
        if self.watched.contains_key(&repo.worktree_root) {
            return Ok(());
        }

        self.watcher
            .watch(&repo.worktree_root, RecursiveMode::Recursive)
            .map_err(|e| {
                GitError::Watcher(format!(
                    "failed to watch worktree {}: {e}",
                    repo.worktree_root.display()
                ))
            })?;

        if repo.is_linked_worktree() && !repo.git_dir.starts_with(&repo.worktree_root) {
            if let Err(e) = self
                .watcher
                .watch(&repo.git_dir, RecursiveMode::NonRecursive)
            {
                let _ = self.watcher.unwatch(&repo.worktree_root);
                return Err(GitError::Watcher(format!(
                    "failed to watch linked git_dir {}: {e}",
                    repo.git_dir.display()
                )));
            }
        }

        self.watched
            .insert(repo.worktree_root.clone(), repo.clone());
        Ok(())
    }

    /// Stop watching `worktree_root` and unregister it from the [`DirtyTracker`].
    pub fn unwatch_worktree(&mut self, worktree_root: impl AsRef<Path>) -> Result<()> {
        let key = canonicalize_best_effort(worktree_root.as_ref())
            .unwrap_or_else(|| worktree_root.as_ref().to_path_buf());
        if let Some(repo) = self.watched.remove(&key) {
            let _ = self.watcher.unwatch(&repo.worktree_root);
            if repo.is_linked_worktree() && !repo.git_dir.starts_with(&repo.worktree_root) {
                let _ = self.watcher.unwatch(&repo.git_dir);
            }
        }
        self.tracker.unregister_worktree(&key);
        Ok(())
    }

    /// Access the shared [`DirtyTracker`].
    #[inline]
    pub fn tracker(&self) -> &Arc<DirtyTracker> {
        &self.tracker
    }

    /// Number of currently watched worktrees.
    #[inline]
    pub fn watched_count(&self) -> usize {
        self.watched.len()
    }
}

enum PathClass {
    File(String),
    GitState,
    Ignore,
}

fn find_best_slot_for_event_path(
    slots: &[Arc<WorktreeSlot>],
    event_path: &Path,
) -> Option<Arc<WorktreeSlot>> {
    // 1. Check exact/prefix match against any registered linked `git_dir` first,
    //    because linked worktrees have `git_dir` inside the main repo's `.git/worktrees/<name>`!
    let mut best_git: Option<(usize, Arc<WorktreeSlot>)> = None;
    for slot in slots {
        if let Some(ref gd) = slot.git_dir {
            if event_path.starts_with(gd) {
                let len = gd.as_os_str().len();
                if best_git.as_ref().is_none_or(|(best_len, _)| len > *best_len) {
                    best_git = Some((len, slot.clone()));
                }
            }
        }
    }
    if let Some((_, slot)) = best_git {
        return Some(slot);
    }

    // 2. Longest-prefix match against `worktree_root`.
    let mut best_wt: Option<(usize, Arc<WorktreeSlot>)> = None;
    for slot in slots {
        if event_path.starts_with(&slot.worktree_root) {
            let len = slot.worktree_root.as_os_str().len();
            if best_wt.as_ref().is_none_or(|(best_len, _)| len > *best_len) {
                best_wt = Some((len, slot.clone()));
            }
        }
    }
    if let Some((_, slot)) = best_wt {
        return Some(slot);
    }

    // 3. Fallback: try canonicalizing `event_path` (handles macOS symlinked paths).
    let canon = canonicalize_best_effort(event_path)?;
    if canon == event_path {
        return None;
    }
    find_best_slot_for_event_path(slots, &canon)
}

fn classify_path_for_slot(slot: &WorktreeSlot, path: &Path) -> PathClass {
    if path.is_absolute() {
        if let Some(ref gd) = slot.git_dir {
            let rel_git = path.strip_prefix(gd).ok().map(Path::to_path_buf).or_else(|| {
                canonicalize_best_effort(path)
                    .and_then(|c| c.strip_prefix(gd).ok().map(Path::to_path_buf))
            });
            if let Some(rel) = rel_git {
                return match rel.to_str() {
                    Some("index") | Some("HEAD") => PathClass::GitState,
                    _ => PathClass::Ignore,
                };
            }
        }

        let rel_inside_wt = if let Ok(r) = path.strip_prefix(&slot.worktree_root) {
            Some(r.to_path_buf())
        } else {
            canonicalize_best_effort(path)
                .and_then(|c| c.strip_prefix(&slot.worktree_root).ok().map(Path::to_path_buf))
        };

        let Some(rel_path) = rel_inside_wt else {
            return PathClass::Ignore;
        };

        // Check `.git/index` or `.git/HEAD` inside normal worktree.
        if let Ok(git_rel) = rel_path.strip_prefix(".git") {
            return match git_rel.to_str() {
                Some("index") | Some("HEAD") => PathClass::GitState,
                _ => PathClass::Ignore,
            };
        }

        match normalize_rel_path(&rel_path) {
            Some(norm) => PathClass::File(norm),
            None => PathClass::Ignore,
        }
    } else {
        if let Ok(git_rel) = path.strip_prefix(".git") {
            return match git_rel.to_str() {
                Some("index") | Some("HEAD") => PathClass::GitState,
                _ => PathClass::Ignore,
            };
        }
        match normalize_rel_path(path) {
            Some(norm) => PathClass::File(norm),
            None => PathClass::Ignore,
        }
    }
}

fn is_ignore_config_rel(rel: &str) -> bool {
    let fname = rel.rsplit('/').next().unwrap_or(rel);
    matches!(fname, ".gitignore" | ".ignore" | ".rgignore")
}
