use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use ferret_proto::BlobId;
use serde::{Deserialize, Serialize};

use crate::error::SymError;
use crate::extract::extract_blob_symbols;
use crate::lang::Language;
use crate::model::BlobSymbols;

/// On-disk schema version for persisted symbol caches.
const DISK_CACHE_VERSION: u32 = 1;

/// Default cache filename inside a repository's cache directory.
pub const DEFAULT_CACHE_FILENAME: &str = "symbols.v1.json";

/// Runtime statistics for [`SymbolStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SymbolStoreStats {
    pub cached_blobs: usize,
    pub parse_count: u64,
    pub cache_hits: u64,
}

#[derive(Debug, Serialize, Deserialize)]
struct PersistedSymbolCache {
    version: u32,
    entries: HashMap<BlobId, BlobSymbols>,
}

/// Thread-safe, content-addressed cache of Tree-sitter [`BlobSymbols`] keyed by [`BlobId`].
///
/// Identical file contents across multiple linked git worktrees hash to the same [`BlobId`] and
/// are parsed strictly once.
#[derive(Debug, Default)]
pub struct SymbolStore {
    entries: RwLock<HashMap<BlobId, Arc<BlobSymbols>>>,
    parse_count: AtomicU64,
    cache_hits: AtomicU64,
    disk_cache_path: Option<PathBuf>,
}

impl SymbolStore {
    /// Creates an empty in-memory symbol store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a symbol store backed by an optional on-disk cache file at `cache_path`.
    ///
    /// If `cache_path` already exists and has a matching schema version, its cached `BlobSymbols`
    /// are preloaded into memory. Corrupt or incompatible cache files are silently ignored so
    /// startup never fails on stale disk state.
    pub fn with_disk_cache(cache_path: impl Into<PathBuf>) -> Self {
        let path = cache_path.into();
        let store = Self {
            entries: RwLock::new(HashMap::new()),
            parse_count: AtomicU64::new(0),
            cache_hits: AtomicU64::new(0),
            disk_cache_path: Some(path.clone()),
        };
        if path.exists() {
            let _ = store.load_from_disk(&path);
        }
        store
    }

    /// Creates a symbol store whose optional disk cache lives inside `cache_dir/symbols.v1.json`.
    pub fn in_cache_dir(cache_dir: impl AsRef<Path>) -> Self {
        Self::with_disk_cache(cache_dir.as_ref().join(DEFAULT_CACHE_FILENAME))
    }

    /// Looks up cached [`BlobSymbols`] for `blob_id` without parsing.
    pub fn get(&self, blob_id: BlobId) -> Option<Arc<BlobSymbols>> {
        let guard = self.entries.read().expect("SymbolStore lock poisoned");
        let found = guard.get(&blob_id).cloned();
        if found.is_some() {
            self.cache_hits.fetch_add(1, Ordering::Relaxed);
        }
        found
    }

    /// Looks up cached [`BlobSymbols`] for `blob_id` without incrementing hit counters.
    pub fn peek(&self, blob_id: BlobId) -> Option<Arc<BlobSymbols>> {
        let guard = self.entries.read().expect("SymbolStore lock poisoned");
        guard.get(&blob_id).cloned()
    }

    /// Returns `true` if `blob_id` is already cached.
    pub fn contains(&self, blob_id: BlobId) -> bool {
        let guard = self.entries.read().expect("SymbolStore lock poisoned");
        guard.contains_key(&blob_id)
    }

    /// Inserts pre-extracted [`BlobSymbols`] for `blob_id`.
    pub fn insert(&self, blob_id: BlobId, symbols: Arc<BlobSymbols>) {
        let mut guard = self.entries.write().expect("SymbolStore lock poisoned");
        guard.insert(blob_id, symbols);
    }

    /// Batch-inserts multiple `(BlobId, Arc<BlobSymbols>)` entries under a single write lock.
    pub fn insert_batch(&self, batch: impl IntoIterator<Item = (BlobId, Arc<BlobSymbols>)>) {
        let mut guard = self.entries.write().expect("SymbolStore lock poisoned");
        for (blob_id, symbols) in batch {
            guard.entry(blob_id).or_insert(symbols);
        }
    }

    /// Fetches `blob_id` from cache, or parses `bytes` with Tree-sitter (outside any lock),
    /// caches the result, and returns it.
    pub fn get_or_parse(
        &self,
        blob_id: BlobId,
        lang: Language,
        bytes: &[u8],
    ) -> Result<Arc<BlobSymbols>, SymError> {
        if let Some(existing) = self.get(blob_id) {
            return Ok(existing);
        }

        let parsed = Arc::new(extract_blob_symbols(lang, bytes)?);
        self.parse_count.fetch_add(1, Ordering::Relaxed);

        let mut guard = self.entries.write().expect("SymbolStore lock poisoned");
        let entry = guard.entry(blob_id).or_insert_with(|| Arc::clone(&parsed));
        Ok(Arc::clone(entry))
    }

    /// Records `n` external parses (used when `SymbolIndex` parses uncached blobs in parallel).
    pub(crate) fn record_parses(&self, n: u64) {
        if n > 0 {
            self.parse_count.fetch_add(n, Ordering::Relaxed);
        }
    }

    /// Records `n` batch cache hits.
    pub(crate) fn record_hits(&self, n: u64) {
        if n > 0 {
            self.cache_hits.fetch_add(n, Ordering::Relaxed);
        }
    }

    /// Batch lookup of multiple `BlobId`s under a single shared read lock.
    pub(crate) fn get_many(&self, blob_ids: &[BlobId]) -> HashMap<BlobId, Arc<BlobSymbols>> {
        let guard = self.entries.read().expect("SymbolStore lock poisoned");
        let mut out = HashMap::new();
        let mut hits = 0u64;
        for &id in blob_ids {
            if out.contains_key(&id) {
                continue;
            }
            if let Some(sym) = guard.get(&id) {
                out.insert(id, Arc::clone(sym));
                hits += 1;
            }
        }
        drop(guard);
        self.record_hits(hits);
        out
    }

    /// Number of unique cached blobs.
    pub fn len(&self) -> usize {
        self.entries.read().expect("SymbolStore lock poisoned").len()
    }

    /// Returns `true` when no blobs are cached.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Reclaims cached symbol entries for blobs no longer present in `live_blobs`.
    /// Returns the number of evicted entries.
    pub fn retain_blobs(&self, live_blobs: &HashSet<BlobId>) -> usize {
        let mut guard = self.entries.write().expect("SymbolStore lock poisoned");
        let before = guard.len();
        guard.retain(|blob_id, _| live_blobs.contains(blob_id));
        before - guard.len()
    }

    /// Removes all cached entries from memory.
    pub fn clear(&self) {
        let mut guard = self.entries.write().expect("SymbolStore lock poisoned");
        guard.clear();
    }

    /// Returns current cache size, total Tree-sitter parse count, and cache hit count.
    pub fn stats(&self) -> SymbolStoreStats {
        SymbolStoreStats {
            cached_blobs: self.len(),
            parse_count: self.parse_count.load(Ordering::Relaxed),
            cache_hits: self.cache_hits.load(Ordering::Relaxed),
        }
    }

    /// Persists the store to its configured `disk_cache_path` (if any).
    pub fn flush_disk_cache(&self) -> Result<bool, SymError> {
        let Some(ref path) = self.disk_cache_path else {
            return Ok(false);
        };
        self.save_to_disk(path)?;
        Ok(true)
    }

    /// Atomically persists all cached `BlobSymbols` to `path`.
    pub fn save_to_disk(&self, path: &Path) -> Result<(), SymError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }

        let snapshot: HashMap<BlobId, BlobSymbols> = {
            let guard = self.entries.read().expect("SymbolStore lock poisoned");
            guard
                .iter()
                .map(|(&id, syms)| (id, (**syms).clone()))
                .collect()
        };

        let payload = PersistedSymbolCache {
            version: DISK_CACHE_VERSION,
            entries: snapshot,
        };
        let bytes = serde_json::to_vec(&payload)?;

        let tmp_name = format!(
            ".{}.tmp.{}",
            path.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("symbols"),
            std::process::id()
        );
        let tmp_path = path.with_file_name(tmp_name);
        fs::write(&tmp_path, bytes)?;
        fs::rename(&tmp_path, path)?;
        Ok(())
    }

    /// Loads cached `BlobSymbols` from `path`, merging into memory. Returns the number of entries
    /// loaded (0 if schema version mismatches).
    pub fn load_from_disk(&self, path: &Path) -> Result<usize, SymError> {
        let bytes = fs::read(path)?;
        let payload: PersistedSymbolCache = serde_json::from_slice(&bytes)?;
        if payload.version != DISK_CACHE_VERSION {
            return Ok(0);
        }
        let count = payload.entries.len();
        let mut guard = self.entries.write().expect("SymbolStore lock poisoned");
        for (blob_id, syms) in payload.entries {
            guard.entry(blob_id).or_insert_with(|| Arc::new(syms));
        }
        Ok(count)
    }
}
