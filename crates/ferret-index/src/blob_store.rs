use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ferret_proto::BlobId;

use crate::chunk::{count_lines, split_into_line_chunks, CHUNK_TARGET_BYTES};

/// Dense monotonically allocated chunk identifier.
pub type ChunkId = u32;

const VIEW_SHARDS: usize = 64;
const CHUNK_PAGE_SIZE: usize = 1024;

/// Metadata for a single line-aligned chunk within a blob.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkRecord {
    pub chunk_id: ChunkId,
    pub byte_start: u32,
    pub byte_end: u32,
    pub start_line: u32,
    pub line_count: u32,
    /// True if the folded representation of this chunk has fewer than 3 bytes
    /// (meaning it emits zero trigrams, so 2-char bigram lookups must include it).
    pub is_short: bool,
}

/// Immutable view of an indexed blob and its line-aligned chunks.
#[derive(Debug, Clone)]
pub struct BlobView {
    pub blob_id: BlobId,
    pub data: Arc<[u8]>,
    pub chunks: Arc<[ChunkRecord]>,
    pub total_lines: u32,
}

impl BlobView {
    #[inline]
    pub fn bytes(&self) -> &[u8] {
        &self.data
    }

    #[inline]
    pub fn chunk_bytes(&self, chunk_index: usize) -> &[u8] {
        let rec = &self.chunks[chunk_index];
        &self.data[rec.byte_start as usize..rec.byte_end as usize]
    }

    #[inline]
    pub fn byte_size(&self) -> usize {
        self.data.len() + self.chunks.len() * std::mem::size_of::<ChunkRecord>()
    }
}

/// Maps a global [`ChunkId`] back to its owning blob and chunk index within that blob.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkLocation {
    pub blob_id: BlobId,
    pub chunk_index: u32,
}

/// Compact immutable/CoW bitset of tombstoned (GC'd) chunk IDs.
#[derive(Debug, Clone, Default)]
pub struct DeadChunkSet {
    words: Vec<u64>,
    count: usize,
}

impl DeadChunkSet {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[inline]
    pub fn dead_count(&self) -> usize {
        self.count
    }

    #[inline]
    pub fn is_dead(&self, chunk_id: ChunkId) -> bool {
        let idx = (chunk_id as usize) >> 6;
        if idx >= self.words.len() {
            return false;
        }
        (self.words[idx] & (1u64 << (chunk_id & 63))) != 0
    }

    pub fn mark_dead(&mut self, chunk_id: ChunkId) {
        let idx = (chunk_id as usize) >> 6;
        if idx >= self.words.len() {
            self.words.resize(idx + 1, 0);
        }
        let mask = 1u64 << (chunk_id & 63);
        if (self.words[idx] & mask) == 0 {
            self.words[idx] |= mask;
            self.count += 1;
        }
    }

    /// Removes dead chunk IDs from a sorted slice in-place.
    pub fn filter_live(&self, ids: &mut Vec<u32>) {
        if self.count == 0 {
            return;
        }
        ids.retain(|&id| !self.is_dead(id));
    }
}

#[derive(Debug, Clone, Copy)]
struct RefMeta {
    ref_count: usize,
    unreferenced_since: Option<Instant>,
}

/// Result statistics returned by [`BlobStore::gc_unreferenced`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GcStats {
    pub reclaimed_blobs: usize,
    pub reclaimed_chunks: usize,
    pub reclaimed_bytes: usize,
    pub still_in_grace_period: usize,
    pub reclaimed_blob_ids: Vec<BlobId>,
    pub reclaimed_chunk_ids: Vec<ChunkId>,
}

type ChunkPage = [Option<ChunkLocation>; CHUNK_PAGE_SIZE];

/// Content-addressed blob storage with reference counting, grace-period reclamation,
/// and lock-free copy-on-write snapshots so active searches never dangle.
#[derive(Debug, Clone)]
pub struct BlobStore {
    views: [Arc<HashMap<BlobId, Arc<BlobView>>>; VIEW_SHARDS],
    chunk_pages: Vec<Arc<ChunkPage>>,
    refs: HashMap<BlobId, RefMeta>,
    next_chunk_id: ChunkId,
    total_chunks: usize,
    total_bytes: usize,
}

impl Default for BlobStore {
    fn default() -> Self {
        Self::new()
    }
}

impl BlobStore {
    pub fn new() -> Self {
        Self {
            views: std::array::from_fn(|_| Arc::new(HashMap::new())),
            chunk_pages: Vec::new(),
            refs: HashMap::new(),
            next_chunk_id: 0,
            total_chunks: 0,
            total_bytes: 0,
        }
    }

    #[inline]
    fn shard_idx(blob_id: &BlobId) -> usize {
        (blob_id.0[0] as usize) & (VIEW_SHARDS - 1)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.refs.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.refs.is_empty()
    }

    #[inline]
    pub fn total_chunks(&self) -> usize {
        self.total_chunks
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    #[inline]
    pub fn next_chunk_id(&self) -> ChunkId {
        self.next_chunk_id
    }

    /// Ensures `next_chunk_id >= min_id` (used when restoring persisted dead-chunk tombstones
    /// so freshly allocated chunks never collide with previously GC'd chunk IDs).
    #[inline]
    pub(crate) fn ensure_min_next_chunk_id(&mut self, min_id: ChunkId) {
        if self.next_chunk_id < min_id {
            self.next_chunk_id = min_id;
        }
    }

    #[inline]
    pub fn contains(&self, blob_id: &BlobId) -> bool {
        self.refs.contains_key(blob_id)
    }

    #[inline]
    pub fn get(&self, blob_id: &BlobId) -> Option<Arc<BlobView>> {
        self.views[Self::shard_idx(blob_id)].get(blob_id).cloned()
    }

    #[inline]
    pub fn get_bytes(&self, blob_id: &BlobId) -> Option<Arc<[u8]>> {
        self.views[Self::shard_idx(blob_id)]
            .get(blob_id)
            .map(|v| Arc::clone(&v.data))
    }

    #[inline]
    pub fn ref_count(&self, blob_id: &BlobId) -> usize {
        self.refs.get(blob_id).map(|r| r.ref_count).unwrap_or(0)
    }

    #[inline]
    pub fn chunk_location(&self, chunk_id: ChunkId) -> Option<ChunkLocation> {
        let idx = chunk_id as usize;
        let page = idx / CHUNK_PAGE_SIZE;
        let off = idx % CHUNK_PAGE_SIZE;
        self.chunk_pages.get(page).and_then(|p| p[off])
    }

    /// Inserts `data` under `blob_id` if not already present, splitting it into ~8 KiB
    /// line-aligned chunks. Returns `(view, was_inserted)`.
    ///
    /// Newly inserted blobs start with `ref_count = 0` and `unreferenced_since = None`
    /// until attached to a worktree via [`Self::inc_ref`]; callers managing lifecycle
    /// explicitly can call [`Self::inc_ref`] / [`Self::dec_ref`].
    pub fn insert_or_get(&mut self, blob_id: BlobId, data: Arc<[u8]>) -> (Arc<BlobView>, bool) {
        self.insert_or_get_with_chunk_target(blob_id, data, CHUNK_TARGET_BYTES)
    }

    pub fn insert_or_get_with_chunk_target(
        &mut self,
        blob_id: BlobId,
        data: Arc<[u8]>,
        target_bytes: usize,
    ) -> (Arc<BlobView>, bool) {
        if let Some(existing) = self.get(&blob_id) {
            return (existing, false);
        }

        let spans = split_into_line_chunks(&data, target_bytes);
        let total_lines = count_lines(&data);
        let mut records = Vec::with_capacity(spans.len());

        for (i, span) in spans.into_iter().enumerate() {
            let chunk_id = self.next_chunk_id;
            self.next_chunk_id = self
                .next_chunk_id
                .checked_add(1)
                .expect("chunk_id space exhausted");

            let slice = &data[span.byte_start as usize..span.byte_end as usize];
            // A chunk can only fold to < 3 bytes if its raw length is <= 6 bytes
            // (since U+212A is 3->1 byte, so 2 Kelvin signs = 6 bytes -> 2 folded bytes).
            let is_short = if slice.len() > 6 {
                false
            } else {
                crate::fold::fold_bytes(slice).len() < 3
            };

            records.push(ChunkRecord {
                chunk_id,
                byte_start: span.byte_start,
                byte_end: span.byte_end,
                start_line: span.start_line,
                line_count: span.line_count,
                is_short,
            });
            self.set_chunk_location(
                chunk_id,
                Some(ChunkLocation {
                    blob_id,
                    chunk_index: i as u32,
                }),
            );
        }

        let view = Arc::new(BlobView {
            blob_id,
            data,
            chunks: Arc::from(records),
            total_lines,
        });

        self.insert_prebuilt(view.clone());
        (view, true)
    }

    /// Inserts an already-constructed `BlobView` (used during persistence loading or batch import).
    pub(crate) fn insert_loaded_view(&mut self, view: Arc<BlobView>) {
        if self.refs.contains_key(&view.blob_id) {
            return;
        }
        for (i, rec) in view.chunks.iter().enumerate() {
            if rec.chunk_id >= self.next_chunk_id {
                self.next_chunk_id = rec.chunk_id + 1;
            }
            self.set_chunk_location(
                rec.chunk_id,
                Some(ChunkLocation {
                    blob_id: view.blob_id,
                    chunk_index: i as u32,
                }),
            );
        }
        self.insert_prebuilt(view);
    }

    fn insert_prebuilt(&mut self, view: Arc<BlobView>) {
        let blob_id = view.blob_id;
        self.total_chunks += view.chunks.len();
        self.total_bytes += view.byte_size();
        let shard = Arc::make_mut(&mut self.views[Self::shard_idx(&blob_id)]);
        shard.insert(blob_id, view);
        self.refs.insert(
            blob_id,
            RefMeta {
                ref_count: 0,
                unreferenced_since: None,
            },
        );
    }

    fn set_chunk_location(&mut self, chunk_id: ChunkId, loc: Option<ChunkLocation>) {
        let idx = chunk_id as usize;
        let page_idx = idx / CHUNK_PAGE_SIZE;
        let off = idx % CHUNK_PAGE_SIZE;
        while self.chunk_pages.len() <= page_idx {
            self.chunk_pages.push(Arc::new([None; CHUNK_PAGE_SIZE]));
        }
        let page = Arc::make_mut(&mut self.chunk_pages[page_idx]);
        page[off] = loc;
    }

    /// Increments the reference count for `blob_id` and clears any pending GC grace timestamp.
    pub fn inc_ref(&mut self, blob_id: &BlobId) {
        if let Some(meta) = self.refs.get_mut(blob_id) {
            meta.ref_count = meta.ref_count.saturating_add(1);
            meta.unreferenced_since = None;
        }
    }

    /// Decrements the reference count for `blob_id`. If it drops to zero, marks the
    /// current timestamp as the start of its reclamation grace period.
    pub fn dec_ref(&mut self, blob_id: &BlobId) {
        self.dec_ref_at(blob_id, Instant::now());
    }

    /// Deterministic timestamp variant of [`Self::dec_ref`].
    pub fn dec_ref_at(&mut self, blob_id: &BlobId, now: Instant) {
        if let Some(meta) = self.refs.get_mut(blob_id) {
            meta.ref_count = meta.ref_count.saturating_sub(1);
            if meta.ref_count == 0 && meta.unreferenced_since.is_none() {
                meta.unreferenced_since = Some(now);
            }
        }
    }

    /// Marks an unreferenced blob (with `ref_count == 0` and no timestamp yet) as eligible
    /// for grace-period reclamation starting at `now`.
    pub fn mark_unreferenced_at(&mut self, blob_id: &BlobId, now: Instant) {
        if let Some(meta) = self.refs.get_mut(blob_id) {
            if meta.ref_count == 0 && meta.unreferenced_since.is_none() {
                meta.unreferenced_since = Some(now);
            }
        }
    }

    /// Reclaims blobs whose `ref_count == 0` and whose grace period has elapsed.
    ///
    /// Any active [`BlobStoreSnapshot`] retains its own `Arc` handles to `BlobView`s and
    /// chunk-location pages, so in-flight searches NEVER dangle.
    pub fn gc_unreferenced(&mut self, grace_period: Duration) -> GcStats {
        self.gc_unreferenced_at(grace_period, Instant::now())
    }

    /// Deterministic timestamp variant of [`Self::gc_unreferenced`].
    pub fn gc_unreferenced_at(&mut self, grace_period: Duration, now: Instant) -> GcStats {
        let mut stats = GcStats::default();
        let mut to_remove = Vec::new();

        for (&blob_id, meta) in &self.refs {
            if meta.ref_count == 0 {
                if let Some(since) = meta.unreferenced_since {
                    if now.saturating_duration_since(since) >= grace_period {
                        to_remove.push(blob_id);
                    } else {
                        stats.still_in_grace_period += 1;
                    }
                }
            }
        }

        for blob_id in to_remove {
            self.refs.remove(&blob_id);
            let shard = Arc::make_mut(&mut self.views[Self::shard_idx(&blob_id)]);
            if let Some(view) = shard.remove(&blob_id) {
                stats.reclaimed_blobs += 1;
                stats.reclaimed_chunks += view.chunks.len();
                stats.reclaimed_bytes += view.byte_size();
                stats.reclaimed_blob_ids.push(blob_id);
                self.total_chunks = self.total_chunks.saturating_sub(view.chunks.len());
                self.total_bytes = self.total_bytes.saturating_sub(view.byte_size());

                for rec in view.chunks.iter() {
                    stats.reclaimed_chunk_ids.push(rec.chunk_id);
                    self.set_chunk_location(rec.chunk_id, None);
                }
            }
        }

        stats
    }

    /// Iterates over all stored [`BlobView`]s (used for persistence).
    pub fn iter_views(&self) -> impl Iterator<Item = &Arc<BlobView>> {
        self.views.iter().flat_map(|shard| shard.values())
    }

    /// Takes a cheap O(1) immutable copy-on-write snapshot for lock-free concurrent searches.
    pub fn snapshot(&self) -> BlobStoreSnapshot {
        BlobStoreSnapshot {
            views: std::array::from_fn(|i| Arc::clone(&self.views[i])),
            chunk_pages: self.chunk_pages.clone(),
        }
    }
}

/// Lock-free immutable snapshot of [`BlobStore`]. Active snapshots keep all referenced
/// blob bytes and chunk locations alive even if [`BlobStore::gc_unreferenced`] runs concurrently.
#[derive(Debug, Clone)]
pub struct BlobStoreSnapshot {
    views: [Arc<HashMap<BlobId, Arc<BlobView>>>; VIEW_SHARDS],
    chunk_pages: Vec<Arc<ChunkPage>>,
}

impl BlobStoreSnapshot {
    #[inline]
    pub fn get(&self, blob_id: &BlobId) -> Option<&Arc<BlobView>> {
        let shard = (blob_id.0[0] as usize) & (VIEW_SHARDS - 1);
        self.views[shard].get(blob_id)
    }

    #[inline]
    pub fn chunk_location(&self, chunk_id: ChunkId) -> Option<ChunkLocation> {
        let idx = chunk_id as usize;
        let page = idx / CHUNK_PAGE_SIZE;
        let off = idx % CHUNK_PAGE_SIZE;
        self.chunk_pages.get(page).and_then(|p| p[off])
    }
}
