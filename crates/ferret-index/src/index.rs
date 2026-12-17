use std::collections::{BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use ferret_proto::{repo_cache_dir, BlobId, SearchEvent, SearchFlags};
use rayon::prelude::*;

use crate::blob_store::{
    BlobStore, BlobStoreSnapshot, BlobView, ChunkId, ChunkRecord, DeadChunkSet, GcStats,
};
use crate::chunk::{count_lines, split_into_line_chunks, CHUNK_TARGET_BYTES};
use crate::error::IndexError;
use crate::filter::FileFilter;
use crate::fold::{extract_unique_trigrams, fold_bytes_into, Bigram, Trigram};
use crate::planner::{BigramQuery, QueryPlan, TrigramQuery};
use crate::rank::{search_top_k, TopKResult};
use crate::search::{search_streaming, CandidateFile, StreamingStats};
use crate::segment::{LiveTable, Segment, SegmentEval};
use crate::worktree::{DeltaSummary, PathDelta, WorktreeSnapshot, WorktreeView};

const INDEX_MAGIC: &[u8; 8] = b"FERRETIX";
const INDEX_FORMAT_VERSION: u32 = 1;
const INDEX_FILENAME: &str = "index.bin";
const DEFAULT_LIVE_FLUSH_THRESHOLD: usize = 512;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Summary returned by [`TrigramIndex::index_blobs_parallel`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BatchIndexStats {
    pub newly_indexed_blobs: usize,
    pub reused_blobs: usize,
    pub newly_indexed_chunks: usize,
}

/// Runtime telemetry reported by [`TrigramIndex::stats`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IndexStats {
    pub unique_blobs: usize,
    pub total_chunks: usize,
    pub live_chunks: usize,
    pub dead_chunks: usize,
    pub segment_count: usize,
    pub live_table_chunks: usize,
    pub blob_bytes: usize,
    pub index_bytes: u64,
}

#[derive(Debug)]
struct IndexInner {
    blobs: BlobStore,
    segments: Vec<Arc<Segment>>,
    live: Arc<LiveTable>,
    dead_chunks: Arc<DeadChunkSet>,
    next_segment_id: u64,
    live_flush_threshold: usize,
}

impl IndexInner {
    fn new(live_flush_threshold: usize) -> Self {
        Self {
            blobs: BlobStore::new(),
            segments: Vec::new(),
            live: Arc::new(LiveTable::new()),
            dead_chunks: Arc::new(DeadChunkSet::default()),
            next_segment_id: 1,
            live_flush_threshold: live_flush_threshold.max(1),
        }
    }

    fn flush_live_locked(&mut self) {
        if self.live.is_empty() {
            return;
        }
        let seg_id = self.next_segment_id;
        self.next_segment_id += 1;
        let seg = Segment::from_live(seg_id, &self.live);
        self.segments.push(seg);
        self.live = Arc::new(LiveTable::new());
    }
}

/// Content-addressed, thread-safe trigram index shared across all linked git worktrees.
///
/// Uses an internal `RwLock` only for brief metadata commits and O(1) copy-on-write
/// [`IndexSnapshot`] creation; all search execution runs lock-free against snapshots,
/// and parallel bulk indexing extracts trigrams across threads outside the write lock.
#[derive(Debug)]
pub struct TrigramIndex {
    inner: RwLock<IndexInner>,
}

impl Default for TrigramIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl TrigramIndex {
    pub fn new() -> Self {
        Self::with_flush_threshold(DEFAULT_LIVE_FLUSH_THRESHOLD)
    }

    pub fn with_flush_threshold(live_chunk_threshold: usize) -> Self {
        Self {
            inner: RwLock::new(IndexInner::new(live_chunk_threshold)),
        }
    }

    /// Returns `true` if `blob_id` is already stored and indexed.
    pub fn contains_blob(&self, blob_id: &BlobId) -> bool {
        self.inner.read().unwrap().blobs.contains(blob_id)
    }

    /// Returns the immutable [`BlobView`] for `blob_id`, if indexed.
    pub fn get_blob(&self, blob_id: &BlobId) -> Option<Arc<BlobView>> {
        self.inner.read().unwrap().blobs.get(blob_id)
    }

    /// Returns the raw content bytes for `blob_id`, if indexed.
    pub fn get_blob_bytes(&self, blob_id: &BlobId) -> Option<Arc<[u8]>> {
        self.inner.read().unwrap().blobs.get_bytes(blob_id)
    }

    /// Returns the current reference count of `blob_id`.
    pub fn blob_ref_count(&self, blob_id: &BlobId) -> usize {
        self.inner.read().unwrap().blobs.ref_count(blob_id)
    }

    /// Indexes a single blob into the in-memory live table if not already present.
    /// Returns `true` if newly indexed, or `false` if already deduplicated in the store.
    pub fn index_blob(&self, blob_id: BlobId, content: impl Into<Arc<[u8]>>) -> bool {
        // Fast read-lock deduplication check.
        if self.contains_blob(&blob_id) {
            return false;
        }
        let data: Arc<[u8]> = content.into();
        let mut inner = self.inner.write().unwrap();
        let (view, inserted) = inner.blobs.insert_or_get(blob_id, data);
        if !inserted {
            return false;
        }

        if !view.chunks.is_empty() {
            let live = Arc::make_mut(&mut inner.live);
            let mut fold_buf = Vec::new();
            let mut tri_buf = Vec::new();
            for (idx, rec) in view.chunks.iter().enumerate() {
                live.index_chunk(rec.chunk_id, view.chunk_bytes(idx), &mut fold_buf, &mut tri_buf);
            }
            if live.chunk_count() >= inner.live_flush_threshold {
                inner.flush_live_locked();
            }
        }
        true
    }

    /// Indexes a batch of `(BlobId, content)` pairs in parallel using Rayon.
    ///
    /// Already-indexed blobs are skipped immediately. New blobs are chunked and their
    /// trigrams extracted in parallel **outside** the write lock, then committed as one
    /// compact immutable [`Segment`].
    pub fn index_blobs_parallel(&self, blobs: Vec<(BlobId, Arc<[u8]>)>) -> BatchIndexStats {
        if blobs.is_empty() {
            return BatchIndexStats::default();
        }

        // Deduplicate within the input batch AND against the existing BlobStore under a brief read lock.
        let mut unique_new: Vec<(BlobId, Arc<[u8]>)> = Vec::new();
        let mut seen: HashMap<BlobId, ()> = HashMap::new();
        let mut reused = 0usize;
        {
            let inner = self.inner.read().unwrap();
            for (id, data) in blobs {
                if inner.blobs.contains(&id) {
                    reused += 1;
                } else if seen.insert(id, ()).is_none() {
                    unique_new.push((id, data));
                } else {
                    reused += 1;
                }
            }
        }

        if unique_new.is_empty() {
            return BatchIndexStats {
                newly_indexed_blobs: 0,
                reused_blobs: reused,
                newly_indexed_chunks: 0,
            };
        }

        // Parallel chunking & trigram extraction OUTSIDE the lock!
        struct PreparedBlob {
            blob_id: BlobId,
            data: Arc<[u8]>,
            total_lines: u32,
            chunks: Vec<(crate::chunk::ChunkSpan, Vec<u32>, bool)>,
        }

        let prepared: Vec<PreparedBlob> = unique_new
            .into_par_iter()
            .map(|(blob_id, data)| {
                let spans = split_into_line_chunks(&data, CHUNK_TARGET_BYTES);
                let total_lines = count_lines(&data);
                let mut fold_buf = Vec::new();
                let mut chunks = Vec::with_capacity(spans.len());
                for span in spans {
                    let slice = &data[span.byte_start as usize..span.byte_end as usize];
                    fold_bytes_into(slice, &mut fold_buf);
                    let is_short = fold_buf.len() < 3;
                    let mut tris = Vec::new();
                    extract_unique_trigrams(&fold_buf, &mut tris);
                    chunks.push((span, tris, is_short));
                }
                PreparedBlob {
                    blob_id,
                    data,
                    total_lines,
                    chunks,
                }
            })
            .collect();

        // Commit into BlobStore + one immutable Segment under write lock.
        let mut inner = self.inner.write().unwrap();
        let mut newly_indexed_blobs = 0usize;
        let mut newly_indexed_chunks = 0usize;
        let mut seg_chunks: Vec<(ChunkId, Vec<u32>, bool)> = Vec::new();

        for pb in prepared {
            if inner.blobs.contains(&pb.blob_id) {
                reused += 1;
                continue;
            }
            let base_chunk_id = inner.blobs.next_chunk_id();
            let mut records = Vec::with_capacity(pb.chunks.len());
            for (idx, (span, tris, is_short)) in pb.chunks.into_iter().enumerate() {
                let assigned = base_chunk_id
                    .checked_add(idx as u32)
                    .expect("chunk_id space exhausted");
                records.push(ChunkRecord {
                    chunk_id: assigned,
                    byte_start: span.byte_start,
                    byte_end: span.byte_end,
                    start_line: span.start_line,
                    line_count: span.line_count,
                    is_short,
                });
                seg_chunks.push((assigned, tris, is_short));
            }
            newly_indexed_chunks += records.len();
            let view = Arc::new(BlobView {
                blob_id: pb.blob_id,
                data: pb.data,
                chunks: Arc::from(records),
                total_lines: pb.total_lines,
            });
            inner.blobs.insert_loaded_view(view);
            newly_indexed_blobs += 1;
        }

        if !seg_chunks.is_empty() {
            let seg_id = inner.next_segment_id;
            inner.next_segment_id += 1;
            let seg = Segment::from_extracted_chunks(seg_id, seg_chunks);
            inner.segments.push(seg);
        }

        BatchIndexStats {
            newly_indexed_blobs,
            reused_blobs: reused,
            newly_indexed_chunks,
        }
    }

    /// Flushes the in-memory live table into an immutable compressed [`Segment`].
    pub fn flush_live(&self) {
        self.inner.write().unwrap().flush_live_locked();
    }

    /// Increments blob reference counts for all files present in `view`.
    pub fn attach_worktree(&self, view: &WorktreeView) {
        let mut inner = self.inner.write().unwrap();
        for file in view.iter() {
            inner.blobs.inc_ref(&file.blob_id);
        }
    }

    /// Decrements blob reference counts for all files present in `view` (starting the
    /// grace period for blobs whose reference count drops to zero).
    pub fn detach_worktree(&self, view: &WorktreeView) {
        let now = Instant::now();
        let mut inner = self.inner.write().unwrap();
        for file in view.iter() {
            inner.blobs.dec_ref_at(&file.blob_id, now);
        }
    }

    /// Applies incremental `deltas` to `view` and updates `BlobStore` reference counts atomically.
    pub fn apply_worktree_deltas(
        &self,
        view: &mut WorktreeView,
        deltas: &[PathDelta],
    ) -> DeltaSummary {
        let summary = view.apply_deltas(deltas);
        if !summary.added_blobs.is_empty() || !summary.removed_blobs.is_empty() {
            let now = Instant::now();
            let mut inner = self.inner.write().unwrap();
            for id in &summary.added_blobs {
                inner.blobs.inc_ref(id);
            }
            for id in &summary.removed_blobs {
                inner.blobs.dec_ref_at(id, now);
            }
        }
        summary
    }

    /// Explicitly increments the reference count for a single blob.
    pub fn inc_blob_ref(&self, blob_id: &BlobId) {
        self.inner.write().unwrap().blobs.inc_ref(blob_id);
    }

    /// Explicitly decrements the reference count for a single blob.
    pub fn dec_blob_ref(&self, blob_id: &BlobId) {
        self.inner.write().unwrap().blobs.dec_ref(blob_id);
    }

    /// Explicitly decrements the reference count for a single blob at timestamp `now`.
    pub fn dec_blob_ref_at(&self, blob_id: &BlobId, now: Instant) {
        self.inner.write().unwrap().blobs.dec_ref_at(blob_id, now);
    }

    /// Marks any currently unreferenced (`ref_count == 0`) blobs with `now` so they
    /// become eligible for grace-period reclamation (useful after loading from disk
    /// and registering active worktrees).
    pub fn start_grace_for_unreferenced(&self, now: Instant) {
        let mut inner = self.inner.write().unwrap();
        let ids: Vec<BlobId> = inner.blobs.iter_views().map(|v| v.blob_id).collect();
        for id in ids {
            inner.blobs.mark_unreferenced_at(&id, now);
        }
    }

    /// Reclaims blobs whose reference count has been zero for at least `grace_period`,
    /// tombstoning their chunks so active [`IndexSnapshot`]s never dangle.
    pub fn gc_unreferenced(&self, grace_period: Duration) -> GcStats {
        self.gc_unreferenced_at(grace_period, Instant::now())
    }

    /// Deterministic timestamp variant of [`Self::gc_unreferenced`].
    pub fn gc_unreferenced_at(&self, grace_period: Duration, now: Instant) -> GcStats {
        let mut inner = self.inner.write().unwrap();
        let stats = inner.blobs.gc_unreferenced_at(grace_period, now);
        if !stats.reclaimed_chunk_ids.is_empty() {
            let dead = Arc::make_mut(&mut inner.dead_chunks);
            for &cid in &stats.reclaimed_chunk_ids {
                dead.mark_dead(cid);
            }
        }
        stats
    }

    /// Takes an O(1) lock-free immutable [`IndexSnapshot`] for concurrent search execution.
    pub fn snapshot(&self) -> IndexSnapshot {
        let inner = self.inner.read().unwrap();
        IndexSnapshot {
            blobs: inner.blobs.snapshot(),
            segments: inner.segments.clone(),
            live: Arc::clone(&inner.live),
            dead_chunks: Arc::clone(&inner.dead_chunks),
        }
    }

    /// Returns current index and memory statistics.
    pub fn stats(&self) -> IndexStats {
        let inner = self.inner.read().unwrap();
        let seg_bytes: usize = inner.segments.iter().map(|s| s.byte_size()).sum();
        let live_bytes = inner.live.byte_size();
        let blob_bytes = inner.blobs.total_bytes();
        let total_chunks = inner.blobs.total_chunks();
        let dead_chunks = inner.dead_chunks.dead_count();
        IndexStats {
            unique_blobs: inner.blobs.len(),
            total_chunks,
            live_chunks: total_chunks,
            dead_chunks,
            segment_count: inner.segments.len(),
            live_table_chunks: inner.live.chunk_count(),
            blob_bytes,
            index_bytes: (seg_bytes + live_bytes + blob_bytes) as u64,
        }
    }

    /// Convenience streaming `rg`-compatible search directly on `self`.
    pub fn search_streaming<F>(
        &self,
        worktree: &WorktreeSnapshot,
        pattern: &str,
        extra_patterns: &[String],
        flags: &SearchFlags,
        cancel: &AtomicBool,
        on_event: F,
    ) -> Result<StreamingStats, IndexError>
    where
        F: FnMut(SearchEvent) -> ControlFlow<()>,
    {
        let snap = self.snapshot();
        search_streaming(&snap, worktree, pattern, extra_patterns, flags, cancel, on_event)
    }

    /// Convenience exact top-K search directly on `self`.
    pub fn search_top_k(
        &self,
        worktree: &WorktreeSnapshot,
        pattern: &str,
        extra_patterns: &[String],
        flags: &SearchFlags,
        k: usize,
        num_threads: usize,
    ) -> Result<TopKResult, IndexError> {
        let snap = self.snapshot();
        search_top_k(&snap, worktree, pattern, extra_patterns, flags, k, num_threads)
    }

    /// Persists the index (all blobs, compressed segments, live table flushed as a segment,
    /// and dead-chunk tombstones) atomically to `<cache_dir>/index.bin`.
    pub fn save(&self, cache_dir: &Path) -> Result<(), IndexError> {
        fs::create_dir_all(cache_dir)?;

        // Take a consistent copy under a brief read lock so serialization happens without
        // holding the write lock (and flushes a copy of the live table into an on-disk segment).
        let (blobs_list, mut segments, next_seg_id, next_chunk_id, dead_ids) = {
            let inner = self.inner.read().unwrap();
            let blobs_list: Vec<Arc<BlobView>> = inner.blobs.iter_views().cloned().collect();
            let mut segments = inner.segments.clone();
            let mut next_seg_id = inner.next_segment_id;
            if !inner.live.is_empty() {
                segments.push(Segment::from_live(next_seg_id, &inner.live));
                next_seg_id += 1;
            }
            let next_chunk_id = inner.blobs.next_chunk_id();
            let mut dead_ids = Vec::new();
            if !inner.dead_chunks.is_empty() {
                for cid in 0..next_chunk_id {
                    if inner.dead_chunks.is_dead(cid) {
                        dead_ids.push(cid);
                    }
                }
            }
            (blobs_list, segments, next_seg_id, next_chunk_id, dead_ids)
        };
        let _ = &mut segments;

        let unique = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = cache_dir.join(format!(
            "{INDEX_FILENAME}.tmp.{}.{unique}",
            std::process::id()
        ));
        let final_path = cache_dir.join(INDEX_FILENAME);

        {
            let file = File::create(&tmp_path)?;
            let mut w = HashingWriter::new(BufWriter::new(file));

            w.write_all(INDEX_MAGIC)?;
            w.write_all(&INDEX_FORMAT_VERSION.to_le_bytes())?;
            w.write_all(&next_seg_id.to_le_bytes())?;
            w.write_all(&next_chunk_id.to_le_bytes())?;

            // Blobs
            w.write_all(&(blobs_list.len() as u32).to_le_bytes())?;
            for view in &blobs_list {
                w.write_all(view.blob_id.as_bytes())?;
                w.write_all(&view.total_lines.to_le_bytes())?;
                w.write_all(&(view.data.len() as u32).to_le_bytes())?;
                w.write_all(&view.data)?;
                w.write_all(&(view.chunks.len() as u32).to_le_bytes())?;
                for rec in view.chunks.iter() {
                    w.write_all(&rec.chunk_id.to_le_bytes())?;
                    w.write_all(&rec.byte_start.to_le_bytes())?;
                    w.write_all(&rec.byte_end.to_le_bytes())?;
                    w.write_all(&rec.start_line.to_le_bytes())?;
                    w.write_all(&rec.line_count.to_le_bytes())?;
                    w.write_all(&[u8::from(rec.is_short)])?;
                }
            }

            // Segments
            w.write_all(&(segments.len() as u32).to_le_bytes())?;
            for seg in &segments {
                seg.write_to(&mut w)?;
            }

            // Dead chunks
            w.write_all(&(dead_ids.len() as u32).to_le_bytes())?;
            for cid in &dead_ids {
                w.write_all(&cid.to_le_bytes())?;
            }

            let checksum = w.finish_hash();
            let mut inner_writer = w.into_inner();
            inner_writer.write_all(&checksum.to_le_bytes())?;
            inner_writer.flush()?;
        }

        fs::rename(&tmp_path, &final_path)?;
        Ok(())
    }

    /// Loads a persisted [`TrigramIndex`] from `<cache_dir>/index.bin`, verifying magic,
    /// version, and FNV-1a integrity checksum.
    pub fn load(cache_dir: &Path) -> Result<Self, IndexError> {
        let path = cache_dir.join(INDEX_FILENAME);
        let bytes = fs::read(&path)?;
        if bytes.len() < 8 + 4 + 8 {
            return Err(IndexError::CorruptIndex("index file too short".into()));
        }

        let payload_len = bytes.len() - 8;
        let expected_hash = u64::from_le_bytes(bytes[payload_len..].try_into().unwrap());
        let actual_hash = fnv1a_64(&bytes[..payload_len]);
        if expected_hash != actual_hash {
            return Err(IndexError::CorruptIndex(format!(
                "checksum mismatch (expected 0x{expected_hash:016x}, got 0x{actual_hash:016x})"
            )));
        }

        let mut r = BufReader::new(&bytes[..payload_len]);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != INDEX_MAGIC {
            return Err(IndexError::CorruptIndex("invalid magic header".into()));
        }

        let version = read_u32(&mut r)?;
        if version != INDEX_FORMAT_VERSION {
            return Err(IndexError::UnsupportedVersion(version));
        }

        let next_segment_id = read_u64(&mut r)?;
        let saved_next_chunk_id = read_u32(&mut r)?;

        let mut inner = IndexInner::new(DEFAULT_LIVE_FLUSH_THRESHOLD);
        inner.next_segment_id = next_segment_id;
        inner.blobs.ensure_min_next_chunk_id(saved_next_chunk_id);

        // Blobs
        let blob_count = read_u32(&mut r)? as usize;
        for _ in 0..blob_count {
            let mut id_bytes = [0u8; 20];
            r.read_exact(&mut id_bytes)?;
            let blob_id = BlobId::from_bytes(id_bytes);
            let total_lines = read_u32(&mut r)?;
            let data_len = read_u32(&mut r)? as usize;
            let mut data_vec = vec![0u8; data_len];
            r.read_exact(&mut data_vec)?;
            let chunk_len = read_u32(&mut r)? as usize;
            let mut chunks = Vec::with_capacity(chunk_len);
            for _ in 0..chunk_len {
                let chunk_id = read_u32(&mut r)?;
                let byte_start = read_u32(&mut r)?;
                let byte_end = read_u32(&mut r)?;
                let start_line = read_u32(&mut r)?;
                let line_count = read_u32(&mut r)?;
                let mut flag = [0u8; 1];
                r.read_exact(&mut flag)?;
                if (byte_end as usize) > data_len || byte_start > byte_end {
                    return Err(IndexError::CorruptIndex(
                        "chunk byte span out of blob bounds".into(),
                    ));
                }
                chunks.push(ChunkRecord {
                    chunk_id,
                    byte_start,
                    byte_end,
                    start_line,
                    line_count,
                    is_short: flag[0] != 0,
                });
            }
            let view = Arc::new(BlobView {
                blob_id,
                data: Arc::from(data_vec),
                chunks: Arc::from(chunks),
                total_lines,
            });
            inner.blobs.insert_loaded_view(view);
        }

        // Segments
        let seg_count = read_u32(&mut r)? as usize;
        inner.segments.reserve(seg_count);
        for _ in 0..seg_count {
            inner.segments.push(Segment::read_from(&mut r)?);
        }

        // Dead chunks
        let dead_count = read_u32(&mut r)? as usize;
        if dead_count > 0 {
            let dead = Arc::make_mut(&mut inner.dead_chunks);
            for _ in 0..dead_count {
                dead.mark_dead(read_u32(&mut r)?);
            }
        }

        Ok(Self {
            inner: RwLock::new(inner),
        })
    }

    /// Saves the index to `~/.cache/ferret/<repo-hash>/` (via [`ferret_proto::repo_cache_dir`]).
    pub fn save_to_repo_cache(&self, git_common_dir: &Path) -> Result<(), IndexError> {
        let dir = repo_cache_dir(git_common_dir);
        self.save(&dir)
    }

    /// Loads the index from `~/.cache/ferret/<repo-hash>/` (via [`ferret_proto::repo_cache_dir`]).
    pub fn load_from_repo_cache(git_common_dir: &Path) -> Result<Self, IndexError> {
        let dir = repo_cache_dir(git_common_dir);
        Self::load(&dir)
    }
}

/// Lock-free immutable snapshot of [`TrigramIndex`] safe to share across search threads.
#[derive(Debug, Clone)]
pub struct IndexSnapshot {
    blobs: BlobStoreSnapshot,
    segments: Vec<Arc<Segment>>,
    live: Arc<LiveTable>,
    dead_chunks: Arc<DeadChunkSet>,
}

impl IndexSnapshot {
    #[inline]
    pub fn get_blob(&self, blob_id: &BlobId) -> Option<&Arc<BlobView>> {
        self.blobs.get(blob_id)
    }

    /// Returns all indexed trigrams across all segments + live table containing `bigram`.
    pub fn indexed_trigrams_for_bigram(&self, bigram: Bigram) -> Vec<Trigram> {
        let mut set = BTreeSet::new();
        for seg in &self.segments {
            for t in seg.trigrams_containing_bigram(bigram) {
                set.insert(t);
            }
        }
        for t in self.live.trigrams_containing_bigram(bigram) {
            set.insert(t);
        }
        set.into_iter().collect()
    }

    /// Resolves `plan` into a concrete [`TrigramQuery`], expanding any 2-char [`BigramQuery`]
    /// into a disjunction of indexed trigrams containing each 2-byte slice.
    pub fn resolve_trigram_query(&self, plan: &QueryPlan) -> TrigramQuery {
        if !plan.query.is_all() {
            return plan.query.clone();
        }
        match &plan.bigram_query {
            None => TrigramQuery::All,
            Some(bq) => self.expand_bigram_query(bq),
        }
    }

    fn expand_bigram_query(&self, bq: &BigramQuery) -> TrigramQuery {
        match bq {
            BigramQuery::All => TrigramQuery::All,
            BigramQuery::Bigram(bg) => {
                let tris = self.indexed_trigrams_for_bigram(*bg);
                if tris.is_empty() {
                    // Empty Or (no matching 3-byte trigrams).
                    TrigramQuery::Or(Vec::new())
                } else {
                    TrigramQuery::Or(tris.into_iter().map(TrigramQuery::Trigram).collect())
                }
            }
            BigramQuery::And(subs) => {
                TrigramQuery::and(subs.iter().map(|s| self.expand_bigram_query(s)).collect())
            }
            BigramQuery::Or(subs) => {
                let branches: Vec<TrigramQuery> =
                    subs.iter().map(|s| self.expand_bigram_query(s)).collect();
                if branches.iter().any(|b| b.is_all()) {
                    return TrigramQuery::All;
                }
                let mut flat = Vec::new();
                for b in branches {
                    match b {
                        TrigramQuery::Or(inner) => flat.extend(inner),
                        other => flat.push(other),
                    }
                }
                flat.sort();
                flat.dedup();
                if flat.len() == 1 {
                    flat.pop().unwrap()
                } else {
                    TrigramQuery::Or(flat)
                }
            }
        }
    }

    /// Resolves candidate files and their candidate chunk indices for `worktree`, `plan`,
    /// and `filter`.
    pub fn candidate_files<'a>(
        &self,
        worktree: &'a WorktreeSnapshot,
        plan: &QueryPlan,
        filter: &FileFilter,
    ) -> Vec<CandidateFile<'a>> {
        // Fast fallback when no trigram OR bigram constraint exists.
        if plan.query.is_all() && plan.bigram_query.is_none() {
            return self.all_worktree_candidates(worktree, filter);
        }

        // Evaluate query independently on each immutable segment and the live table.
        let mut all_chunk_ids: Vec<ChunkId> = Vec::new();
        let mut need_full_scan = false;

        let eval_store = |eval: SegmentEval,
                          all_store_chunks: &dyn Fn() -> Vec<ChunkId>,
                          out: &mut Vec<ChunkId>|
         -> bool {
            match eval {
                SegmentEval::All => {
                    let mut all = all_store_chunks();
                    self.dead_chunks.filter_live(&mut all);
                    out.extend(all);
                    true
                }
                SegmentEval::Chunks(ids) => {
                    out.extend(ids);
                    false
                }
            }
        };

        if !plan.query.is_all() {
            for seg in &self.segments {
                let ev = seg.eval_query(&plan.query, &self.dead_chunks);
                if eval_store(ev, &|| seg.all_chunks.decode_all(), &mut all_chunk_ids) {
                    need_full_scan = true;
                }
            }
            if !self.live.is_empty() {
                let ev = self.live.eval_query(&plan.query, &self.dead_chunks);
                if eval_store(ev, &|| self.live.all_chunks().to_vec(), &mut all_chunk_ids) {
                    need_full_scan = true;
                }
            }
        } else if let Some(ref bq) = plan.bigram_query {
            for seg in &self.segments {
                let ev = seg.eval_bigram_query(bq, &self.dead_chunks);
                if eval_store(ev, &|| seg.all_chunks.decode_all(), &mut all_chunk_ids) {
                    need_full_scan = true;
                }
            }
            if !self.live.is_empty() {
                let ev = self.live.eval_bigram_query(bq, &self.dead_chunks);
                if eval_store(ev, &|| self.live.all_chunks().to_vec(), &mut all_chunk_ids) {
                    need_full_scan = true;
                }
            }
        }

        let _ = need_full_scan;

        // Group candidate chunk IDs by owning BlobId.
        let mut by_blob: HashMap<BlobId, Vec<u32>> = HashMap::new();
        for cid in all_chunk_ids {
            if let Some(loc) = self.blobs.chunk_location(cid) {
                by_blob.entry(loc.blob_id).or_default().push(loc.chunk_index);
            }
        }

        // Map candidate BlobIds -> paths in THIS worktree in O(1) via reverse map.
        let mut candidates = Vec::with_capacity(by_blob.len());
        for (blob_id, mut chunk_indices) in by_blob {
            let paths = worktree.paths_for_blob(&blob_id);
            if paths.is_empty() {
                continue;
            }
            let Some(blob) = self.blobs.get(&blob_id) else {
                continue;
            };
            chunk_indices.sort_unstable();
            chunk_indices.dedup();

            for path in paths {
                if !filter.matches(path) {
                    continue;
                }
                if let Some(file) = worktree.get_file(path) {
                    candidates.push(CandidateFile {
                        file,
                        blob: Arc::clone(blob),
                        chunk_indices: Some(chunk_indices.clone()),
                    });
                }
            }
        }

        candidates
    }

    fn all_worktree_candidates<'a>(
        &self,
        worktree: &'a WorktreeSnapshot,
        filter: &FileFilter,
    ) -> Vec<CandidateFile<'a>> {
        let mut candidates = Vec::new();
        for file in worktree.iter() {
            if !filter.matches(&file.path) {
                continue;
            }
            if let Some(blob) = self.blobs.get(&file.blob_id) {
                candidates.push(CandidateFile {
                    file,
                    blob: Arc::clone(blob),
                    chunk_indices: None,
                });
            }
        }
        candidates
    }
}

// ---------------------------------------------------------------------------
// Streaming FNV-1a 64-bit integrity checksum for disk persistence
// ---------------------------------------------------------------------------

const FNV_OFFSET: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = FNV_OFFSET;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

struct HashingWriter<W: Write> {
    inner: W,
    hash: u64,
}

impl<W: Write> HashingWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            hash: FNV_OFFSET,
        }
    }

    fn finish_hash(&self) -> u64 {
        self.hash
    }

    fn into_inner(self) -> W {
        self.inner
    }
}

impl<W: Write> Write for HashingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        for &b in &buf[..n] {
            self.hash ^= b as u64;
            self.hash = self.hash.wrapping_mul(FNV_PRIME);
        }
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

#[inline]
fn read_u32(r: &mut impl Read) -> Result<u32, IndexError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

#[inline]
fn read_u64(r: &mut impl Read) -> Result<u64, IndexError> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
