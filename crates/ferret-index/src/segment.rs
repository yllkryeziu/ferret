use std::collections::HashMap;
use std::io::{Read, Write};
use std::sync::Arc;

use crate::blob_store::{ChunkId, DeadChunkSet};
use crate::error::IndexError;
use crate::fold::{extract_unique_trigrams, fold_bytes_into, Bigram, Trigram};
use crate::planner::{BigramQuery, TrigramQuery};
use crate::posting::{
    intersect_posting_lists, intersect_sorted_slices, union_many_slices, union_posting_lists,
    union_sorted_slices, PostingList,
};

/// Result of evaluating a query against a single segment or live table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SegmentEval {
    /// No trigram pruning possible in this store; scan all live chunks.
    All,
    /// Sorted unique candidate `ChunkId`s within this store.
    Chunks(Vec<ChunkId>),
}

impl SegmentEval {
    #[inline]
    pub fn is_empty(&self) -> bool {
        matches!(self, SegmentEval::Chunks(v) if v.is_empty())
    }
}

/// Mutable in-memory trigram table for fresh edits not yet flushed into an immutable segment.
#[derive(Debug, Clone, Default)]
pub struct LiveTable {
    postings: HashMap<u32, Vec<ChunkId>>,
    all_chunks: Vec<ChunkId>,
    short_chunks: Vec<ChunkId>,
}

impl LiveTable {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn chunk_count(&self) -> usize {
        self.all_chunks.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.all_chunks.is_empty()
    }

    #[inline]
    pub fn all_chunks(&self) -> &[ChunkId] {
        &self.all_chunks
    }

    #[inline]
    pub fn short_chunks(&self) -> &[ChunkId] {
        &self.short_chunks
    }

    pub fn byte_size(&self) -> usize {
        let map_bytes: usize = self
            .postings
            .values()
            .map(|v| v.len() * std::mem::size_of::<ChunkId>() + 32)
            .sum();
        map_bytes
            + (self.all_chunks.len() + self.short_chunks.len()) * std::mem::size_of::<ChunkId>()
    }

    /// Indexes a single chunk's raw bytes into the live table.
    /// Chunks must be inserted with strictly increasing `chunk_id`s to preserve sortedness;
    /// if out-of-order, the affected posting list is kept sorted.
    pub fn index_chunk(
        &mut self,
        chunk_id: ChunkId,
        raw_bytes: &[u8],
        fold_buf: &mut Vec<u8>,
        tri_buf: &mut Vec<u32>,
    ) {
        fold_bytes_into(raw_bytes, fold_buf);
        let is_short = fold_buf.len() < 3;
        extract_unique_trigrams(fold_buf, tri_buf);
        self.insert_precomputed(chunk_id, tri_buf, is_short);
    }

    /// Inserts pre-extracted unique sorted trigrams for `chunk_id`.
    pub fn insert_precomputed(&mut self, chunk_id: ChunkId, trigrams: &[u32], is_short: bool) {
        push_sorted_unique(&mut self.all_chunks, chunk_id);
        if is_short {
            push_sorted_unique(&mut self.short_chunks, chunk_id);
        }
        for &tri in trigrams {
            let list = self.postings.entry(tri).or_default();
            push_sorted_unique(list, chunk_id);
        }
    }

    pub fn lookup(&self, trigram: Trigram) -> Option<&[ChunkId]> {
        self.postings.get(&trigram.as_u32()).map(|v| v.as_slice())
    }

    /// Returns all indexed trigrams in this live table containing `bigram`.
    pub fn trigrams_containing_bigram(&self, bigram: Bigram) -> Vec<Trigram> {
        let [a, b] = bigram.0;
        let mut out = Vec::new();
        for &tri_u32 in self.postings.keys() {
            let t = Trigram::from_u32(tri_u32);
            if (t.0[0] == a && t.0[1] == b) || (t.0[1] == a && t.0[2] == b) {
                out.push(t);
            }
        }
        out.sort_unstable();
        out
    }

    /// Evaluates a [`TrigramQuery`] against this live table.
    pub fn eval_query(&self, query: &TrigramQuery, dead: &DeadChunkSet) -> SegmentEval {
        if self.all_chunks.is_empty() {
            return SegmentEval::Chunks(Vec::new());
        }
        let mut res = self.eval_query_inner(query);
        if let SegmentEval::Chunks(ref mut ids) = res {
            dead.filter_live(ids);
        }
        res
    }

    fn eval_query_inner(&self, query: &TrigramQuery) -> SegmentEval {
        match query {
            TrigramQuery::All => SegmentEval::All,
            TrigramQuery::Trigram(t) => {
                let ids = self
                    .postings
                    .get(&t.as_u32())
                    .cloned()
                    .unwrap_or_default();
                SegmentEval::Chunks(ids)
            }
            TrigramQuery::And(subs) => {
                if subs.is_empty() {
                    return SegmentEval::All;
                }
                let mut slices: Vec<&[ChunkId]> = Vec::new();
                let mut complex: Vec<&TrigramQuery> = Vec::new();
                for sub in subs {
                    match sub {
                        TrigramQuery::All => {}
                        TrigramQuery::Trigram(t) => match self.postings.get(&t.as_u32()) {
                            Some(v) if !v.is_empty() => slices.push(v.as_slice()),
                            _ => return SegmentEval::Chunks(Vec::new()),
                        },
                        other => complex.push(other),
                    }
                }
                let mut acc: Option<Vec<ChunkId>> = None;
                if !slices.is_empty() {
                    slices.sort_unstable_by_key(|s| s.len());
                    let mut cur = slices[0].to_vec();
                    for s in &slices[1..] {
                        cur = intersect_sorted_slices(&cur, s);
                        if cur.is_empty() {
                            return SegmentEval::Chunks(Vec::new());
                        }
                    }
                    acc = Some(cur);
                }
                for sub in complex {
                    match self.eval_query_inner(sub) {
                        SegmentEval::All => {}
                        SegmentEval::Chunks(ids) => {
                            if ids.is_empty() {
                                return SegmentEval::Chunks(Vec::new());
                            }
                            acc = Some(match acc {
                                None => ids,
                                Some(prev) => intersect_sorted_slices(&prev, &ids),
                            });
                            if acc.as_ref().is_some_and(|v| v.is_empty()) {
                                return SegmentEval::Chunks(Vec::new());
                            }
                        }
                    }
                }
                match acc {
                    None => SegmentEval::All,
                    Some(ids) => SegmentEval::Chunks(ids),
                }
            }
            TrigramQuery::Or(subs) => {
                if subs.is_empty() {
                    return SegmentEval::Chunks(Vec::new());
                }
                let mut parts: Vec<Vec<ChunkId>> = Vec::with_capacity(subs.len());
                for sub in subs {
                    match self.eval_query_inner(sub) {
                        SegmentEval::All => return SegmentEval::All,
                        SegmentEval::Chunks(ids) => {
                            if !ids.is_empty() {
                                parts.push(ids);
                            }
                        }
                    }
                }
                let refs: Vec<&[u32]> = parts.iter().map(|v| v.as_slice()).collect();
                SegmentEval::Chunks(union_many_slices(&refs))
            }
        }
    }

    /// Evaluates a [`BigramQuery`] (for 2-char short queries) against this live table.
    pub fn eval_bigram_query(&self, bq: &BigramQuery, dead: &DeadChunkSet) -> SegmentEval {
        if self.all_chunks.is_empty() {
            return SegmentEval::Chunks(Vec::new());
        }
        let mut res = self.eval_bigram_inner(bq);
        if let SegmentEval::Chunks(ref mut ids) = res {
            dead.filter_live(ids);
        }
        res
    }

    fn eval_bigram_inner(&self, bq: &BigramQuery) -> SegmentEval {
        match bq {
            BigramQuery::All => SegmentEval::All,
            BigramQuery::Bigram(bg) => {
                let [a, b] = bg.0;
                let mut slices: Vec<&[u32]> = Vec::new();
                if !self.short_chunks.is_empty() {
                    slices.push(&self.short_chunks);
                }
                for (&tri_u32, list) in &self.postings {
                    let t = Trigram::from_u32(tri_u32);
                    if (t.0[0] == a && t.0[1] == b) || (t.0[1] == a && t.0[2] == b) {
                        slices.push(list.as_slice());
                    }
                }
                SegmentEval::Chunks(union_many_slices(&slices))
            }
            BigramQuery::And(subs) => {
                let mut acc: Option<Vec<u32>> = None;
                for sub in subs {
                    match self.eval_bigram_inner(sub) {
                        SegmentEval::All => {}
                        SegmentEval::Chunks(ids) => {
                            if ids.is_empty() {
                                return SegmentEval::Chunks(Vec::new());
                            }
                            acc = Some(match acc {
                                None => ids,
                                Some(prev) => intersect_sorted_slices(&prev, &ids),
                            });
                            if acc.as_ref().is_some_and(|v| v.is_empty()) {
                                return SegmentEval::Chunks(Vec::new());
                            }
                        }
                    }
                }
                match acc {
                    None => SegmentEval::All,
                    Some(ids) => SegmentEval::Chunks(ids),
                }
            }
            BigramQuery::Or(subs) => {
                let mut parts = Vec::with_capacity(subs.len());
                for sub in subs {
                    match self.eval_bigram_inner(sub) {
                        SegmentEval::All => return SegmentEval::All,
                        SegmentEval::Chunks(ids) => {
                            if !ids.is_empty() {
                                parts.push(ids);
                            }
                        }
                    }
                }
                let refs: Vec<&[u32]> = parts.iter().map(|v| v.as_slice()).collect();
                SegmentEval::Chunks(union_many_slices(&refs))
            }
        }
    }
}

/// Immutable compressed trigram index segment covering a disjoint set of chunks.
#[derive(Debug, Clone)]
pub struct Segment {
    pub segment_id: u64,
    pub chunk_count: u32,
    pub all_chunks: PostingList,
    pub short_chunks: Vec<ChunkId>,
    /// Sorted ascending 24-bit trigrams.
    trigrams: Vec<u32>,
    /// Parallel compressed posting lists matching `trigrams`.
    postings: Vec<PostingList>,
    /// 256-bucket first-byte directory into `trigrams` for O(log(N/256)) lookup
    /// and instant `[a, b, *]` range scans.
    prefix_offsets: [u32; 257],
}

impl Segment {
    /// Builds an immutable compressed [`Segment`] from a [`LiveTable`].
    pub fn from_live(segment_id: u64, live: &LiveTable) -> Arc<Self> {
        let mut entries: Vec<(u32, &[ChunkId])> = live
            .postings
            .iter()
            .filter(|(_, v)| !v.is_empty())
            .map(|(&k, v)| (k, v.as_slice()))
            .collect();
        entries.sort_unstable_by_key(|(k, _)| *k);

        let mut trigrams = Vec::with_capacity(entries.len());
        let mut postings = Vec::with_capacity(entries.len());
        for (tri, ids) in entries {
            trigrams.push(tri);
            postings.push(PostingList::encode(ids));
        }

        let prefix_offsets = build_prefix_offsets(&trigrams);
        let all_chunks = PostingList::encode(&live.all_chunks);
        let short_chunks = live.short_chunks.clone();

        Arc::new(Self {
            segment_id,
            chunk_count: live.all_chunks.len() as u32,
            all_chunks,
            short_chunks,
            trigrams,
            postings,
            prefix_offsets,
        })
    }

    /// Builds an immutable compressed [`Segment`] directly from pre-extracted per-chunk trigrams.
    /// `chunks` elements are `(chunk_id, sorted_unique_trigrams, is_short)`.
    pub fn from_extracted_chunks(
        segment_id: u64,
        mut chunks: Vec<(ChunkId, Vec<u32>, bool)>,
    ) -> Arc<Self> {
        chunks.sort_unstable_by_key(|(id, _, _)| *id);

        let mut all_ids = Vec::with_capacity(chunks.len());
        let mut short_chunks = Vec::new();
        let mut postings_map: HashMap<u32, Vec<ChunkId>> = HashMap::new();

        for (chunk_id, tris, is_short) in chunks {
            all_ids.push(chunk_id);
            if is_short {
                short_chunks.push(chunk_id);
            }
            for tri in tris {
                postings_map.entry(tri).or_default().push(chunk_id);
            }
        }

        let mut entries: Vec<(u32, Vec<ChunkId>)> = postings_map.into_iter().collect();
        entries.sort_unstable_by_key(|(k, _)| *k);

        let mut trigrams = Vec::with_capacity(entries.len());
        let mut postings = Vec::with_capacity(entries.len());
        for (tri, ids) in entries {
            trigrams.push(tri);
            postings.push(PostingList::encode(&ids));
        }

        let prefix_offsets = build_prefix_offsets(&trigrams);
        let chunk_count = all_ids.len() as u32;
        let all_chunks = PostingList::encode(&all_ids);

        Arc::new(Self {
            segment_id,
            chunk_count,
            all_chunks,
            short_chunks,
            trigrams,
            postings,
            prefix_offsets,
        })
    }

    #[inline]
    pub fn trigram_count(&self) -> usize {
        self.trigrams.len()
    }

    /// Approximate memory footprint of this segment in bytes.
    pub fn byte_size(&self) -> usize {
        let posting_bytes: usize = self.postings.iter().map(|p| p.byte_size()).sum();
        posting_bytes
            + self.all_chunks.byte_size()
            + self.trigrams.len() * std::mem::size_of::<u32>()
            + self.short_chunks.len() * std::mem::size_of::<ChunkId>()
            + std::mem::size_of::<[u32; 257]>()
    }

    /// Fast O(log(N/256)) lookup using the first-byte prefix directory.
    #[inline]
    pub fn lookup(&self, trigram: Trigram) -> Option<&PostingList> {
        let key = trigram.as_u32();
        let b0 = trigram.0[0] as usize;
        let lo = self.prefix_offsets[b0] as usize;
        let hi = self.prefix_offsets[b0 + 1] as usize;
        if lo == hi {
            return None;
        }
        self.trigrams[lo..hi]
            .binary_search(&key)
            .ok()
            .map(|rel| &self.postings[lo + rel])
    }

    /// Returns all indexed trigrams in this segment containing `bigram` (`[a, b, *]` or `[*, a, b]`).
    pub fn trigrams_containing_bigram(&self, bigram: Bigram) -> Vec<Trigram> {
        let [a, b] = bigram.0;
        let mut out = Vec::new();

        // 1. All trigrams `[a, b, *]` form a contiguous slice inside bucket `a`.
        let lo_a = self.prefix_offsets[a as usize] as usize;
        let hi_a = self.prefix_offsets[a as usize + 1] as usize;
        if lo_a < hi_a {
            let prefix_min = ((a as u32) << 16) | ((b as u32) << 8);
            let prefix_max = prefix_min | 0xFF;
            let start = lo_a + self.trigrams[lo_a..hi_a].partition_point(|&t| t < prefix_min);
            let mut idx = start;
            while idx < hi_a && self.trigrams[idx] <= prefix_max {
                out.push(Trigram::from_u32(self.trigrams[idx]));
                idx += 1;
            }
        }

        // 2. All trigrams `[c, a, b]` for each occupied bucket `c`.
        let suffix = ((a as u32) << 8) | (b as u32);
        for c in 0..256usize {
            let lo = self.prefix_offsets[c] as usize;
            let hi = self.prefix_offsets[c + 1] as usize;
            if lo == hi {
                continue;
            }
            let target = ((c as u32) << 16) | suffix;
            if self.trigrams[lo..hi].binary_search(&target).is_ok() {
                let tri = Trigram::from_u32(target);
                // Avoid double-adding `[a, a, a]` when `a == b == c`.
                if !(c == a as usize && a == b) {
                    out.push(tri);
                }
            }
        }

        out.sort_unstable();
        out.dedup();
        out
    }

    /// Evaluates a [`TrigramQuery`] against this segment using compressed block-skipping
    /// intersection wherever possible.
    pub fn eval_query(&self, query: &TrigramQuery, dead: &DeadChunkSet) -> SegmentEval {
        if self.chunk_count == 0 {
            return SegmentEval::Chunks(Vec::new());
        }
        let mut res = self.eval_query_inner(query);
        if let SegmentEval::Chunks(ref mut ids) = res {
            dead.filter_live(ids);
        }
        res
    }

    fn eval_query_inner(&self, query: &TrigramQuery) -> SegmentEval {
        match query {
            TrigramQuery::All => SegmentEval::All,
            TrigramQuery::Trigram(t) => match self.lookup(*t) {
                Some(pl) => SegmentEval::Chunks(pl.decode_all()),
                None => SegmentEval::Chunks(Vec::new()),
            },
            TrigramQuery::And(subs) => {
                if subs.is_empty() {
                    return SegmentEval::All;
                }
                let mut direct_lists: Vec<&PostingList> = Vec::new();
                let mut complex: Vec<&TrigramQuery> = Vec::new();
                for sub in subs {
                    match sub {
                        TrigramQuery::All => {}
                        TrigramQuery::Trigram(t) => match self.lookup(*t) {
                            Some(pl) if !pl.is_empty() => direct_lists.push(pl),
                            _ => return SegmentEval::Chunks(Vec::new()),
                        },
                        other => complex.push(other),
                    }
                }
                let mut acc: Option<Vec<ChunkId>> = None;
                if !direct_lists.is_empty() {
                    let ids = intersect_posting_lists(&direct_lists);
                    if ids.is_empty() {
                        return SegmentEval::Chunks(Vec::new());
                    }
                    acc = Some(ids);
                }
                for sub in complex {
                    match self.eval_query_inner(sub) {
                        SegmentEval::All => {}
                        SegmentEval::Chunks(ids) => {
                            if ids.is_empty() {
                                return SegmentEval::Chunks(Vec::new());
                            }
                            acc = Some(match acc {
                                None => ids,
                                Some(prev) => intersect_sorted_slices(&prev, &ids),
                            });
                            if acc.as_ref().is_some_and(|v| v.is_empty()) {
                                return SegmentEval::Chunks(Vec::new());
                            }
                        }
                    }
                }
                match acc {
                    None => SegmentEval::All,
                    Some(ids) => SegmentEval::Chunks(ids),
                }
            }
            TrigramQuery::Or(subs) => {
                if subs.is_empty() {
                    return SegmentEval::Chunks(Vec::new());
                }
                let mut direct_lists: Vec<&PostingList> = Vec::new();
                let mut parts: Vec<Vec<ChunkId>> = Vec::new();
                for sub in subs {
                    match sub {
                        TrigramQuery::All => return SegmentEval::All,
                        TrigramQuery::Trigram(t) => {
                            if let Some(pl) = self.lookup(*t) {
                                direct_lists.push(pl);
                            }
                        }
                        other => match self.eval_query_inner(other) {
                            SegmentEval::All => return SegmentEval::All,
                            SegmentEval::Chunks(ids) => {
                                if !ids.is_empty() {
                                    parts.push(ids);
                                }
                            }
                        },
                    }
                }
                if !direct_lists.is_empty() {
                    let u = union_posting_lists(&direct_lists);
                    if !u.is_empty() {
                        parts.push(u);
                    }
                }
                let refs: Vec<&[u32]> = parts.iter().map(|v| v.as_slice()).collect();
                SegmentEval::Chunks(union_many_slices(&refs))
            }
        }
    }

    /// Evaluates a [`BigramQuery`] against this segment by unioning all indexed trigrams
    /// containing the 2-byte slice plus any short (`< 3`-byte) chunks.
    pub fn eval_bigram_query(&self, bq: &BigramQuery, dead: &DeadChunkSet) -> SegmentEval {
        if self.chunk_count == 0 {
            return SegmentEval::Chunks(Vec::new());
        }
        let mut res = self.eval_bigram_inner(bq);
        if let SegmentEval::Chunks(ref mut ids) = res {
            dead.filter_live(ids);
        }
        res
    }

    fn eval_bigram_inner(&self, bq: &BigramQuery) -> SegmentEval {
        match bq {
            BigramQuery::All => SegmentEval::All,
            BigramQuery::Bigram(bg) => {
                let [a, b] = bg.0;
                let mut lists: Vec<&PostingList> = Vec::new();

                // `[a, b, *]` contiguous slice.
                let lo_a = self.prefix_offsets[a as usize] as usize;
                let hi_a = self.prefix_offsets[a as usize + 1] as usize;
                if lo_a < hi_a {
                    let prefix_min = ((a as u32) << 16) | ((b as u32) << 8);
                    let prefix_max = prefix_min | 0xFF;
                    let mut idx =
                        lo_a + self.trigrams[lo_a..hi_a].partition_point(|&t| t < prefix_min);
                    while idx < hi_a && self.trigrams[idx] <= prefix_max {
                        lists.push(&self.postings[idx]);
                        idx += 1;
                    }
                }

                // `[c, a, b]` across occupied buckets.
                let suffix = ((a as u32) << 8) | (b as u32);
                for c in 0..256usize {
                    if c == a as usize && a == b {
                        continue;
                    }
                    let lo = self.prefix_offsets[c] as usize;
                    let hi = self.prefix_offsets[c + 1] as usize;
                    if lo == hi {
                        continue;
                    }
                    let target = ((c as u32) << 16) | suffix;
                    if let Ok(rel) = self.trigrams[lo..hi].binary_search(&target) {
                        lists.push(&self.postings[lo + rel]);
                    }
                }

                let mut unioned = union_posting_lists(&lists);
                if !self.short_chunks.is_empty() {
                    unioned = union_sorted_slices(&unioned, &self.short_chunks);
                }
                SegmentEval::Chunks(unioned)
            }
            BigramQuery::And(subs) => {
                let mut acc: Option<Vec<ChunkId>> = None;
                for sub in subs {
                    match self.eval_bigram_inner(sub) {
                        SegmentEval::All => {}
                        SegmentEval::Chunks(ids) => {
                            if ids.is_empty() {
                                return SegmentEval::Chunks(Vec::new());
                            }
                            acc = Some(match acc {
                                None => ids,
                                Some(prev) => intersect_sorted_slices(&prev, &ids),
                            });
                            if acc.as_ref().is_some_and(|v| v.is_empty()) {
                                return SegmentEval::Chunks(Vec::new());
                            }
                        }
                    }
                }
                match acc {
                    None => SegmentEval::All,
                    Some(ids) => SegmentEval::Chunks(ids),
                }
            }
            BigramQuery::Or(subs) => {
                let mut parts = Vec::with_capacity(subs.len());
                for sub in subs {
                    match self.eval_bigram_inner(sub) {
                        SegmentEval::All => return SegmentEval::All,
                        SegmentEval::Chunks(ids) => {
                            if !ids.is_empty() {
                                parts.push(ids);
                            }
                        }
                    }
                }
                let refs: Vec<&[u32]> = parts.iter().map(|v| v.as_slice()).collect();
                SegmentEval::Chunks(union_many_slices(&refs))
            }
        }
    }

    /// Serializes this segment in compact binary form.
    pub fn write_to(&self, w: &mut impl Write) -> Result<(), IndexError> {
        w.write_all(&self.segment_id.to_le_bytes())?;
        w.write_all(&self.chunk_count.to_le_bytes())?;
        self.all_chunks.write_to(w)?;
        w.write_all(&(self.short_chunks.len() as u32).to_le_bytes())?;
        for &cid in &self.short_chunks {
            w.write_all(&cid.to_le_bytes())?;
        }
        w.write_all(&(self.trigrams.len() as u32).to_le_bytes())?;
        for (tri, pl) in self.trigrams.iter().zip(self.postings.iter()) {
            w.write_all(&tri.to_le_bytes())?;
            pl.write_to(w)?;
        }
        Ok(())
    }

    /// Deserializes a segment written by [`Self::write_to`].
    pub fn read_from(r: &mut impl Read) -> Result<Arc<Self>, IndexError> {
        let segment_id = read_u64(r)?;
        let chunk_count = read_u32(r)?;
        let all_chunks = PostingList::read_from(r)?;
        let short_len = read_u32(r)? as usize;
        let mut short_chunks = Vec::with_capacity(short_len);
        for _ in 0..short_len {
            short_chunks.push(read_u32(r)?);
        }
        let tri_len = read_u32(r)? as usize;
        let mut trigrams = Vec::with_capacity(tri_len);
        let mut postings = Vec::with_capacity(tri_len);
        for _ in 0..tri_len {
            let tri = read_u32(r)?;
            let pl = PostingList::read_from(r)?;
            trigrams.push(tri);
            postings.push(pl);
        }
        let prefix_offsets = build_prefix_offsets(&trigrams);
        Ok(Arc::new(Self {
            segment_id,
            chunk_count,
            all_chunks,
            short_chunks,
            trigrams,
            postings,
            prefix_offsets,
        }))
    }
}

fn build_prefix_offsets(trigrams: &[u32]) -> [u32; 257] {
    let mut offsets = [0u32; 257];
    let mut counts = [0u32; 256];
    for &tri in trigrams {
        let b0 = ((tri >> 16) & 0xFF) as usize;
        counts[b0] += 1;
    }
    let mut acc = 0u32;
    for b in 0..256 {
        offsets[b] = acc;
        acc += counts[b];
    }
    offsets[256] = acc;
    offsets
}

#[inline]
fn push_sorted_unique(vec: &mut Vec<ChunkId>, id: ChunkId) {
    match vec.last() {
        None => vec.push(id),
        Some(&last) if id > last => vec.push(id),
        Some(&last) if id == last => {}
        Some(_) => {
            if let Err(pos) = vec.binary_search(&id) {
                vec.insert(pos, id);
            }
        }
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
