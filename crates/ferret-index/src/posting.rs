use std::cmp::Ordering;
use std::io::{Read, Write};

use crate::error::IndexError;

/// Number of posting IDs grouped per skip block.
pub const BLOCK_SIZE: usize = 128;

/// Skip metadata for one compressed block of up to [`BLOCK_SIZE`] sorted chunk IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SkipEntry {
    /// Maximum (last) chunk ID stored in this block.
    pub last_id: u32,
    /// Byte offset of the start of this block in `PostingList::data`.
    pub byte_offset: u32,
    /// Number of entries in this block (`1..=BLOCK_SIZE`).
    pub count: u16,
}

/// Block-skipping delta-varint encoded sorted posting list of `u32` chunk IDs.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PostingList {
    len: u32,
    skip_table: Vec<SkipEntry>,
    data: Vec<u8>,
}

impl PostingList {
    /// Encodes a strictly increasing slice of unique `u32` chunk IDs.
    ///
    /// If duplicates or unsorted elements are present in debug builds, asserts;
    /// callers must supply sorted unique IDs (use [`Self::encode_unsorted`] otherwise).
    pub fn encode(ids: &[u32]) -> Self {
        if ids.is_empty() {
            return Self::default();
        }
        debug_assert!(ids.windows(2).all(|w| w[0] < w[1]));

        let num_blocks = ids.len().div_ceil(BLOCK_SIZE);
        let mut skip_table = if num_blocks > 1 {
            Vec::with_capacity(num_blocks)
        } else {
            Vec::new()
        };
        let mut data = Vec::with_capacity(ids.len() * 2);

        for chunk in ids.chunks(BLOCK_SIZE) {
            let block_offset = data.len() as u32;
            let first = chunk[0];
            write_varint(first, &mut data);
            let mut prev = first;
            for &id in &chunk[1..] {
                write_varint(id - prev, &mut data);
                prev = id;
            }
            if num_blocks > 1 {
                skip_table.push(SkipEntry {
                    last_id: prev,
                    byte_offset: block_offset,
                    count: chunk.len() as u16,
                });
            }
        }

        Self {
            len: ids.len() as u32,
            skip_table,
            data,
        }
    }

    /// Sorts and deduplicates `ids` in-place, then encodes them.
    pub fn encode_unsorted(ids: &mut Vec<u32>) -> Self {
        ids.sort_unstable();
        ids.dedup();
        Self::encode(ids)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Approximate in-memory byte footprint of this posting list.
    #[inline]
    pub fn byte_size(&self) -> usize {
        self.data.len() + self.skip_table.len() * std::mem::size_of::<SkipEntry>()
    }

    /// Returns a lazy block-skipping cursor over this posting list.
    #[inline]
    pub fn cursor(&self) -> PostingCursor<'_> {
        PostingCursor::new(self)
    }

    /// Decodes all chunk IDs in this posting list.
    pub fn decode_all(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.len as usize);
        if self.len == 0 {
            return out;
        }
        if self.skip_table.is_empty() {
            decode_block(&self.data, self.len as usize, &mut out);
        } else {
            for entry in &self.skip_table {
                decode_block(
                    &self.data[entry.byte_offset as usize..],
                    entry.count as usize,
                    &mut out,
                );
            }
        }
        out
    }

    /// Serializes this posting list in compact binary form.
    pub fn write_to(&self, w: &mut impl Write) -> Result<(), IndexError> {
        w.write_all(&self.len.to_le_bytes())?;
        let skip_len = self.skip_table.len() as u32;
        w.write_all(&skip_len.to_le_bytes())?;
        for s in &self.skip_table {
            w.write_all(&s.last_id.to_le_bytes())?;
            w.write_all(&s.byte_offset.to_le_bytes())?;
            w.write_all(&s.count.to_le_bytes())?;
        }
        let data_len = self.data.len() as u32;
        w.write_all(&data_len.to_le_bytes())?;
        w.write_all(&self.data)?;
        Ok(())
    }

    /// Deserializes a posting list written by [`Self::write_to`].
    pub fn read_from(r: &mut impl Read) -> Result<Self, IndexError> {
        let len = read_u32(r)?;
        let skip_len = read_u32(r)? as usize;
        let mut skip_table = Vec::with_capacity(skip_len);
        for _ in 0..skip_len {
            let last_id = read_u32(r)?;
            let byte_offset = read_u32(r)?;
            let count = read_u16(r)?;
            skip_table.push(SkipEntry {
                last_id,
                byte_offset,
                count,
            });
        }
        let data_len = read_u32(r)? as usize;
        let mut data = vec![0u8; data_len];
        r.read_exact(&mut data)?;

        // Validate skip offsets so corrupt cache files never panic.
        for s in &skip_table {
            if (s.byte_offset as usize) > data.len() || (s.count as usize) > BLOCK_SIZE {
                return Err(IndexError::CorruptIndex(
                    "posting list skip entry out of bounds".into(),
                ));
            }
        }

        Ok(Self {
            len,
            skip_table,
            data,
        })
    }
}

/// Lazy block-skipping cursor over a [`PostingList`].
pub struct PostingCursor<'a> {
    list: &'a PostingList,
    block_idx: usize,
    buf: [u32; BLOCK_SIZE],
    buf_len: usize,
    pos: usize,
    exhausted: bool,
}

impl<'a> PostingCursor<'a> {
    pub fn new(list: &'a PostingList) -> Self {
        let mut c = Self {
            list,
            block_idx: 0,
            buf: [0u32; BLOCK_SIZE],
            buf_len: 0,
            pos: 0,
            exhausted: list.is_empty(),
        };
        if !c.exhausted {
            c.load_block(0);
        }
        c
    }

    #[inline]
    pub fn remaining_estimate(&self) -> usize {
        self.list.len()
    }

    #[inline]
    pub fn current(&self) -> Option<u32> {
        if self.exhausted {
            None
        } else {
            Some(self.buf[self.pos])
        }
    }

    #[inline]
    pub fn advance(&mut self) -> Option<u32> {
        if self.exhausted {
            return None;
        }
        self.pos += 1;
        if self.pos < self.buf_len {
            return Some(self.buf[self.pos]);
        }
        let next_block = self.block_idx + 1;
        let total_blocks = self.num_blocks();
        if next_block >= total_blocks {
            self.exhausted = true;
            return None;
        }
        self.load_block(next_block);
        Some(self.buf[0])
    }

    /// Advances the cursor to the first element `>= target` (or exhausts it).
    /// Skips entire compressed blocks without decoding them whenever `last_id < target`.
    #[inline]
    pub fn seek(&mut self, target: u32) -> Option<u32> {
        if self.exhausted {
            return None;
        }
        if self.buf[self.pos] >= target {
            return Some(self.buf[self.pos]);
        }

        // Check if `target` lies inside the currently decoded block.
        if self.buf[self.buf_len - 1] >= target {
            let slice = &self.buf[self.pos..self.buf_len];
            let rel = lower_bound_u32(slice, target);
            self.pos += rel;
            return Some(self.buf[self.pos]);
        }

        // If single-block list, we're past the end.
        if self.list.skip_table.is_empty() {
            self.exhausted = true;
            return None;
        }

        // Gallop forward in `skip_table` to find the first block with `last_id >= target`.
        let skip = &self.list.skip_table;
        let next_start = self.block_idx + 1;
        if next_start >= skip.len() {
            self.exhausted = true;
            return None;
        }
        let target_block = gallop_skip_table(skip, next_start, target);
        if target_block >= skip.len() {
            self.exhausted = true;
            return None;
        }

        self.load_block(target_block);
        let rel = lower_bound_u32(&self.buf[..self.buf_len], target);
        if rel >= self.buf_len {
            self.exhausted = true;
            return None;
        }
        self.pos = rel;
        Some(self.buf[self.pos])
    }

    #[inline]
    fn num_blocks(&self) -> usize {
        if self.list.skip_table.is_empty() {
            usize::from(!self.list.is_empty())
        } else {
            self.list.skip_table.len()
        }
    }

    fn load_block(&mut self, block_idx: usize) {
        self.block_idx = block_idx;
        self.pos = 0;
        let (bytes, count) = if self.list.skip_table.is_empty() {
            (self.list.data.as_slice(), self.list.len as usize)
        } else {
            let entry = self.list.skip_table[block_idx];
            (
                &self.list.data[entry.byte_offset as usize..],
                entry.count as usize,
            )
        };
        self.buf_len = decode_block_into_array(bytes, count, &mut self.buf);
        if self.buf_len == 0 {
            self.exhausted = true;
        }
    }
}

/// Intersects multiple compressed [`PostingList`]s directly using leapfrog/galloping
/// block-skipping intersection without decompressing skipped blocks.
pub fn intersect_posting_lists(lists: &[&PostingList]) -> Vec<u32> {
    if lists.is_empty() {
        return Vec::new();
    }
    if lists.iter().any(|l| l.is_empty()) {
        return Vec::new();
    }
    if lists.len() == 1 {
        return lists[0].decode_all();
    }

    // Sort shortest posting lists first to maximize block skips on longer lists.
    let mut ordered: Vec<&PostingList> = lists.to_vec();
    ordered.sort_unstable_by_key(|l| l.len());

    let mut cursors: Vec<PostingCursor<'_>> = ordered.iter().map(|l| l.cursor()).collect();
    let mut out = Vec::with_capacity(ordered[0].len().min(4096));

    'outer: while let Some(mut candidate) = cursors[0].current() {
        let mut i = 1;
        while i < cursors.len() {
            match cursors[i].seek(candidate) {
                None => break 'outer,
                Some(v) if v == candidate => {
                    i += 1;
                }
                Some(v) => {
                    // Advance driver cursor to `v` and restart verification.
                    match cursors[0].seek(v) {
                        None => break 'outer,
                        Some(next_cand) => {
                            candidate = next_cand;
                            i = 1;
                        }
                    }
                }
            }
        }
        out.push(candidate);
        if cursors[0].advance().is_none() {
            break;
        }
    }

    out
}

/// Computes the sorted union of multiple [`PostingList`]s.
pub fn union_posting_lists(lists: &[&PostingList]) -> Vec<u32> {
    let non_empty: Vec<&PostingList> = lists.iter().copied().filter(|l| !l.is_empty()).collect();
    if non_empty.is_empty() {
        return Vec::new();
    }
    if non_empty.len() == 1 {
        return non_empty[0].decode_all();
    }
    let decoded: Vec<Vec<u32>> = non_empty.iter().map(|l| l.decode_all()).collect();
    let refs: Vec<&[u32]> = decoded.iter().map(|v| v.as_slice()).collect();
    union_many_slices(&refs)
}

/// Intersects two sorted deduplicated `u32` slices using adaptive galloping or merge.
pub fn intersect_sorted_slices(a: &[u32], b: &[u32]) -> Vec<u32> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };

    // Fast disjoint range check.
    if small[small.len() - 1] < large[0] || large[large.len() - 1] < small[0] {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(small.len().min(4096));

    // When one slice is much smaller than the other, galloping dominates.
    if large.len() >= small.len().saturating_mul(8) {
        let mut lo = 0;
        for &target in small {
            let rel = gallop_u32(&large[lo..], target);
            lo += rel;
            if lo >= large.len() {
                break;
            }
            if large[lo] == target {
                out.push(target);
                lo += 1;
            }
        }
        return out;
    }

    // Balanced two-pointer merge.
    let mut i = 0;
    let mut j = 0;
    while i < small.len() && j < large.len() {
        let va = small[i];
        let vb = large[j];
        match va.cmp(&vb) {
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
            Ordering::Equal => {
                out.push(va);
                i += 1;
                j += 1;
            }
        }
    }
    out
}

/// Computes the sorted deduplicated union of two sorted deduplicated `u32` slices.
pub fn union_sorted_slices(a: &[u32], b: &[u32]) -> Vec<u32> {
    if a.is_empty() {
        return b.to_vec();
    }
    if b.is_empty() {
        return a.to_vec();
    }
    let mut out = Vec::with_capacity(a.len() + b.len());
    let mut i = 0;
    let mut j = 0;
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
    if i < a.len() {
        out.extend_from_slice(&a[i..]);
    }
    if j < b.len() {
        out.extend_from_slice(&b[j..]);
    }
    out
}

/// Computes the sorted deduplicated union of many sorted `u32` slices via balanced pairwise merge.
pub fn union_many_slices(slices: &[&[u32]]) -> Vec<u32> {
    let non_empty: Vec<&[u32]> = slices.iter().copied().filter(|s| !s.is_empty()).collect();
    if non_empty.is_empty() {
        return Vec::new();
    }
    if non_empty.len() == 1 {
        return non_empty[0].to_vec();
    }

    // Pairwise bottom-up merge keeps total work O(N log K) with cache-friendly sequential scans.
    let mut owned: Vec<Vec<u32>> = non_empty.iter().map(|s| s.to_vec()).collect();
    while owned.len() > 1 {
        let mut next = Vec::with_capacity(owned.len().div_ceil(2));
        let mut iter = owned.into_iter();
        while let Some(a) = iter.next() {
            if let Some(b) = iter.next() {
                next.push(union_sorted_slices(&a, &b));
            } else {
                next.push(a);
            }
        }
        owned = next;
    }
    owned.pop().unwrap_or_default()
}

/// Finds the smallest index `idx` in `slice` such that `slice[idx] >= target` (or `slice.len()`).
/// Uses verified NEON SIMD block scanning on aarch64 for medium blocks, falling back to binary
/// search on other architectures or large slices.
#[inline]
pub(crate) fn lower_bound_u32(slice: &[u32], target: u32) -> usize {
    #[cfg(target_arch = "aarch64")]
    {
        if slice.len() <= BLOCK_SIZE {
            // SAFETY: NEON is mandatory on all aarch64 targets.
            return unsafe { lower_bound_u32_neon(slice, target) };
        }
    }
    lower_bound_u32_scalar(slice, target)
}

#[inline]
pub(crate) fn lower_bound_u32_scalar(slice: &[u32], target: u32) -> usize {
    slice.partition_point(|&x| x < target)
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) unsafe fn lower_bound_u32_neon(slice: &[u32], target: u32) -> usize {
    use std::arch::aarch64::{vcltq_u32, vdupq_n_u32, vld1q_u32, vminvq_u32};

    let len = slice.len();
    let ptr = slice.as_ptr();
    let vt = vdupq_n_u32(target);
    let mut i = 0;

    // Advance 4 u32s at a time while all 4 lanes are strictly `< target`.
    while i + 4 <= len {
        let v = vld1q_u32(ptr.add(i));
        let lt = vcltq_u32(v, vt);
        if vminvq_u32(lt) != 0 {
            i += 4;
        } else {
            break;
        }
    }

    while i < len && *ptr.add(i) < target {
        i += 1;
    }
    i
}

/// Exponential (galloping) search for the first element `>= target` in a sorted slice.
#[inline]
fn gallop_u32(slice: &[u32], target: u32) -> usize {
    if slice.is_empty() || slice[0] >= target {
        return 0;
    }
    let mut bound = 1;
    while bound < slice.len() && slice[bound] < target {
        bound <<= 1;
    }
    let lo = bound >> 1;
    let hi = bound.min(slice.len());
    lo + slice[lo..hi].partition_point(|&x| x < target)
}

/// Exponential (galloping) search in `skip_table[start..]` for the first block with `last_id >= target`.
#[inline]
fn gallop_skip_table(skip: &[SkipEntry], start: usize, target: u32) -> usize {
    let tail = &skip[start..];
    if tail.is_empty() || tail[0].last_id >= target {
        return start;
    }
    let mut bound = 1;
    while bound < tail.len() && tail[bound].last_id < target {
        bound <<= 1;
    }
    let lo = bound >> 1;
    let hi = bound.min(tail.len());
    start + lo + tail[lo..hi].partition_point(|e| e.last_id < target)
}

#[inline]
fn write_varint(mut v: u32, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7F) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[inline]
fn read_varint(bytes: &[u8], pos: &mut usize) -> Option<u32> {
    let mut result: u32 = 0;
    let mut shift: u32 = 0;
    loop {
        let b = *bytes.get(*pos)?;
        *pos += 1;
        result |= ((b & 0x7F) as u32) << shift;
        if b < 0x80 {
            return Some(result);
        }
        shift += 7;
        if shift >= 35 {
            return None;
        }
    }
}

fn decode_block(bytes: &[u8], count: usize, out: &mut Vec<u32>) {
    let mut pos = 0;
    if count == 0 {
        return;
    }
    let Some(first) = read_varint(bytes, &mut pos) else {
        return;
    };
    out.push(first);
    let mut prev = first;
    for _ in 1..count {
        let Some(delta) = read_varint(bytes, &mut pos) else {
            break;
        };
        prev = prev.wrapping_add(delta);
        out.push(prev);
    }
}

fn decode_block_into_array(bytes: &[u8], count: usize, buf: &mut [u32; BLOCK_SIZE]) -> usize {
    let count = count.min(BLOCK_SIZE);
    if count == 0 {
        return 0;
    }
    let mut pos = 0;
    let Some(first) = read_varint(bytes, &mut pos) else {
        return 0;
    };
    buf[0] = first;
    let mut prev = first;
    let mut decoded = 1;
    for slot in buf.iter_mut().take(count).skip(1) {
        let Some(delta) = read_varint(bytes, &mut pos) else {
            break;
        };
        prev = prev.wrapping_add(delta);
        *slot = prev;
        decoded += 1;
    }
    decoded
}

#[inline]
fn read_u32(r: &mut impl Read) -> Result<u32, IndexError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

#[inline]
fn read_u16(r: &mut impl Read) -> Result<u16, IndexError> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lower_bound_matches_scalar_reference() {
        for len in 0..=BLOCK_SIZE {
            let slice: Vec<u32> = (0..len).map(|i| (i as u32) * 3 + 10).collect();
            for target in [0u32, 9, 10, 11, 13, 25, 100, 391, 394, 500, u32::MAX] {
                let expected = lower_bound_u32_scalar(&slice, target);
                let actual = lower_bound_u32(&slice, target);
                assert_eq!(actual, expected, "len={len} target={target}");
                #[cfg(target_arch = "aarch64")]
                {
                    let neon = unsafe { lower_bound_u32_neon(&slice, target) };
                    assert_eq!(neon, expected, "neon mismatch len={len} target={target}");
                }
            }
        }
    }
}
