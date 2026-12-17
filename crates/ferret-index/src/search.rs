use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use ferret_proto::{SearchEvent, SearchFlags};
use memchr::memchr_iter;

use crate::blob_store::BlobView;
use crate::error::IndexError;
use crate::filter::FileFilter;
use crate::index::IndexSnapshot;
use crate::planner::{plan_query, QueryPlan};
use crate::worktree::{WorktreeFile, WorktreeSnapshot};

/// Summary statistics returned by [`search_streaming`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StreamingStats {
    pub matched_files: usize,
    pub matched_lines: usize,
    pub total_matches: usize,
    pub candidate_files: usize,
    pub elapsed_us: u64,
    pub truncated: bool,
    pub cancelled: bool,
}

/// Candidate file resolved from trigram/bigram index + worktree mapping + file filter.
#[derive(Debug, Clone)]
pub struct CandidateFile<'a> {
    pub file: &'a WorktreeFile,
    pub blob: Arc<BlobView>,
    /// Sorted indices into `blob.chunks` to verify, or `None` to scan all chunks.
    pub chunk_indices: Option<Vec<u32>>,
}

/// A single verified matching line inside a blob.
#[derive(Debug, Clone)]
pub(crate) struct VerifiedLine {
    pub line_number: u32,
    pub byte_start: usize,
    pub byte_end: usize,
    pub match_ranges: Vec<(usize, usize)>,
}

/// Executes a streaming `rg`-compatible search against an immutable [`IndexSnapshot`]
/// and [`WorktreeSnapshot`].
///
/// Streams [`SearchEvent`] frames to `on_event` and terminates immediately if `cancel`
/// becomes `true` or `on_event` returns [`ControlFlow::Break`] (for `SIGPIPE` / `| head`).
/// When not cancelled, emits [`SearchEvent::Summary`] followed by [`SearchEvent::Done`].
pub fn search_streaming<F>(
    snapshot: &IndexSnapshot,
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
    let plan = plan_query(pattern, extra_patterns, flags)?;
    let filter = FileFilter::from_flags(flags)?;
    search_streaming_with_plan(snapshot, worktree, &plan, &filter, flags, cancel, on_event)
}

/// Streaming search using a precompiled [`QueryPlan`] and [`FileFilter`].
pub fn search_streaming_with_plan<F>(
    snapshot: &IndexSnapshot,
    worktree: &WorktreeSnapshot,
    plan: &QueryPlan,
    filter: &FileFilter,
    flags: &SearchFlags,
    cancel: &AtomicBool,
    mut on_event: F,
) -> Result<StreamingStats, IndexError>
where
    F: FnMut(SearchEvent) -> ControlFlow<()>,
{
    let start = Instant::now();
    let mut stats = StreamingStats::default();

    if flags.max_count == Some(0) || flags.max_files == Some(0) {
        stats.elapsed_us = start.elapsed().as_micros() as u64;
        if !cancel.load(Ordering::Relaxed) {
            let _ = emit_terminal_events(&mut on_event, &stats);
        }
        return Ok(stats);
    }

    let mut candidates = snapshot.candidate_files(worktree, plan, filter);
    // Deterministic lexicographical path order.
    candidates.sort_unstable_by(|a, b| a.file.path.cmp(&b.file.path));
    stats.candidate_files = candidates.len();

    let need_ranges = !flags.files_with_matches && !flags.count_only;
    let stop_after_first = flags.files_with_matches && !flags.count_only;

    for cand in &candidates {
        if cancel.load(Ordering::Relaxed) {
            stats.cancelled = true;
            break;
        }
        if let Some(max_f) = flags.max_files {
            if stats.matched_files >= max_f {
                stats.truncated = true;
                break;
            }
        }

        let effective_max_count = if stop_after_first {
            Some(1)
        } else {
            flags.max_count
        };

        let matched = scan_candidate_blob(
            &cand.blob,
            cand.chunk_indices.as_deref(),
            plan,
            effective_max_count,
            need_ranges,
            cancel,
        );

        if cancel.load(Ordering::Relaxed) {
            stats.cancelled = true;
            break;
        }

        if matched.is_empty() {
            continue;
        }

        stats.matched_files += 1;
        stats.matched_lines += matched.len();
        if need_ranges {
            stats.total_matches += matched
                .iter()
                .map(|m| m.match_ranges.len().max(1))
                .sum::<usize>();
        } else {
            stats.total_matches += matched.len();
        }

        let path = cand.file.path.as_ref().to_owned();

        if flags.files_with_matches || flags.count_only {
            if on_event(SearchEvent::MatchFile {
                path,
                match_count: matched.len(),
            })
            .is_break()
            {
                stats.cancelled = true;
                break;
            }
            continue;
        }

        if flags.before_context == 0 && flags.after_context == 0 {
            let data = cand.blob.bytes();
            for m in &matched {
                if cancel.load(Ordering::Relaxed) {
                    stats.cancelled = true;
                    break;
                }
                let line = String::from_utf8_lossy(&data[m.byte_start..m.byte_end]).into_owned();
                if on_event(SearchEvent::MatchLine {
                    path: path.clone(),
                    line_number: m.line_number,
                    line,
                    match_ranges: m.match_ranges.clone(),
                })
                .is_break()
                {
                    stats.cancelled = true;
                    break;
                }
            }
        } else if emit_with_context(
            &path,
            &cand.blob,
            &matched,
            flags.before_context,
            flags.after_context,
            cancel,
            &mut on_event,
        )
        .is_break()
        {
            stats.cancelled = true;
            break;
        }

        if stats.cancelled {
            break;
        }
    }

    stats.elapsed_us = start.elapsed().as_micros() as u64;
    if !stats.cancelled
        && !cancel.load(Ordering::Relaxed)
        && emit_terminal_events(&mut on_event, &stats).is_break()
    {
        stats.cancelled = true;
    }

    Ok(stats)
}

fn emit_terminal_events<F>(on_event: &mut F, stats: &StreamingStats) -> ControlFlow<()>
where
    F: FnMut(SearchEvent) -> ControlFlow<()>,
{
    on_event(SearchEvent::Summary {
        matched_files: stats.matched_files,
        matched_lines: stats.matched_lines,
        total_matches: stats.total_matches,
        candidate_files: stats.candidate_files,
        elapsed_us: stats.elapsed_us,
        truncated: stats.truncated,
    })?;
    on_event(SearchEvent::Done {
        matched: stats.matched_files > 0,
    })
}

/// Verifies candidate chunks of a blob line-by-line against `plan`.
pub(crate) fn scan_candidate_blob(
    blob: &BlobView,
    chunk_indices: Option<&[u32]>,
    plan: &QueryPlan,
    max_count: Option<usize>,
    compute_ranges: bool,
    cancel: &AtomicBool,
) -> Vec<VerifiedLine> {
    let mut matches = Vec::new();
    let data = blob.bytes();
    if data.is_empty() || blob.chunks.is_empty() {
        return matches;
    }

    let limit = max_count.unwrap_or(usize::MAX);
    if limit == 0 {
        return matches;
    }

    let mut scan_chunk = |chunk_idx: usize| -> bool {
        if cancel.load(Ordering::Relaxed) {
            return false;
        }
        let Some(rec) = blob.chunks.get(chunk_idx) else {
            return true;
        };
        let chunk_start = rec.byte_start as usize;
        let chunk_end = rec.byte_end as usize;
        let chunk_bytes = &data[chunk_start..chunk_end];

        if !plan.may_match_chunk(chunk_bytes) {
            return true;
        }

        let mut line_no = rec.start_line;
        let mut line_start = chunk_start;

        for rel_nl in memchr_iter(b'\n', chunk_bytes) {
            let line_end = chunk_start + rel_nl;
            let line_bytes = &data[line_start..line_end];
            if plan.is_line_match(line_bytes) {
                let match_ranges = if compute_ranges {
                    plan.find_line_match_ranges(line_bytes)
                } else {
                    Vec::new()
                };
                matches.push(VerifiedLine {
                    line_number: line_no,
                    byte_start: line_start,
                    byte_end: line_end,
                    match_ranges,
                });
                if matches.len() >= limit {
                    return false;
                }
            }
            line_start = line_end + 1;
            line_no += 1;
        }

        // Trailing line without a terminating `\n`.
        if line_start < chunk_end {
            let line_bytes = &data[line_start..chunk_end];
            if plan.is_line_match(line_bytes) {
                let match_ranges = if compute_ranges {
                    plan.find_line_match_ranges(line_bytes)
                } else {
                    Vec::new()
                };
                matches.push(VerifiedLine {
                    line_number: line_no,
                    byte_start: line_start,
                    byte_end: chunk_end,
                    match_ranges,
                });
                if matches.len() >= limit {
                    return false;
                }
            }
        }

        true
    };

    match chunk_indices {
        Some(indices) => {
            for &idx in indices {
                if !scan_chunk(idx as usize) {
                    break;
                }
            }
        }
        None => {
            for idx in 0..blob.chunks.len() {
                if !scan_chunk(idx) {
                    break;
                }
            }
        }
    }

    matches
}

/// Emits strictly ascending, deduplicated `MatchLine` and `ContextLine` events for a file,
/// seamlessly resolving context lines even across 8 KiB chunk boundaries.
fn emit_with_context<F>(
    path: &str,
    blob: &BlobView,
    matched: &[VerifiedLine],
    before: usize,
    after: usize,
    cancel: &AtomicBool,
    on_event: &mut F,
) -> ControlFlow<()>
where
    F: FnMut(SearchEvent) -> ControlFlow<()>,
{
    if matched.is_empty() {
        return ControlFlow::Continue(());
    }
    let total_lines = blob.total_lines;
    let before_u32 = before.min(u32::MAX as usize) as u32;
    let after_u32 = after.min(u32::MAX as usize) as u32;

    // Build merged inclusive line intervals `[start, end]`.
    let mut ranges: Vec<(u32, u32)> = Vec::with_capacity(matched.len());
    for m in matched {
        let lo = m.line_number.saturating_sub(before_u32).max(1);
        let hi = m.line_number.saturating_add(after_u32).min(total_lines);
        if let Some(last) = ranges.last_mut() {
            if lo <= last.1.saturating_add(1) {
                last.1 = last.1.max(hi);
                continue;
            }
        }
        ranges.push((lo, hi));
    }

    let data = blob.bytes();
    let mut m_idx = 0usize;

    for (range_lo, range_hi) in ranges {
        for line_no in range_lo..=range_hi {
            if cancel.load(Ordering::Relaxed) {
                return ControlFlow::Break(());
            }
            while m_idx < matched.len() && matched[m_idx].line_number < line_no {
                m_idx += 1;
            }
            if m_idx < matched.len() && matched[m_idx].line_number == line_no {
                let m = &matched[m_idx];
                let line = String::from_utf8_lossy(&data[m.byte_start..m.byte_end]).into_owned();
                on_event(SearchEvent::MatchLine {
                    path: path.to_owned(),
                    line_number: m.line_number,
                    line,
                    match_ranges: m.match_ranges.clone(),
                })?;
                m_idx += 1;
            } else if let Some(slice) = get_line_slice(blob, line_no) {
                let line = String::from_utf8_lossy(slice).into_owned();
                on_event(SearchEvent::ContextLine {
                    path: path.to_owned(),
                    line_number: line_no,
                    line,
                })?;
            }
        }
    }

    ControlFlow::Continue(())
}

/// Fetches the raw byte slice (without trailing `\n`) of 1-based `line_no` in `blob`
/// in O(log chunks) + single-chunk scan.
pub(crate) fn get_line_slice(blob: &BlobView, line_no: u32) -> Option<&[u8]> {
    if line_no == 0 || line_no > blob.total_lines || blob.chunks.is_empty() {
        return None;
    }
    // Binary search for the chunk whose `start_line <= line_no < start_line + line_count`.
    let idx = blob
        .chunks
        .partition_point(|c| c.start_line <= line_no)
        .saturating_sub(1);
    let rec = &blob.chunks[idx];
    if line_no < rec.start_line || line_no >= rec.start_line + rec.line_count {
        return None;
    }

    let data = blob.bytes();
    let chunk_start = rec.byte_start as usize;
    let chunk_end = rec.byte_end as usize;
    let chunk_bytes = &data[chunk_start..chunk_end];
    let target_offset = (line_no - rec.start_line) as usize;

    let mut cur_idx = 0usize;
    let mut line_start = chunk_start;
    for rel_nl in memchr_iter(b'\n', chunk_bytes) {
        let line_end = chunk_start + rel_nl;
        if cur_idx == target_offset {
            return Some(&data[line_start..line_end]);
        }
        line_start = line_end + 1;
        cur_idx += 1;
    }
    if cur_idx == target_offset && line_start < chunk_end {
        return Some(&data[line_start..chunk_end]);
    }
    None
}
