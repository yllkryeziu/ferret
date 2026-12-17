use std::cmp::Ordering as CmpOrdering;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use ferret_proto::SearchFlags;

use crate::error::IndexError;
use crate::filter::FileFilter;
use crate::index::IndexSnapshot;
use crate::planner::{plan_query, QueryPlan};
use crate::search::{scan_candidate_blob, CandidateFile, VerifiedLine};
use crate::worktree::{FileTier, WorktreeSnapshot};

// ---------------------------------------------------------------------------
// Provably admissible integer scoring constants
// ---------------------------------------------------------------------------

pub const EXACT_BASENAME_BONUS: u32 = 2000;
pub const BASENAME_CONTAINS_BONUS: u32 = 1000;
pub const PATH_CONTAINS_BONUS: u32 = 400;
pub const MAX_NAME_BONUS: u32 = EXACT_BASENAME_BONUS;

pub const MAX_SCORED_LINES: u32 = 10;
pub const PER_MATCHED_LINE_BONUS: u32 = 100;
pub const MAX_DENSITY_BONUS: u32 = MAX_SCORED_LINES * PER_MATCHED_LINE_BONUS;

pub const DEF_LINE_BONUS: u32 = 1500;
pub const WORD_BOUNDARY_BONUS: u32 = 700;
pub const MAX_CODE_TOKEN_BONUS: u32 = DEF_LINE_BONUS;

/// Three progressively tighter provably admissible upper bounds for a candidate file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UpperBounds {
    /// Static prior + max possible dynamic bonuses (zero path inspection).
    pub basic: u32,
    /// Replaces `MAX_NAME_BONUS` with exact filename/path match bonus.
    pub name_aware: u32,
    /// Tightens density bonus by candidate line count and caps code-token bonus by
    /// file code-eligibility and query word-character capability.
    pub code_token: u32,
}

/// A single matching line snippet inside a ranked [`TopKFile`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopKLine {
    pub line_number: u32,
    pub line: String,
    pub match_ranges: Vec<(usize, usize)>,
}

/// Ranked file result returned by top-K search.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopKFile {
    pub path: String,
    pub tier: FileTier,
    pub score: u32,
    pub static_prior: u32,
    pub name_bonus: u32,
    pub density_bonus: u32,
    pub code_token_bonus: u32,
    pub matched_line_count: usize,
    pub lines: Vec<TopKLine>,
}

/// Execution telemetry for top-K search (verifying pruning effectiveness).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TopKStats {
    pub candidate_files: usize,
    pub files_evaluated: usize,
    pub files_pruned_basic: usize,
    pub files_pruned_name: usize,
    pub files_pruned_code_token: usize,
    pub early_stopped: bool,
    pub elapsed_us: u64,
}

/// Result of a ranked top-K search.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopKResult {
    /// Ranked best-first (`score` desc, then `path` asc), length `<= k`.
    pub files: Vec<TopKFile>,
    pub stats: TopKStats,
}

impl TopKResult {
    /// Converts this ranked top-K result into wire [`ferret_proto::SearchEvent`] frames
    /// (`MatchFile` when `files_with_matches`/`count_only`, else `MatchLine`s, followed by
    /// `Summary` and `Done`).
    pub fn to_search_events(&self, flags: &SearchFlags) -> Vec<ferret_proto::SearchEvent> {
        use ferret_proto::SearchEvent;
        let mut events = Vec::new();
        let mut matched_lines = 0usize;
        let mut total_matches = 0usize;

        for file in &self.files {
            matched_lines += file.matched_line_count;
            if flags.files_with_matches || flags.count_only {
                total_matches += file.matched_line_count;
                events.push(SearchEvent::MatchFile {
                    path: file.path.clone(),
                    match_count: file.matched_line_count,
                });
            } else {
                for l in &file.lines {
                    total_matches += l.match_ranges.len().max(1);
                    events.push(SearchEvent::MatchLine {
                        path: file.path.clone(),
                        line_number: l.line_number,
                        line: l.line.clone(),
                        match_ranges: l.match_ranges.clone(),
                    });
                }
            }
        }

        events.push(SearchEvent::Summary {
            matched_files: self.files.len(),
            matched_lines,
            total_matches,
            candidate_files: self.stats.candidate_files,
            elapsed_us: self.stats.elapsed_us,
            truncated: self.stats.early_stopped,
        });
        events.push(SearchEvent::Done {
            matched: !self.files.is_empty(),
        });
        events
    }
}

/// Computes the exact filename/path relevance bonus for `rel_path` against `name_tokens`.
pub fn compute_name_bonus(rel_path: &str, name_tokens: &[String]) -> u32 {
    if name_tokens.is_empty() {
        return 0;
    }
    let lower_path = rel_path.to_ascii_lowercase();
    let basename = lower_path.rsplit('/').next().unwrap_or(&lower_path);
    let stem = basename
        .rfind('.')
        .filter(|&dot| dot > 0)
        .map(|dot| &basename[..dot])
        .unwrap_or(basename);

    let mut best = 0u32;
    for tok in name_tokens {
        if stem == tok.as_str() || basename == tok.as_str() {
            return EXACT_BASENAME_BONUS;
        }
        if basename.contains(tok.as_str()) {
            best = best.max(BASENAME_CONTAINS_BONUS);
        } else if lower_path.contains(tok.as_str()) {
            best = best.max(PATH_CONTAINS_BONUS);
        }
    }
    best
}

/// Computes all three admissible upper bounds for `cand`.
///
/// Invariant: for any match of `cand`, `actual_score <= ub.code_token <= ub.name_aware <= ub.basic`.
pub fn compute_upper_bounds(cand: &CandidateFile<'_>, plan: &QueryPlan) -> (u32, UpperBounds) {
    let prior = cand.file.static_prior;
    let name_bonus = compute_name_bonus(&cand.file.path, &plan.name_tokens);

    let candidate_lines: u32 = match &cand.chunk_indices {
        None => cand.blob.total_lines,
        Some(indices) => indices
            .iter()
            .filter_map(|&idx| cand.blob.chunks.get(idx as usize))
            .fold(0u32, |acc, c| acc.saturating_add(c.line_count)),
    };

    let max_density = candidate_lines.min(MAX_SCORED_LINES) * PER_MATCHED_LINE_BONUS;
    let max_code = if !plan.query_has_word_char {
        0
    } else if cand.file.is_code {
        DEF_LINE_BONUS
    } else {
        WORD_BOUNDARY_BONUS
    };

    let basic = prior + MAX_NAME_BONUS + MAX_DENSITY_BONUS + MAX_CODE_TOKEN_BONUS;
    let name_aware = prior + name_bonus + MAX_DENSITY_BONUS + MAX_CODE_TOKEN_BONUS;
    let code_token = prior + name_bonus + max_density + max_code;

    debug_assert!(code_token <= name_aware && name_aware <= basic);

    (
        name_bonus,
        UpperBounds {
            basic,
            name_aware,
            code_token,
        },
    )
}

/// Computes the exact code-token bonus for matched lines inside a file.
fn compute_code_token_bonus(
    blob_bytes: &[u8],
    is_code: bool,
    query_has_word_char: bool,
    matched: &[VerifiedLine],
) -> u32 {
    if !query_has_word_char {
        return 0;
    }

    let mut best = 0u32;
    for m in matched {
        let line = &blob_bytes[m.byte_start..m.byte_end];
        for &(start, end) in &m.match_ranges {
            if start >= end || end > line.len() {
                continue;
            }
            if !is_whole_word_match(line, start, end) {
                continue;
            }
            if is_code && line_looks_like_definition(line, start) {
                return DEF_LINE_BONUS;
            }
            best = best.max(WORD_BOUNDARY_BONUS);
        }
    }
    best
}

#[inline]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80
}

#[inline]
fn is_whole_word_match(line: &[u8], start: usize, end: usize) -> bool {
    let left_ok = start == 0 || !is_word_byte(line[start - 1]);
    let right_ok = end >= line.len() || !is_word_byte(line[end]);
    left_ok && right_ok
}

/// Heuristic check for definition lines (Rust, Python, TS/JS, Go, C/C++, Java, etc.).
fn line_looks_like_definition(line: &[u8], match_start: usize) -> bool {
    let prefix = match std::str::from_utf8(&line[..match_start]) {
        Ok(s) => s.trim_start(),
        Err(_) => return false,
    };
    const DEF_KEYWORDS: &[&str] = &[
        "fn ",
        "pub fn ",
        "pub(crate) fn ",
        "async fn ",
        "pub async fn ",
        "struct ",
        "pub struct ",
        "enum ",
        "pub enum ",
        "trait ",
        "pub trait ",
        "type ",
        "pub type ",
        "const ",
        "pub const ",
        "static ",
        "pub static ",
        "macro_rules! ",
        "def ",
        "async def ",
        "class ",
        "function ",
        "async function ",
        "export function ",
        "export async function ",
        "export class ",
        "export interface ",
        "export type ",
        "export const ",
        "interface ",
        "func ",
        "#define ",
    ];
    DEF_KEYWORDS.iter().any(|kw| prefix.ends_with(kw) || prefix.starts_with(kw))
}

/// Min-heap wrapper so `BinaryHeap::peek()` always returns the WORST entry in top-K
/// (lowest score, or on equal score, lexicographically largest path).
#[derive(Debug, Clone, PartialEq, Eq)]
struct MinHeapEntry(TopKFile);

impl Ord for MinHeapEntry {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        // Reverse ordering so lowest score / largest path sits at the top of Rust's max-heap.
        other
            .0
            .score
            .cmp(&self.0.score)
            .then_with(|| self.0.path.cmp(&other.0.path))
    }
}

impl PartialOrd for MinHeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

#[inline]
fn is_better(candidate: &TopKFile, worst: &TopKFile) -> bool {
    candidate.score > worst.score
        || (candidate.score == worst.score && candidate.path < worst.path)
}

fn evaluate_candidate(
    cand: &CandidateFile<'_>,
    name_bonus: u32,
    plan: &QueryPlan,
    max_lines_per_file: Option<usize>,
    cancel: &AtomicBool,
) -> Option<TopKFile> {
    // When scoring `density_bonus`, we need up to `max(MAX_SCORED_LINES, max_lines_per_file)`
    // matching lines so the density bonus is exact!
    let scan_limit = max_lines_per_file.map(|m| m.max(MAX_SCORED_LINES as usize));
    let matched = scan_candidate_blob(
        &cand.blob,
        cand.chunk_indices.as_deref(),
        plan,
        scan_limit,
        true,
        cancel,
    );
    if matched.is_empty() {
        return None;
    }

    let data = cand.blob.bytes();
    let density_bonus = (matched.len() as u32).min(MAX_SCORED_LINES) * PER_MATCHED_LINE_BONUS;
    let code_token_bonus =
        compute_code_token_bonus(data, cand.file.is_code, plan.query_has_word_char, &matched);
    let score = cand.file.static_prior + name_bonus + density_bonus + code_token_bonus;

    let display_cap = max_lines_per_file.unwrap_or(matched.len());
    let lines: Vec<TopKLine> = matched
        .iter()
        .take(display_cap)
        .map(|m| TopKLine {
            line_number: m.line_number,
            line: String::from_utf8_lossy(&data[m.byte_start..m.byte_end]).into_owned(),
            match_ranges: m.match_ranges.clone(),
        })
        .collect();

    Some(TopKFile {
        path: cand.file.path.as_ref().to_owned(),
        tier: cand.file.tier,
        score,
        static_prior: cand.file.static_prior,
        name_bonus,
        density_bonus,
        code_token_bonus,
        matched_line_count: matched.len(),
        lines,
    })
}

/// Ranked top-K search with provably exact early-stop.
///
/// - `num_threads <= 1`: runs single-threaded exact early-stop.
/// - `num_threads > 1`: runs multi-threaded exact early-stop sharing an atomic worst-score
///   threshold across workers.
///
/// Guaranteed to produce the **exact same top-K files, scores, and tie-break order** as
/// [`search_top_k_exhaustive`].
pub fn search_top_k(
    snapshot: &IndexSnapshot,
    worktree: &WorktreeSnapshot,
    pattern: &str,
    extra_patterns: &[String],
    flags: &SearchFlags,
    k: usize,
    num_threads: usize,
) -> Result<TopKResult, IndexError> {
    let plan = plan_query(pattern, extra_patterns, flags)?;
    let filter = FileFilter::from_flags(flags)?;
    Ok(search_top_k_with_plan(
        snapshot,
        worktree,
        &plan,
        &filter,
        flags.max_count,
        k,
        num_threads,
    ))
}

/// Ranked top-K search using a precompiled [`QueryPlan`] and [`FileFilter`].
pub fn search_top_k_with_plan(
    snapshot: &IndexSnapshot,
    worktree: &WorktreeSnapshot,
    plan: &QueryPlan,
    filter: &FileFilter,
    max_lines_per_file: Option<usize>,
    k: usize,
    num_threads: usize,
) -> TopKResult {
    let start = Instant::now();
    if k == 0 || max_lines_per_file == Some(0) {
        return TopKResult {
            files: Vec::new(),
            stats: TopKStats {
                elapsed_us: start.elapsed().as_micros() as u64,
                ..TopKStats::default()
            },
        };
    }

    let raw_candidates = snapshot.candidate_files(worktree, plan, filter);
    let candidate_files = raw_candidates.len();

    // Precompute upper bounds and sort descending by tightest bound (`code_token`),
    // breaking ties by `path` ascending.
    let mut prepared: Vec<(CandidateFile<'_>, u32, UpperBounds)> = raw_candidates
        .into_iter()
        .map(|cand| {
            let (name_bonus, ub) = compute_upper_bounds(&cand, plan);
            (cand, name_bonus, ub)
        })
        .collect();
    prepared.sort_unstable_by(|a, b| {
        b.2.code_token
            .cmp(&a.2.code_token)
            .then_with(|| a.0.file.path.cmp(&b.0.file.path))
    });

    if num_threads <= 1 || prepared.len() < 32 {
        return run_single_threaded(prepared, candidate_files, plan, max_lines_per_file, k, start);
    }

    run_multi_threaded(
        prepared,
        candidate_files,
        plan,
        max_lines_per_file,
        k,
        num_threads,
        start,
    )
}

fn run_single_threaded(
    prepared: Vec<(CandidateFile<'_>, u32, UpperBounds)>,
    candidate_files: usize,
    plan: &QueryPlan,
    max_lines_per_file: Option<usize>,
    k: usize,
    start: Instant,
) -> TopKResult {
    let mut heap: BinaryHeap<MinHeapEntry> = BinaryHeap::with_capacity(k + 1);
    let mut stats = TopKStats {
        candidate_files,
        ..TopKStats::default()
    };
    let cancel = AtomicBool::new(false);

    for (idx, (cand, name_bonus, ub)) in prepared.iter().enumerate() {
        if heap.len() == k {
            let worst = &heap.peek().unwrap().0;
            let thresh = worst.score;

            // Strict `<` guarantees tie-breaking exactness.
            if ub.basic < thresh {
                stats.files_pruned_basic += prepared.len() - idx;
                stats.early_stopped = true;
                break;
            }
            if ub.name_aware < thresh {
                stats.files_pruned_name += prepared.len() - idx;
                stats.early_stopped = true;
                break;
            }
            if ub.code_token < thresh
                || (ub.code_token == thresh && cand.file.path.as_ref() > worst.path.as_str())
            {
                if ub.code_token < thresh {
                    // Since `prepared` is sorted by `ub.code_token` descending, EVERY
                    // remaining candidate also has `ub.code_token < thresh` -> stop immediately!
                    stats.files_pruned_code_token += prepared.len() - idx;
                    stats.early_stopped = true;
                    break;
                } else {
                    stats.files_pruned_code_token += 1;
                    continue;
                }
            }
        }

        stats.files_evaluated += 1;
        if let Some(entry) =
            evaluate_candidate(cand, *name_bonus, plan, max_lines_per_file, &cancel)
        {
            debug_assert!(
                entry.score <= ub.code_token,
                "admissibility violated: score {} > ub_code_token {}",
                entry.score,
                ub.code_token
            );
            if heap.len() < k {
                heap.push(MinHeapEntry(entry));
            } else if is_better(&entry, &heap.peek().unwrap().0) {
                heap.pop();
                heap.push(MinHeapEntry(entry));
            }
        }
    }

    let files = finalize_heap(heap);
    stats.elapsed_us = start.elapsed().as_micros() as u64;
    TopKResult { files, stats }
}

fn run_multi_threaded(
    prepared: Vec<(CandidateFile<'_>, u32, UpperBounds)>,
    candidate_files: usize,
    plan: &QueryPlan,
    max_lines_per_file: Option<usize>,
    k: usize,
    num_threads: usize,
    start: Instant,
) -> TopKResult {
    let workers = num_threads.min(prepared.len()).max(1);
    let cursor = AtomicUsize::new(0);
    let atomic_threshold = AtomicU32::new(0);
    let early_stopped = AtomicBool::new(false);
    let cancel = AtomicBool::new(false);

    let files_evaluated = AtomicUsize::new(0);
    let pruned_basic = AtomicUsize::new(0);
    let pruned_name = AtomicUsize::new(0);
    let pruned_code_token = AtomicUsize::new(0);

    let shared_heap: Arc<Mutex<BinaryHeap<MinHeapEntry>>> =
        Arc::new(Mutex::new(BinaryHeap::with_capacity(k + 1)));

    std::thread::scope(|scope| {
        for _ in 0..workers {
            let prepared = &prepared;
            let cursor = &cursor;
            let atomic_threshold = &atomic_threshold;
            let early_stopped = &early_stopped;
            let cancel = &cancel;
            let files_evaluated = &files_evaluated;
            let pruned_basic = &pruned_basic;
            let pruned_name = &pruned_name;
            let pruned_code_token = &pruned_code_token;
            let shared_heap = Arc::clone(&shared_heap);

            scope.spawn(move || loop {
                if early_stopped.load(Ordering::Acquire) {
                    break;
                }
                let idx = cursor.fetch_add(1, Ordering::Relaxed);
                if idx >= prepared.len() {
                    break;
                }

                let (ref cand, name_bonus, ub) = prepared[idx];
                let thresh = atomic_threshold.load(Ordering::Acquire);
                if thresh > 0 {
                    // Strict `<` guarantees provable tie-breaking equivalence across any thread interleaving!
                    if ub.basic < thresh {
                        pruned_basic.fetch_add(1, Ordering::Relaxed);
                        early_stopped.store(true, Ordering::Release);
                        break;
                    }
                    if ub.name_aware < thresh {
                        pruned_name.fetch_add(1, Ordering::Relaxed);
                        early_stopped.store(true, Ordering::Release);
                        break;
                    }
                    if ub.code_token < thresh {
                        pruned_code_token.fetch_add(1, Ordering::Relaxed);
                        early_stopped.store(true, Ordering::Release);
                        break;
                    }
                }

                files_evaluated.fetch_add(1, Ordering::Relaxed);
                if let Some(entry) =
                    evaluate_candidate(cand, name_bonus, plan, max_lines_per_file, cancel)
                {
                    debug_assert!(entry.score <= ub.code_token);
                    // Quick lock-free pre-check before taking the heap mutex.
                    let cur_thresh = atomic_threshold.load(Ordering::Acquire);
                    if cur_thresh > 0 && entry.score < cur_thresh {
                        continue;
                    }
                    let mut heap = shared_heap.lock().unwrap();
                    if heap.len() < k {
                        heap.push(MinHeapEntry(entry));
                        if heap.len() == k {
                            let worst_score = heap.peek().unwrap().0.score;
                            atomic_threshold.fetch_max(worst_score, Ordering::Release);
                        }
                    } else if is_better(&entry, &heap.peek().unwrap().0) {
                        heap.pop();
                        heap.push(MinHeapEntry(entry));
                        let worst_score = heap.peek().unwrap().0.score;
                        atomic_threshold.fetch_max(worst_score, Ordering::Release);
                    }
                }
            });
        }
    });

    let heap = Arc::try_unwrap(shared_heap)
        .expect("all worker threads joined")
        .into_inner()
        .unwrap();
    let files = finalize_heap(heap);

    let claimed = cursor.load(Ordering::Relaxed).min(prepared.len());
    let unvisited = prepared.len().saturating_sub(claimed);
    let stopped = early_stopped.load(Ordering::Acquire);

    let stats = TopKStats {
        candidate_files,
        files_evaluated: files_evaluated.load(Ordering::Relaxed),
        files_pruned_basic: pruned_basic.load(Ordering::Relaxed),
        files_pruned_name: pruned_name.load(Ordering::Relaxed),
        files_pruned_code_token: pruned_code_token.load(Ordering::Relaxed) + unvisited,
        early_stopped: stopped,
        elapsed_us: start.elapsed().as_micros() as u64,
    };

    TopKResult { files, stats }
}

/// Exhaustive top-K reference scan (evaluates EVERY file in the worktree matching `filter`
/// with zero early-stop and zero trigram pruning) used to verify exact equivalence.
pub fn search_top_k_exhaustive(
    snapshot: &IndexSnapshot,
    worktree: &WorktreeSnapshot,
    pattern: &str,
    extra_patterns: &[String],
    flags: &SearchFlags,
    k: usize,
) -> Result<TopKResult, IndexError> {
    let start = Instant::now();
    let plan = plan_query(pattern, extra_patterns, flags)?;
    let filter = FileFilter::from_flags(flags)?;
    if k == 0 || flags.max_count == Some(0) {
        return Ok(TopKResult {
            files: Vec::new(),
            stats: TopKStats {
                elapsed_us: start.elapsed().as_micros() as u64,
                ..TopKStats::default()
            },
        });
    }

    let cancel = AtomicBool::new(false);
    let mut all_matches = Vec::new();
    let mut evaluated = 0usize;

    for file in worktree.iter() {
        if !filter.matches(&file.path) {
            continue;
        }
        let Some(blob) = snapshot.get_blob(&file.blob_id) else {
            continue;
        };
        evaluated += 1;
        let cand = CandidateFile {
            file,
            blob: Arc::clone(blob),
            chunk_indices: None,
        };
        let name_bonus = compute_name_bonus(&file.path, &plan.name_tokens);
        if let Some(entry) =
            evaluate_candidate(&cand, name_bonus, &plan, flags.max_count, &cancel)
        {
            all_matches.push(entry);
        }
    }

    all_matches.sort_unstable_by(|a, b| b.score.cmp(&a.score).then_with(|| a.path.cmp(&b.path)));
    all_matches.truncate(k);

    Ok(TopKResult {
        files: all_matches,
        stats: TopKStats {
            candidate_files: evaluated,
            files_evaluated: evaluated,
            files_pruned_basic: 0,
            files_pruned_name: 0,
            files_pruned_code_token: 0,
            early_stopped: false,
            elapsed_us: start.elapsed().as_micros() as u64,
        },
    })
}

fn finalize_heap(heap: BinaryHeap<MinHeapEntry>) -> Vec<TopKFile> {
    let mut files: Vec<TopKFile> = heap.into_iter().map(|e| e.0).collect();
    files.sort_unstable_by(|a, b| b.score.cmp(&a.score).then_with(|| a.path.cmp(&b.path)));
    files
}
