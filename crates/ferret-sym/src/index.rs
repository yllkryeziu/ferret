use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use ferret_proto::{BlobId, SymbolDef, SymbolRef, SymbolRequest, SymbolResponse};
use memchr::memchr2_iter;
use rayon::prelude::*;

use crate::error::SymError;
use crate::extract::extract_blob_symbols;
use crate::lang::Language;
use crate::model::{
    slice_definition_body, BlobSymbols, ExtractedDef, PathTier, WorktreeFiles,
};
use crate::store::{SymbolStore, SymbolStoreStats};

/// Turn-compressing Tree-sitter symbol and call-site query engine backed by a shared
/// content-addressed [`SymbolStore`].
#[derive(Debug, Default)]
pub struct SymbolIndex {
    store: Arc<SymbolStore>,
}

impl SymbolIndex {
    /// Creates a new `SymbolIndex` with a fresh in-memory [`SymbolStore`].
    pub fn new() -> Self {
        Self {
            store: Arc::new(SymbolStore::new()),
        }
    }

    /// Creates a `SymbolIndex` backed by an existing shared [`SymbolStore`].
    pub fn with_store(store: Arc<SymbolStore>) -> Self {
        Self { store }
    }

    /// Returns a reference to the underlying [`SymbolStore`].
    pub fn store(&self) -> &Arc<SymbolStore> {
        &self.store
    }

    /// Number of unique blobs currently cached in the symbol store.
    pub fn cached_blob_count(&self) -> usize {
        self.store.len()
    }

    /// Returns cache size, Tree-sitter parse count, and hit count statistics.
    pub fn stats(&self) -> SymbolStoreStats {
        self.store.stats()
    }

    /// Reclaims cached symbol entries for blobs no longer present in `live_blobs`.
    pub fn gc_unreferenced(&self, live_blobs: &HashSet<BlobId>) -> usize {
        self.store.retain_blobs(live_blobs)
    }

    /// Eagerly parses and caches a single blob if its path has a supported language.
    /// Returns `Ok(None)` for unsupported file extensions.
    pub fn index_blob(
        &self,
        blob_id: BlobId,
        path: &str,
        bytes: &[u8],
    ) -> Result<Option<Arc<BlobSymbols>>, SymError> {
        let Some(lang) = Language::from_path(path) else {
            return Ok(None);
        };
        self.store.get_or_parse(blob_id, lang, bytes).map(Some)
    }

    /// Eagerly parses and caches all uncached supported blobs in `worktree` in parallel,
    /// deduplicating identical `BlobId`s so each unique blob is parsed strictly once.
    ///
    /// Returns the number of newly parsed blobs.
    pub fn index_worktree<W, R, B>(&self, worktree: &W, read_blob: R) -> usize
    where
        W: WorktreeFiles + ?Sized,
        R: Fn(BlobId, &str) -> Option<B> + Sync,
        B: AsRef<[u8]>,
    {
        let mut uncached: Vec<(BlobId, Language, String)> = Vec::new();
        let mut seen = HashSet::new();

        worktree.for_each_file(&mut |path, blob_id| {
            if let Some(lang) = Language::from_path(path) {
                if seen.insert(blob_id) && !self.store.contains(blob_id) {
                    uncached.push((blob_id, lang, path.to_owned()));
                }
            }
        });

        if uncached.is_empty() {
            return 0;
        }

        let parsed: Vec<(BlobId, Arc<BlobSymbols>)> = uncached
            .par_iter()
            .filter_map(|(blob_id, lang, path)| {
                let bytes = read_blob(*blob_id, path.as_str())?;
                let syms = extract_blob_symbols(*lang, bytes.as_ref()).ok()?;
                Some((*blob_id, Arc::new(syms)))
            })
            .collect();

        let count = parsed.len();
        self.store.record_parses(count as u64);
        self.store.insert_batch(parsed);
        count
    }

    /// Executes a turn-compressing `fsym` query against `worktree`.
    ///
    /// - Filters files by `request.path_prefix` (if present) and supported language extension.
    /// - Reuses cached [`BlobSymbols`] from [`SymbolStore`] whenever available (zero blob reads
    ///   for non-defining files on cache hit).
    /// - For uncached blobs, runs a fast SIMD case-insensitive byte prefilter before invoking
    ///   Tree-sitter in parallel, deduplicating identical `BlobId`s across files/worktrees.
    /// - Matches definitions (exact first, case-insensitive fallback if 0 exact hits), ranked
    ///   `source > tests > docs > generated` then shorter path first, slicing the full enclosing
    ///   body with clean line-boundary truncation at `request.body_max_lines`.
    /// - Finds call sites and references (excluding definition lines themselves), ranking actual
    ///   call expressions ahead of plain mentions and source files ahead of tests, grouped by file.
    pub fn query<W, R, B>(
        &self,
        worktree: &W,
        request: &SymbolRequest,
        read_blob: R,
    ) -> SymbolResponse
    where
        W: WorktreeFiles + ?Sized,
        R: Fn(BlobId, &str) -> Option<B> + Sync,
        B: AsRef<[u8]>,
    {
        let start = Instant::now();
        let raw_query = request.name.trim();

        if raw_query.is_empty() {
            return SymbolResponse {
                query: request.name.clone(),
                defs: Vec::new(),
                refs: Vec::new(),
                total_defs: 0,
                total_refs: 0,
                elapsed_us: start.elapsed().as_micros() as u64,
            };
        }

        let parsed_query = ParsedQuery::parse(raw_query);
        let norm_prefix = request
            .path_prefix
            .as_deref()
            .map(normalize_rel_path)
            .filter(|p| !p.is_empty() && p != ".");

        // 1. Collect eligible files matching path_prefix and supported language.
        let mut eligible: Vec<(String, BlobId, Language)> =
            Vec::with_capacity(worktree.len_hint().min(4096));
        worktree.for_each_file(&mut |path, blob_id| {
            let Some(lang) = Language::from_path(path) else {
                return;
            };
            if let Some(ref prefix) = norm_prefix {
                if !path_matches_prefix(path, prefix) {
                    return;
                }
            }
            eligible.push((path.to_owned(), blob_id, lang));
        });

        if eligible.is_empty() {
            return SymbolResponse {
                query: request.name.clone(),
                defs: Vec::new(),
                refs: Vec::new(),
                total_defs: 0,
                total_refs: 0,
                elapsed_us: start.elapsed().as_micros() as u64,
            };
        }

        // 2. Batch lookup cached blobs under one read lock.
        let all_blob_ids: Vec<BlobId> = eligible.iter().map(|(_, id, _)| *id).collect();
        let mut symbols_by_blob = self.store.get_many(&all_blob_ids);

        // 3. Deduplicate uncached blobs and parse matching ones in parallel.
        let mut uncached: Vec<(BlobId, Language, &str)> = Vec::new();
        let mut seen_uncached = HashSet::new();
        for (path, blob_id, lang) in &eligible {
            if !symbols_by_blob.contains_key(blob_id) && seen_uncached.insert(*blob_id) {
                uncached.push((*blob_id, *lang, path.as_str()));
            }
        }

        if !uncached.is_empty() {
            let needle = parsed_query.ident;
            let newly_parsed: Vec<(BlobId, Arc<BlobSymbols>)> = uncached
                .par_iter()
                .filter_map(|&(blob_id, lang, rep_path)| {
                    let bytes = read_blob(blob_id, rep_path)?;
                    let slice = bytes.as_ref();
                    if !bytes_might_contain_ident(slice, needle) {
                        return None;
                    }
                    let syms = extract_blob_symbols(lang, slice).ok()?;
                    Some((blob_id, Arc::new(syms)))
                })
                .collect();

            if !newly_parsed.is_empty() {
                self.store.record_parses(newly_parsed.len() as u64);
                self.store.insert_batch(
                    newly_parsed
                        .iter()
                        .map(|(id, syms)| (*id, Arc::clone(syms))),
                );
                for (id, syms) in newly_parsed {
                    symbols_by_blob.insert(id, syms);
                }
            }
        }

        // 4. Match definitions (exact first, case-insensitive fallback if 0 exact hits).
        let mut exact_defs: Vec<MatchedDef<'_>> = Vec::new();
        let mut ci_defs: Vec<MatchedDef<'_>> = Vec::new();

        for (path, blob_id, _) in &eligible {
            let Some(syms) = symbols_by_blob.get(blob_id) else {
                continue;
            };
            let tier = PathTier::classify(path);
            for def in &syms.defs {
                if let Some(kind_filter) = request.kind_filter {
                    if def.kind != kind_filter {
                        continue;
                    }
                }
                if parsed_query.matches_def_exact(def) {
                    exact_defs.push(MatchedDef {
                        path: path.as_str(),
                        blob_id: *blob_id,
                        tier,
                        def,
                    });
                } else if exact_defs.is_empty() && parsed_query.matches_def_ci(def) {
                    ci_defs.push(MatchedDef {
                        path: path.as_str(),
                        blob_id: *blob_id,
                        tier,
                        def,
                    });
                }
            }
        }

        let used_ci_defs = exact_defs.is_empty() && !ci_defs.is_empty();
        let mut matched_defs = if exact_defs.is_empty() {
            ci_defs
        } else {
            exact_defs
        };

        // Rank definitions: source > tests > docs > generated, shorter path first, then path & line.
        matched_defs.sort_by(|a, b| {
            a.tier
                .cmp(&b.tier)
                .then_with(|| a.path.len().cmp(&b.path.len()))
                .then_with(|| a.path.cmp(b.path))
                .then_with(|| a.def.start_line.cmp(&b.def.start_line))
                .then_with(|| a.def.name.cmp(&b.def.name))
        });

        let total_defs = matched_defs.len();

        // Record all matched definition line spans (before max_defs truncation) so definition
        // lines themselves are excluded from call sites / references.
        let mut def_line_ranges: HashMap<&str, Vec<(u32, u32)>> = HashMap::new();
        for m in &matched_defs {
            def_line_ranges
                .entry(m.path)
                .or_default()
                .push((m.def.start_line, m.def.end_line));
        }

        // Materialize top `max_defs` definitions with full enclosing bodies sliced from blobs.
        let mut blob_bytes_cache: HashMap<BlobId, Vec<u8>> = HashMap::new();
        let mut out_defs = Vec::with_capacity(matched_defs.len().min(request.max_defs));

        for m in matched_defs.into_iter().take(request.max_defs) {
            let bytes = blob_bytes_cache.entry(m.blob_id).or_insert_with(|| {
                read_blob(m.blob_id, m.path)
                    .map(|b| b.as_ref().to_vec())
                    .unwrap_or_default()
            });
            let (body, truncated_lines) =
                slice_definition_body(bytes, m.def.byte_range, request.body_max_lines);
            out_defs.push(SymbolDef {
                name: m.def.name.clone(),
                kind: m.def.kind,
                path: m.path.to_owned(),
                start_line: m.def.start_line,
                end_line: m.def.end_line,
                signature: m.def.signature.clone(),
                body,
                truncated_lines,
            });
        }

        // 5. Collect call sites and references across the worktree (excluding definition lines).
        let exact_refs = collect_matching_refs(
            &eligible,
            &symbols_by_blob,
            &def_line_ranges,
            &parsed_query,
            false,
        );
        let matched_refs = if used_ci_defs || (total_defs == 0 && exact_refs.is_empty()) {
            let ci_refs = collect_matching_refs(
                &eligible,
                &symbols_by_blob,
                &def_line_ranges,
                &parsed_query,
                true,
            );
            if !exact_refs.is_empty() && !used_ci_defs {
                exact_refs
            } else {
                ci_refs
            }
        } else {
            exact_refs
        };

        let total_refs = matched_refs.len();
        let out_refs = rank_and_group_refs(matched_refs, request.max_call_sites);

        SymbolResponse {
            query: request.name.clone(),
            defs: out_defs,
            refs: out_refs,
            total_defs,
            total_refs,
            elapsed_us: start.elapsed().as_micros() as u64,
        }
    }
}

struct ParsedQuery<'a> {
    full: &'a str,
    scope: Option<&'a str>,
    ident: &'a str,
}

impl<'a> ParsedQuery<'a> {
    fn parse(raw: &'a str) -> Self {
        if let Some((scope, ident)) = raw.rsplit_once("::") {
            let scope = scope.trim();
            let ident = ident.trim();
            if !scope.is_empty() && !ident.is_empty() {
                return Self {
                    full: raw,
                    scope: Some(scope),
                    ident,
                };
            }
        }
        if let Some((scope, ident)) = raw.rsplit_once('.') {
            let scope = scope.trim();
            let ident = ident.trim();
            if !scope.is_empty() && !ident.is_empty() {
                return Self {
                    full: raw,
                    scope: Some(scope),
                    ident,
                };
            }
        }
        Self {
            full: raw,
            scope: None,
            ident: raw,
        }
    }

    fn matches_def_exact(&self, def: &ExtractedDef) -> bool {
        if let Some(scope) = self.scope {
            if def.name == self.ident {
                if let Some(ref c) = def.container {
                    if c == scope || c.rsplit("::").next() == Some(scope) {
                        return true;
                    }
                }
            }
        }
        def.name == self.full
    }

    fn matches_def_ci(&self, def: &ExtractedDef) -> bool {
        if let Some(scope) = self.scope {
            if eq_case_insensitive(&def.name, self.ident) {
                if let Some(ref c) = def.container {
                    let leaf_c = c.rsplit("::").next().unwrap_or(c.as_str());
                    if eq_case_insensitive(c, scope) || eq_case_insensitive(leaf_c, scope) {
                        return true;
                    }
                }
            }
        }
        eq_case_insensitive(&def.name, self.full)
    }

    fn matches_ref(&self, name: &str, case_insensitive: bool) -> bool {
        if case_insensitive {
            eq_case_insensitive(name, self.ident)
        } else {
            name == self.ident
        }
    }
}

struct MatchedDef<'a> {
    path: &'a str,
    blob_id: BlobId,
    tier: PathTier,
    def: &'a ExtractedDef,
}

struct CandidateRef {
    path: String,
    tier: PathTier,
    line: u32,
    is_call: bool,
    snippet: String,
}

fn collect_matching_refs(
    eligible: &[(String, BlobId, Language)],
    symbols_by_blob: &HashMap<BlobId, Arc<BlobSymbols>>,
    def_line_ranges: &HashMap<&str, Vec<(u32, u32)>>,
    query: &ParsedQuery<'_>,
    case_insensitive: bool,
) -> Vec<CandidateRef> {
    let mut out = Vec::new();

    for (path, blob_id, _) in eligible {
        let Some(syms) = symbols_by_blob.get(blob_id) else {
            continue;
        };
        let excluded_ranges = def_line_ranges.get(path.as_str());
        let tier = PathTier::classify(path);

        // Deduplicate references on the same line within a file (keeping `is_call` if any
        // occurrence on that line is a call expression).
        let mut by_line: HashMap<u32, (bool, &str)> = HashMap::new();
        for r in &syms.refs {
            if !query.matches_ref(&r.name, case_insensitive) {
                continue;
            }
            if let Some(ranges) = excluded_ranges {
                if ranges.iter().any(|&(s, e)| r.line >= s && r.line <= e) {
                    continue;
                }
            }
            by_line
                .entry(r.line)
                .and_modify(|(is_call, _)| *is_call |= r.is_call)
                .or_insert((r.is_call, r.snippet.as_str()));
        }

        for (line, (is_call, snippet)) in by_line {
            out.push(CandidateRef {
                path: path.clone(),
                tier,
                line,
                is_call,
                snippet: snippet.to_owned(),
            });
        }
    }

    out
}

fn rank_and_group_refs(mut refs: Vec<CandidateRef>, max_call_sites: usize) -> Vec<SymbolRef> {
    if max_call_sites == 0 || refs.is_empty() {
        return Vec::new();
    }

    // 1. Prioritize actual call expressions ahead of plain mentions, then source > tests > docs,
    //    then shorter path, then line number.
    refs.sort_by(|a, b| {
        b.is_call
            .cmp(&a.is_call)
            .then_with(|| a.tier.cmp(&b.tier))
            .then_with(|| a.path.len().cmp(&b.path.len()))
            .then_with(|| a.path.cmp(&b.path))
            .then_with(|| a.line.cmp(&b.line))
    });
    refs.truncate(max_call_sites);

    // 2. Group the selected top refs by file so output is cleanly grouped per file while
    //    preserving priority ordering across files and calls-first ordering within each file.
    struct FileGroup {
        path: String,
        tier: PathTier,
        has_call: bool,
        refs: Vec<SymbolRef>,
    }

    let mut groups_map: HashMap<String, FileGroup> = HashMap::new();
    for r in refs {
        let entry = groups_map
            .entry(r.path.clone())
            .or_insert_with(|| FileGroup {
                path: r.path.clone(),
                tier: r.tier,
                has_call: false,
                refs: Vec::new(),
            });
        entry.has_call |= r.is_call;
        entry.refs.push(SymbolRef {
            path: r.path,
            line: r.line,
            is_call: r.is_call,
            snippet: r.snippet,
        });
    }

    let mut groups: Vec<FileGroup> = groups_map.into_values().collect();
    groups.sort_by(|a, b| {
        b.has_call
            .cmp(&a.has_call)
            .then_with(|| a.tier.cmp(&b.tier))
            .then_with(|| a.path.len().cmp(&b.path.len()))
            .then_with(|| a.path.cmp(&b.path))
    });

    let mut out = Vec::with_capacity(max_call_sites.min(groups.iter().map(|g| g.refs.len()).sum()));
    for mut g in groups {
        g.refs
            .sort_by(|a, b| b.is_call.cmp(&a.is_call).then_with(|| a.line.cmp(&b.line)));
        out.extend(g.refs);
    }
    out
}

#[inline]
fn eq_case_insensitive(a: &str, b: &str) -> bool {
    if a.is_ascii() && b.is_ascii() {
        a.eq_ignore_ascii_case(b)
    } else {
        a.to_lowercase() == b.to_lowercase()
    }
}

/// Fast SIMD-accelerated ASCII case-insensitive substring check used to skip Tree-sitter
/// parsing for uncached blobs that cannot possibly contain `needle`.
fn bytes_might_contain_ident(haystack: &[u8], needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    if !needle.is_ascii() {
        return match std::str::from_utf8(haystack) {
            Ok(s) => s.to_lowercase().contains(&needle.to_lowercase()),
            Err(_) => true,
        };
    }

    let nb = needle.as_bytes();
    if haystack.len() < nb.len() {
        return false;
    }
    let b0_lo = nb[0].to_ascii_lowercase();
    let b0_hi = nb[0].to_ascii_uppercase();
    let limit = haystack.len() - nb.len();

    for pos in memchr2_iter(b0_lo, b0_hi, &haystack[..=limit]) {
        if haystack[pos..pos + nb.len()].eq_ignore_ascii_case(nb) {
            return true;
        }
    }
    false
}

fn normalize_rel_path(path: &str) -> String {
    let replaced = path.replace('\\', "/");
    let mut s = replaced.as_str();
    while let Some(rest) = s.strip_prefix("./") {
        s = rest;
    }
    s = s.trim_start_matches('/').trim_end_matches('/');
    s.to_owned()
}

fn path_matches_prefix(path: &str, normalized_prefix: &str) -> bool {
    let norm = normalize_rel_path(path);
    if norm == normalized_prefix {
        return true;
    }
    norm.len() > normalized_prefix.len()
        && norm.starts_with(normalized_prefix)
        && norm.as_bytes()[normalized_prefix.len()] == b'/'
}
