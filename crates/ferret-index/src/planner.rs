use std::collections::{BTreeSet, HashSet};

use ferret_proto::SearchFlags;
use memchr::{memchr, memchr2, memmem};
use regex::bytes::{Regex, RegexBuilder};
use regex_syntax::ast::{self, Ast};
use regex_syntax::hir::{self, Class, Hir, HirKind};
use regex_syntax::ParserBuilder;

use crate::error::IndexError;
use crate::fold::{fold_bytes, fold_literal_safe, is_special_fold_byte, Bigram, Trigram};

const MAX_EXACT_SET: usize = 32;
const MAX_EXACT_LEN: usize = 128;
const MAX_EDGE_LEN: usize = 8;
const MAX_SEAM_PAIRS: usize = 64;
const MAX_OR_BRANCHES: usize = 64;

/// Monotone AND/OR trigram query tree compiled from a regex AST.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TrigramQuery {
    /// No trigram filter constraint (every chunk is a candidate).
    All,
    /// Requires the chunk to contain this folded trigram.
    Trigram(Trigram),
    /// Requires all sub-queries to hold simultaneously.
    And(Vec<TrigramQuery>),
    /// Requires at least one sub-query to hold.
    Or(Vec<TrigramQuery>),
}

impl TrigramQuery {
    /// Constructs a simplified conjunction of sub-queries.
    pub fn and(items: Vec<TrigramQuery>) -> TrigramQuery {
        let mut flat = Vec::with_capacity(items.len());
        for item in items {
            match item {
                TrigramQuery::All => {}
                TrigramQuery::And(sub) => flat.extend(sub),
                other => flat.push(other),
            }
        }
        flat.sort();
        flat.dedup();
        match flat.len() {
            0 => TrigramQuery::All,
            1 => flat.pop().unwrap(),
            _ => TrigramQuery::And(flat),
        }
    }

    /// Constructs a simplified disjunction of sub-queries, factoring out any trigrams
    /// common to every branch and degrading oversized disjunctions to [`Self::All`].
    pub fn or(items: Vec<TrigramQuery>) -> TrigramQuery {
        if items.is_empty() {
            return TrigramQuery::All;
        }
        let mut flat = Vec::with_capacity(items.len());
        for item in items {
            match item {
                TrigramQuery::All => return TrigramQuery::All,
                TrigramQuery::Or(sub) => flat.extend(sub),
                other => flat.push(other),
            }
        }
        flat.sort();
        flat.dedup();
        if flat.is_empty() || flat.len() > MAX_OR_BRANCHES {
            return TrigramQuery::All;
        }
        if flat.len() == 1 {
            return flat.pop().unwrap();
        }

        // Factor out trigrams that are required by EVERY branch of the disjunction.
        if let Some((common, remainder)) = factor_common_trigrams(&flat) {
            let mut and_parts: Vec<TrigramQuery> =
                common.into_iter().map(TrigramQuery::Trigram).collect();
            let or_part = TrigramQuery::or_no_factor(remainder);
            and_parts.push(or_part);
            return TrigramQuery::and(and_parts);
        }

        TrigramQuery::Or(flat)
    }

    fn or_no_factor(mut flat: Vec<TrigramQuery>) -> TrigramQuery {
        for item in &flat {
            if matches!(item, TrigramQuery::All) {
                return TrigramQuery::All;
            }
        }
        flat.sort();
        flat.dedup();
        if flat.is_empty() || flat.len() > MAX_OR_BRANCHES {
            return TrigramQuery::All;
        }
        if flat.len() == 1 {
            return flat.pop().unwrap();
        }
        TrigramQuery::Or(flat)
    }

    #[inline]
    pub fn is_all(&self) -> bool {
        matches!(self, TrigramQuery::All)
    }
}

fn factor_common_trigrams(branches: &[TrigramQuery]) -> Option<(Vec<Trigram>, Vec<TrigramQuery>)> {
    if branches.len() < 2 {
        return None;
    }
    let mut common: BTreeSet<Trigram> = top_level_trigrams(&branches[0]);
    if common.is_empty() {
        return None;
    }
    for b in &branches[1..] {
        let next = top_level_trigrams(b);
        common.retain(|t| next.contains(t));
        if common.is_empty() {
            return None;
        }
    }

    let remainder: Vec<TrigramQuery> = branches
        .iter()
        .map(|b| strip_top_level_trigrams(b, &common))
        .collect();
    Some((common.into_iter().collect(), remainder))
}

fn top_level_trigrams(q: &TrigramQuery) -> BTreeSet<Trigram> {
    let mut set = BTreeSet::new();
    match q {
        TrigramQuery::Trigram(t) => {
            set.insert(*t);
        }
        TrigramQuery::And(subs) => {
            for s in subs {
                if let TrigramQuery::Trigram(t) = s {
                    set.insert(*t);
                }
            }
        }
        _ => {}
    }
    set
}

fn strip_top_level_trigrams(q: &TrigramQuery, to_remove: &BTreeSet<Trigram>) -> TrigramQuery {
    match q {
        TrigramQuery::Trigram(t) if to_remove.contains(t) => TrigramQuery::All,
        TrigramQuery::And(subs) => {
            let kept: Vec<TrigramQuery> = subs
                .iter()
                .filter(|s| !matches!(s, TrigramQuery::Trigram(t) if to_remove.contains(t)))
                .cloned()
                .collect();
            TrigramQuery::and(kept)
        }
        other => other.clone(),
    }
}

/// Evaluates a [`TrigramQuery`] directly against a set of trigrams (useful for testing
/// planner soundness).
pub fn eval_trigram_query_on_set(query: &TrigramQuery, trigrams: &HashSet<Trigram>) -> bool {
    match query {
        TrigramQuery::All => true,
        TrigramQuery::Trigram(t) => trigrams.contains(t),
        TrigramQuery::And(subs) => subs.iter().all(|s| eval_trigram_query_on_set(s, trigrams)),
        TrigramQuery::Or(subs) => subs.iter().any(|s| eval_trigram_query_on_set(s, trigrams)),
    }
}

/// Monotone AND/OR bigram query tree used for 2-character short queries when no
/// 3-byte trigram is guaranteed.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BigramQuery {
    All,
    Bigram(Bigram),
    And(Vec<BigramQuery>),
    Or(Vec<BigramQuery>),
}

impl BigramQuery {
    pub fn and(items: Vec<BigramQuery>) -> BigramQuery {
        let mut flat = Vec::with_capacity(items.len());
        for item in items {
            match item {
                BigramQuery::All => {}
                BigramQuery::And(sub) => flat.extend(sub),
                other => flat.push(other),
            }
        }
        flat.sort();
        flat.dedup();
        match flat.len() {
            0 => BigramQuery::All,
            1 => flat.pop().unwrap(),
            _ => BigramQuery::And(flat),
        }
    }

    pub fn or(items: Vec<BigramQuery>) -> BigramQuery {
        if items.is_empty() {
            return BigramQuery::All;
        }
        let mut flat = Vec::with_capacity(items.len());
        for item in items {
            match item {
                BigramQuery::All => return BigramQuery::All,
                BigramQuery::Or(sub) => flat.extend(sub),
                other => flat.push(other),
            }
        }
        flat.sort();
        flat.dedup();
        if flat.is_empty() || flat.len() > MAX_OR_BRANCHES {
            return BigramQuery::All;
        }
        if flat.len() == 1 {
            return flat.pop().unwrap();
        }
        BigramQuery::Or(flat)
    }

    #[inline]
    pub fn is_all(&self) -> bool {
        matches!(self, BigramQuery::All)
    }
}

/// Evaluates a [`BigramQuery`] against a set of bigrams (for soundness testing).
pub fn eval_bigram_query_on_set(query: &BigramQuery, bigrams: &HashSet<Bigram>) -> bool {
    match query {
        BigramQuery::All => true,
        BigramQuery::Bigram(b) => bigrams.contains(b),
        BigramQuery::And(subs) => subs.iter().all(|s| eval_bigram_query_on_set(s, bigrams)),
        BigramQuery::Or(subs) => subs.iter().any(|s| eval_bigram_query_on_set(s, bigrams)),
    }
}

/// A provably sound raw-byte prefilter literal for fast SIMD chunk skipping before
/// running full regex verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Prefilter {
    /// Exact raw byte sequence checked via SIMD `memchr::memmem`.
    CaseSensitive(Vec<u8>),
    /// Pure-ASCII lowercase literal guaranteed NOT to contain `k` or `s`
    /// (because Unicode `(?i)k` matches `U+212A` and `(?i)s` matches `U+017F`).
    AsciiCaseInsensitive(Vec<u8>),
}

impl Prefilter {
    /// Returns the literal bytes of this prefilter.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Prefilter::CaseSensitive(b) | Prefilter::AsciiCaseInsensitive(b) => b,
        }
    }

    /// Returns `true` if `haystack` may match the compiled regex according to this prefilter.
    /// Guaranteed zero false negatives.
    #[inline]
    pub fn matches_haystack(&self, haystack: &[u8]) -> bool {
        match self {
            Prefilter::CaseSensitive(needle) => {
                if needle.is_empty() {
                    return true;
                }
                memmem::find(haystack, needle).is_some()
            }
            Prefilter::AsciiCaseInsensitive(lower_needle) => {
                ascii_ci_contains(haystack, lower_needle)
            }
        }
    }
}

/// Fast SIMD-assisted ASCII case-insensitive substring check.
/// Precondition: `lower_needle` contains only ASCII bytes with `A..=Z` already lowercased.
#[inline]
fn ascii_ci_contains(haystack: &[u8], lower_needle: &[u8]) -> bool {
    let nlen = lower_needle.len();
    if nlen == 0 {
        return true;
    }
    if haystack.len() < nlen {
        return false;
    }

    // Choose a non-alphabetic anchor byte when available (single-byte `memchr`),
    // otherwise pick the first byte (`memchr2` on lower + upper).
    let anchor_idx = lower_needle
        .iter()
        .position(|b| !b.is_ascii_alphabetic())
        .unwrap_or(0);
    let anchor = lower_needle[anchor_idx];
    let search_end = haystack.len() - nlen + anchor_idx + 1;
    let search_slice = &haystack[anchor_idx..search_end];

    let mut offset = 0;
    if anchor.is_ascii_alphabetic() {
        let upper = anchor.to_ascii_uppercase();
        while offset < search_slice.len() {
            let Some(rel) = memchr2(anchor, upper, &search_slice[offset..]) else {
                return false;
            };
            let start = offset + rel;
            if haystack[start..start + nlen].eq_ignore_ascii_case(lower_needle) {
                return true;
            }
            offset = start + 1;
        }
    } else {
        while offset < search_slice.len() {
            let Some(rel) = memchr(anchor, &search_slice[offset..]) else {
                return false;
            };
            let start = offset + rel;
            if haystack[start..start + nlen].eq_ignore_ascii_case(lower_needle) {
                return true;
            }
            offset = start + 1;
        }
    }
    false
}

/// Compiled search plan combining the trigram/bigram index queries, raw-byte prefilter,
/// ranking hints, and exact `regex::bytes::Regex` verifier.
#[derive(Debug, Clone)]
pub struct QueryPlan {
    pub query: TrigramQuery,
    pub bigram_query: Option<BigramQuery>,
    pub prefilter: Option<Prefilter>,
    pub effective_case_insensitive: bool,
    pub word_regexp: bool,
    /// Lowercase literal tokens extracted from the pattern for name-aware top-K scoring.
    pub name_tokens: Vec<String>,
    /// Whether the pattern can match a word character (`[a-zA-Z0-9_]`), used for the
    /// provably admissible code-token upper bound.
    pub query_has_word_char: bool,
    /// Effective inner regex pattern (after `-F` escaping and `-e` alternation).
    pub inner_pattern: String,
    /// Exact line-level matcher (`word_regexp` already incorporated when enabled).
    pub line_regex: Regex,
    /// Multiline chunk-level pre-check regex (exact superset of line matches).
    pub chunk_regex: Regex,
    /// False if the pattern contains `\A` or `\z` haystack anchors that differ between
    /// whole-chunk and per-line matching.
    pub can_use_chunk_regex: bool,
    /// Inner regex without word wrapper (for computing match ranges cleanly if needed).
    pub inner_regex: Regex,
}

impl QueryPlan {
    /// Checks whether a single line (without trailing `\n`) matches this plan.
    #[inline]
    pub fn is_line_match(&self, line: &[u8]) -> bool {
        self.line_regex.is_match(line)
    }

    /// Fast chunk-level pre-check combining safe raw-byte prefilter and multiline regex.
    #[inline]
    pub fn may_match_chunk(&self, chunk: &[u8]) -> bool {
        if let Some(ref pf) = self.prefilter {
            if !pf.matches_haystack(chunk) {
                return false;
            }
        }
        if !self.can_use_chunk_regex {
            return true;
        }
        self.chunk_regex.is_match(chunk)
    }

    /// Finds all non-overlapping `(start, end)` byte match ranges on a single line.
    pub fn find_line_match_ranges(&self, line: &[u8]) -> Vec<(usize, usize)> {
        if !self.word_regexp {
            return self
                .line_regex
                .find_iter(line)
                .map(|m| (m.start(), m.end()))
                .collect();
        }

        // For `-w`, `line_regex` is `(?:^|\W)(INNER)(?:$|\W)` where group 1 is `INNER`.
        let mut ranges = Vec::new();
        let mut pos = 0;
        while pos <= line.len() {
            let Some(caps) = self.line_regex.captures_at(line, pos) else {
                break;
            };
            let Some(m) = caps.get(1) else {
                break;
            };
            ranges.push((m.start(), m.end()));
            if m.end() > m.start() {
                // Start next search at `m.end()`, which is the non-word separator byte
                // immediately preceding any adjacent word match (e.g. `foo bar`).
                pos = m.end();
            } else {
                // Zero-width match: advance by one byte (or UTF-8 char) to guarantee progress.
                pos = next_char_boundary(line, m.end() + 1);
            }
        }
        ranges
    }
}

#[inline]
fn next_char_boundary(bytes: &[u8], mut pos: usize) -> usize {
    while pos < bytes.len() && (bytes[pos] & 0xC0) == 0x80 {
        pos += 1;
    }
    pos
}

/// Convenience planner for standalone regex strings (useful in unit and property tests).
pub fn plan_regex(pattern: &str, case_insensitive: bool) -> Result<QueryPlan, IndexError> {
    let flags = SearchFlags {
        case_insensitive,
        ..SearchFlags::default()
    };
    plan_query(pattern, &[], &flags)
}

/// Compiles a search pattern (plus optional `-e` extra patterns and [`SearchFlags`]) into
/// a complete [`QueryPlan`].
pub fn plan_query(
    pattern: &str,
    extra_patterns: &[String],
    flags: &SearchFlags,
) -> Result<QueryPlan, IndexError> {
    let raw_patterns: Vec<&str> = if pattern.is_empty() && !extra_patterns.is_empty() {
        extra_patterns.iter().map(|s| s.as_str()).collect()
    } else {
        let mut v = Vec::with_capacity(1 + extra_patterns.len());
        v.push(pattern);
        v.extend(extra_patterns.iter().map(|s| s.as_str()));
        v
    };

    // Determine effective case-insensitivity (handling `-i` and `-S` smart-case).
    let effective_ci = if flags.case_insensitive {
        true
    } else if flags.smart_case {
        !patterns_have_uppercase(&raw_patterns, flags.fixed_strings)?
    } else {
        false
    };

    // Escape if `-F` (`fixed_strings`), then combine multiple patterns with `|`.
    let escaped: Vec<String> = raw_patterns
        .iter()
        .map(|p| {
            if flags.fixed_strings {
                regex_syntax::escape(p)
            } else {
                (*p).to_owned()
            }
        })
        .collect();

    let inner_pattern = if escaped.len() == 1 {
        escaped[0].clone()
    } else {
        escaped
            .iter()
            .map(|p| format!("(?:{p})"))
            .collect::<Vec<_>>()
            .join("|")
    };

    // Parse HIR via `regex-syntax` with the exact same case-insensitivity flag and byte
    // mode matching `regex::bytes::Regex`.
    let hir = ParserBuilder::new()
        .utf8(false)
        .case_insensitive(effective_ci)
        .build()
        .parse(&inner_pattern)
        .map_err(|e| IndexError::InvalidRegex(e.to_string()))?;

    // Compile exact `regex::bytes::Regex` matchers.
    let inner_regex = RegexBuilder::new(&inner_pattern)
        .case_insensitive(effective_ci)
        .build()
        .map_err(|e| IndexError::InvalidRegex(e.to_string()))?;

    let (line_regex, chunk_regex) = if flags.word_regexp {
        let wrapped = format!(r"(?:^|\W)({inner_pattern})(?:$|\W)");
        let lr = RegexBuilder::new(&wrapped)
            .case_insensitive(effective_ci)
            .build()
            .map_err(|e| IndexError::InvalidRegex(e.to_string()))?;
        let cr = RegexBuilder::new(&wrapped)
            .case_insensitive(effective_ci)
            .multi_line(true)
            .build()
            .map_err(|e| IndexError::InvalidRegex(e.to_string()))?;
        (lr, cr)
    } else {
        let lr = inner_regex.clone();
        let cr = RegexBuilder::new(&inner_pattern)
            .case_insensitive(effective_ci)
            .multi_line(true)
            .build()
            .map_err(|e| IndexError::InvalidRegex(e.to_string()))?;
        (lr, cr)
    };

    // Run HIR analysis for trigram query + bigram fallback.
    let info = analyze_hir(&hir);
    let query = info.query;
    let bigram_query = if query.is_all() && !info.bigram.is_all() {
        Some(info.bigram)
    } else {
        None
    };

    // Extract provably safe raw-byte prefilter literal directly from raw HIR.
    let prefilter = extract_safe_prefilter(&hir);

    // Extract ranking hints (name tokens & whether pattern can match word characters).
    let name_tokens = extract_name_tokens(&hir, &raw_patterns, flags.fixed_strings);
    let query_has_word_char = hir_can_match_word_char(&hir);
    let look_set = hir.properties().look_set();
    let can_use_chunk_regex =
        !look_set.contains(hir::Look::Start) && !look_set.contains(hir::Look::End);

    Ok(QueryPlan {
        query,
        bigram_query,
        prefilter,
        effective_case_insensitive: effective_ci,
        word_regexp: flags.word_regexp,
        name_tokens,
        query_has_word_char,
        inner_pattern,
        line_regex,
        chunk_regex,
        can_use_chunk_regex,
        inner_regex,
    })
}

/// Checks whether any pattern contains an uppercase literal character (`rg -S` semantics:
/// escapes like `\S`, `\W`, `\D`, `\B`, `\A`, `\Z` do NOT count as uppercase).
fn patterns_have_uppercase(patterns: &[&str], fixed_strings: bool) -> Result<bool, IndexError> {
    if fixed_strings {
        return Ok(patterns
            .iter()
            .any(|p| p.chars().any(char::is_uppercase)));
    }
    for &pat in patterns {
        let ast = ast::parse::Parser::new()
            .parse(pat)
            .map_err(|e| IndexError::InvalidRegex(e.to_string()))?;
        if ast_has_uppercase_literal(&ast) {
            return Ok(true);
        }
    }
    Ok(false)
}

fn ast_has_uppercase_literal(ast: &Ast) -> bool {
    match ast {
        Ast::Empty(_) | Ast::Flags(_) | Ast::Dot(_) | Ast::Assertion(_) => false,
        Ast::Literal(lit) => lit.c.is_uppercase(),
        Ast::ClassUnicode(_) | Ast::ClassPerl(_) => false,
        Ast::ClassBracketed(cb) => class_set_has_uppercase(&cb.kind),
        Ast::Repetition(rep) => ast_has_uppercase_literal(&rep.ast),
        Ast::Group(grp) => ast_has_uppercase_literal(&grp.ast),
        Ast::Alternation(alt) => alt.asts.iter().any(ast_has_uppercase_literal),
        Ast::Concat(cat) => cat.asts.iter().any(ast_has_uppercase_literal),
    }
}

fn class_set_has_uppercase(set: &ast::ClassSet) -> bool {
    match set {
        ast::ClassSet::Item(item) => class_set_item_has_uppercase(item),
        ast::ClassSet::BinaryOp(op) => {
            class_set_has_uppercase(&op.lhs) || class_set_has_uppercase(&op.rhs)
        }
    }
}

fn class_set_item_has_uppercase(item: &ast::ClassSetItem) -> bool {
    match item {
        ast::ClassSetItem::Empty(_)
        | ast::ClassSetItem::Ascii(_)
        | ast::ClassSetItem::Unicode(_)
        | ast::ClassSetItem::Perl(_) => false,
        ast::ClassSetItem::Literal(lit) => lit.c.is_uppercase(),
        ast::ClassSetItem::Range(r) => r.start.c.is_uppercase() || r.end.c.is_uppercase(),
        ast::ClassSetItem::Bracketed(cb) => class_set_has_uppercase(&cb.kind),
        ast::ClassSetItem::Union(u) => u.items.iter().any(class_set_item_has_uppercase),
    }
}

// ---------------------------------------------------------------------------
// HIR Algebraic Analyzer -> TrigramQuery + BigramQuery (with seam recovery)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct RegexInfo {
    nullable: bool,
    query: TrigramQuery,
    bigram: BigramQuery,
    /// Complete finite set of folded strings matching this node (when small).
    exact: Option<Vec<Vec<u8>>>,
    /// Complete covering set of folded prefixes (when `exact` is `None`).
    prefixes: Option<Vec<Vec<u8>>>,
    /// Complete covering set of folded suffixes (when `exact` is `None`).
    suffixes: Option<Vec<Vec<u8>>>,
}

impl RegexInfo {
    fn empty() -> Self {
        Self {
            nullable: true,
            query: TrigramQuery::All,
            bigram: BigramQuery::All,
            exact: Some(vec![Vec::new()]),
            prefixes: None,
            suffixes: None,
        }
    }

    fn unknown(nullable: bool) -> Self {
        Self {
            nullable,
            query: TrigramQuery::All,
            bigram: BigramQuery::All,
            exact: None,
            prefixes: None,
            suffixes: None,
        }
    }

    fn prefix_set(&self) -> Option<&[Vec<u8>]> {
        self.exact.as_deref().or(self.prefixes.as_deref())
    }

    fn suffix_set(&self) -> Option<&[Vec<u8>]> {
        self.exact.as_deref().or(self.suffixes.as_deref())
    }
}

fn analyze_hir(hir: &Hir) -> RegexInfo {
    match hir.kind() {
        HirKind::Empty | HirKind::Look(_) => RegexInfo::empty(),
        HirKind::Literal(lit) => analyze_literal(&lit.0),
        HirKind::Class(class) => analyze_class(class),
        HirKind::Capture(cap) => analyze_hir(&cap.sub),
        HirKind::Concat(subs) => {
            if subs.is_empty() {
                return RegexInfo::empty();
            }
            let mut acc = analyze_hir(&subs[0]);
            for sub in &subs[1..] {
                let rhs = analyze_hir(sub);
                acc = concat_info(acc, rhs);
            }
            acc
        }
        HirKind::Alternation(subs) => {
            if subs.is_empty() {
                return RegexInfo::unknown(false);
            }
            let infos: Vec<RegexInfo> = subs.iter().map(analyze_hir).collect();
            alt_info(infos)
        }
        HirKind::Repetition(rep) => analyze_repetition(rep),
    }
}

fn analyze_literal(raw: &[u8]) -> RegexInfo {
    let (folded, safe_left, safe_right) = fold_literal_safe(raw);
    if folded.is_empty() {
        return RegexInfo::unknown(!safe_left || !safe_right || raw.is_empty());
    }

    let query = trigrams_of_slice(&folded);
    let bigram = bigrams_of_slice(&folded);

    if safe_left && safe_right {
        if folded.len() <= MAX_EXACT_LEN {
            RegexInfo {
                nullable: false,
                query,
                bigram,
                exact: Some(vec![folded]),
                prefixes: None,
                suffixes: None,
            }
        } else {
            let pre = folded[..MAX_EDGE_LEN.min(folded.len())].to_vec();
            let suf = folded[folded.len().saturating_sub(MAX_EDGE_LEN)..].to_vec();
            RegexInfo {
                nullable: false,
                query,
                bigram,
                exact: None,
                prefixes: Some(vec![pre]),
                suffixes: Some(vec![suf]),
            }
        }
    } else {
        let prefixes = if safe_left {
            Some(vec![folded[..MAX_EDGE_LEN.min(folded.len())].to_vec()])
        } else {
            None
        };
        let suffixes = if safe_right {
            Some(vec![
                folded[folded.len().saturating_sub(MAX_EDGE_LEN)..].to_vec(),
            ])
        } else {
            None
        };
        RegexInfo {
            nullable: false,
            query,
            bigram,
            exact: None,
            prefixes,
            suffixes,
        }
    }
}

fn analyze_class(class: &Class) -> RegexInfo {
    match class {
        Class::Unicode(uc) => {
            let mut set: BTreeSet<Vec<u8>> = BTreeSet::new();
            let mut buf = [0u8; 4];
            for range in uc.iter() {
                let start = range.start() as u32;
                let end = range.end() as u32;
                // Bail early on large ranges (still check small ranges completely,
                // noting that ASCII A..=Z folds down to a..=z of size 26 <= MAX_EXACT_SET).
                if end - start > 128 {
                    return RegexInfo::unknown(false);
                }
                for cp in start..=end {
                    let Some(c) = char::from_u32(cp) else {
                        continue;
                    };
                    let utf8 = c.encode_utf8(&mut buf);
                    let folded = fold_bytes(utf8.as_bytes());
                    set.insert(folded);
                    if set.len() > MAX_EXACT_SET {
                        return RegexInfo::unknown(false);
                    }
                }
            }
            if set.is_empty() {
                return RegexInfo::unknown(false);
            }
            let exact: Vec<Vec<u8>> = set.into_iter().collect();
            let query = query_from_set(&exact);
            let bigram = bigram_query_from_set(&exact);
            RegexInfo {
                nullable: false,
                query,
                bigram,
                exact: Some(exact),
                prefixes: None,
                suffixes: None,
            }
        }
        Class::Bytes(bc) => {
            let mut set: BTreeSet<Vec<u8>> = BTreeSet::new();
            for range in bc.iter() {
                for b in range.start()..=range.end() {
                    // Raw bytes that overlap U+212A or U+017F UTF-8 bytes could fold
                    // across adjacent bytes in the haystack; be conservative.
                    if is_special_fold_byte(b) {
                        return RegexInfo::unknown(false);
                    }
                    set.insert(vec![b.to_ascii_lowercase()]);
                    if set.len() > MAX_EXACT_SET {
                        return RegexInfo::unknown(false);
                    }
                }
            }
            if set.is_empty() {
                return RegexInfo::unknown(false);
            }
            let exact: Vec<Vec<u8>> = set.into_iter().collect();
            RegexInfo {
                nullable: false,
                query: TrigramQuery::All,
                bigram: BigramQuery::All,
                exact: Some(exact),
                prefixes: None,
                suffixes: None,
            }
        }
    }
}

fn analyze_repetition(rep: &hir::Repetition) -> RegexInfo {
    let min = rep.min;
    let max = rep.max;

    if min == 0 && max == Some(0) {
        return RegexInfo::empty();
    }

    let sub = analyze_hir(&rep.sub);

    if min == 1 && max == Some(1) {
        return sub;
    }

    if min == 0 && max == Some(1) {
        return alt_info(vec![RegexInfo::empty(), sub]);
    }

    if min == 0 {
        // Optional repetition (`sub*` or `sub{0,max}`).
        if let Some(m) = max {
            if m <= 4 && sub.exact.as_ref().is_some_and(|e| e.len() <= 4) {
                let mut branches = Vec::with_capacity((m + 1) as usize);
                let mut cur = RegexInfo::empty();
                branches.push(cur.clone());
                for _ in 0..m {
                    cur = concat_info(cur, sub.clone());
                    if cur.exact.is_none() {
                        return RegexInfo::unknown(true);
                    }
                    branches.push(cur.clone());
                }
                return alt_info(branches);
            }
        }
        return RegexInfo::unknown(true);
    }

    // `min >= 1`: every match starts with `sub^{min}`, ends with `sub^{min}`, and contains `sub^{min}`.
    let repeat_for_exact = if max == Some(min) && min <= 8 {
        min
    } else {
        min.min(3)
    };

    let mut base = sub.clone();
    for _ in 1..repeat_for_exact {
        base = concat_info(base, sub.clone());
    }

    if max == Some(min) && min <= 8 {
        return base;
    }

    // If `max` is small and bounded (e.g. `sub{1,3}`), compute exact union if small.
    if let Some(m) = max {
        if m <= 4 && sub.exact.as_ref().is_some_and(|e| e.len() <= 4) {
            let mut branches = Vec::new();
            let mut cur = base.clone();
            branches.push(cur.clone());
            for _ in min..m {
                cur = concat_info(cur, sub.clone());
                if cur.exact.is_none() {
                    branches.clear();
                    break;
                }
                branches.push(cur.clone());
            }
            if !branches.is_empty() {
                return alt_info(branches);
            }
        }
    }

    // Unbounded (or large) `min >= 1`: `base`'s query, bigram, prefixes, and suffixes are all sound!
    let prefixes = base.prefix_set().map(|s| s.to_vec());
    let suffixes = base.suffix_set().map(|s| s.to_vec());
    RegexInfo {
        nullable: base.nullable,
        query: base.query,
        bigram: base.bigram,
        exact: None,
        prefixes,
        suffixes,
    }
}

fn concat_info(a: RegexInfo, b: RegexInfo) -> RegexInfo {
    let nullable = a.nullable && b.nullable;
    let mut query = TrigramQuery::and(vec![a.query.clone(), b.query.clone()]);
    let mut bigram = BigramQuery::and(vec![a.bigram.clone(), b.bigram.clone()]);

    // Recover seam trigrams & seam bigrams across `a.suffix_set() × b.prefix_set()`.
    if let (Some(a_sufs), Some(b_pres)) = (a.suffix_set(), b.prefix_set()) {
        if !a_sufs.is_empty()
            && !b_pres.is_empty()
            && a_sufs.len().saturating_mul(b_pres.len()) <= MAX_SEAM_PAIRS
        {
            let mut seam_tri_branches = Vec::with_capacity(a_sufs.len() * b_pres.len());
            let mut seam_bi_branches = Vec::with_capacity(a_sufs.len() * b_pres.len());
            let mut tri_aborted = false;
            let mut bi_aborted = false;

            for s in a_sufs {
                let s_tail2 = &s[s.len().saturating_sub(2)..];
                let s_tail1 = &s[s.len().saturating_sub(1)..];
                for p in b_pres {
                    if !tri_aborted {
                        let p_head2 = &p[..p.len().min(2)];
                        let mut joined = Vec::with_capacity(s_tail2.len() + p_head2.len());
                        joined.extend_from_slice(s_tail2);
                        joined.extend_from_slice(p_head2);
                        let sq = trigrams_of_slice(&joined);
                        if sq.is_all() {
                            tri_aborted = true;
                        } else {
                            seam_tri_branches.push(sq);
                        }
                    }
                    if !bi_aborted {
                        let p_head1 = &p[..p.len().min(1)];
                        let mut joined = Vec::with_capacity(s_tail1.len() + p_head1.len());
                        joined.extend_from_slice(s_tail1);
                        joined.extend_from_slice(p_head1);
                        let bq = bigrams_of_slice(&joined);
                        if bq.is_all() {
                            bi_aborted = true;
                        } else {
                            seam_bi_branches.push(bq);
                        }
                    }
                }
            }

            if !tri_aborted && !seam_tri_branches.is_empty() {
                let seam_q = TrigramQuery::or(seam_tri_branches);
                query = TrigramQuery::and(vec![query, seam_q]);
            }
            if !bi_aborted && !seam_bi_branches.is_empty() {
                let seam_bq = BigramQuery::or(seam_bi_branches);
                bigram = BigramQuery::and(vec![bigram, seam_bq]);
            }
        }
    }

    // Compute combined exact / prefixes / suffixes.
    if let (Some(ea), Some(eb)) = (&a.exact, &b.exact) {
        let product_len = ea.len().saturating_mul(eb.len());
        let max_len = ea
            .iter()
            .map(|v| v.len())
            .max()
            .unwrap_or(0)
            .saturating_add(eb.iter().map(|v| v.len()).max().unwrap_or(0));

        if product_len <= MAX_EXACT_SET && max_len <= MAX_EXACT_LEN {
            let mut exact_set: BTreeSet<Vec<u8>> = BTreeSet::new();
            for x in ea {
                for y in eb {
                    let mut v = Vec::with_capacity(x.len() + y.len());
                    v.extend_from_slice(x);
                    v.extend_from_slice(y);
                    exact_set.insert(v);
                }
            }
            let exact: Vec<Vec<u8>> = exact_set.into_iter().collect();
            let exact_q = query_from_set(&exact);
            let exact_bq = bigram_query_from_set(&exact);
            query = TrigramQuery::and(vec![query, exact_q]);
            bigram = BigramQuery::and(vec![bigram, exact_bq]);
            return RegexInfo {
                nullable,
                query,
                bigram,
                exact: Some(exact),
                prefixes: None,
                suffixes: None,
            };
        }
    }

    let prefixes = if let Some(ea) = &a.exact {
        if let Some(pb) = b.prefix_set() {
            if ea.len().saturating_mul(pb.len()) <= MAX_EXACT_SET {
                let mut set = BTreeSet::new();
                for x in ea {
                    for y in pb {
                        let mut v = Vec::with_capacity((x.len() + y.len()).min(MAX_EDGE_LEN));
                        let take_x = x.len().min(MAX_EDGE_LEN);
                        v.extend_from_slice(&x[..take_x]);
                        let rem = MAX_EDGE_LEN - v.len();
                        if rem > 0 {
                            v.extend_from_slice(&y[..y.len().min(rem)]);
                        }
                        set.insert(v);
                    }
                }
                Some(set.into_iter().collect())
            } else {
                truncate_prefix_set(ea)
            }
        } else {
            truncate_prefix_set(ea)
        }
    } else {
        a.prefixes.clone()
    };

    let suffixes = if let Some(eb) = &b.exact {
        if let Some(sa) = a.suffix_set() {
            if sa.len().saturating_mul(eb.len()) <= MAX_EXACT_SET {
                let mut set = BTreeSet::new();
                for x in sa {
                    for y in eb {
                        let take_y = y.len().min(MAX_EDGE_LEN);
                        let rem = MAX_EDGE_LEN - take_y;
                        let take_x = x.len().min(rem);
                        let mut v = Vec::with_capacity(take_x + take_y);
                        v.extend_from_slice(&x[x.len() - take_x..]);
                        v.extend_from_slice(&y[y.len() - take_y..]);
                        set.insert(v);
                    }
                }
                Some(set.into_iter().collect())
            } else {
                truncate_suffix_set(eb)
            }
        } else {
            truncate_suffix_set(eb)
        }
    } else {
        b.suffixes
    };

    RegexInfo {
        nullable,
        query,
        bigram,
        exact: None,
        prefixes,
        suffixes,
    }
}

fn alt_info(infos: Vec<RegexInfo>) -> RegexInfo {
    let nullable = infos.iter().any(|i| i.nullable);
    let query = TrigramQuery::or(infos.iter().map(|i| i.query.clone()).collect());
    let bigram = BigramQuery::or(infos.iter().map(|i| i.bigram.clone()).collect());

    // Exact set if ALL branches have exact sets and union stays within cap.
    let exact = if infos.iter().all(|i| i.exact.is_some()) {
        let mut union = BTreeSet::new();
        let mut ok = true;
        for info in &infos {
            for s in info.exact.as_ref().unwrap() {
                union.insert(s.clone());
                if union.len() > MAX_EXACT_SET {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
        }
        if ok {
            Some(union.into_iter().collect())
        } else {
            None
        }
    } else {
        None
    };

    if exact.is_some() {
        return RegexInfo {
            nullable,
            query,
            bigram,
            exact,
            prefixes: None,
            suffixes: None,
        };
    }

    let prefixes = if infos.iter().all(|i| i.prefix_set().is_some()) {
        let mut union = BTreeSet::new();
        let mut ok = true;
        for info in &infos {
            for s in info.prefix_set().unwrap() {
                union.insert(s[..s.len().min(MAX_EDGE_LEN)].to_vec());
                if union.len() > MAX_EXACT_SET {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
        }
        if ok {
            Some(union.into_iter().collect())
        } else {
            None
        }
    } else {
        None
    };

    let suffixes = if infos.iter().all(|i| i.suffix_set().is_some()) {
        let mut union = BTreeSet::new();
        let mut ok = true;
        for info in &infos {
            for s in info.suffix_set().unwrap() {
                let start = s.len().saturating_sub(MAX_EDGE_LEN);
                union.insert(s[start..].to_vec());
                if union.len() > MAX_EXACT_SET {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
        }
        if ok {
            Some(union.into_iter().collect())
        } else {
            None
        }
    } else {
        None
    };

    RegexInfo {
        nullable,
        query,
        bigram,
        exact: None,
        prefixes,
        suffixes,
    }
}

fn truncate_prefix_set(set: &[Vec<u8>]) -> Option<Vec<Vec<u8>>> {
    if set.iter().any(|s| s.is_empty()) {
        return None;
    }
    let uniq: BTreeSet<Vec<u8>> = set
        .iter()
        .map(|s| s[..s.len().min(MAX_EDGE_LEN)].to_vec())
        .collect();
    if uniq.len() <= MAX_EXACT_SET {
        Some(uniq.into_iter().collect())
    } else {
        None
    }
}

fn truncate_suffix_set(set: &[Vec<u8>]) -> Option<Vec<Vec<u8>>> {
    if set.iter().any(|s| s.is_empty()) {
        return None;
    }
    let uniq: BTreeSet<Vec<u8>> = set
        .iter()
        .map(|s| s[s.len().saturating_sub(MAX_EDGE_LEN)..].to_vec())
        .collect();
    if uniq.len() <= MAX_EXACT_SET {
        Some(uniq.into_iter().collect())
    } else {
        None
    }
}

fn trigrams_of_slice(s: &[u8]) -> TrigramQuery {
    if s.len() < 3 {
        return TrigramQuery::All;
    }
    let tris: Vec<TrigramQuery> = s
        .windows(3)
        .map(|w| TrigramQuery::Trigram(Trigram([w[0], w[1], w[2]])))
        .collect();
    TrigramQuery::and(tris)
}

fn bigrams_of_slice(s: &[u8]) -> BigramQuery {
    if s.len() < 2 {
        return BigramQuery::All;
    }
    let bis: Vec<BigramQuery> = s
        .windows(2)
        .map(|w| BigramQuery::Bigram(Bigram([w[0], w[1]])))
        .collect();
    BigramQuery::and(bis)
}

fn query_from_set(set: &[Vec<u8>]) -> TrigramQuery {
    if set.is_empty() || set.len() > MAX_OR_BRANCHES {
        return TrigramQuery::All;
    }
    let mut branches = Vec::with_capacity(set.len());
    for s in set {
        let q = trigrams_of_slice(s);
        if q.is_all() {
            return TrigramQuery::All;
        }
        branches.push(q);
    }
    TrigramQuery::or(branches)
}

fn bigram_query_from_set(set: &[Vec<u8>]) -> BigramQuery {
    if set.is_empty() || set.len() > MAX_OR_BRANCHES {
        return BigramQuery::All;
    }
    let mut branches = Vec::with_capacity(set.len());
    for s in set {
        let q = bigrams_of_slice(s);
        if q.is_all() {
            return BigramQuery::All;
        }
        branches.push(q);
    }
    BigramQuery::or(branches)
}

// ---------------------------------------------------------------------------
// Safe Raw-Byte Prefilter Extraction directly from Raw HIR
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct PrefilterInfo {
    /// Longest required exact raw-byte substring (case-sensitive).
    best_cs: Vec<u8>,
    /// Exact raw bytes if this node matches a single deterministic raw byte sequence.
    exact_cs: Option<Vec<u8>>,
    /// Longest required safe ASCII case-insensitive substring (never contains `k` or `s`).
    best_ci: Vec<u8>,
    /// Exact safe ASCII case-insensitive bytes if this node matches a single sequence.
    exact_ci: Option<Vec<u8>>,
}

impl PrefilterInfo {
    fn none() -> Self {
        Self {
            best_cs: Vec::new(),
            exact_cs: None,
            best_ci: Vec::new(),
            exact_ci: None,
        }
    }

    fn empty() -> Self {
        Self {
            best_cs: Vec::new(),
            exact_cs: Some(Vec::new()),
            best_ci: Vec::new(),
            exact_ci: Some(Vec::new()),
        }
    }
}

fn extract_safe_prefilter(hir: &Hir) -> Option<Prefilter> {
    let info = analyze_prefilter_hir(hir);
    // Prefer a case-sensitive literal when it is at least as long as (or longer than)
    // the ASCII case-insensitive literal, since `memmem` on exact bytes is fastest and
    // more selective.
    let cs_len = info.best_cs.len();
    let ci_len = info.best_ci.len();
    if cs_len >= 2 && cs_len >= ci_len {
        Some(Prefilter::CaseSensitive(info.best_cs))
    } else if ci_len >= 2 {
        Some(Prefilter::AsciiCaseInsensitive(info.best_ci))
    } else if cs_len == 1 {
        Some(Prefilter::CaseSensitive(info.best_cs))
    } else {
        None
    }
}

fn analyze_prefilter_hir(hir: &Hir) -> PrefilterInfo {
    match hir.kind() {
        HirKind::Empty | HirKind::Look(_) => PrefilterInfo::empty(),
        HirKind::Literal(lit) => {
            let bytes = lit.0.to_vec();
            // For safe ASCII CI runs inside an exact literal, split on non-ASCII or k/K/s/S.
            let best_ci = longest_safe_ascii_ci_run(&bytes);
            let exact_ci = if is_all_safe_ascii_ci(&bytes) {
                Some(bytes.iter().map(|b| b.to_ascii_lowercase()).collect())
            } else {
                None
            };
            PrefilterInfo {
                best_cs: bytes.clone(),
                exact_cs: Some(bytes),
                best_ci,
                exact_ci,
            }
        }
        HirKind::Class(class) => analyze_prefilter_class(class),
        HirKind::Capture(cap) => analyze_prefilter_hir(&cap.sub),
        HirKind::Concat(subs) => {
            if subs.is_empty() {
                return PrefilterInfo::empty();
            }
            // Accumulate contiguous runs of exact_cs and exact_ci across concat items!
            let mut best_cs: Vec<u8> = Vec::new();
            let mut cur_cs: Vec<u8> = Vec::new();
            let mut all_exact_cs = true;
            let mut full_cs: Vec<u8> = Vec::new();

            let mut best_ci: Vec<u8> = Vec::new();
            let mut cur_ci: Vec<u8> = Vec::new();
            let mut all_exact_ci = true;
            let mut full_ci: Vec<u8> = Vec::new();

            for sub in subs {
                let info = analyze_prefilter_hir(sub);

                if info.best_cs.len() > best_cs.len() {
                    best_cs = info.best_cs.clone();
                }
                if let Some(ref ex) = info.exact_cs {
                    cur_cs.extend_from_slice(ex);
                    if cur_cs.len() > best_cs.len() {
                        best_cs = cur_cs.clone();
                    }
                    if all_exact_cs {
                        full_cs.extend_from_slice(ex);
                    }
                } else {
                    cur_cs.clear();
                    all_exact_cs = false;
                }

                if info.best_ci.len() > best_ci.len() {
                    best_ci = info.best_ci.clone();
                }
                if let Some(ref ex) = info.exact_ci {
                    cur_ci.extend_from_slice(ex);
                    if cur_ci.len() > best_ci.len() {
                        best_ci = cur_ci.clone();
                    }
                    if all_exact_ci {
                        full_ci.extend_from_slice(ex);
                    }
                } else {
                    cur_ci.clear();
                    all_exact_ci = false;
                }
            }

            PrefilterInfo {
                best_cs,
                exact_cs: if all_exact_cs { Some(full_cs) } else { None },
                best_ci,
                exact_ci: if all_exact_ci { Some(full_ci) } else { None },
            }
        }
        HirKind::Alternation(subs) => {
            if subs.is_empty() {
                return PrefilterInfo::none();
            }
            let infos: Vec<PrefilterInfo> = subs.iter().map(analyze_prefilter_hir).collect();
            // Common prefix across all exact_cs branches (e.g. `foo_bar|foo_baz` -> `foo_ba`)!
            let common_cs = if infos.iter().all(|i| i.exact_cs.is_some()) {
                longest_common_prefix(
                    &infos
                        .iter()
                        .map(|i| i.exact_cs.as_deref().unwrap())
                        .collect::<Vec<_>>(),
                )
            } else {
                Vec::new()
            };
            let common_ci = if infos.iter().all(|i| i.exact_ci.is_some()) {
                longest_common_prefix(
                    &infos
                        .iter()
                        .map(|i| i.exact_ci.as_deref().unwrap())
                        .collect::<Vec<_>>(),
                )
            } else {
                Vec::new()
            };
            PrefilterInfo {
                best_cs: common_cs,
                exact_cs: None,
                best_ci: common_ci,
                exact_ci: None,
            }
        }
        HirKind::Repetition(rep) => {
            if rep.min == 0 {
                return PrefilterInfo::none();
            }
            let sub = analyze_prefilter_hir(&rep.sub);
            if rep.min == 1 && rep.max == Some(1) {
                return sub;
            }
            let mut best_cs = sub.best_cs;
            let mut best_ci = sub.best_ci;
            let repeat = (rep.min as usize).min(16);
            if let Some(ref ex) = sub.exact_cs {
                if !ex.is_empty() {
                    let repeated = ex.repeat(repeat);
                    if repeated.len() > best_cs.len() {
                        best_cs = repeated;
                    }
                }
            }
            if let Some(ref ex) = sub.exact_ci {
                if !ex.is_empty() {
                    let repeated = ex.repeat(repeat);
                    if repeated.len() > best_ci.len() {
                        best_ci = repeated;
                    }
                }
            }
            PrefilterInfo {
                best_cs,
                exact_cs: if rep.max == Some(rep.min) {
                    sub.exact_cs.map(|e| e.repeat(repeat))
                } else {
                    None
                },
                best_ci,
                exact_ci: if rep.max == Some(rep.min) {
                    sub.exact_ci.map(|e| e.repeat(repeat))
                } else {
                    None
                },
            }
        }
    }
}

fn analyze_prefilter_class(class: &Class) -> PrefilterInfo {
    match class {
        Class::Unicode(uc) => {
            let mut chars = Vec::with_capacity(4);
            for r in uc.iter() {
                let s = r.start() as u32;
                let e = r.end() as u32;
                if e - s > 2 || chars.len() + (e - s) as usize + 1 > 3 {
                    return PrefilterInfo::none();
                }
                for cp in s..=e {
                    if let Some(c) = char::from_u32(cp) {
                        chars.push(c);
                    }
                }
            }
            match chars.as_slice() {
                [c] => {
                    let mut buf = [0u8; 4];
                    let bytes = c.encode_utf8(&mut buf).as_bytes().to_vec();
                    let best_ci = longest_safe_ascii_ci_run(&bytes);
                    let exact_ci = if is_all_safe_ascii_ci(&bytes) {
                        Some(bytes.iter().map(|b| b.to_ascii_lowercase()).collect())
                    } else {
                        None
                    };
                    PrefilterInfo {
                        best_cs: bytes.clone(),
                        exact_cs: Some(bytes),
                        best_ci,
                        exact_ci,
                    }
                }
                [a, b] if a.is_ascii() && b.is_ascii() => {
                    let ba = (*a as u8).to_ascii_lowercase();
                    let bb = (*b as u8).to_ascii_lowercase();
                    // Strictly exclude `k` and `s` (Note: `(?i)k` actually has 3 chars
                    // including `K`, so it wouldn't even reach here, and we double-check
                    // explicitly for defense in depth!).
                    if ba == bb && is_safe_ascii_ci_byte(ba) {
                        PrefilterInfo {
                            best_cs: Vec::new(),
                            exact_cs: None,
                            best_ci: vec![ba],
                            exact_ci: Some(vec![ba]),
                        }
                    } else {
                        PrefilterInfo::none()
                    }
                }
                _ => PrefilterInfo::none(),
            }
        }
        Class::Bytes(bc) => {
            let mut bytes = Vec::with_capacity(4);
            for r in bc.iter() {
                if r.end() - r.start() > 2 || bytes.len() + (r.end() - r.start()) as usize + 1 > 3 {
                    return PrefilterInfo::none();
                }
                for b in r.start()..=r.end() {
                    bytes.push(b);
                }
            }
            match bytes.as_slice() {
                [b] => {
                    let v = vec![*b];
                    let exact_ci = if is_safe_ascii_ci_byte(b.to_ascii_lowercase()) && b.is_ascii()
                    {
                        Some(vec![b.to_ascii_lowercase()])
                    } else {
                        None
                    };
                    PrefilterInfo {
                        best_cs: v.clone(),
                        exact_cs: Some(v),
                        best_ci: exact_ci.clone().unwrap_or_default(),
                        exact_ci,
                    }
                }
                [a, b] if a.is_ascii() && b.is_ascii() => {
                    let la = a.to_ascii_lowercase();
                    let lb = b.to_ascii_lowercase();
                    if la == lb && is_safe_ascii_ci_byte(la) {
                        PrefilterInfo {
                            best_cs: Vec::new(),
                            exact_cs: None,
                            best_ci: vec![la],
                            exact_ci: Some(vec![la]),
                        }
                    } else {
                        PrefilterInfo::none()
                    }
                }
                _ => PrefilterInfo::none(),
            }
        }
    }
}

#[inline]
const fn is_safe_ascii_ci_byte(b: u8) -> bool {
    b < 0x80 && !matches!(b, b'k' | b'K' | b's' | b'S')
}

fn is_all_safe_ascii_ci(bytes: &[u8]) -> bool {
    bytes.iter().all(|&b| is_safe_ascii_ci_byte(b))
}

fn longest_safe_ascii_ci_run(bytes: &[u8]) -> Vec<u8> {
    let mut best: &[u8] = &[];
    let mut start = 0;
    for (i, &b) in bytes.iter().enumerate() {
        if !is_safe_ascii_ci_byte(b) {
            if i - start > best.len() {
                best = &bytes[start..i];
            }
            start = i + 1;
        }
    }
    if bytes.len() - start > best.len() {
        best = &bytes[start..];
    }
    best.iter().map(|b| b.to_ascii_lowercase()).collect()
}

fn longest_common_prefix(slices: &[&[u8]]) -> Vec<u8> {
    if slices.is_empty() {
        return Vec::new();
    }
    let min_len = slices.iter().map(|s| s.len()).min().unwrap_or(0);
    let mut end = 0;
    while end < min_len {
        let b = slices[0][end];
        if slices[1..].iter().all(|s| s[end] == b) {
            end += 1;
        } else {
            break;
        }
    }
    slices[0][..end].to_vec()
}

// ---------------------------------------------------------------------------
// Ranking hints (name tokens & word-char eligibility for Top-K upper bounds)
// ---------------------------------------------------------------------------

fn extract_name_tokens(hir: &Hir, raw_patterns: &[&str], fixed_strings: bool) -> Vec<String> {
    let mut tokens = BTreeSet::new();
    if fixed_strings {
        for &p in raw_patterns {
            collect_ident_tokens(p, &mut tokens);
        }
    } else {
        collect_hir_tokens(hir, &mut tokens);
    }
    tokens.into_iter().collect()
}

fn collect_ident_tokens(s: &str, out: &mut BTreeSet<String>) {
    let mut cur = String::new();
    for c in s.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            cur.push(c.to_ascii_lowercase());
        } else {
            if cur.len() >= 2 {
                out.insert(cur.clone());
            }
            cur.clear();
        }
    }
    if cur.len() >= 2 {
        out.insert(cur);
    }
}

fn collect_hir_tokens(hir: &Hir, out: &mut BTreeSet<String>) {
    match hir.kind() {
        HirKind::Literal(lit) => {
            if let Ok(s) = std::str::from_utf8(&lit.0) {
                collect_ident_tokens(s, out);
            }
        }
        HirKind::Concat(subs) => {
            // Reconstruct contiguous ASCII literal/CI-letter runs so `(?i)parse_token`
            // yields `"parse_token"` as a single name token!
            let mut run = String::new();
            for sub in subs {
                match extract_single_ascii_word_run(sub) {
                    Some(s) => run.push_str(&s),
                    None => {
                        collect_ident_tokens(&run, out);
                        run.clear();
                        collect_hir_tokens(sub, out);
                    }
                }
            }
            collect_ident_tokens(&run, out);
        }
        HirKind::Capture(cap) => collect_hir_tokens(&cap.sub, out),
        HirKind::Alternation(subs) => {
            for s in subs {
                collect_hir_tokens(s, out);
            }
        }
        HirKind::Repetition(rep) if rep.min >= 1 => collect_hir_tokens(&rep.sub, out),
        _ => {}
    }
}

fn extract_single_ascii_word_run(hir: &Hir) -> Option<String> {
    match hir.kind() {
        HirKind::Literal(lit) => std::str::from_utf8(&lit.0)
            .ok()
            .map(|s| s.to_ascii_lowercase()),
        HirKind::Class(Class::Unicode(uc)) => {
            // Handle `(?i)` folded ASCII letters (`[A, a]`, `[K, k, K]`, `[S, s, ſ]`).
            let mut folded: Option<u8> = None;
            let mut buf = [0u8; 4];
            for r in uc.iter() {
                if (r.end() as u32) - (r.start() as u32) > 4 {
                    return None;
                }
                for cp in (r.start() as u32)..=(r.end() as u32) {
                    let c = char::from_u32(cp)?;
                    let f = fold_bytes(c.encode_utf8(&mut buf).as_bytes());
                    if f.len() != 1 || !(f[0].is_ascii_alphanumeric() || f[0] == b'_') {
                        return None;
                    }
                    match folded {
                        None => folded = Some(f[0]),
                        Some(prev) if prev == f[0] => {}
                        Some(_) => return None,
                    }
                }
            }
            folded.map(|b| (b as char).to_string())
        }
        HirKind::Capture(cap) => extract_single_ascii_word_run(&cap.sub),
        _ => None,
    }
}

/// Conservatively determines whether any match of `hir` could contain an ASCII/Unicode
/// word character (`alphanumeric` or `_`). Used to guarantee admissibility of the
/// code-token upper bound: if this returns `false`, `actual_code_bonus` MUST be `0`.
fn hir_can_match_word_char(hir: &Hir) -> bool {
    match hir.kind() {
        HirKind::Empty | HirKind::Look(_) => false,
        HirKind::Literal(lit) => lit
            .0
            .iter()
            .any(|&b| b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80),
        HirKind::Class(Class::Unicode(uc)) => uc.iter().any(|r| {
            // Check if range intersects any word char (or any non-ASCII char conservatively).
            let s = r.start();
            let e = r.end();
            if e >= '\u{80}' {
                return true;
            }
            (s..=e).any(|c| c.is_ascii_alphanumeric() || c == '_')
        }),
        HirKind::Class(Class::Bytes(bc)) => bc.iter().any(|r| {
            (r.start()..=r.end()).any(|b| b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80)
        }),
        HirKind::Capture(cap) => hir_can_match_word_char(&cap.sub),
        HirKind::Repetition(rep) => rep.max != Some(0) && hir_can_match_word_char(&rep.sub),
        HirKind::Concat(subs) | HirKind::Alternation(subs) => {
            subs.iter().any(hir_can_match_word_char)
        }
    }
}
