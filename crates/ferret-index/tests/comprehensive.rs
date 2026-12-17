use std::collections::{BTreeSet, HashSet};
use std::io::Cursor;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use ferret_index::*;
use ferret_proto::{BlobId, SearchEvent, SearchFlags};
use regex::bytes::RegexBuilder;
use regex_syntax::hir::{ClassUnicode, ClassUnicodeRange};

// ---------------------------------------------------------------------------
// Deterministic SplitMix64 PRNG for zero-dep reproducible property testing
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, max: usize) -> usize {
        (self.next_u64() as usize) % max
    }

    fn gen_bool(&mut self, num: usize, den: usize) -> bool {
        self.gen_range(den) < num
    }
}

fn make_blob(content: &[u8]) -> (BlobId, Arc<[u8]>) {
    (BlobId::hash_git_blob(content), Arc::from(content))
}

fn trigrams_set(raw: &[u8]) -> HashSet<Trigram> {
    let folded = fold_bytes(raw);
    folded
        .windows(3)
        .map(|w| Trigram([w[0], w[1], w[2]]))
        .collect()
}

fn bigrams_set(raw: &[u8]) -> HashSet<Bigram> {
    let folded = fold_bytes(raw);
    folded
        .windows(2)
        .map(|w| Bigram([w[0], w[1]]))
        .collect()
}

// ===========================================================================
// 1. Case Folding & Unicode Soundness Proofs
// ===========================================================================

#[test]
fn unicode_simple_case_fold_to_ascii_is_only_kelvin_and_long_s() {
    // Exhaustively check all 1,114,112 Unicode code points via `regex-syntax`!
    let mut non_ascii_folding_to_ascii = Vec::new();
    for cp in 0x80u32..=0x10FFFF {
        let Some(c) = char::from_u32(cp) else {
            continue;
        };
        let mut cls = ClassUnicode::new([ClassUnicodeRange::new(c, c)]);
        cls.case_fold_simple();
        for range in cls.iter() {
            if range.start() < '\u{80}' {
                non_ascii_folding_to_ascii.push((c, range.start()));
            }
        }
    }
    assert_eq!(
        non_ascii_folding_to_ascii,
        vec![('\u{017f}', 'S'), ('\u{017f}', 's'), ('\u{212a}', 'K'), ('\u{212a}', 'k')],
        "only U+017F (long s) and U+212A (Kelvin) simple-fold into ASCII"
    );
}

#[test]
fn case_folding_handles_ascii_kelvin_long_s_and_partial_raw_bytes() {
    assert_eq!(fold_bytes(b"Hello_WORLD"), b"hello_world");
    assert_eq!(fold_bytes("Kelvin".as_bytes()), b"kelvin");
    assert_eq!(fold_bytes("ſearch".as_bytes()), b"search");
    assert_eq!(fold_bytes("KeſT".as_bytes()), b"kest");
    // Unrelated UTF-8 passes through unchanged.
    assert_eq!(fold_bytes("café🦀".as_bytes()), "café🦀".as_bytes());

    // Safe boundary stripping for non-UTF-8 raw byte literals.
    let (folded, left, right) = fold_literal_safe(&[0x84, 0xAA, b'A', b'B', b'C', 0xE2]);
    assert_eq!(folded, b"abc");
    assert!(!left);
    assert!(!right);

    let (folded2, left2, right2) = fold_literal_safe("Kelvin".as_bytes());
    assert_eq!(folded2, b"kelvin");
    assert!(left2 && right2);
}

// ===========================================================================
// 2. Line-Aligned Chunking (~8 KiB)
// ===========================================================================

#[test]
fn chunking_never_splits_lines_and_tracks_exact_offsets() {
    // Empty blob -> 0 chunks.
    assert!(split_into_line_chunks(b"", CHUNK_TARGET_BYTES).is_empty());
    assert_eq!(count_lines(b""), 0);

    // Build a ~40 KiB multi-line file with varied line lengths + no trailing newline.
    let mut content = String::new();
    for i in 1..=600 {
        content.push_str(&format!("line_{i:04}: {}\n", "x".repeat((i * 17) % 120)));
    }
    content.push_str("final_line_without_newline");
    let bytes = content.as_bytes();

    let chunks = split_into_line_chunks(bytes, CHUNK_TARGET_BYTES);
    assert!(chunks.len() >= 4, "expected multiple ~8 KiB chunks");

    let mut reconstructed = Vec::new();
    let mut expected_line = 1u32;
    let mut expected_byte = 0u32;

    for (idx, c) in chunks.iter().enumerate() {
        assert_eq!(c.byte_start, expected_byte);
        assert_eq!(c.start_line, expected_line);
        assert!(c.line_count >= 1);

        let slice = &bytes[c.byte_start as usize..c.byte_end as usize];
        // Every non-final chunk MUST end on a newline boundary!
        if idx + 1 < chunks.len() {
            assert_eq!(slice.last(), Some(&b'\n'), "chunk {idx} split a line!");
        }
        assert_eq!(count_lines(slice), c.line_count);
        reconstructed.extend_from_slice(slice);

        expected_byte = c.byte_end;
        expected_line += c.line_count;
    }

    assert_eq!(reconstructed, bytes);
    assert_eq!(expected_line - 1, 601);
    assert_eq!(count_lines(bytes), 601);

    // Oversized single line (> 8 KiB) stays whole in a single chunk!
    let mut giant = Vec::new();
    giant.extend_from_slice(b"short1\n");
    giant.extend(std::iter::repeat_n(b'A', 20_000));
    giant.push(b'\n');
    giant.extend_from_slice(b"short2\n");
    let gchunks = split_into_line_chunks(&giant, CHUNK_TARGET_BYTES);
    assert_eq!(gchunks.len(), 3);
    assert_eq!(gchunks[0].start_line, 1);
    assert_eq!(gchunks[0].line_count, 1);
    assert_eq!(gchunks[1].start_line, 2);
    assert_eq!(gchunks[1].line_count, 1);
    assert_eq!(gchunks[1].byte_end - gchunks[1].byte_start, 20_001);
    assert_eq!(gchunks[2].start_line, 3);
    assert_eq!(gchunks[2].line_count, 1);
}

// ===========================================================================
// 3. Block-Skipping Posting Lists & Randomized Set Operations
// ===========================================================================

#[test]
fn posting_list_encode_decode_serialize_and_corrupt_check() {
    let cases: Vec<Vec<u32>> = vec![
        vec![],
        vec![0],
        vec![42],
        (0..128).collect(),
        (0..129).collect(),
        (0..500).map(|i| i * 7 + 3).collect(),
        (0..3000).map(|i| i * 131 + 17).collect(),
        vec![1, 1000, 1_000_000, 500_000_000],
    ];

    for ids in cases {
        let pl = PostingList::encode(&ids);
        assert_eq!(pl.len(), ids.len());
        assert_eq!(pl.decode_all(), ids);

        // Serialization roundtrip.
        let mut buf = Vec::new();
        pl.write_to(&mut buf).unwrap();
        let decoded = PostingList::read_from(&mut Cursor::new(&buf)).unwrap();
        assert_eq!(decoded, pl);
        assert_eq!(decoded.decode_all(), ids);

        // Cursor seek tests.
        if !ids.is_empty() {
            let mut cursor = pl.cursor();
            for &target in ids.iter().step_by(17) {
                assert_eq!(cursor.seek(target), Some(target));
            }
            assert_eq!(cursor.seek(ids.last().unwrap() + 1), None);
        }
    }

    // Corrupt skip entry rejected cleanly.
    let mut bad = Vec::new();
    bad.extend_from_slice(&200u32.to_le_bytes()); // len
    bad.extend_from_slice(&1u32.to_le_bytes()); // 1 skip entry
    bad.extend_from_slice(&100u32.to_le_bytes()); // last_id
    bad.extend_from_slice(&9999u32.to_le_bytes()); // out-of-bounds offset!
    bad.extend_from_slice(&128u16.to_le_bytes()); // count
    bad.extend_from_slice(&4u32.to_le_bytes()); // data_len = 4
    bad.extend_from_slice(&[0u8; 4]);
    assert!(matches!(
        PostingList::read_from(&mut Cursor::new(&bad)),
        Err(IndexError::CorruptIndex(_))
    ));
}

#[test]
fn posting_list_intersection_and_union_match_btreeset_randomized() {
    let mut rng = Rng::new(0x5EED_CAFE_1234);

    for trial in 0..80 {
        let num_lists = 2 + rng.gen_range(4);
        let mut raw_lists: Vec<Vec<u32>> = Vec::with_capacity(num_lists);
        for l_idx in 0..num_lists {
            // Mix tiny lists (len 3..20) with large lists (len 200..1200) to exercise galloping
            // AND block-skipping across many 128-entry blocks!
            let size = if l_idx == 0 && trial % 2 == 0 {
                3 + rng.gen_range(20)
            } else {
                50 + rng.gen_range(1200)
            };
            let max_val = 200 + rng.gen_range(5000);
            let mut set = BTreeSet::new();
            for _ in 0..size {
                set.insert(rng.gen_range(max_val) as u32);
            }
            raw_lists.push(set.into_iter().collect());
        }

        let encoded: Vec<PostingList> = raw_lists.iter().map(|v| PostingList::encode(v)).collect();
        let enc_refs: Vec<&PostingList> = encoded.iter().collect();

        // Expected intersection.
        let mut expected_inter: BTreeSet<u32> = raw_lists[0].iter().copied().collect();
        for l in &raw_lists[1..] {
            let s: BTreeSet<u32> = l.iter().copied().collect();
            expected_inter.retain(|x| s.contains(x));
        }
        let expected_inter: Vec<u32> = expected_inter.into_iter().collect();

        // Compressed block-skipping intersection.
        let got_inter = intersect_posting_lists(&enc_refs);
        assert_eq!(got_inter, expected_inter, "compressed inter trial {trial}");

        // Slice intersection pairwise.
        let mut slice_inter = raw_lists[0].clone();
        for l in &raw_lists[1..] {
            slice_inter = intersect_sorted_slices(&slice_inter, l);
        }
        assert_eq!(slice_inter, expected_inter, "slice inter trial {trial}");

        // Expected union.
        let mut expected_union = BTreeSet::new();
        for l in &raw_lists {
            expected_union.extend(l.iter().copied());
        }
        let expected_union: Vec<u32> = expected_union.into_iter().collect();

        let got_union = union_posting_lists(&enc_refs);
        assert_eq!(got_union, expected_union, "compressed union trial {trial}");

        let slice_refs: Vec<&[u32]> = raw_lists.iter().map(|v| v.as_slice()).collect();
        assert_eq!(
            union_many_slices(&slice_refs),
            expected_union,
            "slice union trial {trial}"
        );
    }
}

// ===========================================================================
// 4. Regex-AST Trigram Query Planner: Unit + Property + Planted-Bug Tests
// ===========================================================================

#[test]
fn planner_extracts_seams_common_factors_ci_kelvin_and_2char_bigrams() {
    // Seam trigram recovery across `(foo|bar)(baz|qux)`.
    let p_seam = plan_regex("(foo|bar)(baz|qux)", false).unwrap();
    assert!(!p_seam.query.is_all());
    // "foobaz" matches, "foobax" (missing baz/qux) shouldn't match query.
    assert!(eval_trigram_query_on_set(&p_seam.query, &trigrams_set(b"xxfoobazyy")));
    assert!(eval_trigram_query_on_set(&p_seam.query, &trigrams_set(b"xxbarquxyy")));
    assert!(!eval_trigram_query_on_set(&p_seam.query, &trigrams_set(b"xxfoo---bazyy")));

    // Common factor extraction across `foo_bar|foo_baz`.
    let p_alt = plan_regex("foo_bar|foo_baz", false).unwrap();
    match &p_alt.query {
        TrigramQuery::And(subs) => {
            assert!(subs.contains(&TrigramQuery::Trigram(Trigram(*b"foo"))));
            assert!(subs.contains(&TrigramQuery::Trigram(Trigram(*b"oo_"))));
        }
        other => panic!("expected factored And, got {other:?}"),
    }

    // Case-insensitive `(?i)parse_token`:
    // 1. Trigram query collapses to single conjunction (1 lookup covers `K` and `ſ`!).
    // 2. Prefilter MUST NOT contain `k` or `s`!
    let p_ci = plan_regex("parse_token", true).unwrap();
    assert!(matches!(p_ci.query, TrigramQuery::And(_)));
    let pf = p_ci.prefilter.as_ref().expect("expected safe ASCII CI prefilter");
    assert_eq!(pf, &Prefilter::AsciiCaseInsensitive(b"e_to".to_vec()));
    assert!(!pf.as_bytes().contains(&b'k'));
    assert!(!pf.as_bytes().contains(&b's'));
    assert!(pf.matches_haystack("parſE_toKen".as_bytes()));
    assert!(eval_trigram_query_on_set(
        &p_ci.query,
        &trigrams_set("parſE_toKen".as_bytes())
    ));

    // Case-sensitive `parse_token` safely keeps full prefilter including `s` and `k`.
    let p_cs = plan_regex("parse_token", false).unwrap();
    assert_eq!(
        p_cs.prefilter,
        Some(Prefilter::CaseSensitive(b"parse_token".to_vec()))
    );

    // Case-insensitive `(?i)sk` has NO safe raw-byte prefilter!
    let p_sk = plan_regex("sk", true).unwrap();
    assert_eq!(p_sk.prefilter, None);
    assert!(p_sk.query.is_all());
    assert_eq!(p_sk.bigram_query, Some(BigramQuery::Bigram(Bigram(*b"sk"))));

    // Smart-case (`-S`): `\S` does NOT trigger case-sensitive, `Foo` and `[A-Z]` DO.
    let s_flags = SearchFlags {
        smart_case: true,
        ..SearchFlags::default()
    };
    assert!(plan_query(r"foo\S+", &[], &s_flags).unwrap().effective_case_insensitive);
    assert!(!plan_query("Foo", &[], &s_flags).unwrap().effective_case_insensitive);
    assert!(!plan_query("[A-Z]foo", &[], &s_flags).unwrap().effective_case_insensitive);

    // Fixed strings (`-F`) treats regex metacharacters literally.
    let f_flags = SearchFlags {
        fixed_strings: true,
        ..SearchFlags::default()
    };
    let p_fixed = plan_query("a+b[0].*", &[], &f_flags).unwrap();
    assert!(!p_fixed.query.is_all());
    assert_eq!(
        p_fixed.prefilter,
        Some(Prefilter::CaseSensitive(b"a+b[0].*".to_vec()))
    );
    assert!(p_fixed.is_line_match(b"let x = a+b[0].*;"));
    assert!(!p_fixed.is_line_match(b"aaab0xyz"));
}

/// Shared soundness verifier used by BOTH the real planner property tests AND the
/// planted-bug meta-tests to prove the test harness catches false negatives!
fn check_soundness_over_corpus<F>(
    patterns: &[(&str, bool)],
    haystacks: &[Vec<u8>],
    mut build_plan: F,
) -> Result<(), String>
where
    F: FnMut(&str, bool) -> (TrigramQuery, Option<BigramQuery>, Option<Prefilter>),
{
    for &(pat, ci) in patterns {
        let re = RegexBuilder::new(pat)
            .case_insensitive(ci)
            .build()
            .map_err(|e| format!("invalid test regex {pat:?}: {e}"))?;
        let (tri_q, bi_q, prefilter) = build_plan(pat, ci);

        for hay in haystacks {
            if !re.is_match(hay) {
                continue;
            }
            let tris = trigrams_set(hay);
            if !eval_trigram_query_on_set(&tri_q, &tris) {
                return Err(format!(
                    "FALSE NEGATIVE (trigram): pat={pat:?} ci={ci} hay={:?} query={tri_q:?}",
                    String::from_utf8_lossy(hay)
                ));
            }
            if let Some(ref bq) = bi_q {
                let bis = bigrams_set(hay);
                if !eval_bigram_query_on_set(bq, &bis) {
                    return Err(format!(
                        "FALSE NEGATIVE (bigram): pat={pat:?} ci={ci} hay={:?} bq={bq:?}",
                        String::from_utf8_lossy(hay)
                    ));
                }
            }
            if let Some(ref pf) = prefilter {
                if !pf.matches_haystack(hay) {
                    return Err(format!(
                        "FALSE NEGATIVE (prefilter): pat={pat:?} ci={ci} hay={:?} pf={pf:?}",
                        String::from_utf8_lossy(hay)
                    ));
                }
            }
        }
    }
    Ok(())
}

fn gen_random_regex(rng: &mut Rng, depth: usize) -> String {
    const ATOMS: &[&str] = &[
        "a", "b", "k", "s", "fn", "foo", "bar", "baz", "tok", "sk", "_", "12",
        "[a-c]", "[kKsS]", "[0-9]", ".", r"\w", r"\s", "^", "$", r"\b",
        "K", "ſ", "é",
    ];
    if depth == 0 {
        return ATOMS[rng.gen_range(ATOMS.len())].to_owned();
    }
    match rng.gen_range(7) {
        0 => ATOMS[rng.gen_range(ATOMS.len())].to_owned(),
        1 | 2 => {
            // Concatenation
            let n = 2 + rng.gen_range(3);
            (0..n)
                .map(|_| gen_random_regex(rng, depth - 1))
                .collect::<String>()
        }
        3 => {
            // Alternation
            let a = gen_random_regex(rng, depth - 1);
            let b = gen_random_regex(rng, depth - 1);
            format!("(?:{a}|{b})")
        }
        4 => {
            // Optional / star / plus
            let sub = gen_random_regex(rng, depth - 1);
            let op = match rng.gen_range(3) {
                0 => "?",
                1 => "*",
                _ => "+",
            };
            format!("(?:{sub}){op}")
        }
        5 => {
            // Bounded repetition
            let sub = gen_random_regex(rng, depth - 1);
            let min = rng.gen_range(3);
            let max = min + rng.gen_range(3);
            format!("(?:{sub}){{{min},{max}}}")
        }
        _ => {
            // Inline case-insensitive group
            let sub = gen_random_regex(rng, depth - 1);
            if rng.gen_bool(1, 2) {
                format!("(?i:{sub})")
            } else {
                format!("(?-i:{sub})")
            }
        }
    }
}

#[test]
fn planner_property_zero_false_negatives_randomized_and_real_code() {
    let mut rng = Rng::new(0xC0DE_F00D_2026);

    // Build a diverse corpus of haystacks: real code snippets, Unicode Kelvin/long-s,
    // edge lengths (0, 1, 2, 3 bytes), mixed case, symbols, punctuation.
    let mut haystacks: Vec<Vec<u8>> = vec![
        b"".to_vec(),
        b"a".to_vec(),
        b"fn".to_vec(),
        b"sk".to_vec(),
        "K".as_bytes().to_vec(),
        "ſ".as_bytes().to_vec(),
        "Kſ".as_bytes().to_vec(),
        "ſK".as_bytes().to_vec(),
        "parſE_toKen".as_bytes().to_vec(),
        "Kelvin_ſcale_FOO_BAR_baz_123".as_bytes().to_vec(),
        b"pub fn parse_token(input: &str) -> Result<Token, Error> { Ok(foo_bar_baz) }".to_vec(),
        b"async fn search_streaming<F>(x: &[u8]) -> ControlFlow<()>".to_vec(),
        b"class UserService { get_user_by_id(id: number): Promise<User> }".to_vec(),
        b"aabbcckkssttt1234567890_foo_bar_baz".to_vec(),
        "cafÉ_CAFé_foo_bar".as_bytes().to_vec(),
    ];

    // Add 40 randomized haystacks mixing ASCII, uppercase, Kelvin, long-s, digits.
    const POOL: &[&str] = &[
        "a", "b", "c", "K", "k", "K", "S", "s", "ſ", "f", "n", "o", "r", "z", "_", "0", "1", " ",
        "foo", "bar", "baz", "tok", "É", "é",
    ];
    for _ in 0..40 {
        let len = 1 + rng.gen_range(24);
        let mut s = String::new();
        for _ in 0..len {
            s.push_str(POOL[rng.gen_range(POOL.len())]);
        }
        haystacks.push(s.into_bytes());
    }

    // Real-world code regexes + 400 randomized AST regexes (both case-sensitive & CI).
    let mut owned_patterns: Vec<(String, bool)> = vec![
        (r"pub\s+fn\s+\w+", false),
        (r"pub\s+fn\s+\w+", true),
        (r"(foo|bar)_?(baz|qux)", false),
        (r"(foo|bar)_?(baz|qux)", true),
        (r"parse_token", true),
        (r"kelvin_scale", true),
        (r"sk+", true),
        (r"k?s+", true),
        (r"a?b?c", false),
        (r"fn|let|pub", false),
        (r"[a-z]{2,4}_bar", true),
        (r"^(?:pub|async)?\s*fn\b", false),
        (r"(?:ab)+c", false),
        (r"(?:foo){2,}", true),
        (r"café", true),
        (r"Kelvin", false),
        (r"ſcale", false),
        (r"\bsk\b", true),
        (r"a.*b", false),
        (r"", false),
    ]
    .into_iter()
    .map(|(p, ci)| (p.to_owned(), ci))
    .collect();

    for _ in 0..400 {
        let depth = 2 + rng.gen_range(2);
        let pat = gen_random_regex(&mut rng, depth);
        let ci = rng.gen_bool(1, 2);
        if RegexBuilder::new(&pat).case_insensitive(ci).build().is_ok() {
            owned_patterns.push((pat, ci));
        }
    }

    let pat_refs: Vec<(&str, bool)> = owned_patterns
        .iter()
        .map(|(p, ci)| (p.as_str(), *ci))
        .collect();

    check_soundness_over_corpus(&pat_refs, &haystacks, |pat, ci| {
        let plan = plan_regex(pat, ci).expect("valid regex must plan");
        (plan.query, plan.bigram_query, plan.prefilter)
    })
    .expect("real planner MUST have ZERO false negatives");
}

#[test]
fn planted_planner_bugs_are_caught_by_soundness_harness() {
    let haystacks: Vec<Vec<u8>> = vec![
        "parſE_toKen".as_bytes().to_vec(),
        "Kelvin".as_bytes().to_vec(),
        b"acde".to_vec(),
        b"bar_only".to_vec(),
        b"foo---bar".to_vec(),
    ];

    // Planted Bug 1: Case-insensitive prefilter fails to avoid `k` / `s` (misses `K` / `ſ`!).
    let bug1 = check_soundness_over_corpus(&[("kelvin", true)], &haystacks, |pat, ci| {
        let plan = plan_regex(pat, ci).unwrap();
        // BUG: use naive ASCII CI prefilter containing `k`!
        (
            plan.query,
            plan.bigram_query,
            Some(Prefilter::AsciiCaseInsensitive(b"kelvin".to_vec())),
        )
    });
    assert!(
        bug1.is_err(),
        "planted bug 1 (naive CI prefilter with 'k') MUST fail soundness test"
    );

    // Planted Bug 2: Treating optional `b?` in `ab?cd` as mandatory `bcd`.
    let bug2 = check_soundness_over_corpus(&[("ab?cd", false)], &haystacks, |_pat, _ci| {
        let buggy_q = TrigramQuery::And(vec![
            TrigramQuery::Trigram(Trigram(*b"abc")),
            TrigramQuery::Trigram(Trigram(*b"bcd")),
        ]);
        (buggy_q, None, None)
    });
    assert!(
        bug2.is_err(),
        "planted bug 2 (mandatory optional) MUST fail soundness test"
    );

    // Planted Bug 3: Dropping second branch of alternation `foo_only|bar_only`.
    let bug3 = check_soundness_over_corpus(&[("foo_only|bar_only", false)], &haystacks, |_, _| {
        let buggy_q = TrigramQuery::Trigram(Trigram(*b"foo"));
        (buggy_q, None, None)
    });
    assert!(
        bug3.is_err(),
        "planted bug 3 (dropped alternation branch) MUST fail soundness test"
    );

    // Planted Bug 4: Bogus seam trigram across wildcard `foo.*bar`.
    let bug4 = check_soundness_over_corpus(&[("foo.*bar", false)], &haystacks, |_, _| {
        let buggy_q = TrigramQuery::And(vec![
            TrigramQuery::Trigram(Trigram(*b"foo")),
            TrigramQuery::Trigram(Trigram(*b"oob")), // BUG: not guaranteed across `.*`!
            TrigramQuery::Trigram(Trigram(*b"bar")),
        ]);
        (buggy_q, None, None)
    });
    assert!(
        bug4.is_err(),
        "planted bug 4 (bogus seam across .*) MUST fail soundness test"
    );
}

// ===========================================================================
// 5. 2-Char Short Queries (including 2-byte files!) & Multi-Segment Index
// ===========================================================================

#[test]
fn two_char_short_queries_cover_indexed_trigrams_and_tiny_files() {
    let index = TrigramIndex::with_flush_threshold(2);

    // Include a 2-byte file with NO newline (0 trigrams!), a 2-byte Kelvin/long-s file,
    // and regular multi-line files across both segments and live table.
    let files: Vec<(&str, &[u8])> = vec![
        ("tiny_exact.rs", b"fn"),
        ("tiny_unicode.txt", "ſK".as_bytes()),
        ("src/a.rs", b"pub fn alpha() {}\n"),
        ("src/b.rs", b"let x = 1;\nlet y = 2;\n"),
        ("src/c.rs", b"const FN_NAME: &str = \"hello\";\n"),
        ("src/d.rs", b"no match here at all\n"),
    ];

    let mut entries = Vec::new();
    for (path, content) in &files {
        let (id, data) = make_blob(content);
        index.index_blob(id, data);
        entries.push(((*path).to_owned(), id, content.len()));
    }
    let wt = WorktreeView::from_entries("/repo", entries);
    index.attach_worktree(&wt);
    let wt_snap = wt.snapshot();
    let idx_snap = index.snapshot();

    // Check resolved trigram query expands 2-char `fn` into indexed trigrams containing `fn`.
    let plan = plan_regex("fn", false).unwrap();
    assert!(plan.query.is_all());
    assert!(plan.bigram_query.is_some());
    let resolved = idx_snap.resolve_trigram_query(&plan);
    assert!(!resolved.is_all(), "2-char query should resolve to Or of indexed trigrams");

    // Streaming search for `fn` MUST find BOTH `tiny_exact.rs` (2 bytes!) AND `src/a.rs`!
    let cancel = AtomicBool::new(false);
    let mut matched_paths = Vec::new();
    let flags = SearchFlags {
        files_with_matches: true,
        ..SearchFlags::default()
    };
    search_streaming(&idx_snap, &wt_snap, "fn", &[], &flags, &cancel, |ev| {
        if let SearchEvent::MatchFile { path, .. } = ev {
            matched_paths.push(path);
        }
        ControlFlow::Continue(())
    })
    .unwrap();
    assert_eq!(matched_paths, vec!["src/a.rs", "tiny_exact.rs"]);

    // Case-insensitive 2-char `sk` MUST find `tiny_unicode.txt` (`ſK`)!
    let mut ci_paths = Vec::new();
    let ci_flags = SearchFlags {
        case_insensitive: true,
        files_with_matches: true,
        ..SearchFlags::default()
    };
    search_streaming(&idx_snap, &wt_snap, "sk", &[], &ci_flags, &cancel, |ev| {
        if let SearchEvent::MatchFile { path, .. } = ev {
            ci_paths.push(path);
        }
        ControlFlow::Continue(())
    })
    .unwrap();
    assert_eq!(ci_paths, vec!["tiny_unicode.txt"]);
}

// ===========================================================================
// 6. BlobStore Deduplication, CoW WorktreeView, Grace-Period GC, Persistence
// ===========================================================================

#[test]
fn multi_worktree_dedup_cow_deltas_and_grace_period_gc_with_live_snapshot() {
    let index = TrigramIndex::new();
    let (id_shared, data_shared) = make_blob(b"pub fn shared_helper() -> i32 { 42 }\n");
    let (id_wt1_only, data_wt1_only) = make_blob(b"pub fn only_in_wt1() -> i32 { 1 }\n");
    let (id_wt2_v2, data_wt2_v2) = make_blob(b"pub fn edited_in_wt2() -> i32 { 2 }\n");

    let batch1 = index.index_blobs_parallel(vec![
        (id_shared, Arc::clone(&data_shared)),
        (id_wt1_only, Arc::clone(&data_wt1_only)),
    ]);
    assert_eq!(batch1.newly_indexed_blobs, 2);
    assert_eq!(batch1.reused_blobs, 0);

    // 2nd worktree reuses `id_shared` and only indexes `id_wt2_v2`!
    let batch2 = index.index_blobs_parallel(vec![
        (id_shared, Arc::clone(&data_shared)),
        (id_wt2_v2, Arc::clone(&data_wt2_v2)),
    ]);
    assert_eq!(batch2.newly_indexed_blobs, 1);
    assert_eq!(batch2.reused_blobs, 1);
    assert_eq!(index.stats().unique_blobs, 3);

    let wt1 = WorktreeView::from_entries(
        "/repo/wt1",
        vec![
            ("src/shared.rs".into(), id_shared, data_shared.len()),
            ("src/feature.rs".into(), id_wt1_only, data_wt1_only.len()),
        ],
    );
    let mut wt2 = WorktreeView::from_entries(
        "/repo/wt2",
        vec![
            ("src/shared.rs".into(), id_shared, data_shared.len()),
            ("src/feature.rs".into(), id_wt2_v2, data_wt2_v2.len()),
        ],
    );
    index.attach_worktree(&wt1);
    index.attach_worktree(&wt2);
    assert_eq!(index.blob_ref_count(&id_shared), 2);
    assert_eq!(index.blob_ref_count(&id_wt1_only), 1);
    assert_eq!(index.blob_ref_count(&id_wt2_v2), 1);

    // Take an active immutable snapshot of wt2 BEFORE mutating wt2 and running GC!
    let active_idx_snap = index.snapshot();
    let active_wt2_snap = wt2.snapshot();

    // Remove `src/feature.rs` from wt2 -> `id_wt2_v2` ref_count drops to 0.
    let delta_summary =
        index.apply_worktree_deltas(&mut wt2, &[PathDelta::remove("src/feature.rs")]);
    assert_eq!(delta_summary.changed_paths, 1);
    assert_eq!(delta_summary.removed_blobs, vec![id_wt2_v2]);
    assert_eq!(index.blob_ref_count(&id_wt2_v2), 0);
    assert_eq!(wt2.len(), 1);
    assert_eq!(active_wt2_snap.len(), 2); // Old snapshot unaffected!

    // GC with a long grace period must NOT reclaim `id_wt2_v2` yet.
    let now = Instant::now();
    let gc_early = index.gc_unreferenced_at(Duration::from_secs(60), now);
    assert_eq!(gc_early.reclaimed_blobs, 0);
    assert_eq!(gc_early.still_in_grace_period, 1);
    assert!(index.contains_blob(&id_wt2_v2));

    // GC after grace period elapses reclaims `id_wt2_v2`!
    let later = now + Duration::from_secs(120);
    let gc_done = index.gc_unreferenced_at(Duration::from_secs(60), later);
    assert_eq!(gc_done.reclaimed_blobs, 1);
    assert_eq!(gc_done.reclaimed_blob_ids, vec![id_wt2_v2]);
    assert!(!index.contains_blob(&id_wt2_v2));

    // CRITICAL: Active snapshot taken BEFORE GC still works cleanly without dangling!
    let cancel = AtomicBool::new(false);
    let mut old_hits = Vec::new();
    search_streaming(
        &active_idx_snap,
        &active_wt2_snap,
        "edited_in_wt2",
        &[],
        &SearchFlags::default(),
        &cancel,
        |ev| {
            if let SearchEvent::MatchLine { path, line, .. } = ev {
                old_hits.push((path, line));
            }
            ControlFlow::Continue(())
        },
    )
    .unwrap();
    assert_eq!(old_hits.len(), 1);
    assert_eq!(old_hits[0].0, "src/feature.rs");

    // Fresh snapshot reflects the deletion & GC!
    let fresh_idx_snap = index.snapshot();
    let fresh_wt2_snap = wt2.snapshot();
    let mut new_hits = Vec::new();
    search_streaming(
        &fresh_idx_snap,
        &fresh_wt2_snap,
        "edited_in_wt2",
        &[],
        &SearchFlags::default(),
        &cancel,
        |ev| {
            if let SearchEvent::MatchLine { path, .. } = ev {
                new_hits.push(path);
            }
            ControlFlow::Continue(())
        },
    )
    .unwrap();
    assert!(new_hits.is_empty());
}

#[test]
fn disk_persistence_roundtrip_including_live_table_dead_chunks_and_corruption() {
    let tmp = tempfile::tempdir().unwrap();
    let index = TrigramIndex::new();

    // Mix parallel segment blobs, live-table blobs, and a GC'd dead blob!
    let (id1, d1) = make_blob(b"fn persisted_segment_fn() {}\n");
    let (id2, d2) = make_blob(b"fn persisted_live_fn() {}\n");
    let (id_dead, d_dead) = make_blob(b"fn will_be_reclaimed() {}\n");

    index.index_blobs_parallel(vec![(id1, Arc::clone(&d1)), (id_dead, Arc::clone(&d_dead))]);
    index.index_blob(id2, Arc::clone(&d2)); // stays in live table!

    // GC `id_dead` so tombstones exist at save time.
    let now = Instant::now();
    index.inc_blob_ref(&id_dead);
    index.dec_blob_ref_at(&id_dead, now);
    let gc = index.gc_unreferenced_at(Duration::ZERO, now);
    assert_eq!(gc.reclaimed_blobs, 1);

    index.save(tmp.path()).unwrap();

    // Load into a brand-new TrigramIndex (simulating daemon restart!).
    let loaded = TrigramIndex::load(tmp.path()).unwrap();
    assert!(loaded.contains_blob(&id1));
    assert!(loaded.contains_blob(&id2));
    assert!(!loaded.contains_blob(&id_dead));

    // Index a brand-new blob after load — verify its chunk_id does NOT collide with dead tombstones!
    let (id3, d3) = make_blob(b"fn brand_new_after_reload() {}\n");
    assert!(loaded.index_blob(id3, Arc::clone(&d3)));

    let wt = WorktreeView::from_entries(
        "/repo",
        vec![
            ("seg.rs".into(), id1, d1.len()),
            ("live.rs".into(), id2, d2.len()),
            ("after.rs".into(), id3, d3.len()),
        ],
    );
    let wt_snap = wt.snapshot();
    let cancel = AtomicBool::new(false);

    for (pat, expected_file) in [
        ("persisted_segment_fn", "seg.rs"),
        ("persisted_live_fn", "live.rs"),
        ("brand_new_after_reload", "after.rs"),
    ] {
        let mut found = Vec::new();
        loaded
            .search_streaming(&wt_snap, pat, &[], &SearchFlags::default(), &cancel, |ev| {
                if let SearchEvent::MatchLine { path, .. } = ev {
                    found.push(path);
                }
                ControlFlow::Continue(())
            })
            .unwrap();
        assert_eq!(found, vec![expected_file]);
    }

    // Flipping a byte in `index.bin` MUST be detected by the FNV-1a checksum!
    let bin_path = tmp.path().join("index.bin");
    let mut raw = std::fs::read(&bin_path).unwrap();
    raw[20] ^= 0xFF;
    std::fs::write(&bin_path, &raw).unwrap();
    assert!(matches!(
        TrigramIndex::load(tmp.path()),
        Err(IndexError::CorruptIndex(_))
    ));
}

// ===========================================================================
// 7. Streaming `rg`-Compatible Mode (Flags, Context Across Chunks, Cancel)
// ===========================================================================

#[test]
fn streaming_rg_mode_globs_types_word_context_max_count_and_cancellation() {
    let index = TrigramIndex::new();

    // Create a >16 KiB file so context lines (`-B 2 -A 2`) MUST cross an 8 KiB chunk boundary!
    let mut big_rs = String::new();
    for i in 1..=300 {
        if i == 110 {
            big_rs.push_str("    let target_val = compute_widget(110);\n");
        } else if i == 112 {
            big_rs.push_str("    let target_val2 = compute_widget(112);\n");
        } else {
            big_rs.push_str(&format!(
                "    // filler line {i:03}: {}\n",
                "a".repeat(60)
            ));
        }
    }
    let (id_big, d_big) = make_blob(big_rs.as_bytes());
    // Ensure line 110 is close to or after chunk 0 boundary!
    index.index_blob(id_big, Arc::clone(&d_big));
    let view_big = index.get_blob(&id_big).unwrap();
    assert!(view_big.chunks.len() >= 2);
    // Find exact boundary line between chunk 0 and chunk 1, and place a match right on it!
    let boundary_line = view_big.chunks[1].start_line;
    let mut cross_chunk = String::new();
    for i in 1..=300 {
        if i == boundary_line {
            cross_chunk.push_str("    fn boundary_match_fn() {}\n");
        } else {
            cross_chunk.push_str(&format!("    // padding line {i:03}: {}\n", "p".repeat(60)));
        }
    }
    let (id_cross, d_cross) = make_blob(cross_chunk.as_bytes());
    let (id_py, d_py) = make_blob(b"def compute_widget():\n    return (foo) + foo_bar + foo\n");
    let (id_hidden, d_hidden) = make_blob(b"compute_widget in hidden file\n");
    let (id_src2, d_src2) = make_blob(b"compute_widget in src2\n");

    index.index_blobs_parallel(vec![
        (id_cross, Arc::clone(&d_cross)),
        (id_py, Arc::clone(&d_py)),
        (id_hidden, Arc::clone(&d_hidden)),
        (id_src2, Arc::clone(&d_src2)),
    ]);

    let wt = WorktreeView::from_entries(
        "/repo",
        vec![
            ("src/big.rs".into(), id_big, d_big.len()),
            ("src/cross.rs".into(), id_cross, d_cross.len()),
            ("src/util.py".into(), id_py, d_py.len()),
            (".github/ci.yml".into(), id_hidden, d_hidden.len()),
            ("src2/other.rs".into(), id_src2, d_src2.len()),
        ],
    );
    let wt_snap = wt.snapshot();
    let cancel = AtomicBool::new(false);

    // 1. Cross-chunk `-B 2 -A 2` context lines on `boundary_match_fn`!
    let ctx_flags = SearchFlags {
        before_context: 2,
        after_context: 2,
        ..SearchFlags::default()
    };
    let mut ctx_events = Vec::new();
    index
        .search_streaming(
            &wt_snap,
            "boundary_match_fn",
            &[],
            &ctx_flags,
            &cancel,
            |ev| {
                ctx_events.push(ev);
                ControlFlow::Continue(())
            },
        )
        .unwrap();
    let line_nums: Vec<(u32, bool)> = ctx_events
        .iter()
        .filter_map(|ev| match ev {
            SearchEvent::ContextLine { line_number, .. } => Some((*line_number, false)),
            SearchEvent::MatchLine { line_number, .. } => Some((*line_number, true)),
            _ => None,
        })
        .collect();
    assert_eq!(
        line_nums,
        vec![
            (boundary_line - 2, false),
            (boundary_line - 1, false),
            (boundary_line, true),
            (boundary_line + 1, false),
            (boundary_line + 2, false),
        ],
        "context lines must resolve cleanly across 8 KiB chunk boundaries!"
    );

    // 2. Overlapping context (`-B 2 -A 2` on lines 110 & 112) must never duplicate or downgrade MatchLine!
    let mut overlap = Vec::new();
    index
        .search_streaming(&wt_snap, "compute_widget", &[], &SearchFlags {
            types: vec!["rust".into()],
            paths: vec!["src".into()], // MUST NOT match `src2/other.rs`!
            before_context: 2,
            after_context: 2,
            ..SearchFlags::default()
        }, &cancel, |ev| {
            overlap.push(ev);
            ControlFlow::Continue(())
        })
        .unwrap();
    let overlap_lines: Vec<(String, u32, bool)> = overlap
        .iter()
        .filter_map(|ev| match ev {
            SearchEvent::ContextLine {
                path, line_number, ..
            } => Some((path.clone(), *line_number, false)),
            SearchEvent::MatchLine {
                path, line_number, ..
            } => Some((path.clone(), *line_number, true)),
            _ => None,
        })
        .collect();
    assert_eq!(
        overlap_lines,
        vec![
            ("src/big.rs".into(), 108, false),
            ("src/big.rs".into(), 109, false),
            ("src/big.rs".into(), 110, true),
            ("src/big.rs".into(), 111, false),
            ("src/big.rs".into(), 112, true),
            ("src/big.rs".into(), 113, false),
            ("src/big.rs".into(), 114, false),
        ]
    );

    // 3. `-m 1 -A 1` stops at 1 match but still emits the after-context line!
    let mut m1_events = Vec::new();
    index
        .search_streaming(
            &wt_snap,
            "compute_widget",
            &[],
            &SearchFlags {
                globs: vec!["*.rs".into(), "!src2/**".into()],
                max_count: Some(1),
                after_context: 1,
                ..SearchFlags::default()
            },
            &cancel,
            |ev| {
                m1_events.push(ev);
                ControlFlow::Continue(())
            },
        )
        .unwrap();
    let m1_lines: Vec<(u32, bool)> = m1_events
        .iter()
        .filter_map(|ev| match ev {
            SearchEvent::MatchLine { line_number, .. } => Some((*line_number, true)),
            SearchEvent::ContextLine { line_number, .. } => Some((*line_number, false)),
            _ => None,
        })
        .collect();
    assert_eq!(m1_lines, vec![(110, true), (111, false)]);

    // 4. Hidden files skipped by default, included with `--hidden`.
    let mut default_files = Vec::new();
    index
        .search_streaming(
            &wt_snap,
            "compute_widget",
            &[],
            &SearchFlags {
                count_only: true,
                ..SearchFlags::default()
            },
            &cancel,
            |ev| {
                if let SearchEvent::MatchFile { path, match_count } = ev {
                    default_files.push((path, match_count));
                }
                ControlFlow::Continue(())
            },
        )
        .unwrap();
    assert_eq!(
        default_files,
        vec![
            ("src/big.rs".into(), 2),
            ("src/util.py".into(), 1),
            ("src2/other.rs".into(), 1),
        ]
    );

    let mut hidden_files = Vec::new();
    index
        .search_streaming(
            &wt_snap,
            "compute_widget",
            &[],
            &SearchFlags {
                include_hidden: true,
                files_with_matches: true,
                ..SearchFlags::default()
            },
            &cancel,
            |ev| {
                if let SearchEvent::MatchFile { path, .. } = ev {
                    hidden_files.push(path);
                }
                ControlFlow::Continue(())
            },
        )
        .unwrap();
    assert!(hidden_files.contains(&".github/ci.yml".to_owned()));

    // 5. `-w` word_regexp including non-word punctuation `(foo)` and whole-word `foo`!
    let mut w_ranges = Vec::new();
    index
        .search_streaming(
            &wt_snap,
            "foo",
            &[],
            &SearchFlags {
                word_regexp: true,
                types: vec!["py".into()],
                ..SearchFlags::default()
            },
            &cancel,
            |ev| {
                if let SearchEvent::MatchLine { match_ranges, .. } = ev {
                    w_ranges = match_ranges;
                }
                ControlFlow::Continue(())
            },
        )
        .unwrap();
    // Line is `    return (foo) + foo_bar + foo`: matches `(foo)` and trailing `foo`, NOT `foo_bar`!
    assert_eq!(w_ranges.len(), 2);

    // `-w -F '(foo)'` matches `(foo)`!
    let mut w_paren = 0usize;
    index
        .search_streaming(
            &wt_snap,
            "(foo)",
            &[],
            &SearchFlags {
                word_regexp: true,
                fixed_strings: true,
                ..SearchFlags::default()
            },
            &cancel,
            |ev| {
                if let SearchEvent::MatchLine { .. } = ev {
                    w_paren += 1;
                }
                ControlFlow::Continue(())
            },
        )
        .unwrap();
    assert_eq!(w_paren, 1);

    // 6. Unknown `-t` returns `IndexError::UnknownFileType`, invalid regex returns `InvalidRegex`.
    assert!(matches!(
        index.search_streaming(
            &wt_snap,
            "foo",
            &[],
            &SearchFlags {
                types: vec!["bogus_lang_xyz".into()],
                ..SearchFlags::default()
            },
            &cancel,
            |_| ControlFlow::Continue(())
        ),
        Err(IndexError::UnknownFileType(_))
    ));
    assert!(matches!(
        index.search_streaming(&wt_snap, "[unclosed", &[], &SearchFlags::default(), &cancel, |_| ControlFlow::Continue(())),
        Err(IndexError::InvalidRegex(_))
    ));

    // 7. Early cancellation via callback `ControlFlow::Break(())` (simulating `| head -n 1`).
    let mut seen = 0usize;
    let st = index
        .search_streaming(
            &wt_snap,
            "compute_widget",
            &[],
            &SearchFlags::default(),
            &cancel,
            |_| {
                seen += 1;
                ControlFlow::Break(())
            },
        )
        .unwrap();
    assert_eq!(seen, 1);
    assert!(st.cancelled);
}

// ===========================================================================
// 8. Exact Top-K Early-Stop & Multithreaded Equivalence Tests
// ===========================================================================

#[test]
fn top_k_tier_ordering_pruning_and_multithreaded_exact_equivalence() {
    let index = TrigramIndex::new();
    let mut blob_batch = Vec::new();
    let mut wt_entries = Vec::new();

    // Verify tier ordering explicitly.
    assert!(classify_tier("src/engine.rs") > classify_tier("tests/engine_test.rs"));
    assert!(classify_tier("tests/engine_test.rs") > classify_tier("docs/guide.md"));
    assert!(classify_tier("docs/guide.md") > classify_tier("vendor/lib/foo.rs"));
    assert!(classify_tier("vendor/lib/foo.rs") > classify_tier("src/proto.pb.rs"));

    // Build a 260-file multi-tier repo with deliberate ties, definitions, word hits,
    // filename hits, non-matches, and large low-tier tail to exercise all 3 upper bounds!
    for i in 0..20 {
        let path = if i == 0 {
            "src/scheduler.rs".to_owned()
        } else if i < 5 {
            format!("src/core/mod_{i:02}.rs")
        } else {
            format!("src/sub/deep/file_{i:02}.rs")
        };
        let body = if i % 3 == 0 {
            format!("pub fn scheduler(task: usize) -> usize {{ task + {i} }}\n// call scheduler()\n")
        } else {
            // Deliberate exact tie group: identical density & structure!
            "let x = scheduler_run(1);\nlet y = scheduler_run(2);\n".to_owned()
        };
        let (id, data) = make_blob(body.as_bytes());
        blob_batch.push((id, Arc::clone(&data)));
        wt_entries.push((path, id, data.len()));
    }

    // 40 test files
    for i in 0..40 {
        let path = format!("tests/sched_test_{i:02}.rs");
        let body = format!("fn test_{i}() {{ scheduler(1); /* === */ }}\n");
        let (id, data) = make_blob(body.as_bytes());
        blob_batch.push((id, Arc::clone(&data)));
        wt_entries.push((path, id, data.len()));
    }

    // 60 docs files
    for i in 0..60 {
        let path = format!("docs/section/page_{i:02}.md");
        let body = format!("# Scheduler docs {i}\nMentions scheduler and === symbols.\n");
        let (id, data) = make_blob(body.as_bytes());
        blob_batch.push((id, Arc::clone(&data)));
        wt_entries.push((path, id, data.len()));
    }

    // 70 vendored files
    for i in 0..70 {
        let path = format!("vendor/pkg_{i:02}/lib.rs");
        let body = format!("// vendored scheduler reference {i} ===\n");
        let (id, data) = make_blob(body.as_bytes());
        blob_batch.push((id, Arc::clone(&data)));
        wt_entries.push((path, id, data.len()));
    }

    // 70 generated files
    for i in 0..70 {
        let path = format!("generated/api_{i:02}.pb.rs");
        let body = format!("// generated scheduler stub {i} ===\n");
        let (id, data) = make_blob(body.as_bytes());
        blob_batch.push((id, Arc::clone(&data)));
        wt_entries.push((path, id, data.len()));
    }

    index.index_blobs_parallel(blob_batch);
    let wt = WorktreeView::from_entries("/repo", wt_entries);
    index.attach_worktree(&wt);
    let snap = index.snapshot();
    let wt_snap = wt.snapshot();

    // Test across multiple query shapes (identifier, CI, non-word punctuation `===`, 2-char `sc`)
    // and multiple K values!
    let queries = [
        ("scheduler", SearchFlags::default()),
        (
            "scheduler",
            SearchFlags {
                case_insensitive: true,
                ..SearchFlags::default()
            },
        ),
        ("===", SearchFlags::default()),
        ("sc", SearchFlags::default()),
    ];

    for (pat, flags) in &queries {
        for &k in &[1usize, 3, 5, 10, 25, 100] {
            let exhaustive = search_top_k_exhaustive(&snap, &wt_snap, pat, &[], flags, k).unwrap();
            let t1 = search_top_k(&snap, &wt_snap, pat, &[], flags, k, 1).unwrap();
            let t2 = search_top_k(&snap, &wt_snap, pat, &[], flags, k, 2).unwrap();
            let t4 = search_top_k(&snap, &wt_snap, pat, &[], flags, k, 4).unwrap();
            let t8 = search_top_k(&snap, &wt_snap, pat, &[], flags, k, 8).unwrap();

            assert_eq!(t1.files, exhaustive.files, "1T mismatch pat={pat} k={k}");
            assert_eq!(t2.files, exhaustive.files, "2T mismatch pat={pat} k={k}");
            assert_eq!(t4.files, exhaustive.files, "4T mismatch pat={pat} k={k}");
            assert_eq!(t8.files, exhaustive.files, "8T mismatch pat={pat} k={k}");
        }
    }

    // Verify top-1 for `"scheduler"` is `src/scheduler.rs` (exact basename + source tier + def!)
    // AND that early-stop actually pruned the majority of the 260 files!
    let top5 = search_top_k(&snap, &wt_snap, "scheduler", &[], &SearchFlags::default(), 5, 1).unwrap();
    assert_eq!(top5.files.len(), 5);
    assert_eq!(top5.files[0].path, "src/scheduler.rs");
    assert!(top5.stats.early_stopped, "expected early-stop to fire on k=5/260");
    assert!(
        top5.stats.files_evaluated < 100,
        "expected significant pruning, evaluated {} of {}",
        top5.stats.files_evaluated,
        top5.stats.candidate_files
    );

    // Verify multi-threaded early-stop also prunes heavily!
    let top5_mt =
        search_top_k(&snap, &wt_snap, "scheduler", &[], &SearchFlags::default(), 5, 4).unwrap();
    assert_eq!(top5_mt.files, top5.files);
    assert!(top5_mt.stats.early_stopped);
    assert!(top5_mt.stats.files_evaluated < top5_mt.stats.candidate_files);

    // Verify `to_search_events` produces well-formed SearchEvent frames.
    let events = top5.to_search_events(&SearchFlags::default());
    assert!(matches!(events.last(), Some(SearchEvent::Done { matched: true })));
}

// ===========================================================================
// 9. Concurrent Multi-Reader Search + Live Edits + GC Stress Test
// ===========================================================================

#[test]
fn concurrent_search_readers_while_writer_edits_flushes_and_gcs() {
    let index = Arc::new(TrigramIndex::with_flush_threshold(8));
    let mut init_blobs = Vec::new();
    let mut init_entries = Vec::new();
    for i in 0..50 {
        let body = format!("pub fn stable_symbol_{i}() {{ let marker = \"ferret_live\"; }}\n");
        let (id, data) = make_blob(body.as_bytes());
        init_blobs.push((id, Arc::clone(&data)));
        init_entries.push((format!("src/file_{i:02}.rs"), id, data.len()));
    }
    index.index_blobs_parallel(init_blobs);
    let wt_shared = Arc::new(std::sync::RwLock::new(WorktreeView::from_entries(
        "/repo",
        init_entries,
    )));
    index.attach_worktree(&wt_shared.read().unwrap());

    let done = Arc::new(AtomicBool::new(false));
    std::thread::scope(|scope| {
        // Spawn 6 concurrent reader threads hammering streaming + top-K searches.
        for _ in 0..6 {
            let idx = Arc::clone(&index);
            let wt = Arc::clone(&wt_shared);
            let done = Arc::clone(&done);
            scope.spawn(move || {
                let cancel = AtomicBool::new(false);
                while !done.load(Ordering::Relaxed) {
                    let wt_snap = wt.read().unwrap().snapshot();
                    let idx_snap = idx.snapshot();
                    let mut count = 0usize;
                    search_streaming(
                        &idx_snap,
                        &wt_snap,
                        "ferret_live",
                        &[],
                        &SearchFlags::default(),
                        &cancel,
                        |ev| {
                            if matches!(ev, SearchEvent::MatchLine { .. }) {
                                count += 1;
                            }
                            ControlFlow::Continue(())
                        },
                    )
                    .unwrap();
                    assert!(count >= 49, "expected stable matches, got {count}");

                    let top = search_top_k(
                        &idx_snap,
                        &wt_snap,
                        "ferret_live",
                        &[],
                        &SearchFlags::default(),
                        5,
                        2,
                    )
                    .unwrap();
                    assert_eq!(top.files.len(), 5);
                }
            });
        }

        // Writer thread performs 40 rapid edits, flushes, and GCs concurrently!
        for iter in 0..40 {
            let body = format!(
                "pub fn dynamic_edit_{iter}() {{ let marker = \"ferret_live\"; }}\n"
            );
            let (id, data) = make_blob(body.as_bytes());
            index.index_blob(id, Arc::clone(&data));
            {
                let mut wt = wt_shared.write().unwrap();
                index.apply_worktree_deltas(
                    &mut wt,
                    &[PathDelta::upsert("src/file_00.rs", id, data.len())],
                );
            }
            if iter % 10 == 0 {
                index.flush_live();
                index.gc_unreferenced(Duration::ZERO);
            }
        }
        done.store(true, Ordering::Relaxed);
    });
}

// ===========================================================================
// 10. Extra Edge Cases: End-to-End Differential, `-e`, Duplicate Blobs, Globs,
//     `\A`/`\z`, CRLF, Grace-Period Cancel, & Microsecond Delta Speed
// ===========================================================================

#[test]
fn end_to_end_index_matches_bruteforce_regex_across_segments_live_unicode_and_anchors() {
    let index = TrigramIndex::with_flush_threshold(4);

    // Mix: empty file, 1-byte file, 2-byte file, multi-chunk (>10 KiB) file,
    // Unicode Kelvin/long-s file, CRLF file, and live-table file.
    let mut big_chunked = String::new();
    for i in 1..=250 {
        if i == 1 || i == 150 || i == 250 {
            big_chunked.push_str(&format!("start_anchor_line_{i} parſE_toKen fn foo_bar\n"));
        } else {
            big_chunked.push_str(&format!("line_{i:03} filler {}\n", "z".repeat(55)));
        }
    }

    let corpus: Vec<(&str, Vec<u8>)> = vec![
        ("empty.rs", b"".to_vec()),
        ("one.rs", b"x".to_vec()),
        ("two.rs", b"fn".to_vec()),
        ("big.rs", big_chunked.into_bytes()),
        ("unicode.rs", "Kelvin\nſearch\nparſE_toKen\n".as_bytes().to_vec()),
        ("crlf.rs", b"alpha\r\nbeta_token\r\ngamma\r\n".to_vec()),
        ("live_only.rs", b"fn live_match() { let s = \"foo_baz\"; }\n".to_vec()),
    ];

    let mut entries = Vec::new();
    for (i, (path, bytes)) in corpus.iter().enumerate() {
        let (id, data) = make_blob(bytes);
        if i < 5 {
            index.index_blobs_parallel(vec![(id, data)]);
        } else {
            index.index_blob(id, data); // stays in live table
        }
        entries.push(((*path).to_owned(), id, bytes.len()));
    }

    let wt = WorktreeView::from_entries("/repo", entries);
    let wt_snap = wt.snapshot();
    let idx_snap = index.snapshot();
    let cancel = AtomicBool::new(false);

    let test_queries: Vec<(&str, Vec<String>, SearchFlags)> = vec![
        ("parse_token", vec![], SearchFlags { case_insensitive: true, ..Default::default() }),
        ("kelvin", vec![], SearchFlags { case_insensitive: true, ..Default::default() }),
        ("search", vec![], SearchFlags { case_insensitive: true, ..Default::default() }),
        ("fn", vec![], SearchFlags::default()),
        ("foo_(bar|baz)", vec![], SearchFlags::default()),
        (r"\Astart_anchor_line_\d+", vec![], SearchFlags::default()),
        (r"beta_token\r$", vec![], SearchFlags::default()),
        ("beta_token$", vec![], SearchFlags::default()),
        ("", vec!["kelvin".into(), "live_match".into()], SearchFlags { case_insensitive: true, ..Default::default() }),
        ("alpha", vec!["gamma".into()], SearchFlags { fixed_strings: true, ..Default::default() }),
        ("", vec![], SearchFlags::default()), // empty pattern matches all lines of non-empty files!
    ];

    for (pat, extra, flags) in &test_queries {
        let plan = plan_query(pat, extra, flags).unwrap();

        // Brute-force reference over raw corpus lines!
        let mut expected: Vec<(String, u32, String)> = Vec::new();
        for (path, bytes) in &corpus {
            if bytes.is_empty() {
                continue;
            }
            let mut line_no = 1u32;
            let mut start = 0usize;
            for (pos, &b) in bytes.iter().enumerate() {
                if b == b'\n' {
                    let line = &bytes[start..pos];
                    if plan.is_line_match(line) {
                        expected.push((
                            (*path).to_owned(),
                            line_no,
                            String::from_utf8_lossy(line).into_owned(),
                        ));
                    }
                    start = pos + 1;
                    line_no += 1;
                }
            }
            if start < bytes.len() {
                let line = &bytes[start..];
                if plan.is_line_match(line) {
                    expected.push((
                        (*path).to_owned(),
                        line_no,
                        String::from_utf8_lossy(line).into_owned(),
                    ));
                }
            }
        }
        expected.sort();

        // Indexed search results!
        let mut actual: Vec<(String, u32, String)> = Vec::new();
        search_streaming(&idx_snap, &wt_snap, pat, extra, flags, &cancel, |ev| {
            if let SearchEvent::MatchLine {
                path,
                line_number,
                line,
                ..
            } = ev
            {
                actual.push((path, line_number, line));
            }
            ControlFlow::Continue(())
        })
        .unwrap();
        actual.sort();

        assert_eq!(
            actual, expected,
            "mismatch for pat={pat:?} extra={extra:?} flags={flags:?}"
        );
    }
}

#[test]
fn duplicate_blobs_in_same_worktree_and_grace_period_revival() {
    let index = TrigramIndex::new();
    let (id, data) = make_blob(b"pub fn duplicated_blob() {}\n");
    index.index_blob(id, Arc::clone(&data));

    let mut wt = WorktreeView::from_entries(
        "/repo",
        vec![
            ("src/a.rs".into(), id, data.len()),
            ("src/b.rs".into(), id, data.len()),
        ],
    );
    index.attach_worktree(&wt);
    assert_eq!(index.blob_ref_count(&id), 2);

    // Both paths appear in streaming search AND top-K!
    let cancel = AtomicBool::new(false);
    let mut paths = Vec::new();
    index
        .search_streaming(
            &wt.snapshot(),
            "duplicated_blob",
            &[],
            &SearchFlags {
                files_with_matches: true,
                ..Default::default()
            },
            &cancel,
            |ev| {
                if let SearchEvent::MatchFile { path, .. } = ev {
                    paths.push(path);
                }
                ControlFlow::Continue(())
            },
        )
        .unwrap();
    assert_eq!(paths, vec!["src/a.rs", "src/b.rs"]);

    // Removing `src/a.rs` drops refcount to 1, NOT 0 -> GC does NOT reclaim!
    index.apply_worktree_deltas(&mut wt, &[PathDelta::remove("src/a.rs")]);
    assert_eq!(index.blob_ref_count(&id), 1);
    let gc1 = index.gc_unreferenced(Duration::ZERO);
    assert_eq!(gc1.reclaimed_blobs, 0);

    // Removing `src/b.rs` drops refcount to 0 -> grace period starts.
    let t0 = Instant::now();
    index.apply_worktree_deltas(&mut wt, &[PathDelta::remove("src/b.rs")]);
    assert_eq!(index.blob_ref_count(&id), 0);

    // Re-attaching BEFORE grace expires revives the blob cleanly!
    index.apply_worktree_deltas(&mut wt, &[PathDelta::upsert("src/c.rs", id, data.len())]);
    assert_eq!(index.blob_ref_count(&id), 1);
    let gc2 = index.gc_unreferenced_at(Duration::from_secs(30), t0 + Duration::from_secs(120));
    assert_eq!(gc2.reclaimed_blobs, 0);
    assert!(index.contains_blob(&id));
}

#[test]
fn glob_and_type_filter_rg_semantics() {
    // `src/*.rs` must NOT match nested `src/sub/a.rs`, whereas `src/**/*.rs` MUST!
    let f1 = FileFilter::from_flags(&SearchFlags {
        globs: vec!["src/*.rs".into()],
        ..Default::default()
    })
    .unwrap();
    assert!(f1.matches("src/lib.rs"));
    assert!(!f1.matches("src/sub/lib.rs"));

    let f2 = FileFilter::from_flags(&SearchFlags {
        globs: vec!["src/**/*.rs".into()],
        ..Default::default()
    })
    .unwrap();
    assert!(f2.matches("src/lib.rs"));
    assert!(f2.matches("src/sub/lib.rs"));

    // `!tests/` excludes `tests/...` at top-level AND nested depth.
    let f3 = FileFilter::from_flags(&SearchFlags {
        globs: vec!["!tests/".into()],
        ..Default::default()
    })
    .unwrap();
    assert!(!f3.matches("tests/foo.rs"));
    assert!(!f3.matches("crates/a/tests/bar.rs"));
    assert!(f3.matches("src/tests_helper.rs"));

    // Last matching glob wins (`!*.rs` followed by `lib.rs`).
    let f4 = FileFilter::from_flags(&SearchFlags {
        globs: vec!["!*.rs".into(), "lib.rs".into()],
        ..Default::default()
    })
    .unwrap();
    assert!(f4.matches("src/lib.rs"));
    assert!(!f4.matches("src/main.rs"));

    // `-T md` excludes markdown files.
    let f5 = FileFilter::from_flags(&SearchFlags {
        types_not: vec!["md".into()],
        ..Default::default()
    })
    .unwrap();
    assert!(!f5.matches("README.md"));
    assert!(f5.matches("src/lib.rs"));

    // Ancestor directory pruning matching real `rg` (`ignore::overrides`):
    // 1. `-g '*.rs' -g '!*test*'` excludes BOTH `tests/integration_smoke.rs` (dir `tests`
    //    matches `*test*`) AND `src/test_util.rs` (basename matches `*test*`)!
    let f6 = FileFilter::from_flags(&SearchFlags {
        globs: vec!["*.rs".into(), "!*test*".into()],
        ..Default::default()
    })
    .unwrap();
    assert!(f6.matches("src/engine.rs"));
    assert!(!f6.matches("tests/integration_smoke.rs"));
    assert!(!f6.matches("a/tests/sub.rs"));
    assert!(!f6.matches("src/test_util.rs"));

    // 2. `-g '!tests' -g '*.rs'` prunes ancestor dir `tests` even though `*.rs` comes later!
    let f7 = FileFilter::from_flags(&SearchFlags {
        globs: vec!["!tests".into(), "*.rs".into()],
        ..Default::default()
    })
    .unwrap();
    assert!(f7.matches("src/engine.rs"));
    assert!(f7.matches("src/test_util.rs"));
    assert!(!f7.matches("tests/integration_smoke.rs"));
    assert!(!f7.matches("a/tests/sub.rs"));

    // 3. Re-whitelisting dir (`-g '!tests' -g 'tests' -g '*.rs'`) allows descending again!
    let f8 = FileFilter::from_flags(&SearchFlags {
        globs: vec!["!tests".into(), "tests".into(), "*.rs".into()],
        ..Default::default()
    })
    .unwrap();
    assert!(f8.matches("tests/integration_smoke.rs"));
    assert!(f8.matches("a/tests/sub.rs"));

    // 4. Anchored `!/tests` excludes top-level `tests/...` but NOT nested `a/tests/...`.
    let f9 = FileFilter::from_flags(&SearchFlags {
        globs: vec!["!/tests".into()],
        ..Default::default()
    })
    .unwrap();
    assert!(!f9.matches("tests/integration_smoke.rs"));
    assert!(f9.matches("a/tests/sub.rs"));
    assert!(f9.matches("src/engine.rs"));

    // 5. `!a/tests` excludes `a/tests/...` but NOT top-level `tests/...`.
    let f10 = FileFilter::from_flags(&SearchFlags {
        globs: vec!["!a/tests".into()],
        ..Default::default()
    })
    .unwrap();
    assert!(!f10.matches("a/tests/sub.rs"));
    assert!(f10.matches("tests/integration_smoke.rs"));
}

#[test]
fn worktree_cow_delta_updates_are_fast_even_with_active_snapshots() {
    let entries: Vec<(String, BlobId, usize)> = (0..5_000)
        .map(|i| {
            let mut b = [0u8; 20];
            b[0..4].copy_from_slice(&(i as u32).to_le_bytes());
            (format!("crates/pkg_{}/src/file_{i}.rs", i % 50), BlobId(b), 1024)
        })
        .collect();
    let mut wt = WorktreeView::from_entries("/repo", entries);
    let snap = wt.snapshot();
    assert_eq!(snap.len(), 5_000);

    let new_blob = BlobId::hash_git_blob(b"updated content\n");
    let start = Instant::now();
    for i in 0..100 {
        wt.apply_deltas(&[PathDelta::upsert(
            format!("crates/pkg_{}/src/file_{i}.rs", i % 50),
            new_blob,
            16,
        )]);
    }
    let elapsed = start.elapsed();
    // Even in debug mode, 100 sharded CoW edits with an active snapshot take just a few ms.
    assert!(
        elapsed < Duration::from_secs(2),
        "CoW delta updates unexpectedly slow: {elapsed:?}"
    );
    assert_eq!(wt.len(), 5_000);
    assert_eq!(wt.generation(), 101);
    assert_eq!(snap.generation(), 1);
}

#[test]
fn empty_index_save_and_load_roundtrip() {
    let tmp = tempfile::tempdir().unwrap();
    let idx = TrigramIndex::new();
    idx.save(tmp.path()).unwrap();
    let loaded = TrigramIndex::load(tmp.path()).unwrap();
    assert_eq!(loaded.stats().unique_blobs, 0);
    assert_eq!(loaded.stats().total_chunks, 0);
}
