use std::fs;
use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};

use ferret_tests::{
    assert_rg_differential, check_rg_differential, run_git, write_repo_file, DiffMode, TestEnv,
};
use tempfile::TempDir;

/// `(label, args, mode, optional piped stdin)` for cases that must exec real `rg`.
type BypassCase<'a> = (&'a str, Vec<&'a str>, DiffMode, Option<&'a [u8]>);

/// Builds a rich, realistic multi-language git repository covering Rust, Python,
/// TypeScript/TSX, Go, C/C++, nested directories, `.gitignore`, binary files,
/// hidden files, Unicode Kelvin sign (`K`) & long s (`ſ`), escaped quotes,
/// regex metacharacters, >24 KiB multi-chunk file, tracked + dirty + untracked files.
fn create_multi_language_fixture() -> TempDir {
    let dir = tempfile::Builder::new()
        .prefix("frt-diff-")
        .tempdir_in("/tmp")
        .expect("create fixture tempdir");
    let root = dir.path();

    run_git(root, &["init"]);

    // .gitignore excluding ignored_dir/, *.log, build_out/
    write_repo_file(
        root,
        ".gitignore",
        "ignored_dir/\n*.log\nbuild_out/\n",
    );

    // --- Rust files ---
    write_repo_file(
        root,
        "src/engine.rs",
        r#"//! Core search engine module.
pub const MAGIC_PORT: u16 = 8443;
pub const FLAG_LITERAL: &str = "-flag_lit";

pub struct SearchEngine {
    pub workers: usize,
    pub label: String,
}

impl SearchEngine {
    pub fn new(workers: usize) -> Self {
        Self {
            workers,
            label: "alpha_needle".to_string(),
        }
    }

    pub fn dispatch_task(&self, token: &str) -> bool {
        let tokenizer = format!("sub_token:{token}");
        let escaped = "\"escaped_quote\" and 'single\'quote' and path\\to\\file";
        let meta = "a+b*c?d[0](x) and foo.bar(1)";
        println!("{tokenizer} {escaped} {meta}");
        self.workers > 0
    }

    pub async fn dispatch_async(&self) -> usize {
        let k_val = 42; // k=42
        let _ = "alpha_needle in async dispatch";
        k_val + self.workers
    }
}

pub fn query_handler(code: u32) -> u32 {
    // gamma_needle inside rust handler
    if code == 12345 {
        return 9999;
    }
    code + 1
}
"#,
    );

    write_repo_file(
        root,
        "src/parser.rs",
        r#"pub fn parse_handler(input: &str) -> Result<Vec<String>, String> {
    if input.is_empty() {
        return Err("empty input".into());
    }
    let items: Vec<String> = input
        .split("::")
        .map(|part| part.trim().to_string())
        .collect();
    // beta_needle and foo_baz_qux seam test
    let _seam = "bar_baz_quux";
    Ok(items)
}

pub fn dispatch(name: &str) -> bool {
    name == "token" || name == "TOKEN" || name == "Token"
}
"#,
    );

    write_repo_file(
        root,
        "src/unicode_cases.rs",
        concat!(
            "// Unicode Kelvin sign U+212A (\u{212A}) and long s U+017F (\u{017F})\n",
            "pub const KELVIN_SIGN: &str = \"\u{212A}elvin_scale\";\n",
            "pub const KELVIN_ASCII: &str = \"kelvin_temp\";\n",
            "pub const KELVIN_UPPER: &str = \"KelvinScale\";\n",
            "pub const KELVIN_SHORT: &str = \"k=100 \u{212A}=273\";\n",
            "pub const LONG_S_SEARCH: &str = \"\u{017F}earch_token\";\n",
            "pub const ASCII_SEARCH: &str = \"search_index\";\n",
            "pub const LONG_S_FAST: &str = \"fa\u{017F}t_path\";\n",
            "pub const LONG_S_SA: &str = \"\u{017F}a_sample\";\n",
            "pub const UTF8_MISC: &str = \"caf\u{00E9} na\u{00EF}ve \u{03BB}_expr \u{691C}\u{7D22}\u{30A8}\u{30F3}\u{30B8}\u{30F3}\";\n",
        ),
    );

    write_repo_file(
        root,
        "src/deep/nested/worker.rs",
        r#"pub fn nested_handler(id: usize) -> String {
    let token = format!("worker-{id}");
    // alpha_needle in deep nested module
    let _ = "foo_baz_quux";
    format!("{token}::ready")
}

pub fn deep_dispatch_task() -> i32 {
    4096
}
"#,
    );

    write_repo_file(
        root,
        "src/context_edges.rs",
        // Match on line 1, two adjacent/overlapping matches, a distant hunk, and match on last line.
        "CTX_MARKER line 1 at top of file\n\
         line 2 quiet\n\
         line 3 quiet\n\
         line 4 quiet\n\
         line 5 quiet\n\
         line 6 quiet\n\
         line 7 CTX_MARKER middle one\n\
         line 8 between overlapping\n\
         line 9 CTX_MARKER middle two\n\
         line 10 quiet\n\
         line 11 quiet\n\
         line 12 quiet\n\
         line 13 quiet\n\
         line 14 quiet\n\
         line 15 quiet\n\
         line 16 CTX_MARKER far apart hunk\n\
         line 17 quiet\n\
         line 18 quiet\n\
         line 19 quiet\n\
         line 20 quiet\n\
         line 21 quiet\n\
         line 22 CTX_MARKER last line at eof\n",
    );

    // Large >28 KiB file spanning 4+ 8 KiB chunks with markers near chunk boundaries!
    {
        let mut large = String::with_capacity(32 * 1024);
        for i in 1..=500 {
            if i == 10 || i == 140 || i == 141 || i == 280 || i == 420 || i == 495 {
                large.push_str(&format!(
                    "pub fn chunk_probe_{i:03}() {{ let _m = \"CHUNK_BOUNDARY_NEEDLE_{i:03}\"; let _ = \"alpha_needle\"; }}\n"
                ));
            } else {
                large.push_str(&format!(
                    "// filler line {i:03}: padding text to push bytes well past the 8192-byte chunk split boundary.\n"
                ));
            }
        }
        write_repo_file(root, "src/large_chunks.rs", large);
    }

    write_repo_file(
        root,
        "tests/integration_smoke.rs",
        r#"#[test]
fn smoke_test_alpha() {
    let s = "alpha_needle";
    let token = "smoke";
    assert_eq!(s.len(), 12);
    assert!(!token.is_empty());
}
"#,
    );

    // --- Python files ---
    write_repo_file(
        root,
        "py/scheduler.py",
        r#"from typing import List

class TaskScheduler:
    """Runs queued tasks for alpha_needle and beta_needle."""
    def __init__(self, concurrency: int = 4) -> None:
        self.concurrency = concurrency
        self.flag = "-flag_lit"

    def dispatch_task(self, token: str) -> str:
        # Escaped quotes and literal metachars
        sample = "\"escaped_quote\" a+b*c?d[0](x)"
        return f"{token}:{self.concurrency}:{sample}"

def run_handler(jobs: List[str]) -> int:
    # Port 54321 and café
    return len(jobs)
"#,
    );

    write_repo_file(
        root,
        "py/models/config.py",
        r#"DEFAULT_TIMEOUT = 1500
RETRY_TOKEN = "token"
TOKENIZER_NAME = "sub_token_fast"
SEAM_TOKEN = "bar_baz_qux"
"#,
    );

    write_repo_file(
        root,
        "py/utils/strings.py",
        "KELVIN_PY = \"\u{212A}elvin_py\"\n\
         SEARCH_PY = \"\u{017F}earch_py\"\n\
         LITERAL_DOT = \"foo.bar(1)\"\n\
         GAMMA_PY = \"gamma_needle\"\n",
    );

    // --- TypeScript / TSX files ---
    write_repo_file(
        root,
        "web/src/components/SearchBar.tsx",
        r#"import React from "react";

export interface SearchProps {
  query: string;
  onDispatch: (token: string) => void;
}

export function SearchBar({ query, onDispatch }: SearchProps) {
  const placeholder = "Search alpha_needle or beta_needle...";
  return (
    <input
      value={query}
      placeholder={placeholder}
      onChange={(e) => onDispatch(e.target.value)}
    />
  );
}
"#,
    );

    write_repo_file(
        root,
        "web/src/api/client.ts",
        r#"export async function dispatch_task(endpoint: string, token: string): Promise<number> {
  const url = `${endpoint}/v1/search?q=gamma_needle`;
  console.log("foo.bar(1)", url, token);
  return 200;
}

export const VERSION_CODE = 20260;
"#,
    );

    write_repo_file(
        root,
        "web/src/types/schema.ts",
        r#"export type IndexStatus = {
  ready: boolean;
  blobs: number;
  label: "alpha_needle" | "beta_needle";
};
"#,
    );

    // --- Go files ---
    write_repo_file(
        root,
        "go/cmd/server/main.go",
        r#"package main

import "fmt"

func dispatch_task(token string) string {
	return fmt.Sprintf("go:%s:alpha_needle", token)
}

func main() {
	fmt.Println(dispatch_task("token"))
	fmt.Println("CHUNK_BOUNDARY_NEEDLE_GO")
}
"#,
    );

    write_repo_file(
        root,
        "go/pkg/router/router.go",
        r#"package router

type Route struct {
	Path    string
	Handler string
}

func RegisterHandler(r Route) bool {
	// gamma_needle in go router
	return r.Path != "" && r.Handler != "sub_token"
}
"#,
    );

    // --- C / C++ files ---
    write_repo_file(
        root,
        "native/hash.h",
        r#"#ifndef FERRET_HASH_H
#define FERRET_HASH_H
#include <stddef.h>
#include <stdint.h>

uint64_t hash_buffer(const uint8_t *data, size_t len);
#endif
"#,
    );

    write_repo_file(
        root,
        "native/hash.c",
        r#"#include "hash.h"

uint64_t hash_buffer(const uint8_t *data, size_t len) {
    /* beta_needle in C implementation */
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)data[i];
        h *= 1099511628211ULL;
    }
    return h;
}
"#,
    );

    write_repo_file(
        root,
        "native/vector.cpp",
        r#"#include <vector>
#include <string>

struct FastVec {
    std::vector<int> items;
    std::string tag = "gamma_needle";

    int dispatch_task(int token) const {
        return items.empty() ? token : items[0];
    }
};
"#,
    );

    // --- Docs & config ---
    write_repo_file(
        root,
        "README.md",
        r#"# Ferret Differential Fixture

Contains `alpha_needle`, `beta_needle`, `gamma_needle`, and `token`.
Also mentions `"escaped_quote"` and `a+b*c?d[0](x)`.
"#,
    );

    write_repo_file(
        root,
        "docs/architecture.md",
        r#"# Architecture Notes

Multi-worktree indexing for `alpha_needle` and `CTX_MARKER` references.
Line two of architecture.
Line three with `CTX_MARKER` second hit in docs.
"#,
    );

    write_repo_file(
        root,
        "config/settings.json",
        "{\n  \"mode\": \"fast\",\n  \"needle\": \"alpha_needle\",\n  \"port\": 8443\n}\n",
    );

    write_repo_file(
        root,
        "config/flags.toml",
        "[search]\nliteral = \"-flag_lit\"\ntoken = \"token\"\n",
    );

    // --- Tiny leaf directory (2 files, for explicit tiny-dir bypass check) ---
    write_repo_file(
        root,
        "tiny_leaf/one.txt",
        "tiny_leaf alpha_needle line one\n",
    );
    write_repo_file(
        root,
        "tiny_leaf/two.txt",
        "tiny_leaf beta_needle line two\n",
    );

    // --- Hidden files (excluded unless `--hidden`) ---
    write_repo_file(
        root,
        ".hidden_cfg/secret.rs",
        "pub const HIDDEN_SECRET: &str = \"hidden_only_needle alpha_needle\";\n",
    );
    write_repo_file(
        root,
        ".env.example",
        "SECRET_TOKEN=hidden_only_needle\n",
    );

    // --- Binary files containing NUL bytes AND search needles (must be skipped like real rg!) ---
    write_repo_file(
        root,
        "assets/blob.bin",
        b"\x00\x01\x02alpha_needle\x00beta_needle\x00token\x00\xff\xfe",
    );
    write_repo_file(
        root,
        "assets/image.png",
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRalpha_needle\x00gamma_needle\x00",
    );

    // Commit everything so far (tracked files + .gitignore + binary + hidden).
    run_git(root, &["add", "-A"]);
    run_git(root, &["commit", "-m", "Initial multi-language fixture"]);

    // --- Ignored files (created AFTER commit so git never tracks them; must match .gitignore) ---
    write_repo_file(
        root,
        "ignored_dir/skip_me.rs",
        "pub const IGNORED: &str = \"ignored_only_needle alpha_needle\";\n",
    );
    write_repo_file(
        root,
        "debug.log",
        "2026-12-17 INFO ignored_only_needle alpha_needle token\n",
    );
    write_repo_file(
        root,
        "build_out/artifact.txt",
        "generated artifact alpha_needle ignored_only_needle\n",
    );

    // --- CRLF file and no-trailing-newline file (classic cross-platform edge cases) ---
    write_repo_file(
        root,
        "src/crlf_file.rs",
        "pub fn crlf_first() {\r\n    let x = \"crlf_needle\";\r\n    let y = \"alpha_needle\";\r\n}\r\n",
    );
    write_repo_file(
        root,
        "src/no_trailing_nl.rs",
        "pub fn eof_no_nl() {\n    let s = \"no_trailing_nl_needle\";\n}",
    );

    // --- Untracked non-ignored file (must be indexed and searched just like real rg!) ---
    write_repo_file(
        root,
        "src/untracked_live.rs",
        "pub fn untracked_fn() -> &'static str {\n    \"untracked_needle alpha_needle\"\n}\n",
    );

    // --- Uncommitted edit to a tracked file (dirty tracked blob) ---
    let mut flags_toml = fs::read_to_string(root.join("config/flags.toml")).unwrap();
    flags_toml.push_str("dirty_edit = \"dirty_tracked_needle\"\n");
    write_repo_file(root, "config/flags.toml", flags_toml);

    dir
}

#[test]
fn differential_55_plus_rg_commands_against_real_rg() {
    let fixture = create_multi_language_fixture();
    let repo = fixture.path();

    let mut env = TestEnv::new();
    let reg = env.index_worktree(repo);
    assert!(
        reg.total_files >= 20,
        "expected >=20 indexed files in fixture, got {}",
        reg.total_files
    );

    // Each entry: (label, args, DiffMode)
    // ALL of these MUST execute through `ferretd` (verified via fail_rg_sentinel!).
    let daemon_cases: Vec<(&str, Vec<&str>, DiffMode)> = vec![
        // --- Basic literal & line number flags ---
        ("01_basic_literal", vec!["alpha_needle"], DiffMode::Standard),
        ("02_explicit_line_number", vec!["-n", "alpha_needle"], DiffMode::Standard),
        ("03_long_line_number", vec!["--line-number", "beta_needle"], DiffMode::Standard),
        ("04_no_line_number", vec!["-N", "alpha_needle"], DiffMode::Standard),
        ("05_long_no_line_number", vec!["--no-line-number", "gamma_needle"], DiffMode::Standard),
        ("06_untracked_file_hit", vec!["untracked_needle"], DiffMode::Standard),
        ("07_dirty_tracked_hit", vec!["dirty_tracked_needle"], DiffMode::Standard),

        // --- Files with matches (-l) and counts (-c) ---
        ("08_files_with_matches", vec!["-l", "alpha_needle"], DiffMode::FilesOnly),
        ("09_files_with_matches_regex", vec!["-l", "alpha_needle|beta_needle"], DiffMode::FilesOnly),
        ("10_count_only", vec!["-c", "alpha_needle"], DiffMode::Counts),
        ("11_count_only_ci", vec!["-c", "-i", "token"], DiffMode::Counts),
        ("12_count_with_max_count", vec!["-c", "-m", "1", "alpha_needle"], DiffMode::Counts),

        // --- Case sensitivity (-i, -S, -s) + Unicode Kelvin (K) & long s (ſ) ---
        ("13_ignore_case_ascii", vec!["-i", "TOKEN"], DiffMode::Standard),
        ("14_ignore_case_kelvin_ascii_query", vec!["-i", "kelvin"], DiffMode::Standard),
        ("15_ignore_case_kelvin_unicode_query", vec!["-i", "\u{212A}elvin"], DiffMode::Standard),
        ("16_ignore_case_long_s_ascii_query", vec!["-i", "search_"], DiffMode::Standard),
        ("17_ignore_case_long_s_fast", vec!["-i", "fast_path"], DiffMode::Standard),
        ("18_ignore_case_long_s_unicode_query", vec!["-i", "\u{017F}earch"], DiffMode::Standard),
        ("19_smart_case_lower_is_ci", vec!["-S", "kelvin"], DiffMode::Standard),
        ("20_smart_case_upper_is_cs", vec!["-S", "KelvinScale"], DiffMode::Standard),
        ("21_case_sensitive_overrides_ci", vec!["-i", "-s", "TOKEN"], DiffMode::Standard),
        ("22_case_sensitive_overrides_smart", vec!["-S", "-s", "token"], DiffMode::Standard),

        // --- Fixed strings (-F) & escaped quotes / metachars ---
        ("23_fixed_metachars", vec!["-F", "a+b*c?d[0](x)"], DiffMode::Standard),
        ("24_fixed_escaped_quote", vec!["-F", "\\\"escaped_quote\\\""], DiffMode::Standard),
        ("25_fixed_dot_parens", vec!["-F", "foo.bar(1)"], DiffMode::Standard),
        ("26_fixed_case_insensitive", vec!["-F", "-i", "FOO.BAR(1)"], DiffMode::Standard),
        ("27_double_dash_hyphen_pattern", vec!["--", "-flag_lit"], DiffMode::Standard),

        // --- Word regexp (-w) ---
        ("28_word_regexp_token", vec!["-w", "token"], DiffMode::Standard),
        ("29_word_regexp_ci", vec!["-w", "-i", "token"], DiffMode::Standard),
        ("30_word_regexp_fixed", vec!["-w", "-F", "token"], DiffMode::Standard),

        // --- Multiple patterns (-e / --regexp) ---
        ("31_single_e", vec!["-e", "beta_needle"], DiffMode::Standard),
        ("32_multi_e_two", vec!["-e", "alpha_needle", "-e", "gamma_needle"], DiffMode::Standard),
        ("33_multi_e_with_hyphen", vec!["-e", "-flag_lit", "-e", "bar_baz_qux"], DiffMode::Standard),
        ("34_multi_e_fixed_ci", vec!["-F", "-i", "-e", "ALPHA_NEEDLE", "-e", "GAMMA_NEEDLE"], DiffMode::Standard),

        // --- Globs (-g / --glob) ---
        ("35_glob_rs_only", vec!["-g", "*.rs", "alpha_needle"], DiffMode::Standard),
        ("36_glob_exclude_md", vec!["-g", "!*.md", "alpha_needle"], DiffMode::Standard),
        ("37_glob_combo_pos_neg", vec!["-g", "*.rs", "-g", "!*test*", "alpha_needle"], DiffMode::Standard),
        ("37b_glob_neg_dir_before_pos", vec!["-g", "!tests", "-g", "*.rs", "alpha_needle"], DiffMode::Standard),
        ("38_glob_subdir_star", vec!["-g", "src/**", "alpha_needle"], DiffMode::Standard),
        ("39_glob_ts_and_tsx", vec!["-g", "*.ts", "-g", "*.tsx", "dispatch_task"], DiffMode::Standard),

        // --- File types (-t / -T) ---
        ("40_type_rust", vec!["-t", "rust", "dispatch_task"], DiffMode::Standard),
        ("41_type_py", vec!["-t", "py", "dispatch_task"], DiffMode::Standard),
        ("42_type_ts", vec!["-t", "ts", "dispatch_task"], DiffMode::Standard),
        ("43_type_go", vec!["-t", "go", "dispatch_task"], DiffMode::Standard),
        ("44_type_c", vec!["-t", "c", "hash_buffer"], DiffMode::Standard),
        ("45_type_cpp", vec!["-t", "cpp", "dispatch_task"], DiffMode::Standard),
        ("46_type_multi", vec!["-t", "rust", "-t", "py", "alpha_needle"], DiffMode::Standard),
        ("47_type_not_rust", vec!["-T", "rust", "alpha_needle"], DiffMode::Standard),
        ("48_type_not_md", vec!["-T", "md", "alpha_needle"], DiffMode::Standard),

        // --- Context lines (-A, -B, -C) including chunk boundaries & line 1 / EOF ---
        ("49_context_after_2", vec!["-A", "2", "CTX_MARKER"], DiffMode::Context),
        ("50_context_before_2", vec!["-B", "2", "CTX_MARKER"], DiffMode::Context),
        ("51_context_both_2", vec!["-C", "2", "CTX_MARKER"], DiffMode::Context),
        ("52_context_asymmetric", vec!["-B", "1", "-A", "3", "CTX_MARKER"], DiffMode::Context),
        ("53_context_cross_8k_chunks", vec!["-C", "2", "CHUNK_BOUNDARY_NEEDLE_"], DiffMode::Context),

        // --- Max count (-m) ---
        ("54_max_count_1", vec!["-m", "1", "CTX_MARKER"], DiffMode::Standard),
        ("55_max_count_2", vec!["-m", "2", "CTX_MARKER"], DiffMode::Standard),
        ("56_max_count_1_with_after_ctx", vec!["-m", "1", "-A", "1", "CTX_MARKER"], DiffMode::Context),

        // --- Path prefixes ---
        ("57_path_prefix_src", vec!["alpha_needle", "src"], DiffMode::Standard),
        ("58_path_prefix_dot_slash", vec!["alpha_needle", "./src"], DiffMode::Standard),
        ("59_path_prefix_trailing_slash", vec!["alpha_needle", "src/"], DiffMode::Standard),
        ("60_path_prefix_deep", vec!["nested_handler", "src/deep"], DiffMode::Standard),
        ("61_path_prefix_multi", vec!["dispatch_task", "src", "py", "go"], DiffMode::Standard),

        // --- Regex patterns (alternations, classes, quantifiers, anchors, seams, UTF-8) ---
        ("62_regex_alternation", vec!["alpha_needle|beta_needle|gamma_needle"], DiffMode::Standard),
        ("63_regex_handler_class", vec![r"fn\s+[a-z]+_handler"], DiffMode::Standard),
        ("64_regex_quantifier_digits", vec![r"\b[0-9]{4,5}\b"], DiffMode::Standard),
        ("65_regex_start_anchor", vec![r"^pub fn "], DiffMode::Standard),
        ("66_regex_end_anchor", vec![r";$"], DiffMode::Standard),
        ("67_regex_optional_async", vec![r"(async\s+)?fn\s+dispatch"], DiffMode::Standard),
        ("68_regex_seam_trigram", vec![r"(foo|bar)_baz_(qux|quux)"], DiffMode::Standard),
        ("69_regex_utf8_cjk_accent", vec!["caf\u{00E9}|\u{691C}\u{7D22}"], DiffMode::Standard),
        ("70_regex_struct_brace", vec![r"struct\s+\w+.*\{"], DiffMode::Standard),

        // --- Short 2-char & 1-char queries ---
        ("71_short_2char_arrow", vec!["--", "->"], DiffMode::Standard),
        ("72_short_2char_colons", vec!["::"], DiffMode::Standard),
        ("73_short_2char_ci_kelvin", vec!["-i", "k="], DiffMode::Standard),
        ("74_short_2char_ci_long_s", vec!["-i", "sa_"], DiffMode::Standard),
        ("75_short_1char_ci_kelvin", vec!["-i", "\u{212A}"], DiffMode::Standard),

        // --- Hidden, heading, filename flags, color ---
        ("76_hidden_excluded_by_default", vec!["hidden_only_needle"], DiffMode::Standard),
        ("77_hidden_included", vec!["--hidden", "hidden_only_needle"], DiffMode::Standard),
        ("78_no_filename", vec!["-I", "gamma_needle"], DiffMode::UnprefixedLines),
        ("79_heading_mode", vec!["--heading", "gamma_needle"], DiffMode::Heading),
        ("80_color_never_no_heading", vec!["--color", "never", "--no-heading", "beta_needle"], DiffMode::Standard),

        // --- Zero-match exit code 1 (also verifies .gitignore & binary skip!) ---
        ("81_zero_match_plain", vec!["this_pattern_matches_nothing_xyz"], DiffMode::Standard),
        ("82_zero_match_ignored_only", vec!["ignored_only_needle"], DiffMode::Standard),
        ("83_zero_match_files_only", vec!["-l", "no_such_token_999"], DiffMode::FilesOnly),
        ("84_zero_match_count_only", vec!["-c", "no_such_token_999"], DiffMode::Counts),
        ("85_zero_match_type_filter", vec!["-t", "go", "kelvin_temp"], DiffMode::Standard),

        // --- Invalid regex exit code 2 ---
        ("86_invalid_regex_bracket", vec!["[unclosed_bracket"], DiffMode::Standard),
        ("87_invalid_regex_paren", vec!["(unclosed_group"], DiffMode::Standard),
        ("88_invalid_regex_repeat", vec!["*dangling_star"], DiffMode::Standard),

        // --- Clustered short flags, attached values, precedence, CRLF, no-trailing-NL, inline (?i) ---
        ("89_clustered_ni", vec!["-ni", "kelvin"], DiffMode::Standard),
        ("90_clustered_il", vec!["-il", "token"], DiffMode::FilesOnly),
        ("91_clustered_ic", vec!["-ic", "token"], DiffMode::Counts),
        ("92_clustered_nw", vec!["-nw", "token"], DiffMode::Standard),
        ("93_attached_C2", vec!["-C2", "CTX_MARKER"], DiffMode::Context),
        ("94_attached_m1_tpy", vec!["-m1", "-tpy", "token"], DiffMode::Standard),
        ("95_flag_override_n_then_N", vec!["-n", "-N", "alpha_needle"], DiffMode::Standard),
        ("96_flag_override_N_then_n", vec!["-N", "-n", "alpha_needle"], DiffMode::Standard),
        ("97_inline_ci_regex", vec!["(?i)kelvin_scale"], DiffMode::Standard),
        ("98_crlf_literal", vec!["-n", "crlf_needle"], DiffMode::Standard),
        ("99_crlf_end_anchor", vec!["-n", r"crlf_needle.;$"], DiffMode::Standard),
        ("100_crlf_context", vec!["-n", "-C", "1", "crlf_needle"], DiffMode::Context),
        ("101_no_trailing_nl", vec!["-n", "no_trailing_nl_needle"], DiffMode::Standard),
        ("102_no_trailing_nl_eof_ctx", vec!["-n", "-A", "2", "no_trailing_nl_needle"], DiffMode::Context),
    ];

    let mut failures: Vec<String> = Vec::new();
    let mut total_cases = 0usize;

    for (label, args, mode) in &daemon_cases {
        total_cases += 1;
        if let Err(err) = check_rg_differential(&env, repo, args, *mode, false, None) {
            failures.push(format!("=== FAIL [daemon:{label}] ===\n{err}"));
        }
    }

    // --- Subdirectory CWD tests (all served by daemon!) ---
    let sub_src = repo.join("src");
    let sub_cases: Vec<(&str, Vec<&str>, DiffMode)> = vec![
        ("sub_cwd_no_path", vec!["alpha_needle"], DiffMode::Standard),
        ("sub_cwd_dot", vec!["alpha_needle", "."], DiffMode::Standard),
        ("sub_cwd_nested", vec!["nested_handler", "deep"], DiffMode::Standard),
        ("sub_cwd_parent_sibling", vec!["dispatch_task", "../py"], DiffMode::Standard),
    ];
    for (label, args, mode) in &sub_cases {
        total_cases += 1;
        if let Err(err) = check_rg_differential(&env, &sub_src, args, *mode, false, None) {
            failures.push(format!("=== FAIL [subdir:{label}] ===\n{err}"));
        }
    }

    // --- Explicit bypass cases (must exec real `/opt/homebrew/bin/rg` and match 100%) ---
    let bypass_cases: Vec<BypassCase<'_>> = vec![
        (
            "bypass_single_file",
            vec!["dispatch_task", "src/engine.rs"],
            DiffMode::UnprefixedLines,
            None,
        ),
        (
            "bypass_pcre2_lookahead",
            vec!["-P", r"dispatch(?=_task)"],
            DiffMode::Standard,
            None,
        ),
        (
            "bypass_invert_match",
            vec!["-v", "filler line", "src/context_edges.rs"],
            DiffMode::UnprefixedLines,
            None,
        ),
        (
            "bypass_only_matching",
            vec!["-o", r"[a-z]+_needle"],
            DiffMode::Standard,
            None,
        ),
        (
            "bypass_no_ignore",
            vec!["--no-ignore", "ignored_only_needle"],
            DiffMode::Standard,
            None,
        ),
        (
            "bypass_files_flag",
            vec!["--files", "py"],
            DiffMode::FilesOnly,
            None,
        ),
        (
            "bypass_piped_stdin",
            vec!["needle"],
            DiffMode::UnprefixedLines,
            Some(b"first needle line\nsecond quiet line\nthird needle line\n"),
        ),
    ];
    for (label, args, mode, stdin_data) in &bypass_cases {
        total_cases += 1;
        if let Err(err) = check_rg_differential(&env, repo, args, *mode, true, *stdin_data) {
            failures.push(format!("=== FAIL [bypass:{label}] ===\n{err}"));
        }
    }

    // Also verify default tiny-dir bypass actually triggers bypass (sentinel exit 99 when
    // FERRET_TINY_DIR_LIMIT is default=4 and FERRET_REAL_RG=fail_rg_sentinel) AND matches
    // real rg when FERRET_REAL_RG=real_rg!
    {
        total_cases += 1;
        let mut sentinel_cmd = env.cmd_ferret_rg_daemon_only();
        sentinel_cmd
            .env_remove("FERRET_TINY_DIR_LIMIT")
            .current_dir(repo)
            .args(["alpha_needle", "tiny_leaf"]);
        let out = sentinel_cmd.output().expect("run tiny_leaf with sentinel");
        if out.status.code() != Some(99) {
            failures.push(format!(
                "=== FAIL [bypass:tiny_leaf_sentinel] ===\nexpected exit 99, got {:?}",
                out.status.code()
            ));
        }
        if let Err(err) = check_rg_differential(
            &env,
            repo,
            &["alpha_needle", "tiny_leaf"],
            DiffMode::Standard,
            true,
            None,
        ) {
            failures.push(format!("=== FAIL [bypass:tiny_leaf_diff] ===\n{err}"));
        }
    }

    eprintln!(
        "Differential suite summary: {}/{} passed",
        total_cases - failures.len(),
        total_cases
    );
    if !failures.is_empty() {
        panic!(
            "{} of {} differential cases failed:\n\n{}",
            failures.len(),
            total_cases,
            failures.join("\n\n")
        );
    }
}

#[test]
fn ferret_rg_sigpipe_head_n_5_is_clean_and_daemon_stays_healthy() {
    let fixture = create_multi_language_fixture();
    let repo = fixture.path();

    let mut env = TestEnv::new();
    env.index_worktree(repo);

    // 1) Direct Rust pipe closed immediately after reading 5 lines (forces EPIPE on ferret-rg).
    let mut child = env
        .cmd_ferret_rg_daemon_only()
        .current_dir(repo)
        .args(["//"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn ferret-rg for SIGPIPE test");

    let stdout = child.stdout.take().unwrap();
    let mut reader = BufReader::new(stdout);
    let mut got_lines = Vec::new();
    for _ in 0..5 {
        let mut line = String::new();
        let n = reader.read_line(&mut line).expect("read line");
        assert!(n > 0, "expected >= 5 matching lines, got {}", got_lines.len());
        got_lines.push(line);
    }
    // Close reader immediately while ferret-rg + ferretd still have hundreds of lines to stream!
    drop(reader);

    let out = child.wait_with_output().expect("wait ferret-rg after EPIPE");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.is_empty(),
        "SIGPIPE/EPIPE produced unexpected stderr output:\n{stderr}"
    );
    assert_eq!(got_lines.len(), 5);

    // 2) Real shell pipeline `ferret-rg '//' | head -n 5` checking zero stderr and exact 5 lines.
    let shell_cmd = format!(
        "\"{}\" '//' | head -n 5",
        env.bins.ferret_rg.display()
    );
    let mut sh = Command::new("/bin/sh");
    env.apply_env(&mut sh);
    sh.env("FERRET_REAL_RG", &env.fail_rg_sentinel)
        .env("FERRET_NO_AUTOSTART", "1")
        .env("FERRET_TINY_DIR_LIMIT", "0")
        .current_dir(repo)
        .args(["-c", &shell_cmd])
        .stdin(Stdio::null());
    let sh_out = sh.output().expect("run shell pipeline with head -n 5");
    assert!(sh_out.status.success(), "shell pipeline failed: {:?}", sh_out.status);
    let sh_stdout = String::from_utf8_lossy(&sh_out.stdout);
    let sh_stderr = String::from_utf8_lossy(&sh_out.stderr);
    assert_eq!(
        sh_stdout.lines().count(),
        5,
        "expected exactly 5 lines from `| head -n 5`, got:\n{sh_stdout}"
    );
    assert!(
        sh_stderr.is_empty(),
        "`ferret-rg | head -n 5` emitted stderr (possible Rust broken-pipe panic):\n{sh_stderr}"
    );

    // 3) Verify daemon is completely healthy and returns exact results immediately afterward.
    let status = env.status(repo);
    assert!(status.pid > 0);
    assert_rg_differential(&env, repo, &["alpha_needle"], DiffMode::Standard, false, None);
}
