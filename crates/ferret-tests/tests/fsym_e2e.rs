use std::fs;
use std::time::Duration;

use ferret_proto::SymbolKind;
use ferret_tests::{run_git, wait_until, write_repo_file, TestEnv};
use tempfile::TempDir;

fn create_fsym_fixture() -> TempDir {
    let dir = tempfile::Builder::new()
        .prefix("frt-fsym-")
        .tempdir_in("/tmp")
        .expect("create fsym fixture tempdir");
    let root = dir.path();
    run_git(root, &["init"]);

    // --- Rust ---
    write_repo_file(
        root,
        "src/rust_mod.rs",
        r#"//! Digest helpers.
/// Doc comment decoy: compute_digest(b"doc", 0)
pub struct DigestEngine {
    pub seed: u64,
}

pub fn compute_digest(input: &[u8], seed: u64) -> u64 {
    let mut acc = seed ^ 0x517c_c1b7_2722_0a95;
    for &b in input {
        acc = acc.wrapping_mul(31).wrapping_add(b as u64);
    }
    acc
}

impl DigestEngine {
    pub fn run_digest(&self, payload: &[u8]) -> u64 {
        compute_digest(payload, self.seed)
    }
}

pub fn long_pipeline_fn(x: i32) -> i32 {
    let a1 = x + 1;
    let a2 = a1 + 2;
    let a3 = a2 + 3;
    let a4 = a3 + 4;
    let a5 = a4 + 5;
    let a6 = a5 + 6;
    let a7 = a6 + 7;
    let a8 = a7 + 8;
    let a9 = a8 + 9;
    let a10 = a9 + 10;
    let a11 = a10 + 11;
    let a12 = a11 + 12;
    a12
}
"#,
    );

    write_repo_file(
        root,
        "src/rust_caller.rs",
        r##"use crate::rust_mod::{compute_digest, DigestEngine};

pub fn invoke_rust_digest() -> u64 {
    // Line comment decoy: compute_digest(b"line_comment", 1)
    /* Block comment decoy: compute_digest(b"block_comment", 2) */
    let decoy_str = "compute_digest(b\"in_string\", 3)";
    let decoy_raw = r#"compute_digest(b"raw_string", 4)"#;
    let _ = (decoy_str, decoy_raw);
    let eng = DigestEngine { seed: 7 };
    let first = compute_digest(b"hello", 42);
    first ^ eng.run_digest(b"world")
}
"##,
    );

    // --- Python ---
    write_repo_file(
        root,
        "py/pipeline.py",
        r#""""Module docstring decoy: transform_batch(['doc'], 1)"""

class BatchProcessor:
    def __init__(self, scale: int) -> None:
        self.scale = scale

    def execute(self, rows: list[str]) -> list[str]:
        return transform_batch(rows, self.scale)


def transform_batch(items: list[str], factor: int) -> list[str]:
    result = []
    for item in items:
        result.append(f"{item}:{factor}")
    return result
"#,
    );

    write_repo_file(
        root,
        "py/runner.py",
        r#"from pipeline import BatchProcessor, transform_batch

def run_job(names: list[str]) -> list[str]:
    # Comment decoy: transform_batch(names, 99)
    decoy_double = "transform_batch(double_quoted, 1)"
    decoy_single = 'transform_batch(single_quoted, 2)'
    _ = (decoy_double, decoy_single)
    proc = BatchProcessor(3)
    direct = transform_batch(names, 2)
    return direct + proc.execute(names)
"#,
    );

    // --- TypeScript ---
    write_repo_file(
        root,
        "web/router.ts",
        r#"export interface RouteMatch {
  handler: string;
  exact: boolean;
}

export function resolveRoute(path: string, strict: boolean): RouteMatch {
  const normalized = path.trim().toLowerCase();
  return {
    handler: normalized.startsWith("/api") ? "api" : "web",
    exact: strict && normalized === path,
  };
}
"#,
    );

    write_repo_file(
        root,
        "web/app.ts",
        r#"import { resolveRoute, RouteMatch } from "./router";

export function handleRequest(url: string): RouteMatch {
  // Comment decoy: resolveRoute("/comment", false)
  /* Block comment decoy: resolveRoute("/block", true) */
  const s1 = "resolveRoute('/double', false)";
  const s2 = 'resolveRoute("/single", true)';
  const s3 = `plain template resolveRoute("/tpl", false)`;
  void s1;
  void s2;
  void s3;
  return resolveRoute(url, true);
}
"#,
    );

    // --- C ---
    write_repo_file(
        root,
        "native/crc.h",
        r#"#ifndef FERRET_CRC_H
#define FERRET_CRC_H
#include <stddef.h>
#include <stdint.h>

uint32_t calc_checksum(const uint8_t *buf, size_t len);
#endif
"#,
    );

    write_repo_file(
        root,
        "native/crc.c",
        r#"#include "crc.h"

uint32_t calc_checksum(const uint8_t *buf, size_t len) {
    uint32_t sum = 0x811c9dc5U;
    for (size_t i = 0; i < len; ++i) {
        sum ^= (uint32_t)buf[i];
        sum *= 16777619U;
    }
    return sum;
}
"#,
    );

    write_repo_file(
        root,
        "native/main.c",
        r#"#include "crc.h"

uint32_t run_c_check(const uint8_t *data, size_t n) {
    // Line comment decoy: calc_checksum(NULL, 0)
    /* Block comment decoy: calc_checksum(data, 999) */
    const char *decoy = "calc_checksum(str_decoy, 123)";
    (void)decoy;
    return calc_checksum(data, n);
}
"#,
    );

    run_git(root, &["add", "-A"]);
    run_git(root, &["commit", "-m", "Initial multi-language symbol fixture"]);

    dir
}

#[test]
fn fsym_multilang_defs_bodies_calls_exclusions_and_live_edits() {
    let fixture = create_fsym_fixture();
    let repo = fixture.path();

    let mut env = TestEnv::new();
    env.index_worktree(repo);

    // -------------------------------------------------------------------------
    // 1. Rust: `compute_digest` definition body, call sites, comment/string exclusion
    // -------------------------------------------------------------------------
    let (code, resp, stderr) = env.fsym_json(repo, &["compute_digest"]);
    assert_eq!(code, 0, "fsym compute_digest failed: {stderr}");
    let resp = resp.expect("expected JSON SymbolResponse");
    assert_eq!(resp.defs.len(), 1, "expected 1 Rust def, got {:?}", resp.defs);
    let rust_def = &resp.defs[0];
    assert_eq!(rust_def.name, "compute_digest");
    assert_eq!(rust_def.kind, SymbolKind::Function);
    assert_eq!(rust_def.path, "src/rust_mod.rs");
    assert!(
        rust_def.body.contains("pub fn compute_digest")
            && rust_def.body.contains("wrapping_mul(31)")
            && rust_def.body.contains("acc"),
        "expected full enclosing Rust body, got:\n{}",
        rust_def.body
    );

    // Verify genuine call sites exist in both `src/rust_mod.rs` (run_digest) and `src/rust_caller.rs`.
    let rust_calls: Vec<_> = resp.refs.iter().filter(|r| r.is_call).collect();
    assert!(
        rust_calls
            .iter()
            .any(|r| r.path == "src/rust_caller.rs" && r.snippet.contains("b\"hello\"")),
        "missing call site in src/rust_caller.rs; refs={:?}",
        resp.refs
    );
    assert!(
        rust_calls
            .iter()
            .any(|r| r.path == "src/rust_mod.rs" && r.snippet.contains("compute_digest(payload")),
        "missing call site in src/rust_mod.rs; refs={:?}",
        resp.refs
    );
    // Verify ZERO matches from comments, doc comments, or string/raw-string literals!
    for r in &resp.refs {
        assert!(
            !r.snippet.contains("decoy")
                && !r.snippet.contains("line_comment")
                && !r.snippet.contains("block_comment")
                && !r.snippet.contains("in_string")
                && !r.snippet.contains("raw_string")
                && !r.snippet.contains("Doc comment"),
            "Rust fsym leaked comment/string decoy ref: {r:?}"
        );
    }

    // Check `--kind struct` on `DigestEngine`
    let (code, resp, _) = env.fsym_json(repo, &["DigestEngine", "--kind", "struct"]);
    assert_eq!(code, 0);
    let resp = resp.unwrap();
    assert_eq!(resp.defs.len(), 1);
    assert_eq!(resp.defs[0].kind, SymbolKind::Struct);
    assert!(resp.defs[0].body.contains("pub seed: u64"));

    // -------------------------------------------------------------------------
    // 2. Python: `transform_batch` definition body, call sites, comment/string exclusion
    // -------------------------------------------------------------------------
    let (code, resp, stderr) = env.fsym_json(repo, &["transform_batch"]);
    assert_eq!(code, 0, "fsym transform_batch failed: {stderr}");
    let resp = resp.unwrap();
    assert_eq!(resp.defs.len(), 1, "expected 1 Python def, got {:?}", resp.defs);
    let py_def = &resp.defs[0];
    assert_eq!(py_def.kind, SymbolKind::Function);
    assert_eq!(py_def.path, "py/pipeline.py");
    assert!(
        py_def.body.contains("def transform_batch")
            && py_def.body.contains("result.append")
            && py_def.body.contains("return result"),
        "expected full Python enclosing body, got:\n{}",
        py_def.body
    );
    assert!(
        resp.refs
            .iter()
            .any(|r| r.is_call && r.path == "py/runner.py" && r.snippet.contains("transform_batch(names, 2)")),
        "missing Python call site in py/runner.py; refs={:?}",
        resp.refs
    );
    assert!(
        resp.refs
            .iter()
            .any(|r| r.is_call && r.path == "py/pipeline.py" && r.snippet.contains("transform_batch(rows")),
        "missing Python call site in py/pipeline.py; refs={:?}",
        resp.refs
    );
    for r in &resp.refs {
        assert!(
            !r.snippet.contains("decoy")
                && !r.snippet.contains("docstring")
                && !r.snippet.contains("double_quoted")
                && !r.snippet.contains("single_quoted")
                && !r.snippet.contains("Comment decoy"),
            "Python fsym leaked comment/string/docstring decoy: {r:?}"
        );
    }

    // Check `--kind class` on `BatchProcessor`
    let (code, resp, _) = env.fsym_json(repo, &["BatchProcessor", "-k", "class"]);
    assert_eq!(code, 0);
    let resp = resp.unwrap();
    assert_eq!(resp.defs.len(), 1);
    assert_eq!(resp.defs[0].kind, SymbolKind::Class);
    assert!(resp.defs[0].body.contains("def execute"));

    // -------------------------------------------------------------------------
    // 3. TypeScript: `resolveRoute` & `RouteMatch` defs, calls, comment/string exclusion
    // -------------------------------------------------------------------------
    let (code, resp, stderr) = env.fsym_json(repo, &["resolveRoute"]);
    assert_eq!(code, 0, "fsym resolveRoute failed: {stderr}");
    let resp = resp.unwrap();
    assert_eq!(resp.defs.len(), 1, "expected 1 TS def, got {:?}", resp.defs);
    let ts_def = &resp.defs[0];
    assert_eq!(ts_def.kind, SymbolKind::Function);
    assert_eq!(ts_def.path, "web/router.ts");
    assert!(
        ts_def.body.contains("export function resolveRoute")
            && ts_def.body.contains("normalized.startsWith")
            && ts_def.body.contains("exact: strict"),
        "expected full TS enclosing body, got:\n{}",
        ts_def.body
    );
    assert!(
        resp.refs
            .iter()
            .any(|r| r.is_call && r.path == "web/app.ts" && r.snippet.contains("return resolveRoute(url, true)")),
        "missing TS call site in web/app.ts; refs={:?}",
        resp.refs
    );
    for r in &resp.refs {
        assert!(
            !r.snippet.contains("decoy")
                && !r.snippet.contains("/comment")
                && !r.snippet.contains("/block")
                && !r.snippet.contains("/double")
                && !r.snippet.contains("/single")
                && !r.snippet.contains("/tpl"),
            "TypeScript fsym leaked comment/string/template decoy: {r:?}"
        );
    }

    let (code, resp, _) = env.fsym_json(repo, &["RouteMatch", "--kind", "interface"]);
    assert_eq!(code, 0);
    let resp = resp.unwrap();
    assert_eq!(resp.defs.len(), 1);
    assert_eq!(resp.defs[0].kind, SymbolKind::Interface);
    assert!(resp.defs[0].body.contains("handler: string;"));

    // -------------------------------------------------------------------------
    // 4. C: `calc_checksum` definition body, call site, comment/string exclusion
    // -------------------------------------------------------------------------
    let (code, resp, stderr) = env.fsym_json(repo, &["calc_checksum"]);
    assert_eq!(code, 0, "fsym calc_checksum failed: {stderr}");
    let resp = resp.unwrap();
    assert!(
        resp.defs
            .iter()
            .any(|d| d.path == "native/crc.c"
                && d.kind == SymbolKind::Function
                && d.body.contains("0x811c9dc5U")
                && d.body.contains("return sum;")),
        "expected full C definition body in native/crc.c, got {:?}",
        resp.defs
    );
    assert!(
        resp.refs
            .iter()
            .any(|r| r.is_call && r.path == "native/main.c" && r.snippet.contains("return calc_checksum(data, n)")),
        "missing C call site in native/main.c; refs={:?}",
        resp.refs
    );
    for r in &resp.refs {
        assert!(
            !r.snippet.contains("decoy")
                && !r.snippet.contains("NULL")
                && !r.snippet.contains("999")
                && !r.snippet.contains("str_decoy"),
            "C fsym leaked comment/string decoy: {r:?}"
        );
    }

    // -------------------------------------------------------------------------
    // 5. Truncation (`--body-lines`), human-readable CLI output, path filter, exit code 1
    // -------------------------------------------------------------------------
    let (code, resp, _) = env.fsym_json(repo, &["long_pipeline_fn", "--body-lines", "5"]);
    assert_eq!(code, 0);
    let resp = resp.unwrap();
    assert_eq!(resp.defs.len(), 1);
    assert!(
        resp.defs[0].truncated_lines > 0,
        "expected truncated_lines > 0 with --body-lines 5, got {:?}",
        resp.defs[0]
    );
    let body_lines: Vec<&str> = resp.defs[0].body.lines().collect();
    assert_eq!(
        body_lines.len(),
        6,
        "expected 5 body lines + 1 truncation footer line, got:\n{}",
        resp.defs[0].body
    );
    assert!(
        body_lines.last().unwrap().starts_with("... (+"),
        "expected trailing truncation footer, got {:?}",
        body_lines.last()
    );

    // Human-readable output format check (includes exactly one `... (+N lines)` footer)
    let human_out = env
        .cmd_fsym()
        .current_dir(repo)
        .args(["long_pipeline_fn", "--body-lines", "5"])
        .output()
        .expect("run human fsym");
    assert_eq!(human_out.status.code(), Some(0));
    let human_stdout = String::from_utf8_lossy(&human_out.stdout);
    assert!(
        human_stdout.contains("long_pipeline_fn") && human_stdout.matches("... (+").count() == 1,
        "expected single truncation footer in human output:\n{human_stdout}"
    );

    // Path prefix scoping and `--max-calls` cap
    let (code, resp, _) = env.fsym_json(repo, &["compute_digest", "src", "--max-calls", "1"]);
    assert_eq!(code, 0);
    let resp = resp.unwrap();
    assert_eq!(resp.defs.len(), 1);
    assert_eq!(resp.refs.len(), 1, "expected --max-calls 1 to cap refs");
    let (code, _, _) = env.fsym_json(repo, &["compute_digest", "py"]);
    assert_eq!(code, 1, "expected exit code 1 when symbol is outside path prefix `py`");

    // Nonexistent symbol => exit code 1
    let (code, _, _) = env.fsym_json(repo, &["definitely_nonexistent_symbol_xyz"]);
    assert_eq!(code, 1, "expected exit code 1 when symbol is not found");

    // -------------------------------------------------------------------------
    // 6. Live uncommitted edits reflected immediately via `ferret notify` AND watcher!
    // -------------------------------------------------------------------------
    let updated_rust_mod = fs::read_to_string(repo.join("src/rust_mod.rs"))
        .unwrap()
        .replace(
            "    acc\n}",
            "    let live_marker = 0xCAFE_BABEu64; // LIVE_EDIT_BODY_MARKER\n    acc ^ live_marker\n}",
        );
    write_repo_file(repo, "src/rust_mod.rs", updated_rust_mod);

    let updated_rust_caller = fs::read_to_string(repo.join("src/rust_caller.rs"))
        .unwrap()
        .replace(
            "    first ^ eng.run_digest(b\"world\")",
            "    let second = compute_digest(b\"live_call_site\", 99);\n    first ^ second ^ eng.run_digest(b\"world\")",
        );
    write_repo_file(repo, "src/rust_caller.rs", updated_rust_caller);

    env.notify(repo, &["src/rust_mod.rs", "src/rust_caller.rs"]);

    let (code, resp, stderr) = env.fsym_json(repo, &["compute_digest"]);
    assert_eq!(code, 0, "fsym after live edit failed: {stderr}");
    let resp = resp.unwrap();
    assert!(
        resp.defs[0].body.contains("0xCAFE_BABEu64")
            && resp.defs[0].body.contains("LIVE_EDIT_BODY_MARKER"),
        "fsym did not reflect live uncommitted body edit:\n{}",
        resp.defs[0].body
    );
    assert!(
        resp.refs
            .iter()
            .any(|r| r.is_call && r.path == "src/rust_caller.rs" && r.snippet.contains("live_call_site")),
        "fsym did not reflect live uncommitted call site; refs={:?}",
        resp.refs
    );

    // Watcher-driven live edit in Python (NO `ferret notify`!)
    let updated_py = fs::read_to_string(repo.join("py/pipeline.py"))
        .unwrap()
        .replace(
            "    return result",
            "    # WATCHER_PY_LIVE_EDIT\n    result.append('live')\n    return result",
        );
    write_repo_file(repo, "py/pipeline.py", updated_py);

    let py_updated = wait_until(Duration::from_secs(5), Duration::from_millis(50), || {
        let (c, r, _) = env.fsym_json(repo, &["transform_batch"]);
        c == 0
            && r.as_ref()
                .and_then(|resp| resp.defs.first())
                .map(|d| d.body.contains("WATCHER_PY_LIVE_EDIT"))
                .unwrap_or(false)
    });
    assert!(
        py_updated,
        "fsym did not pick up live Python edit via OS watcher within 5s"
    );
}
