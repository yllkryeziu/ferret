//! Content-addressed multi-language Tree-sitter symbol & call-site engine (`ferret-sym`).
//!
//! Provides:
//! - [`Language`]: extension-based language detection for Rust, Python, TypeScript, TSX,
//!   JavaScript, Go, C, and C++.
//! - [`extract_blob_symbols`]: Tree-sitter AST extractor producing [`BlobSymbols`]
//!   (`defs: Vec<ExtractedDef>`, `refs: Vec<ExtractedRef>`) while strictly skipping comments
//!   and string literals.
//! - [`SymbolStore`]: thread-safe `BlobId`-keyed cache (with optional atomic disk persistence)
//!   so identical blobs across linked git worktrees are parsed strictly once.
//! - [`SymbolIndex`]: turn-compressing `fsym` query engine returning [`ferret_proto::SymbolResponse`]
//!   with ranked definitions, full enclosing bodies cleanly truncated at line boundaries, and
//!   file-grouped call sites / references.

pub mod error;
pub mod extract;
pub mod index;
pub mod lang;
pub mod model;
pub mod store;

pub use error::SymError;
pub use extract::{extract_blob_symbols, extract_blob_symbols_for_path};
pub use index::SymbolIndex;
pub use lang::Language;
pub use model::{
    slice_definition_body, BlobSymbols, ExtractedDef, ExtractedRef, PathTier, WorktreeFiles,
    WorktreeView,
};
pub use store::{SymbolStore, SymbolStoreStats, DEFAULT_CACHE_FILENAME};

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};
    use std::sync::Arc;
    use std::thread;

    use ferret_proto::{BlobId, SymbolKind, SymbolRequest};

    use super::*;

    /// Helper fixture holding an in-memory blob map + worktree view.
    struct TestRepo {
        blobs: HashMap<BlobId, Vec<u8>>,
        view: WorktreeView,
    }

    impl TestRepo {
        fn new() -> Self {
            Self {
                blobs: HashMap::new(),
                view: WorktreeView::new(),
            }
        }

        fn add_file(&mut self, path: &str, content: &str) -> BlobId {
            let bytes = content.as_bytes().to_vec();
            let id = BlobId::hash_git_blob(&bytes);
            self.blobs.insert(id, bytes);
            self.view.insert(path.to_owned(), id);
            id
        }

        fn reader<'a>(&'a self) -> impl Fn(BlobId, &str) -> Option<&'a [u8]> + Sync + 'a {
            move |blob_id, _path| self.blobs.get(&blob_id).map(|v| v.as_slice())
        }
    }

    #[test]
    fn language_detection_covers_all_extensions() {
        assert_eq!(Language::from_path("src/lib.rs"), Some(Language::Rust));
        assert_eq!(Language::from_path("SRC/MAIN.RS"), Some(Language::Rust));
        assert_eq!(Language::from_path("app/worker.py"), Some(Language::Python));
        assert_eq!(Language::from_path("stubs/mod.pyi"), Some(Language::Python));
        assert_eq!(Language::from_path("web/api.ts"), Some(Language::TypeScript));
        assert_eq!(Language::from_path("web/mod.mts"), Some(Language::TypeScript));
        assert_eq!(Language::from_path("web/App.tsx"), Some(Language::Tsx));
        assert_eq!(Language::from_path("web/index.js"), Some(Language::JavaScript));
        assert_eq!(Language::from_path("web/Card.jsx"), Some(Language::JavaScript));
        assert_eq!(Language::from_path("cmd/server.go"), Some(Language::Go));
        assert_eq!(Language::from_path("src/hash.c"), Some(Language::C));
        assert_eq!(Language::from_path("include/hash.h"), Some(Language::Cpp));
        assert_eq!(Language::from_path("src/engine.cpp"), Some(Language::Cpp));
        assert_eq!(Language::from_path("src/engine.cc"), Some(Language::Cpp));
        assert_eq!(Language::from_path("include/engine.hpp"), Some(Language::Cpp));

        assert_eq!(Language::from_path("README.md"), None);
        assert_eq!(Language::from_path("Cargo.toml"), None);
        assert_eq!(Language::from_path("Makefile"), None);
    }

    #[test]
    fn rust_extraction_defs_calls_and_comment_string_exclusion() {
        let src = r##"
// compute_hash() should NEVER be matched in a line comment
/* compute_hash() in a block comment */
pub const MAX_BUCKETS: usize = 64;
pub type HashVal = u64;

pub struct Engine {
    seed: u64,
}

pub enum Mode {
    Fast,
    Exact,
}

pub trait Runner {
    fn execute(&self, input: &str) -> HashVal;
}

macro_rules! trace_call {
    ($x:expr) => {
        $x
    };
}

impl Engine {
    pub fn compute_hash(
        &self,
        data: &[u8],
    ) -> HashVal {
        let msg = "compute_hash() inside string literal";
        let raw = r#"compute_hash() inside raw string"#;
        let _ = (msg, raw);
        self.seed.wrapping_add(data.len() as u64)
    }
}

pub fn run_pipeline(engine: &Engine) -> HashVal {
    let val = engine.compute_hash(b"compute_hash()");
    let _note = "Engine::compute_hash";
    trace_call!(val)
}
"##;

        let syms = extract_blob_symbols(Language::Rust, src.as_bytes()).unwrap();

        let def_map: HashMap<&str, &ExtractedDef> =
            syms.defs.iter().map(|d| (d.name.as_str(), d)).collect();
        assert_eq!(def_map["MAX_BUCKETS"].kind, SymbolKind::Const);
        assert_eq!(def_map["HashVal"].kind, SymbolKind::Type);
        assert_eq!(def_map["Engine"].kind, SymbolKind::Struct);
        assert_eq!(def_map["Mode"].kind, SymbolKind::Enum);
        assert_eq!(def_map["Runner"].kind, SymbolKind::Trait);
        assert_eq!(def_map["execute"].kind, SymbolKind::Method);
        assert_eq!(def_map["execute"].container.as_deref(), Some("Runner"));
        assert_eq!(def_map["trace_call"].kind, SymbolKind::Macro);
        assert_eq!(def_map["compute_hash"].kind, SymbolKind::Method);
        assert_eq!(def_map["compute_hash"].container.as_deref(), Some("Engine"));
        assert_eq!(def_map["run_pipeline"].kind, SymbolKind::Function);

        // Multi-line signature should collapse cleanly onto one line.
        assert!(def_map["compute_hash"]
            .signature
            .contains("pub fn compute_hash( &self, data: &[u8], ) -> HashVal")
            || def_map["compute_hash"]
                .signature
                .starts_with("pub fn compute_hash("));
        assert!(!def_map["compute_hash"].signature.contains('\n'));

        // Full body slice includes closing brace and body lines.
        let (body, trunc) = slice_definition_body(src.as_bytes(), def_map["compute_hash"].byte_range, 100);
        assert_eq!(trunc, 0);
        assert!(body.contains("pub fn compute_hash("));
        assert!(body.contains("self.seed.wrapping_add"));
        assert!(body.trim_end().ends_with('}'));

        // References to `compute_hash`: ONLY the real method call in `run_pipeline`!
        let ch_refs: Vec<&ExtractedRef> = syms
            .refs
            .iter()
            .filter(|r| r.name == "compute_hash")
            .collect();
        assert_eq!(ch_refs.len(), 1, "expected only 1 real call ref, got: {ch_refs:?}");
        assert!(ch_refs[0].is_call);
        assert!(ch_refs[0].snippet.contains("engine.compute_hash"));

        // Macro invocation `trace_call!(val)` is marked as a call!
        let mac_refs: Vec<&ExtractedRef> =
            syms.refs.iter().filter(|r| r.name == "trace_call").collect();
        assert_eq!(mac_refs.len(), 1);
        assert!(mac_refs[0].is_call);
    }

    #[test]
    fn python_extraction_defs_decorators_calls_and_string_exclusion() {
        let src = r#"
# process_batch() in comment should be ignored
MAX_RETRIES = 5

def cached(fn):
    return fn

class BatchWorker:
    """Calls process_batch() in docstring - must be ignored."""
    DEFAULT_SIZE = 100

    @cached
    def process_batch(self, items):
        note = "process_batch() in plain string"
        fstr = f"literal process_batch() {helper_fn(items)}"
        return len(items)

def helper_fn(xs):
    return xs

def main():
    w = BatchWorker()
    return w.process_batch([1, 2, 3])
"#;

        let syms = extract_blob_symbols(Language::Python, src.as_bytes()).unwrap();
        let defs: HashMap<&str, &ExtractedDef> =
            syms.defs.iter().map(|d| (d.name.as_str(), d)).collect();

        assert_eq!(defs["MAX_RETRIES"].kind, SymbolKind::Const);
        assert_eq!(defs["DEFAULT_SIZE"].kind, SymbolKind::Const);
        assert_eq!(defs["DEFAULT_SIZE"].container.as_deref(), Some("BatchWorker"));
        assert_eq!(defs["BatchWorker"].kind, SymbolKind::Class);
        assert_eq!(defs["process_batch"].kind, SymbolKind::Method);
        assert_eq!(defs["process_batch"].container.as_deref(), Some("BatchWorker"));
        assert_eq!(defs["helper_fn"].kind, SymbolKind::Function);
        assert_eq!(defs["main"].kind, SymbolKind::Function);

        // Decorated method body should include `@cached`.
        let (body, trunc) = slice_definition_body(src.as_bytes(), defs["process_batch"].byte_range, 100);
        assert_eq!(trunc, 0);
        assert!(body.contains("@cached"));
        assert!(body.contains("def process_batch(self, items):"));
        assert!(body.contains("return len(items)"));

        // `process_batch` refs: ONLY `w.process_batch([1, 2, 3])` (comments, docstring, strings,
        // and f-string literal text are all excluded!).
        let pb_refs: Vec<&ExtractedRef> = syms
            .refs
            .iter()
            .filter(|r| r.name == "process_batch")
            .collect();
        assert_eq!(pb_refs.len(), 1, "unexpected refs: {pb_refs:?}");
        assert!(pb_refs[0].is_call);
        assert!(pb_refs[0].snippet.contains("w.process_batch"));

        // Real executable call inside f-string interpolation `{helper_fn(items)}` IS captured!
        let hf_refs: Vec<&ExtractedRef> = syms
            .refs
            .iter()
            .filter(|r| r.name == "helper_fn")
            .collect();
        assert_eq!(hf_refs.len(), 1);
        assert!(hf_refs[0].is_call);

        // Class instantiation `BatchWorker()` is a call.
        let bw_refs: Vec<&ExtractedRef> = syms
            .refs
            .iter()
            .filter(|r| r.name == "BatchWorker")
            .collect();
        assert_eq!(bw_refs.len(), 1);
        assert!(bw_refs[0].is_call);
    }

    #[test]
    fn typescript_tsx_and_javascript_extraction() {
        let ts_src = r#"
// formatScore() in comment
export const MAX_SCORE = 100;
export type UserId = string;

export interface Scorer {
    formatScore(n: number): string;
}

export enum Tier {
    Gold,
    Silver,
}

export class DefaultScorer implements Scorer {
    formatScore(n: number): string {
        const s = "formatScore(1)";
        const tpl = `formatScore(2) ${clampValue(n)}`;
        return `${s}:${tpl}`;
    }
}

export const clampValue = (n: number): number => {
    return n > MAX_SCORE ? MAX_SCORE : n;
};

export function runDemo(): string {
    const sc = new DefaultScorer();
    return sc.formatScore(42);
}
"#;

        let syms = extract_blob_symbols(Language::TypeScript, ts_src.as_bytes()).unwrap();
        let defs_by_name_kind: Vec<(&str, SymbolKind)> =
            syms.defs.iter().map(|d| (d.name.as_str(), d.kind)).collect();

        assert!(defs_by_name_kind.contains(&("MAX_SCORE", SymbolKind::Const)));
        assert!(defs_by_name_kind.contains(&("UserId", SymbolKind::Type)));
        assert!(defs_by_name_kind.contains(&("Scorer", SymbolKind::Interface)));
        assert!(defs_by_name_kind.contains(&("Tier", SymbolKind::Enum)));
        assert!(defs_by_name_kind.contains(&("DefaultScorer", SymbolKind::Class)));
        assert!(defs_by_name_kind.contains(&("formatScore", SymbolKind::Method)));
        assert!(defs_by_name_kind.contains(&("clampValue", SymbolKind::Function)));
        assert!(defs_by_name_kind.contains(&("runDemo", SymbolKind::Function)));

        // Arrow function body includes `export const clampValue`.
        let clamp_def = syms.defs.iter().find(|d| d.name == "clampValue").unwrap();
        let (clamp_body, _) =
            slice_definition_body(ts_src.as_bytes(), clamp_def.byte_range, 100);
        assert!(clamp_body.starts_with("export const clampValue"));
        assert!(clamp_body.contains("MAX_SCORE"));

        // `formatScore` refs: ONLY `sc.formatScore(42)`!
        let fs_refs: Vec<&ExtractedRef> = syms
            .refs
            .iter()
            .filter(|r| r.name == "formatScore")
            .collect();
        assert_eq!(fs_refs.len(), 1, "unexpected refs: {fs_refs:?}");
        assert!(fs_refs[0].is_call);

        // `clampValue` call inside template literal interpolation `${clampValue(n)}` IS captured!
        let cv_refs: Vec<&ExtractedRef> = syms
            .refs
            .iter()
            .filter(|r| r.name == "clampValue")
            .collect();
        assert_eq!(cv_refs.len(), 1);
        assert!(cv_refs[0].is_call);

        // `new DefaultScorer()` is marked as call.
        let ds_refs: Vec<&ExtractedRef> = syms
            .refs
            .iter()
            .filter(|r| r.name == "DefaultScorer")
            .collect();
        assert_eq!(ds_refs.len(), 1);
        assert!(ds_refs[0].is_call);

        // TSX test: JSX text should be excluded, component references kept without closing-tag dupes.
        let tsx_src = r#"
export const Badge = () => <span>renderBadge()</span>;
export function Page() {
    return (
        <div>
            renderBadge()
            <Badge></Badge>
        </div>
    );
}
"#;
        let tsx_syms = extract_blob_symbols(Language::Tsx, tsx_src.as_bytes()).unwrap();
        assert!(tsx_syms.defs.iter().any(|d| d.name == "Badge" && d.kind == SymbolKind::Function));
        assert!(tsx_syms.defs.iter().any(|d| d.name == "Page" && d.kind == SymbolKind::Function));
        assert!(
            !tsx_syms.refs.iter().any(|r| r.name == "renderBadge"),
            "JSX text must not produce symbol refs"
        );
        let badge_refs: Vec<&ExtractedRef> = tsx_syms
            .refs
            .iter()
            .filter(|r| r.name == "Badge")
            .collect();
        assert_eq!(badge_refs.len(), 1, "closing </Badge> should not duplicate ref");

        // JavaScript test: regex literal and comments excluded.
        let js_src = r#"
// triggerJob()
function triggerJob(x) {
    const re = /triggerJob/;
    return x + 1;
}
const out = triggerJob(7);
"#;
        let js_syms = extract_blob_symbols(Language::JavaScript, js_src.as_bytes()).unwrap();
        assert!(js_syms.defs.iter().any(|d| d.name == "triggerJob" && d.kind == SymbolKind::Function));
        let tj_refs: Vec<&ExtractedRef> = js_syms
            .refs
            .iter()
            .filter(|r| r.name == "triggerJob")
            .collect();
        assert_eq!(tj_refs.len(), 1);
        assert!(tj_refs[0].is_call);
    }

    #[test]
    fn go_extraction_defs_methods_calls_and_exclusions() {
        let src = r#"package engine

// HandleRequest() in comment
const DefaultPort = 8080

type Handler interface {
	HandleRequest(path string) error
}

type Server struct {
	Port int
}

func (s *Server) HandleRequest(path string) error {
	_ = "HandleRequest() in string"
	_ = `HandleRequest() in raw string`
	return validatePath(path)
}

func validatePath(p string) error {
	return nil
}

func Start(s *Server) error {
	return s.HandleRequest("/health")
}
"#;

        let syms = extract_blob_symbols(Language::Go, src.as_bytes()).unwrap();
        assert!(syms.defs.iter().any(|d| d.name == "DefaultPort" && d.kind == SymbolKind::Const));
        assert!(syms.defs.iter().any(|d| d.name == "Handler" && d.kind == SymbolKind::Interface));
        assert!(syms.defs.iter().any(|d| d.name == "Server" && d.kind == SymbolKind::Struct));
        assert!(syms.defs.iter().any(|d| {
            d.name == "HandleRequest"
                && d.kind == SymbolKind::Method
                && d.container.as_deref() == Some("Server")
        }));
        assert!(syms.defs.iter().any(|d| d.name == "validatePath" && d.kind == SymbolKind::Function));
        assert!(syms.defs.iter().any(|d| d.name == "Start" && d.kind == SymbolKind::Function));

        let hr_refs: Vec<&ExtractedRef> = syms
            .refs
            .iter()
            .filter(|r| r.name == "HandleRequest")
            .collect();
        assert_eq!(hr_refs.len(), 1, "unexpected refs: {hr_refs:?}");
        assert!(hr_refs[0].is_call);
        assert!(hr_refs[0].snippet.contains("s.HandleRequest"));

        let vp_refs: Vec<&ExtractedRef> = syms
            .refs
            .iter()
            .filter(|r| r.name == "validatePath")
            .collect();
        assert_eq!(vp_refs.len(), 1);
        assert!(vp_refs[0].is_call);
    }

    #[test]
    fn c_and_cpp_extraction_including_headers() {
        let c_src = r#"
/* compute_crc() in block comment */
// compute_crc() in line comment
#define BUFFER_CAP 256
#define MAX_OF(a, b) ((a) > (b) ? (a) : (b))

typedef unsigned long Millis;

typedef struct Packet {
    int len;
} Packet;

enum Status {
    OK = 0,
    ERR = 1,
};

static const int DEFAULT_LIMIT = 32;

int compute_crc(const char *data, int n);

int compute_crc(const char *data, int n) {
    const char *s = "compute_crc() inside string";
    (void)s;
    return n + data[0];
}

int driver(struct Packet *p) {
    return compute_crc("abc", p->len);
}
"#;

        let c_syms = extract_blob_symbols(Language::C, c_src.as_bytes()).unwrap();
        assert!(c_syms.defs.iter().any(|d| d.name == "BUFFER_CAP" && d.kind == SymbolKind::Macro));
        assert!(c_syms.defs.iter().any(|d| d.name == "MAX_OF" && d.kind == SymbolKind::Macro));
        assert!(c_syms.defs.iter().any(|d| d.name == "Millis" && d.kind == SymbolKind::Type));
        assert_eq!(
            c_syms.defs.iter().filter(|d| d.name == "Packet").count(),
            1,
            "typedef struct Packet {{...}} Packet; should emit one Struct def"
        );
        assert!(c_syms.defs.iter().any(|d| d.name == "Packet" && d.kind == SymbolKind::Struct));
        assert!(c_syms.defs.iter().any(|d| d.name == "Status" && d.kind == SymbolKind::Enum));
        assert!(c_syms.defs.iter().any(|d| d.name == "DEFAULT_LIMIT" && d.kind == SymbolKind::Const));
        // Only the actual function definition (not the forward prototype).
        assert_eq!(
            c_syms.defs.iter().filter(|d| d.name == "compute_crc").count(),
            1
        );

        let crc_calls: Vec<&ExtractedRef> = c_syms
            .refs
            .iter()
            .filter(|r| r.name == "compute_crc" && r.is_call)
            .collect();
        assert_eq!(crc_calls.len(), 1);
        assert!(crc_calls[0].snippet.contains("compute_crc(\"abc\""));

        // C++ + header `.h` test (both C++ classes/templates/namespaces and raw string exclusion).
        let cpp_src = r#"
namespace core {

constexpr int MAX_DEPTH = 16;
using ByteCount = unsigned long;

enum class Color { Red, Blue };

template <typename T>
class Widget {
public:
    int render(T x) const {
        const char *raw = R"(render() inside raw string)";
        (void)raw;
        return 1;
    }
};

class Canvas {
public:
    void paint();
};

void Canvas::paint() {
    Widget<int> w;
    w.render(42);
}

} // namespace core
"#;
        let cpp_syms = extract_blob_symbols(Language::Cpp, cpp_src.as_bytes()).unwrap();
        assert!(cpp_syms.defs.iter().any(|d| d.name == "core" && d.kind == SymbolKind::Module));
        assert!(cpp_syms.defs.iter().any(|d| d.name == "MAX_DEPTH" && d.kind == SymbolKind::Const));
        assert!(cpp_syms.defs.iter().any(|d| d.name == "ByteCount" && d.kind == SymbolKind::Type));
        assert!(cpp_syms.defs.iter().any(|d| d.name == "Color" && d.kind == SymbolKind::Enum));
        assert!(cpp_syms.defs.iter().any(|d| d.name == "Widget" && d.kind == SymbolKind::Class));
        assert!(cpp_syms.defs.iter().any(|d| {
            d.name == "render"
                && d.kind == SymbolKind::Method
                && d.container.as_deref() == Some("Widget")
        }));
        assert!(cpp_syms.defs.iter().any(|d| {
            d.name == "paint"
                && d.kind == SymbolKind::Method
                && d.container.as_deref() == Some("Canvas")
        }));

        // Template class body should include `template <typename T>`.
        let widget_def = cpp_syms.defs.iter().find(|d| d.name == "Widget").unwrap();
        let (wbody, _) = slice_definition_body(cpp_src.as_bytes(), widget_def.byte_range, 100);
        assert!(wbody.contains("template <typename T>"));
        assert!(wbody.contains("class Widget"));

        let render_refs: Vec<&ExtractedRef> = cpp_syms
            .refs
            .iter()
            .filter(|r| r.name == "render")
            .collect();
        assert_eq!(render_refs.len(), 1, "raw string must be excluded: {render_refs:?}");
        assert!(render_refs[0].is_call);
        assert!(render_refs[0].snippet.contains("w.render(42)"));

        // Pure C header parsed via `.h` -> `Language::Cpp` still works cleanly.
        let c_hdr = r#"
#define HDR_VER 2
typedef struct { int x; int y; } Point;
static inline int add_pts(Point a, Point b) { return a.x + b.x; }
"#;
        let hdr_syms = extract_blob_symbols_for_path("include/geom.h", c_hdr.as_bytes())
            .unwrap()
            .unwrap();
        assert!(hdr_syms.defs.iter().any(|d| d.name == "HDR_VER" && d.kind == SymbolKind::Macro));
        assert!(hdr_syms.defs.iter().any(|d| d.name == "Point" && d.kind == SymbolKind::Struct));
        assert!(hdr_syms.defs.iter().any(|d| d.name == "add_pts" && d.kind == SymbolKind::Function));
    }

    #[test]
    fn query_engine_ranking_truncation_case_fallback_and_grouping() {
        let mut repo = TestRepo::new();

        // Source definition (tall body to test body_max_lines truncation).
        let long_fn = [
            "pub fn parse_record(input: &str) -> usize {",
            "    let a = input.len();",
            "    let b = a + 1;",
            "    let c = b + 2;",
            "    let d = c + 3;",
            "    let e = d + 4;",
            "    e",
            "}",
        ]
        .join("\n");
        repo.add_file("src/parser.rs", &long_fn);

        // Longer-path source definition (should rank AFTER shorter src/parser.rs).
        repo.add_file(
            "src/sub/deep/parser.rs",
            "pub fn parse_record(x: &str) -> usize {\n    x.len()\n}\n",
        );

        // Test definition (should rank AFTER source definitions).
        repo.add_file(
            "tests/parser_test.rs",
            "fn parse_record() {}\nfn t() {\n    parse_record();\n}\n",
        );

        // Docs example definition (should rank AFTER tests).
        repo.add_file(
            "docs/example.rs",
            "fn parse_record() {}\n",
        );

        // Caller file with BOTH a plain mention (line 1) and two calls (lines 3 and 5).
        repo.add_file(
            "src/caller.rs",
            "use crate::parser::parse_record;\nfn go() {\n    let x = parse_record(\"a\");\n    // parse_record(\"comment\")\n    let y = parse_record(\"b\") + parse_record(\"c\");\n    let _ = (x, y);\n}\n",
        );

        // Plain mention-only file in source.
        repo.add_file(
            "src/reexport.rs",
            "pub use crate::parser::parse_record;\n",
        );

        let index = SymbolIndex::new();
        let mut req = SymbolRequest::new("/repo", "parse_record");
        req.body_max_lines = 4;

        let resp = index.query(&repo.view, &req, repo.reader());
        assert_eq!(resp.total_defs, 4);
        assert_eq!(resp.defs.len(), 4);

        // Ranking: Source (shorter path first) > Test > Docs.
        assert_eq!(resp.defs[0].path, "src/parser.rs");
        assert_eq!(resp.defs[1].path, "src/sub/deep/parser.rs");
        assert_eq!(resp.defs[2].path, "tests/parser_test.rs");
        assert_eq!(resp.defs[3].path, "docs/example.rs");

        // Body truncation on 8-line fn with body_max_lines=4 -> 4 lines + `... (+4 lines)`.
        assert_eq!(resp.defs[0].start_line, 1);
        assert_eq!(resp.defs[0].end_line, 8);
        assert_eq!(resp.defs[0].truncated_lines, 4);
        let body_lines: Vec<&str> = resp.defs[0].body.lines().collect();
        assert_eq!(body_lines.len(), 5);
        assert_eq!(body_lines[4], "... (+4 lines)");

        // Refs exclude definition lines themselves, deduplicate line 5 (two calls on one line),
        // rank calls ahead of plain mentions & source ahead of tests, and group by file!
        assert!(
            !resp.refs.iter().any(|r| r.path == "src/parser.rs"),
            "definition lines must be excluded from refs"
        );
        assert!(
            !resp.refs.iter().any(|r| r.snippet.contains("comment")),
            "comments must be excluded from refs"
        );

        // File group order: src/caller.rs (source w/ calls) -> tests/parser_test.rs (test w/ call)
        // -> src/reexport.rs (source mention-only).
        let file_order: Vec<&str> = resp.refs.iter().map(|r| r.path.as_str()).collect();
        assert_eq!(
            file_order,
            vec![
                "src/caller.rs",
                "src/caller.rs",
                "src/caller.rs",
                "tests/parser_test.rs",
                "src/reexport.rs",
            ]
        );
        // Within src/caller.rs, calls (lines 3, 5) come before the plain mention (line 1).
        assert!(resp.refs[0].is_call && resp.refs[0].line == 3);
        assert!(resp.refs[1].is_call && resp.refs[1].line == 5);
        assert!(!resp.refs[2].is_call && resp.refs[2].line == 1);

        // Tight `max_call_sites = 3`: all 3 real call sites (2 in src/caller.rs + 1 in test)
        // must beat plain mentions even in source files!
        req.max_call_sites = 3;
        let tight = index.query(&repo.view, &req, repo.reader());
        assert_eq!(tight.refs.len(), 3);
        assert!(tight.refs.iter().all(|r| r.is_call));
        assert_eq!(tight.total_refs, 5);

        // Case-insensitive fallback when 0 exact hits exist.
        let ci_req = SymbolRequest::new("/repo", "PARSE_RECORD");
        let ci_resp = index.query(&repo.view, &ci_req, repo.reader());
        assert_eq!(ci_resp.total_defs, 4);
        assert_eq!(ci_resp.defs[0].name, "parse_record");
        assert!(!ci_resp.refs.is_empty());

        // Path prefix scoping respects directory boundaries.
        let mut pref_req = SymbolRequest::new("/repo", "parse_record");
        pref_req.path_prefix = Some("src/sub".into());
        let pref_resp = index.query(&repo.view, &pref_req, repo.reader());
        assert_eq!(pref_resp.defs.len(), 1);
        assert_eq!(pref_resp.defs[0].path, "src/sub/deep/parser.rs");

        // Kind filtering.
        let mut kind_req = SymbolRequest::new("/repo", "parse_record");
        kind_req.kind_filter = Some(SymbolKind::Struct);
        let kind_resp = index.query(&repo.view, &kind_req, repo.reader());
        assert_eq!(kind_resp.defs.len(), 0);
    }

    #[test]
    fn deduplication_across_worktrees_sharing_blob_id() {
        let shared_lib = r#"
pub struct Cache {
    cap: usize,
}

impl Cache {
    pub fn lookup(&self, key: &str) -> bool {
        !key.is_empty() && self.cap > 0
    }
}
"#;
        let wt1_main = "fn main() {\n    let c = Cache { cap: 4 };\n    c.lookup(\"v1\");\n}\n";
        let wt2_main = "fn main() {\n    let c = Cache { cap: 8 };\n    c.lookup(\"v2\");\n}\n";
        let unrelated = "pub fn something_else() -> i32 { 42 }\n";

        let mut blobs = HashMap::new();
        let mut put = |s: &str| {
            let b = s.as_bytes().to_vec();
            let id = BlobId::hash_git_blob(&b);
            blobs.insert(id, b);
            id
        };

        let id_lib = put(shared_lib);
        let id_wt1 = put(wt1_main);
        let id_wt2 = put(wt2_main);
        let id_unrel = put(unrelated);

        let wt1 = WorktreeView::from_entries([
            ("src/cache.rs".into(), id_lib),
            ("src/main.rs".into(), id_wt1),
            ("src/other.rs".into(), id_unrel),
        ]);
        let wt2 = WorktreeView::from_entries([
            ("src/cache.rs".into(), id_lib), // Exact same BlobId as wt1!
            ("src/main.rs".into(), id_wt2),  // Divergent uncommitted edit in wt2!
            ("src/other.rs".into(), id_unrel),
        ]);

        let reader = |id: BlobId, _path: &str| blobs.get(&id).map(|v| v.as_slice());
        let index = SymbolIndex::new();

        // Query on worktree #1: parses `src/cache.rs` and `src/main.rs`, skips `src/other.rs`
        // via fast byte prefilter!
        let r1 = index.query(&wt1, &SymbolRequest::new("/wt1", "lookup"), reader);
        assert_eq!(r1.defs.len(), 1);
        assert_eq!(r1.refs.len(), 1);
        assert!(r1.refs[0].snippet.contains("\"v1\""));
        assert_eq!(index.stats().parse_count, 2);

        // Query on worktree #2: reuses cached `id_lib` without re-parsing, parses ONLY `id_wt2`!
        let r2 = index.query(&wt2, &SymbolRequest::new("/wt2", "lookup"), reader);
        assert_eq!(r2.defs.len(), 1);
        assert_eq!(r2.refs.len(), 1);
        assert!(r2.refs[0].snippet.contains("\"v2\""));
        assert_eq!(
            index.stats().parse_count,
            3,
            "shared BlobId across worktrees must be parsed ONCE"
        );
        assert!(index.stats().cache_hits >= 1);

        // Qualified query `Cache::lookup` works cleanly from cache with 0 new parses!
        let r3 = index.query(&wt2, &SymbolRequest::new("/wt2", "Cache::lookup"), reader);
        assert_eq!(r3.defs.len(), 1);
        assert_eq!(r3.defs[0].name, "lookup");
        assert_eq!(index.stats().parse_count, 3);

        // Eager parallel indexing deduplicates already-cached blobs.
        let newly_indexed = index.index_worktree(&wt1, reader);
        assert_eq!(newly_indexed, 1, "only src/other.rs was uncached");
        assert_eq!(index.cached_blob_count(), 4);

        // Re-indexing wt2 parses 0 blobs because all its blobs are now cached.
        assert_eq!(index.index_worktree(&wt2, reader), 0);
    }

    #[test]
    fn disk_cache_persistence_gc_and_concurrency() {
        let tmp = tempfile::tempdir().unwrap();
        let cache_file = tmp.path().join("symbols.v1.json");

        let mut repo = TestRepo::new();
        let id_a = repo.add_file("src/a.rs", "pub fn alpha() -> i32 { 1 }\n");
        let id_b = repo.add_file("src/b.rs", "pub fn beta() -> i32 { alpha() }\n");

        // Populate store and persist to disk.
        let store1 = Arc::new(SymbolStore::with_disk_cache(&cache_file));
        let idx1 = SymbolIndex::with_store(Arc::clone(&store1));
        assert_eq!(idx1.index_worktree(&repo.view, repo.reader()), 2);
        assert!(store1.flush_disk_cache().unwrap());
        assert!(cache_file.exists());

        // Reload in a brand-new SymbolStore -> 0 parses needed!
        let store2 = Arc::new(SymbolStore::with_disk_cache(&cache_file));
        assert_eq!(store2.len(), 2);
        let idx2 = Arc::new(SymbolIndex::with_store(store2));

        // Hammer concurrently from 8 threads.
        let blobs = Arc::new(repo.blobs.clone());
        let view = Arc::new(repo.view.clone());
        let mut handles = Vec::new();
        for _ in 0..8 {
            let idx = Arc::clone(&idx2);
            let b = Arc::clone(&blobs);
            let v = Arc::clone(&view);
            handles.push(thread::spawn(move || {
                let resp = idx.query(&*v, &SymbolRequest::new("/repo", "alpha"), |id, _| {
                    b.get(&id).cloned()
                });
                assert_eq!(resp.defs.len(), 1);
                assert_eq!(resp.refs.len(), 1);
                assert!(resp.refs[0].is_call);
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(idx2.stats().parse_count, 0, "disk-loaded cache must serve 0 parses");

        // GC evicts unreferenced blobs.
        let mut live = HashSet::new();
        live.insert(id_a);
        assert_eq!(idx2.gc_unreferenced(&live), 1);
        assert!(idx2.store().contains(id_a));
        assert!(!idx2.store().contains(id_b));
    }
}
