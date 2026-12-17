use std::collections::{BTreeMap, HashMap};

use ferret_proto::{BlobId, SymbolKind, SymbolRequest};
use ferret_sym::{
    extract_blob_symbols, slice_definition_body, Language, PathTier, SymbolIndex, WorktreeView,
};

#[test]
fn rust_edge_cases_generics_doc_comments_macro_calls_and_raw_idents() {
    let src = r#"
/// Doc comment referencing compute_value() must be ignored!
/** Block doc comment referencing compute_value() must be ignored! */
pub struct GenericBox<T> {
    pub inner: T,
}

pub struct TupleWrap(pub usize);
pub struct UnitMarker;

pub mod helpers {
    pub fn compute_value<T: Copy>(x: T) -> T {
        x
    }
}

pub fn r#match(x: i32) -> i32 {
    x + 1
}

impl<T> GenericBox<T> {
    pub fn unwrap_inner(self) -> T {
        self.inner
    }
}

fn caller() {
    let v = helpers::compute_value::<i32>(10);
    assert_eq!(helpers::compute_value(v), 10);
    println!("compute_value() inside format string");
    let _m = r#match(v);
    let b = GenericBox { inner: v };
    let _ = b.unwrap_inner();
}
"#;

    let syms = extract_blob_symbols(Language::Rust, src.as_bytes()).unwrap();
    assert!(syms
        .defs
        .iter()
        .any(|d| d.name == "GenericBox" && d.kind == SymbolKind::Struct));
    assert!(syms
        .defs
        .iter()
        .any(|d| d.name == "TupleWrap" && d.kind == SymbolKind::Struct));
    assert!(syms
        .defs
        .iter()
        .any(|d| d.name == "UnitMarker" && d.kind == SymbolKind::Struct));
    assert!(syms
        .defs
        .iter()
        .any(|d| d.name == "helpers" && d.kind == SymbolKind::Module));
    assert!(syms
        .defs
        .iter()
        .any(|d| d.name == "match" && d.kind == SymbolKind::Function));
    assert!(syms.defs.iter().any(|d| {
        d.name == "unwrap_inner"
            && d.kind == SymbolKind::Method
            && d.container.as_deref() == Some("GenericBox")
    }));

    // `compute_value` calls: turbofish call AND call inside `assert_eq!(...)`, ZERO from doc comments or println string!
    let cv_refs: Vec<_> = syms
        .refs
        .iter()
        .filter(|r| r.name == "compute_value")
        .collect();
    assert_eq!(cv_refs.len(), 2, "got: {cv_refs:?}");
    assert!(cv_refs.iter().all(|r| r.is_call));

    // Raw identifier `r#match(v)` call.
    let match_refs: Vec<_> = syms.refs.iter().filter(|r| r.name == "match").collect();
    assert_eq!(match_refs.len(), 1);
    assert!(match_refs[0].is_call);
}

#[test]
fn python_edge_cases_async_nested_type_alias_and_typed_const() {
    let src = r#"
from pkg.mod import fetch_remote as fr

MAX_CONCURRENCY: int = 16
type Point = tuple[int, int]

async def fetch_remote(
    url: str,
    timeout: float = 5.0,
) -> bytes:
    """fetch_remote() inside docstring"""
    raw = r"fetch_remote() raw"
    raw_b = b"fetch_remote() bytes"
    return raw.encode() + raw_b

class Client:
    async def send(self, url: str) -> bytes:
        def local_helper() -> str:
            return url
        return await fetch_remote(local_helper())
"#;

    let syms = extract_blob_symbols(Language::Python, src.as_bytes()).unwrap();
    assert!(syms
        .defs
        .iter()
        .any(|d| d.name == "MAX_CONCURRENCY" && d.kind == SymbolKind::Const));
    assert!(syms
        .defs
        .iter()
        .any(|d| d.name == "Point" && d.kind == SymbolKind::Type));
    assert!(syms
        .defs
        .iter()
        .any(|d| d.name == "fetch_remote" && d.kind == SymbolKind::Function));
    assert!(syms.defs.iter().any(|d| {
        d.name == "send"
            && d.kind == SymbolKind::Method
            && d.container.as_deref() == Some("Client")
    }));
    // Nested def inside method is Function (not Method).
    assert!(syms
        .defs
        .iter()
        .any(|d| d.name == "local_helper" && d.kind == SymbolKind::Function));

    // `fetch_remote`: 1 plain mention in import + 1 real call in `send`; strings/docstring ignored.
    let fr_refs: Vec<_> = syms
        .refs
        .iter()
        .filter(|r| r.name == "fetch_remote")
        .collect();
    assert_eq!(fr_refs.len(), 2, "got: {fr_refs:?}");
    assert_eq!(fr_refs.iter().filter(|r| r.is_call).count(), 1);
    assert_eq!(fr_refs.iter().filter(|r| !r.is_call).count(), 1);
}

#[test]
fn typescript_edge_cases_abstract_optional_chaining_generics_and_field_arrows() {
    let src = r#"
export abstract class BaseService {
    abstract process(id: string): void;
}

export class UserService extends BaseService {
    handleEvent = (ev: string): number => {
        return ev.length;
    };

    process(id: string): void {
        const parsed = parseJson<string>(id);
        this.handleEvent(parsed);
    }
}

export function parseJson<T>(raw: string): T {
    return JSON.parse(raw) as T;
}

export function run(svc?: UserService) {
    svc?.process("123");
    svc?.handleEvent?.("ping");
}
"#;

    let syms = extract_blob_symbols(Language::TypeScript, src.as_bytes()).unwrap();
    assert!(syms
        .defs
        .iter()
        .any(|d| d.name == "BaseService" && d.kind == SymbolKind::Class));
    assert!(syms
        .defs
        .iter()
        .any(|d| d.name == "UserService" && d.kind == SymbolKind::Class));
    assert!(syms.defs.iter().any(|d| {
        d.name == "handleEvent"
            && d.kind == SymbolKind::Method
            && d.container.as_deref() == Some("UserService")
    }));
    assert!(syms
        .defs
        .iter()
        .any(|d| d.name == "parseJson" && d.kind == SymbolKind::Function));

    // Generic call `parseJson<string>(id)`.
    let pj_refs: Vec<_> = syms.refs.iter().filter(|r| r.name == "parseJson").collect();
    assert_eq!(pj_refs.len(), 1, "got: {pj_refs:?}");
    assert!(pj_refs[0].is_call);

    // Optional chaining calls `svc?.process(...)` and `svc?.handleEvent?.(...)`.
    let proc_calls: Vec<_> = syms
        .refs
        .iter()
        .filter(|r| r.name == "process" && r.is_call)
        .collect();
    assert_eq!(proc_calls.len(), 1);
    let he_calls: Vec<_> = syms
        .refs
        .iter()
        .filter(|r| r.name == "handleEvent" && r.is_call)
        .collect();
    assert_eq!(he_calls.len(), 2, "got: {he_calls:?}");
}

#[test]
fn go_edge_cases_grouped_const_type_generics_and_interface_methods() {
    let src = r#"package collections

const (
	StatusOK  = 200
	StatusErr = 500
)

type (
	Pair struct {
		A int
		B int
	}
	AliasInt = int
)

type Store interface {
	Put(key string, val int) error
}

type Set[T comparable] struct {
	items map[T]struct{}
}

func (s *Set[T]) Add(v T) {
	s.items[v] = struct{}{}
}

func MapSlice[T any](xs []T) []T {
	return xs
}

func demo(s *Set[int]) {
	s.Add(1)
	_ = MapSlice[int]([]int{1, 2})
}
"#;

    let syms = extract_blob_symbols(Language::Go, src.as_bytes()).unwrap();
    assert!(syms
        .defs
        .iter()
        .any(|d| d.name == "StatusOK" && d.kind == SymbolKind::Const));
    assert!(syms
        .defs
        .iter()
        .any(|d| d.name == "StatusErr" && d.kind == SymbolKind::Const));
    assert!(syms
        .defs
        .iter()
        .any(|d| d.name == "Pair" && d.kind == SymbolKind::Struct));
    assert!(syms
        .defs
        .iter()
        .any(|d| d.name == "AliasInt" && d.kind == SymbolKind::Type));
    assert!(syms.defs.iter().any(|d| {
        d.name == "Put"
            && d.kind == SymbolKind::Method
            && d.container.as_deref() == Some("Store")
    }));
    assert!(syms.defs.iter().any(|d| {
        d.name == "Add"
            && d.kind == SymbolKind::Method
            && d.container.as_deref() == Some("Set")
    }));
    assert!(syms
        .defs
        .iter()
        .any(|d| d.name == "MapSlice" && d.kind == SymbolKind::Function));

    let add_refs: Vec<_> = syms.refs.iter().filter(|r| r.name == "Add").collect();
    assert_eq!(add_refs.len(), 1);
    assert!(add_refs[0].is_call);

    let map_refs: Vec<_> = syms.refs.iter().filter(|r| r.name == "MapSlice").collect();
    assert_eq!(map_refs.len(), 1, "got: {map_refs:?}");
    assert!(map_refs[0].is_call);
}

#[test]
fn c_and_cpp_edge_cases_anon_typedef_pointer_fn_inheritance_and_templates() {
    let c_src = r#"
typedef struct {
    int width;
    int height;
} Rect;

typedef struct Ops {
    int (*dispatch)(int code);
} Ops;

const char *find_label(int id) {
    return id == 0 ? "find_label()" : "other";
}

int run_ops(Ops *ops) {
    const char *lbl = find_label(1);
    (void)lbl;
    return ops->dispatch(7);
}
"#;
    let c_syms = extract_blob_symbols(Language::C, c_src.as_bytes()).unwrap();
    let rect = c_syms.defs.iter().find(|d| d.name == "Rect").unwrap();
    assert_eq!(rect.kind, SymbolKind::Struct);
    assert!(
        rect.signature.contains("Rect"),
        "anonymous typedef struct signature should contain alias name: {:?}",
        rect.signature
    );

    assert!(c_syms
        .defs
        .iter()
        .any(|d| d.name == "find_label" && d.kind == SymbolKind::Function));
    let fl_refs: Vec<_> = c_syms
        .refs
        .iter()
        .filter(|r| r.name == "find_label")
        .collect();
    assert_eq!(fl_refs.len(), 1);
    assert!(fl_refs[0].is_call);

    let disp_refs: Vec<_> = c_syms
        .refs
        .iter()
        .filter(|r| r.name == "dispatch" && r.is_call)
        .collect();
    assert_eq!(disp_refs.len(), 1);

    let cpp_src = r#"
class Base {
public:
    virtual ~Base() {}
};

class Derived final : public Base {
public:
    int compute(int x) const { return x * 2; }
};

template <typename T>
T clamp_val(T v, T hi) {
    return v > hi ? hi : v;
}

int main() {
    Derived *d = new Derived();
    int r = clamp_val<int>(d->compute(5), 20);
    return r;
}
"#;
    let cpp_syms = extract_blob_symbols(Language::Cpp, cpp_src.as_bytes()).unwrap();
    assert!(cpp_syms
        .defs
        .iter()
        .any(|d| d.name == "Derived" && d.kind == SymbolKind::Class));
    assert!(cpp_syms.defs.iter().any(|d| {
        d.name == "compute"
            && d.kind == SymbolKind::Method
            && d.container.as_deref() == Some("Derived")
    }));
    assert!(cpp_syms
        .defs
        .iter()
        .any(|d| d.name == "clamp_val" && d.kind == SymbolKind::Function));

    let cv_def = cpp_syms
        .defs
        .iter()
        .find(|d| d.name == "clamp_val")
        .unwrap();
    let (cv_body, _) = slice_definition_body(cpp_src.as_bytes(), cv_def.byte_range, 50);
    assert!(cv_body.contains("template <typename T>"));

    let cv_calls: Vec<_> = cpp_syms
        .refs
        .iter()
        .filter(|r| r.name == "clamp_val" && r.is_call)
        .collect();
    assert_eq!(cv_calls.len(), 1);
    let comp_calls: Vec<_> = cpp_syms
        .refs
        .iter()
        .filter(|r| r.name == "compute" && r.is_call)
        .collect();
    assert_eq!(comp_calls.len(), 1);
}

#[test]
fn query_edge_cases_crlf_empty_limits_exact_vs_ci_external_and_prefilter_scale() {
    // 1. CRLF handling: zero stray `\r` in body, signature, or snippet.
    let crlf_src = "pub fn win_fn(x: i32) -> i32 {\r\n    x + 1\r\n}\r\nfn use_it() {\r\n    win_fn(9);\r\n}\r\n";
    let id_crlf = BlobId::hash_git_blob(crlf_src.as_bytes());
    let mut blobs: HashMap<BlobId, Vec<u8>> = HashMap::new();
    blobs.insert(id_crlf, crlf_src.as_bytes().to_vec());

    // Exact vs case-insensitive: when BOTH `ExactSym` and `exactsym` exist, querying `exactsym`
    // returns ONLY `exactsym` (no fallback pollution).
    let case_src = "pub fn ExactSym() {}\npub fn exactsym() {}\nfn caller() { exactsym(); ExactSym(); }\n";
    let id_case = BlobId::hash_git_blob(case_src.as_bytes());
    blobs.insert(id_case, case_src.as_bytes().to_vec());

    // External symbol (0 definitions in repo, only call sites).
    let ext_src = "fn run() {\n    external_api(1);\n    external_api(2);\n}\n";
    let id_ext = BlobId::hash_git_blob(ext_src.as_bytes());
    blobs.insert(id_ext, ext_src.as_bytes().to_vec());

    // Add 300 unrelated files to verify SIMD prefilter skips Tree-sitter parsing on cold query!
    let mut btree: BTreeMap<String, BlobId> = BTreeMap::new();
    btree.insert("src/win.rs".into(), id_crlf);
    btree.insert("src/cases.rs".into(), id_case);
    btree.insert("src/ext.rs".into(), id_ext);
    for i in 0..300 {
        let code = format!("pub fn unrelated_func_{i}(v: usize) -> usize {{ v + {i} }}\n");
        let id = BlobId::hash_git_blob(code.as_bytes());
        blobs.insert(id, code.into_bytes());
        btree.insert(format!("src/generated_mod_{i}.rs"), id);
    }

    let index = SymbolIndex::new();
    let reader = |id: BlobId, _p: &str| blobs.get(&id).map(|v| v.as_slice());

    // Cold query for `win_fn` across 303 files parses ONLY 1 file!
    let resp = index.query(&btree, &SymbolRequest::new("/repo", "win_fn"), reader);
    assert_eq!(index.stats().parse_count, 1, "prefilter must skip 302 unrelated files");
    assert_eq!(resp.defs.len(), 1);
    assert!(!resp.defs[0].body.contains('\r'));
    assert!(!resp.defs[0].signature.contains('\r'));
    assert_eq!(resp.refs.len(), 1);
    assert!(!resp.refs[0].snippet.contains('\r'));

    // Empty/whitespace query returns empty response cleanly.
    let empty = index.query(&btree, &SymbolRequest::new("/repo", "   "), reader);
    assert!(empty.defs.is_empty() && empty.refs.is_empty());

    // `body_max_lines = 0`, `max_defs = 0`, `max_call_sites = 0`.
    let mut zero_body = SymbolRequest::new("/repo", "win_fn");
    zero_body.body_max_lines = 0;
    let zb = index.query(&btree, &zero_body, reader);
    assert_eq!(zb.defs[0].body, "");
    assert_eq!(zb.defs[0].truncated_lines, 3);

    let mut zero_limits = SymbolRequest::new("/repo", "win_fn");
    zero_limits.max_defs = 0;
    zero_limits.max_call_sites = 0;
    let zl = index.query(&btree, &zero_limits, reader);
    assert_eq!(zl.defs.len(), 0);
    assert_eq!(zl.total_defs, 1);
    assert_eq!(zl.refs.len(), 0);
    assert_eq!(zl.total_refs, 1);

    // Exact match takes strict precedence over different-case symbol.
    let exact_resp = index.query(&btree, &SymbolRequest::new("/repo", "exactsym"), reader);
    assert_eq!(exact_resp.defs.len(), 1);
    assert_eq!(exact_resp.defs[0].name, "exactsym");
    assert_eq!(exact_resp.refs.len(), 1);
    assert!(exact_resp.refs[0].snippet.contains("exactsym()"));

    // External symbol with 0 defs still returns call sites.
    let ext_resp = index.query(&btree, &SymbolRequest::new("/repo", "external_api"), reader);
    assert_eq!(ext_resp.total_defs, 0);
    assert_eq!(ext_resp.refs.len(), 2);
    assert!(ext_resp.refs.iter().all(|r| r.is_call));

    // Path prefix boundary check: `src/win` must NOT match `src/win.rs`, exact `src/win.rs` MUST match!
    let mut bad_pref = SymbolRequest::new("/repo", "win_fn");
    bad_pref.path_prefix = Some("src/win".into());
    assert_eq!(index.query(&btree, &bad_pref, reader).defs.len(), 0);

    let mut exact_file_pref = SymbolRequest::new("/repo", "win_fn");
    exact_file_pref.path_prefix = Some("./src/win.rs".into());
    assert_eq!(index.query(&btree, &exact_file_pref, reader).defs.len(), 1);

    // PathTier classification sanity checks.
    assert_eq!(PathTier::classify("src/lib.rs"), PathTier::Source);
    assert_eq!(PathTier::classify("tests/e2e.rs"), PathTier::Test);
    assert_eq!(PathTier::classify("pkg/foo_test.go"), PathTier::Test);
    assert_eq!(PathTier::classify("web/App.spec.tsx"), PathTier::Test);
    assert_eq!(PathTier::classify("docs/guide.rs"), PathTier::Docs);
    assert_eq!(PathTier::classify("vendor/dep/a.go"), PathTier::Generated);
    assert_eq!(PathTier::classify("web/bundle.min.js"), PathTier::Generated);

    // Slice WorktreeFiles impl works directly.
    let slice_entries: Vec<(&str, BlobId)> = vec![("src/win.rs", id_crlf)];
    let via_slice = index.query(
        slice_entries.as_slice(),
        &SymbolRequest::new("/repo", "win_fn"),
        reader,
    );
    assert_eq!(via_slice.defs.len(), 1);
    let _ = WorktreeView::new();
}
