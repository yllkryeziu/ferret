use std::cell::RefCell;
use std::collections::HashSet;

use ferret_proto::SymbolKind;
use memchr::memchr_iter;
use tree_sitter::{Node, Parser};

use crate::error::SymError;
use crate::lang::Language;
use crate::model::{BlobSymbols, ExtractedDef, ExtractedRef};

const MAX_SIGNATURE_CHARS: usize = 240;
const MAX_SNIPPET_CHARS: usize = 240;

thread_local! {
    static TL_PARSER: RefCell<Parser> = RefCell::new(Parser::new());
}

/// Parses `source` with Tree-sitter for `lang` and extracts all symbol definitions and
/// non-comment/non-string references (distinguishing call expressions from plain mentions).
pub fn extract_blob_symbols(lang: Language, source: &[u8]) -> Result<BlobSymbols, SymError> {
    let tree = TL_PARSER.with(|cell| {
        let mut parser = cell.borrow_mut();
        parser
            .set_language(&lang.ts_language())
            .map_err(|source| SymError::LanguageLoad { lang, source })?;
        parser
            .parse(source, None)
            .ok_or(SymError::ParseFailed { lang })
    })?;

    let lines = LineIndex::new(source);
    let root = tree.root_node();

    let mut defs = Vec::new();
    let mut def_name_nodes = HashSet::new();
    let mut visited_defs = HashSet::new();
    let mut scope_stack: Vec<ScopeFrame> = Vec::new();

    collect_defs(
        lang,
        root,
        source,
        &lines,
        &mut scope_stack,
        &mut visited_defs,
        &mut def_name_nodes,
        &mut defs,
    );

    let mut refs = Vec::new();
    let mut callee_nodes = HashSet::new();
    collect_refs(
        lang,
        root,
        source,
        &lines,
        &def_name_nodes,
        &mut callee_nodes,
        &mut refs,
    );

    Ok(BlobSymbols {
        language: lang,
        defs,
        refs,
    })
}

/// Convenience wrapper that detects the language from `path` before parsing.
pub fn extract_blob_symbols_for_path(
    path: &str,
    source: &[u8],
) -> Result<Option<BlobSymbols>, SymError> {
    let Some(lang) = Language::from_path(path) else {
        return Ok(None);
    };
    extract_blob_symbols(lang, source).map(Some)
}

#[derive(Debug, Clone)]
struct ScopeFrame {
    name: String,
    is_type_container: bool,
}

/// Fast byte-offset <-> 1-based line-number table built once per blob.
struct LineIndex<'a> {
    source: &'a [u8],
    /// Byte offset of the start of each 0-based line.
    starts: Vec<usize>,
}

impl<'a> LineIndex<'a> {
    fn new(source: &'a [u8]) -> Self {
        let mut starts = Vec::with_capacity((source.len() / 32).max(16));
        starts.push(0);
        for nl in memchr_iter(b'\n', source) {
            starts.push(nl + 1);
        }
        Self { source, starts }
    }

    /// Returns 1-based line number containing `byte_offset`.
    #[inline]
    fn line_for_byte(&self, byte_offset: usize) -> u32 {
        let clamped = byte_offset.min(self.source.len());
        let idx = self.starts.partition_point(|&s| s <= clamped);
        idx.max(1) as u32
    }

    /// Returns `(start_byte, end_byte_excluding_crlf)` for a 1-based line number.
    #[inline]
    fn line_byte_range(&self, line_1based: u32) -> (usize, usize) {
        let idx = (line_1based as usize).saturating_sub(1);
        if idx >= self.starts.len() {
            return (self.source.len(), self.source.len());
        }
        let start = self.starts[idx];
        let raw_end = if idx + 1 < self.starts.len() {
            self.starts[idx + 1]
        } else {
            self.source.len()
        };
        let mut end = raw_end;
        if end > start && self.source[end - 1] == b'\n' {
            end -= 1;
        }
        if end > start && self.source[end - 1] == b'\r' {
            end -= 1;
        }
        (start, end)
    }

    fn snippet_for_line(&self, line_1based: u32) -> String {
        let (start, end) = self.line_byte_range(line_1based);
        let text = String::from_utf8_lossy(&self.source[start..end]);
        truncate_chars(text.trim(), MAX_SNIPPET_CHARS)
    }

    /// Computes `(start_line, end_line, byte_range)` for a definition node, trimming trailing
    /// newlines and aligning cleanly to line boundaries when nothing else shares the line.
    fn def_span(&self, node: Node<'_>) -> (u32, u32, (usize, usize)) {
        let raw_start = node.start_byte().min(self.source.len());
        let mut raw_end = node.end_byte().min(self.source.len()).max(raw_start);
        while raw_end > raw_start && matches!(self.source[raw_end - 1], b'\n' | b'\r') {
            raw_end -= 1;
        }

        let start_line = self.line_for_byte(raw_start);
        let end_line = if raw_end > raw_start {
            self.line_for_byte(raw_end - 1)
        } else {
            start_line
        };

        let (ls, _) = self.line_byte_range(start_line);
        let aligned_start = if self.source[ls..raw_start]
            .iter()
            .all(|b| matches!(b, b' ' | b'\t'))
        {
            ls
        } else {
            raw_start
        };

        let (_, le) = self.line_byte_range(end_line);
        let aligned_end = if raw_end <= le
            && self.source[raw_end..le]
                .iter()
                .all(|b| matches!(b, b' ' | b'\t' | b';'))
        {
            // Include a trailing semicolon (e.g. C/C++ struct/class/typedef) if directly attached.
            let mut end = raw_end;
            while end < le && self.source[end] == b';' {
                end += 1;
            }
            end
        } else {
            raw_end
        };

        (start_line, end_line, (aligned_start, aligned_end))
    }
}

fn node_text<'a>(node: Node<'_>, source: &'a [u8]) -> &'a str {
    let start = node.start_byte().min(source.len());
    let end = node.end_byte().min(source.len()).max(start);
    std::str::from_utf8(&source[start..end]).unwrap_or("")
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let collected: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{collected}...")
    } else {
        collected
    }
}

fn collapse_ws(s: &str) -> String {
    let mut out = String::with_capacity(s.len().min(MAX_SIGNATURE_CHARS + 16));
    let mut prev_ws = false;
    for ch in s.trim().chars() {
        if ch.is_whitespace() {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            out.push(ch);
            prev_ws = false;
        }
    }
    truncate_chars(&out, MAX_SIGNATURE_CHARS)
}

fn extract_signature(
    sig_node: Node<'_>,
    body_start: Option<usize>,
    source: &[u8],
    lines: &LineIndex<'_>,
) -> String {
    let start = sig_node.start_byte().min(source.len());
    if let Some(body) = body_start {
        if body > start && body <= source.len() {
            let slice = String::from_utf8_lossy(&source[start..body]);
            let collapsed = collapse_ws(&slice);
            if !collapsed.is_empty() {
                return collapsed;
            }
        }
    }
    let first_line = lines.line_for_byte(start);
    let (ls, le) = lines.line_byte_range(first_line);
    let line_slice = String::from_utf8_lossy(&source[ls..le]);
    truncate_chars(line_slice.trim(), MAX_SIGNATURE_CHARS)
}

#[allow(clippy::too_many_arguments)]
fn push_def(
    name: String,
    kind: SymbolKind,
    container: Option<String>,
    name_node: Node<'_>,
    span_node: Node<'_>,
    sig_node: Node<'_>,
    body_start: Option<usize>,
    source: &[u8],
    lines: &LineIndex<'_>,
    def_name_nodes: &mut HashSet<usize>,
    defs: &mut Vec<ExtractedDef>,
) {
    let name = name.strip_prefix("r#").unwrap_or(&name).to_owned();
    if name.is_empty() {
        return;
    }
    def_name_nodes.insert(name_node.id());
    let (start_line, end_line, byte_range) = lines.def_span(span_node);
    let name_line = lines.line_for_byte(name_node.start_byte());
    let signature = extract_signature(sig_node, body_start, source, lines);
    defs.push(ExtractedDef {
        name,
        kind,
        container,
        start_line,
        end_line,
        name_line,
        signature,
        byte_range,
    });
}

fn current_type_container(scope: &[ScopeFrame]) -> Option<String> {
    scope
        .last()
        .filter(|frame| frame.is_type_container)
        .map(|frame| frame.name.clone())
}

fn current_any_container(scope: &[ScopeFrame]) -> Option<String> {
    scope.last().map(|frame| frame.name.clone())
}

#[allow(clippy::too_many_arguments)]
fn collect_defs(
    lang: Language,
    node: Node<'_>,
    source: &[u8],
    lines: &LineIndex<'_>,
    scope: &mut Vec<ScopeFrame>,
    visited_defs: &mut HashSet<usize>,
    def_name_nodes: &mut HashSet<usize>,
    defs: &mut Vec<ExtractedDef>,
) {
    if is_comment_or_opaque_string(lang, node.kind()) {
        return;
    }

    let pushed_scope = match lang {
        Language::Rust => handle_rust_def(
            node,
            source,
            lines,
            scope,
            visited_defs,
            def_name_nodes,
            defs,
        ),
        Language::Python => handle_python_def(
            node,
            source,
            lines,
            scope,
            visited_defs,
            def_name_nodes,
            defs,
        ),
        Language::TypeScript | Language::Tsx | Language::JavaScript => handle_js_ts_def(
            node,
            source,
            lines,
            scope,
            visited_defs,
            def_name_nodes,
            defs,
        ),
        Language::Go => handle_go_def(
            node,
            source,
            lines,
            scope,
            visited_defs,
            def_name_nodes,
            defs,
        ),
        Language::C | Language::Cpp => handle_c_cpp_def(
            node,
            source,
            lines,
            scope,
            visited_defs,
            def_name_nodes,
            defs,
        ),
    };

    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        collect_defs(
            lang,
            child,
            source,
            lines,
            scope,
            visited_defs,
            def_name_nodes,
            defs,
        );
    }

    if pushed_scope {
        scope.pop();
    }
}

// ============================================================================
// Rust definitions
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn handle_rust_def(
    node: Node<'_>,
    source: &[u8],
    lines: &LineIndex<'_>,
    scope: &mut Vec<ScopeFrame>,
    visited_defs: &mut HashSet<usize>,
    def_name_nodes: &mut HashSet<usize>,
    defs: &mut Vec<ExtractedDef>,
) -> bool {
    match node.kind() {
        "impl_item" => {
            if let Some(ty) = node.child_by_field_name("type") {
                let name = extract_rust_base_type_name(ty, source);
                if !name.is_empty() {
                    scope.push(ScopeFrame {
                        name,
                        is_type_container: true,
                    });
                    return true;
                }
            }
            false
        }
        "trait_item" => {
            if visited_defs.insert(node.id()) {
                if let Some(name_node) = node.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_owned();
                    let body_start = node.child_by_field_name("body").map(|n| n.start_byte());
                    push_def(
                        name.clone(),
                        SymbolKind::Trait,
                        current_any_container(scope),
                        name_node,
                        node,
                        node,
                        body_start,
                        source,
                        lines,
                        def_name_nodes,
                        defs,
                    );
                    scope.push(ScopeFrame {
                        name,
                        is_type_container: true,
                    });
                    return true;
                }
            }
            false
        }
        "function_item" => {
            if visited_defs.insert(node.id()) {
                if let Some(name_node) = node.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_owned();
                    let container = current_type_container(scope);
                    let kind = if container.is_some() {
                        SymbolKind::Method
                    } else {
                        SymbolKind::Function
                    };
                    let body_start = node.child_by_field_name("body").map(|n| n.start_byte());
                    push_def(
                        name.clone(),
                        kind,
                        container,
                        name_node,
                        node,
                        node,
                        body_start,
                        source,
                        lines,
                        def_name_nodes,
                        defs,
                    );
                    scope.push(ScopeFrame {
                        name,
                        is_type_container: false,
                    });
                    return true;
                }
            }
            false
        }
        "function_signature_item" => {
            if visited_defs.insert(node.id()) {
                if let Some(name_node) = node.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_owned();
                    let container = current_type_container(scope);
                    let kind = if container.is_some() {
                        SymbolKind::Method
                    } else {
                        SymbolKind::Function
                    };
                    push_def(
                        name,
                        kind,
                        container,
                        name_node,
                        node,
                        node,
                        None,
                        source,
                        lines,
                        def_name_nodes,
                        defs,
                    );
                }
            }
            false
        }
        "struct_item" | "union_item" => {
            if visited_defs.insert(node.id()) {
                if let Some(name_node) = node.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_owned();
                    let body_start = node.child_by_field_name("body").map(|n| n.start_byte());
                    push_def(
                        name,
                        SymbolKind::Struct,
                        current_any_container(scope),
                        name_node,
                        node,
                        node,
                        body_start,
                        source,
                        lines,
                        def_name_nodes,
                        defs,
                    );
                }
            }
            false
        }
        "enum_item" => {
            if visited_defs.insert(node.id()) {
                if let Some(name_node) = node.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_owned();
                    let body_start = node.child_by_field_name("body").map(|n| n.start_byte());
                    push_def(
                        name,
                        SymbolKind::Enum,
                        current_any_container(scope),
                        name_node,
                        node,
                        node,
                        body_start,
                        source,
                        lines,
                        def_name_nodes,
                        defs,
                    );
                }
            }
            false
        }
        "type_item" => {
            if visited_defs.insert(node.id()) {
                if let Some(name_node) = node.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_owned();
                    push_def(
                        name,
                        SymbolKind::Type,
                        current_any_container(scope),
                        name_node,
                        node,
                        node,
                        None,
                        source,
                        lines,
                        def_name_nodes,
                        defs,
                    );
                }
            }
            false
        }
        "const_item" | "static_item" => {
            if visited_defs.insert(node.id()) {
                if let Some(name_node) = node.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_owned();
                    push_def(
                        name,
                        SymbolKind::Const,
                        current_any_container(scope),
                        name_node,
                        node,
                        node,
                        None,
                        source,
                        lines,
                        def_name_nodes,
                        defs,
                    );
                }
            }
            false
        }
        "macro_definition" => {
            if visited_defs.insert(node.id()) {
                if let Some(name_node) = node.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_owned();
                    let body_start = find_child_by_kind(node, "macro_rule")
                        .map(|n| n.start_byte())
                        .or_else(|| {
                            let text = node_text(node, source);
                            text.find('{').map(|i| node.start_byte() + i)
                        });
                    push_def(
                        name,
                        SymbolKind::Macro,
                        current_any_container(scope),
                        name_node,
                        node,
                        node,
                        body_start,
                        source,
                        lines,
                        def_name_nodes,
                        defs,
                    );
                }
            }
            false
        }
        "mod_item" => {
            if let Some(body) = node.child_by_field_name("body") {
                if visited_defs.insert(node.id()) {
                    if let Some(name_node) = node.child_by_field_name("name") {
                        let name = node_text(name_node, source).to_owned();
                        push_def(
                            name.clone(),
                            SymbolKind::Module,
                            current_any_container(scope),
                            name_node,
                            node,
                            node,
                            Some(body.start_byte()),
                            source,
                            lines,
                            def_name_nodes,
                            defs,
                        );
                        scope.push(ScopeFrame {
                            name,
                            is_type_container: false,
                        });
                        return true;
                    }
                }
            }
            false
        }
        _ => false,
    }
}

fn extract_rust_base_type_name(ty: Node<'_>, source: &[u8]) -> String {
    match ty.kind() {
        "type_identifier" | "identifier" => node_text(ty, source).to_owned(),
        "generic_type" => ty
            .child_by_field_name("type")
            .map(|inner| extract_rust_base_type_name(inner, source))
            .unwrap_or_default(),
        "scoped_type_identifier" => ty
            .child_by_field_name("name")
            .map(|n| node_text(n, source).to_owned())
            .unwrap_or_default(),
        "reference_type" => ty
            .child_by_field_name("type")
            .map(|inner| extract_rust_base_type_name(inner, source))
            .unwrap_or_default(),
        _ => node_text(ty, source)
            .split('<')
            .next()
            .unwrap_or("")
            .trim()
            .to_owned(),
    }
}

// ============================================================================
// Python definitions
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn handle_python_def(
    node: Node<'_>,
    source: &[u8],
    lines: &LineIndex<'_>,
    scope: &mut Vec<ScopeFrame>,
    visited_defs: &mut HashSet<usize>,
    def_name_nodes: &mut HashSet<usize>,
    defs: &mut Vec<ExtractedDef>,
) -> bool {
    match node.kind() {
        "decorated_definition" => {
            if let Some(inner) = node.child_by_field_name("definition") {
                return extract_python_func_or_class(
                    inner,
                    node,
                    source,
                    lines,
                    scope,
                    visited_defs,
                    def_name_nodes,
                    defs,
                );
            }
            false
        }
        "function_definition" | "class_definition" => extract_python_func_or_class(
            node,
            node,
            source,
            lines,
            scope,
            visited_defs,
            def_name_nodes,
            defs,
        ),
        "type_alias_statement" => {
            if visited_defs.insert(node.id()) {
                let mut cursor = node.walk();
                for child in node.named_children(&mut cursor) {
                    if let Some(ident) = find_first_identifier(child) {
                        let name = node_text(ident, source).to_owned();
                        push_def(
                            name,
                            SymbolKind::Type,
                            current_any_container(scope),
                            ident,
                            node,
                            node,
                            None,
                            source,
                            lines,
                            def_name_nodes,
                            defs,
                        );
                        break;
                    }
                }
            }
            false
        }
        "assignment" => {
            // Top-level or direct class-body UPPER_CASE constant assignments.
            let is_top_or_class = node.parent().is_some_and(|p| {
                p.kind() == "expression_statement"
                    && p.parent().is_some_and(|gp| {
                        gp.kind() == "module"
                            || (gp.kind() == "block"
                                && gp
                                    .parent()
                                    .is_some_and(|ggp| ggp.kind() == "class_definition"))
                    })
            });
            if is_top_or_class && visited_defs.insert(node.id()) {
                if let Some(left) = node.child_by_field_name("left") {
                    if left.kind() == "identifier" {
                        let name = node_text(left, source);
                        if is_python_const_name(name) {
                            let span = node.parent().unwrap_or(node);
                            push_def(
                                name.to_owned(),
                                SymbolKind::Const,
                                current_type_container(scope),
                                left,
                                span,
                                node,
                                None,
                                source,
                                lines,
                                def_name_nodes,
                                defs,
                            );
                        }
                    }
                }
            }
            false
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn extract_python_func_or_class(
    inner: Node<'_>,
    span_node: Node<'_>,
    source: &[u8],
    lines: &LineIndex<'_>,
    scope: &mut Vec<ScopeFrame>,
    visited_defs: &mut HashSet<usize>,
    def_name_nodes: &mut HashSet<usize>,
    defs: &mut Vec<ExtractedDef>,
) -> bool {
    if !visited_defs.insert(inner.id()) {
        return false;
    }
    let Some(name_node) = inner.child_by_field_name("name") else {
        return false;
    };
    let name = node_text(name_node, source).to_owned();
    let body_start = inner.child_by_field_name("body").map(|n| n.start_byte());
    match inner.kind() {
        "class_definition" => {
            push_def(
                name.clone(),
                SymbolKind::Class,
                current_any_container(scope),
                name_node,
                span_node,
                inner,
                body_start,
                source,
                lines,
                def_name_nodes,
                defs,
            );
            scope.push(ScopeFrame {
                name,
                is_type_container: true,
            });
            true
        }
        "function_definition" => {
            let container = current_type_container(scope);
            let kind = if container.is_some() {
                SymbolKind::Method
            } else {
                SymbolKind::Function
            };
            push_def(
                name.clone(),
                kind,
                container,
                name_node,
                span_node,
                inner,
                body_start,
                source,
                lines,
                def_name_nodes,
                defs,
            );
            scope.push(ScopeFrame {
                name,
                is_type_container: false,
            });
            true
        }
        _ => false,
    }
}

fn is_python_const_name(name: &str) -> bool {
    if name.len() < 2 || (name.starts_with("__") && name.ends_with("__")) {
        return false;
    }
    let mut has_upper = false;
    for b in name.bytes() {
        if b.is_ascii_uppercase() {
            has_upper = true;
        } else if !b.is_ascii_digit() && b != b'_' {
            return false;
        }
    }
    has_upper
}

// ============================================================================
// TypeScript / TSX / JavaScript definitions
// ============================================================================

fn export_or_self(n: Node<'_>) -> Node<'_> {
    if let Some(parent) = n.parent() {
        if parent.kind() == "export_statement" {
            return parent;
        }
    }
    n
}

#[allow(clippy::too_many_arguments)]
fn handle_js_ts_def(
    node: Node<'_>,
    source: &[u8],
    lines: &LineIndex<'_>,
    scope: &mut Vec<ScopeFrame>,
    visited_defs: &mut HashSet<usize>,
    def_name_nodes: &mut HashSet<usize>,
    defs: &mut Vec<ExtractedDef>,
) -> bool {
    match node.kind() {
        "function_declaration" | "generator_function_declaration" => {
            if visited_defs.insert(node.id()) {
                if let Some(name_node) = node.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_owned();
                    let span = export_or_self(node);
                    let body_start = node.child_by_field_name("body").map(|n| n.start_byte());
                    push_def(
                        name.clone(),
                        SymbolKind::Function,
                        current_any_container(scope),
                        name_node,
                        span,
                        span,
                        body_start,
                        source,
                        lines,
                        def_name_nodes,
                        defs,
                    );
                    scope.push(ScopeFrame {
                        name,
                        is_type_container: false,
                    });
                    return true;
                }
            }
            false
        }
        "class_declaration" | "abstract_class_declaration" => {
            if visited_defs.insert(node.id()) {
                if let Some(name_node) = node.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_owned();
                    let span = export_or_self(node);
                    let body_start = node.child_by_field_name("body").map(|n| n.start_byte());
                    push_def(
                        name.clone(),
                        SymbolKind::Class,
                        current_any_container(scope),
                        name_node,
                        span,
                        span,
                        body_start,
                        source,
                        lines,
                        def_name_nodes,
                        defs,
                    );
                    scope.push(ScopeFrame {
                        name,
                        is_type_container: true,
                    });
                    return true;
                }
            }
            false
        }
        "interface_declaration" => {
            if visited_defs.insert(node.id()) {
                if let Some(name_node) = node.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_owned();
                    let span = export_or_self(node);
                    let body_start = node.child_by_field_name("body").map(|n| n.start_byte());
                    push_def(
                        name.clone(),
                        SymbolKind::Interface,
                        current_any_container(scope),
                        name_node,
                        span,
                        span,
                        body_start,
                        source,
                        lines,
                        def_name_nodes,
                        defs,
                    );
                    scope.push(ScopeFrame {
                        name,
                        is_type_container: true,
                    });
                    return true;
                }
            }
            false
        }
        "type_alias_declaration" => {
            if visited_defs.insert(node.id()) {
                if let Some(name_node) = node.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_owned();
                    let span = export_or_self(node);
                    push_def(
                        name,
                        SymbolKind::Type,
                        current_any_container(scope),
                        name_node,
                        span,
                        span,
                        None,
                        source,
                        lines,
                        def_name_nodes,
                        defs,
                    );
                }
            }
            false
        }
        "enum_declaration" => {
            if visited_defs.insert(node.id()) {
                if let Some(name_node) = node.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_owned();
                    let span = export_or_self(node);
                    let body_start = node.child_by_field_name("body").map(|n| n.start_byte());
                    push_def(
                        name,
                        SymbolKind::Enum,
                        current_any_container(scope),
                        name_node,
                        span,
                        span,
                        body_start,
                        source,
                        lines,
                        def_name_nodes,
                        defs,
                    );
                }
            }
            false
        }
        "method_definition" | "method_signature" | "abstract_method_signature" => {
            if visited_defs.insert(node.id()) {
                if let Some(name_node) = node.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_owned();
                    let body_start = node.child_by_field_name("body").map(|n| n.start_byte());
                    push_def(
                        name.clone(),
                        SymbolKind::Method,
                        current_type_container(scope),
                        name_node,
                        node,
                        node,
                        body_start,
                        source,
                        lines,
                        def_name_nodes,
                        defs,
                    );
                    scope.push(ScopeFrame {
                        name,
                        is_type_container: false,
                    });
                    return true;
                }
            }
            false
        }
        "public_field_definition" | "field_definition" => {
            if visited_defs.insert(node.id()) {
                if let (Some(name_node), Some(value)) = (
                    node.child_by_field_name("name"),
                    node.child_by_field_name("value"),
                ) {
                    if is_js_function_value(value.kind()) {
                        let name = node_text(name_node, source).to_owned();
                        let body_start = value.child_by_field_name("body").map(|n| n.start_byte());
                        push_def(
                            name,
                            SymbolKind::Method,
                            current_type_container(scope),
                            name_node,
                            node,
                            node,
                            body_start,
                            source,
                            lines,
                            def_name_nodes,
                            defs,
                        );
                    }
                }
            }
            false
        }
        "internal_module" | "module" => {
            if visited_defs.insert(node.id()) {
                if let Some(name_node) = node.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_owned();
                    let span = export_or_self(node);
                    let body_start = node.child_by_field_name("body").map(|n| n.start_byte());
                    push_def(
                        name.clone(),
                        SymbolKind::Module,
                        current_any_container(scope),
                        name_node,
                        span,
                        span,
                        body_start,
                        source,
                        lines,
                        def_name_nodes,
                        defs,
                    );
                    scope.push(ScopeFrame {
                        name,
                        is_type_container: false,
                    });
                    return true;
                }
            }
            false
        }
        "lexical_declaration" | "variable_declaration" => {
            if !visited_defs.insert(node.id()) {
                return false;
            }
            let is_const = node_text(node, source).trim_start().starts_with("const");
            let is_top_level = node.parent().is_some_and(|p| {
                p.kind() == "program"
                    || (p.kind() == "export_statement"
                        && p.parent().is_some_and(|gp| gp.kind() == "program"))
            });
            let mut declarators = Vec::new();
            let mut cursor = node.walk();
            for child in node.named_children(&mut cursor) {
                if child.kind() == "variable_declarator" {
                    declarators.push(child);
                }
            }
            let single = declarators.len() == 1;
            let outer_span = export_or_self(node);

            for decl in declarators {
                let Some(name_node) = decl.child_by_field_name("name") else {
                    continue;
                };
                if name_node.kind() != "identifier" {
                    continue;
                }
                let value = decl.child_by_field_name("value");
                let is_fn = value.is_some_and(|v| is_js_function_value(v.kind()));
                let is_class_expr = value.is_some_and(|v| v.kind() == "class");

                let kind = if is_fn {
                    Some(SymbolKind::Function)
                } else if is_class_expr {
                    Some(SymbolKind::Class)
                } else if is_const && is_top_level {
                    Some(SymbolKind::Const)
                } else {
                    None
                };

                if let Some(kind) = kind {
                    let name = node_text(name_node, source).to_owned();
                    let span = if single { outer_span } else { decl };
                    let body_start = value
                        .and_then(|v| v.child_by_field_name("body"))
                        .filter(|b| matches!(b.kind(), "statement_block" | "class_body"))
                        .map(|b| b.start_byte());
                    push_def(
                        name,
                        kind,
                        current_any_container(scope),
                        name_node,
                        span,
                        span,
                        body_start,
                        source,
                        lines,
                        def_name_nodes,
                        defs,
                    );
                }
            }
            false
        }
        _ => false,
    }
}

fn is_js_function_value(kind: &str) -> bool {
    matches!(
        kind,
        "arrow_function" | "function_expression" | "function" | "generator_function"
    )
}

// ============================================================================
// Go definitions
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn handle_go_def(
    node: Node<'_>,
    source: &[u8],
    lines: &LineIndex<'_>,
    scope: &[ScopeFrame],
    visited_defs: &mut HashSet<usize>,
    def_name_nodes: &mut HashSet<usize>,
    defs: &mut Vec<ExtractedDef>,
) -> bool {
    match node.kind() {
        "function_declaration" => {
            if visited_defs.insert(node.id()) {
                if let Some(name_node) = node.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_owned();
                    let body_start = node.child_by_field_name("body").map(|n| n.start_byte());
                    push_def(
                        name,
                        SymbolKind::Function,
                        None,
                        name_node,
                        node,
                        node,
                        body_start,
                        source,
                        lines,
                        def_name_nodes,
                        defs,
                    );
                }
            }
            false
        }
        "method_declaration" => {
            if visited_defs.insert(node.id()) {
                if let Some(name_node) = node.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_owned();
                    let container = node
                        .child_by_field_name("receiver")
                        .and_then(|r| extract_go_receiver_type(r, source));
                    let body_start = node.child_by_field_name("body").map(|n| n.start_byte());
                    push_def(
                        name,
                        SymbolKind::Method,
                        container,
                        name_node,
                        node,
                        node,
                        body_start,
                        source,
                        lines,
                        def_name_nodes,
                        defs,
                    );
                }
            }
            false
        }
        "type_declaration" => {
            if !visited_defs.insert(node.id()) {
                return false;
            }
            let mut specs = Vec::new();
            let mut cursor = node.walk();
            for child in node.named_children(&mut cursor) {
                if matches!(child.kind(), "type_spec" | "type_alias") {
                    specs.push(child);
                }
            }
            let single = specs.len() == 1;
            for spec in specs {
                visited_defs.insert(spec.id());
                let Some(name_node) = spec.child_by_field_name("name") else {
                    continue;
                };
                let name = node_text(name_node, source).to_owned();
                let ty = spec.child_by_field_name("type");
                let kind = match ty.map(|t| t.kind()) {
                    Some("struct_type") => SymbolKind::Struct,
                    Some("interface_type") => SymbolKind::Interface,
                    _ => SymbolKind::Type,
                };
                let span = if single { node } else { spec };
                let body_start = ty.and_then(|t| match t.kind() {
                    "struct_type" => find_child_by_kind(t, "field_declaration_list")
                        .map(|n| n.start_byte()),
                    "interface_type" => {
                        let s = node_text(t, source);
                        s.find('{').map(|i| t.start_byte() + i)
                    }
                    _ => None,
                });
                push_def(
                    name.clone(),
                    kind,
                    None,
                    name_node,
                    span,
                    span,
                    body_start,
                    source,
                    lines,
                    def_name_nodes,
                    defs,
                );
                // Extract interface method signatures with enclosing interface name.
                if let Some(iface) = ty.filter(|t| t.kind() == "interface_type") {
                    let mut ic = iface.walk();
                    for member in iface.named_children(&mut ic) {
                        if matches!(member.kind(), "method_elem" | "method_spec") {
                            if let Some(mname) = member.child_by_field_name("name") {
                                push_def(
                                    node_text(mname, source).to_owned(),
                                    SymbolKind::Method,
                                    Some(name.clone()),
                                    mname,
                                    member,
                                    member,
                                    None,
                                    source,
                                    lines,
                                    def_name_nodes,
                                    defs,
                                );
                            }
                        }
                    }
                }
            }
            false
        }
        "const_declaration" => {
            if !visited_defs.insert(node.id()) {
                return false;
            }
            let mut specs = Vec::new();
            let mut cursor = node.walk();
            for child in node.named_children(&mut cursor) {
                if child.kind() == "const_spec" {
                    specs.push(child);
                }
            }
            let single = specs.len() == 1;
            for spec in specs {
                let span = if single { node } else { spec };
                let mut sc = spec.walk();
                for name_node in spec.children_by_field_name("name", &mut sc) {
                    let name = node_text(name_node, source).to_owned();
                    push_def(
                        name,
                        SymbolKind::Const,
                        None,
                        name_node,
                        span,
                        span,
                        None,
                        source,
                        lines,
                        def_name_nodes,
                        defs,
                    );
                }
            }
            false
        }
        "var_declaration" => {
            let is_top = node.parent().is_some_and(|p| p.kind() == "source_file");
            if is_top && visited_defs.insert(node.id()) {
                let mut specs = Vec::new();
                let mut cursor = node.walk();
                for child in node.named_children(&mut cursor) {
                    if child.kind() == "var_spec" {
                        specs.push(child);
                    }
                }
                let single = specs.len() == 1;
                for spec in specs {
                    let span = if single { node } else { spec };
                    let mut sc = spec.walk();
                    for name_node in spec.children_by_field_name("name", &mut sc) {
                        let name = node_text(name_node, source).to_owned();
                        push_def(
                            name,
                            SymbolKind::Variable,
                            current_any_container(scope),
                            name_node,
                            span,
                            span,
                            None,
                            source,
                            lines,
                            def_name_nodes,
                            defs,
                        );
                    }
                }
            }
            false
        }
        _ => false,
    }
}

fn extract_go_receiver_type(receiver: Node<'_>, source: &[u8]) -> Option<String> {
    let mut cursor = receiver.walk();
    for child in receiver.named_children(&mut cursor) {
        if child.kind() == "parameter_declaration" {
            if let Some(ty) = child.child_by_field_name("type") {
                return extract_go_type_ident(ty, source);
            }
        }
    }
    None
}

fn extract_go_type_ident(node: Node<'_>, source: &[u8]) -> Option<String> {
    match node.kind() {
        "type_identifier" => Some(node_text(node, source).to_owned()),
        "pointer_type" => {
            let mut cursor = node.walk();
            for child in node.named_children(&mut cursor) {
                if let Some(name) = extract_go_type_ident(child, source) {
                    return Some(name);
                }
            }
            None
        }
        "generic_type" => node
            .child_by_field_name("type")
            .and_then(|t| extract_go_type_ident(t, source)),
        _ => None,
    }
}

// ============================================================================
// C / C++ definitions
// ============================================================================

fn template_or_self(n: Node<'_>) -> Node<'_> {
    if let Some(parent) = n.parent() {
        if parent.kind() == "template_declaration" {
            return parent;
        }
    }
    n
}

#[allow(clippy::too_many_arguments)]
fn handle_c_cpp_def(
    node: Node<'_>,
    source: &[u8],
    lines: &LineIndex<'_>,
    scope: &mut Vec<ScopeFrame>,
    visited_defs: &mut HashSet<usize>,
    def_name_nodes: &mut HashSet<usize>,
    defs: &mut Vec<ExtractedDef>,
) -> bool {
    match node.kind() {
        "namespace_definition" => {
            if visited_defs.insert(node.id()) {
                if let Some(name_node) = node.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_owned();
                    let body_start = node.child_by_field_name("body").map(|n| n.start_byte());
                    push_def(
                        name.clone(),
                        SymbolKind::Module,
                        current_any_container(scope),
                        name_node,
                        node,
                        node,
                        body_start,
                        source,
                        lines,
                        def_name_nodes,
                        defs,
                    );
                    scope.push(ScopeFrame {
                        name,
                        is_type_container: false,
                    });
                    return true;
                }
            }
            false
        }
        "class_specifier" | "struct_specifier" | "union_specifier" => {
            // Only extract definitions that actually have a body (not forward decls / field types).
            let Some(body) = node.child_by_field_name("body") else {
                return false;
            };
            // If wrapped directly in `typedef struct Foo { ... } Bar;`, let `type_definition` handle it.
            if node
                .parent()
                .is_some_and(|p| p.kind() == "type_definition")
            {
                if let Some(name_node) = node.child_by_field_name("name") {
                    let name = extract_c_type_name(name_node, source);
                    if !name.is_empty() {
                        scope.push(ScopeFrame {
                            name,
                            is_type_container: true,
                        });
                        return true;
                    }
                }
                return false;
            }
            if visited_defs.insert(node.id()) {
                if let Some(name_node) = node.child_by_field_name("name") {
                    let (name, leaf_node) = extract_c_type_name_and_node(name_node, source);
                    let kind = if node.kind() == "class_specifier" {
                        SymbolKind::Class
                    } else {
                        SymbolKind::Struct
                    };
                    let span = template_or_self(node);
                    push_def(
                        name.clone(),
                        kind,
                        current_any_container(scope),
                        leaf_node,
                        span,
                        span,
                        Some(body.start_byte()),
                        source,
                        lines,
                        def_name_nodes,
                        defs,
                    );
                    scope.push(ScopeFrame {
                        name,
                        is_type_container: true,
                    });
                    return true;
                }
            }
            false
        }
        "enum_specifier" => {
            let Some(body) = node.child_by_field_name("body") else {
                return false;
            };
            if node
                .parent()
                .is_some_and(|p| p.kind() == "type_definition")
            {
                return false;
            }
            if visited_defs.insert(node.id()) {
                if let Some(name_node) = node.child_by_field_name("name") {
                    let (name, leaf_node) = extract_c_type_name_and_node(name_node, source);
                    push_def(
                        name,
                        SymbolKind::Enum,
                        current_any_container(scope),
                        leaf_node,
                        node,
                        node,
                        Some(body.start_byte()),
                        source,
                        lines,
                        def_name_nodes,
                        defs,
                    );
                }
            }
            false
        }
        "type_definition" => {
            if !visited_defs.insert(node.id()) {
                return false;
            }
            let ty = node.child_by_field_name("type");
            let decl = node.child_by_field_name("declarator");
            let alias = decl.and_then(|d| extract_c_declarator_name(d, source));

            let (tag_kind, tag_info, body_start) = match ty {
                Some(t)
                    if matches!(
                        t.kind(),
                        "struct_specifier" | "union_specifier" | "class_specifier"
                    ) && t.child_by_field_name("body").is_some() =>
                {
                    let kind = if t.kind() == "class_specifier" {
                        SymbolKind::Class
                    } else {
                        SymbolKind::Struct
                    };
                    let tag = t
                        .child_by_field_name("name")
                        .map(|n| extract_c_type_name_and_node(n, source));
                    let bs = t.child_by_field_name("body").map(|b| b.start_byte());
                    (Some(kind), tag, bs)
                }
                Some(t)
                    if t.kind() == "enum_specifier" && t.child_by_field_name("body").is_some() =>
                {
                    let tag = t
                        .child_by_field_name("name")
                        .map(|n| extract_c_type_name_and_node(n, source));
                    let bs = t.child_by_field_name("body").map(|b| b.start_byte());
                    (Some(SymbolKind::Enum), tag, bs)
                }
                _ => (None, None, None),
            };

            if let Some((alias_name, alias_node, _)) = alias {
                let kind = tag_kind.unwrap_or(SymbolKind::Type);
                let had_tag = tag_info.is_some();
                if let Some((tag_name, tag_node)) = tag_info {
                    def_name_nodes.insert(tag_node.id());
                    if tag_name != alias_name {
                        push_def(
                            tag_name,
                            kind,
                            current_any_container(scope),
                            tag_node,
                            node,
                            node,
                            body_start,
                            source,
                            lines,
                            def_name_nodes,
                            defs,
                        );
                    }
                }
                push_def(
                    alias_name.clone(),
                    kind,
                    current_any_container(scope),
                    alias_node,
                    node,
                    node,
                    if tag_kind.is_some() { body_start } else { None },
                    source,
                    lines,
                    def_name_nodes,
                    defs,
                );
                if !had_tag && tag_kind.is_some() {
                    if let Some(last) = defs.last_mut() {
                        if !last.signature.contains(&alias_name) {
                            last.signature = format!("{} {}", last.signature, alias_name);
                        }
                    }
                }
            } else if let Some((tag_name, tag_node)) = tag_info {
                push_def(
                    tag_name,
                    tag_kind.unwrap_or(SymbolKind::Type),
                    current_any_container(scope),
                    tag_node,
                    node,
                    node,
                    body_start,
                    source,
                    lines,
                    def_name_nodes,
                    defs,
                );
            }
            false
        }
        "alias_declaration" => {
            if visited_defs.insert(node.id()) {
                if let Some(name_node) = node.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_owned();
                    let span = template_or_self(node);
                    push_def(
                        name,
                        SymbolKind::Type,
                        current_any_container(scope),
                        name_node,
                        span,
                        span,
                        None,
                        source,
                        lines,
                        def_name_nodes,
                        defs,
                    );
                }
            }
            false
        }
        "function_definition" => {
            if visited_defs.insert(node.id()) {
                if let Some(decl) = node.child_by_field_name("declarator") {
                    if let Some((name, name_node, qual_scope)) =
                        extract_c_declarator_name(decl, source)
                    {
                        let enclosing_type = current_type_container(scope);
                        let is_method = enclosing_type.is_some() || qual_scope.is_some();
                        let kind = if is_method {
                            SymbolKind::Method
                        } else {
                            SymbolKind::Function
                        };
                        let container = qual_scope.or(enclosing_type);
                        let span = template_or_self(node);
                        let body_start = node.child_by_field_name("body").map(|n| n.start_byte());
                        push_def(
                            name.clone(),
                            kind,
                            container,
                            name_node,
                            span,
                            span,
                            body_start,
                            source,
                            lines,
                            def_name_nodes,
                            defs,
                        );
                        scope.push(ScopeFrame {
                            name,
                            is_type_container: false,
                        });
                        return true;
                    }
                }
            }
            false
        }
        "preproc_def" | "preproc_function_def" => {
            if visited_defs.insert(node.id()) {
                if let Some(name_node) = node.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_owned();
                    push_def(
                        name,
                        SymbolKind::Macro,
                        None,
                        name_node,
                        node,
                        node,
                        None,
                        source,
                        lines,
                        def_name_nodes,
                        defs,
                    );
                }
            }
            false
        }
        "declaration" | "field_declaration" => {
            // Top-level, namespace-level, or class-level `const` / `constexpr` variables.
            let at_decl_scope = node.parent().is_some_and(|p| {
                matches!(
                    p.kind(),
                    "translation_unit" | "declaration_list" | "field_declaration_list"
                )
            });
            if at_decl_scope && visited_defs.insert(node.id()) && is_c_const_declaration(node, source)
            {
                let mut cursor = node.walk();
                for decl in node.children_by_field_name("declarator", &mut cursor) {
                    if decl.kind() == "init_declarator" {
                        if let Some(inner) = decl.child_by_field_name("declarator") {
                            if !contains_function_declarator(inner) {
                                if let Some((name, name_node, _)) =
                                    extract_c_declarator_name(inner, source)
                                {
                                    push_def(
                                        name,
                                        SymbolKind::Const,
                                        current_any_container(scope),
                                        name_node,
                                        node,
                                        node,
                                        None,
                                        source,
                                        lines,
                                        def_name_nodes,
                                        defs,
                                    );
                                }
                            }
                        }
                    }
                }
            }
            false
        }
        _ => false,
    }
}

fn is_c_const_declaration(node: Node<'_>, source: &[u8]) -> bool {
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        let kind = child.kind();
        if matches!(
            kind,
            "type_qualifier" | "storage_class_specifier" | "constexpr" | "const"
        ) {
            let txt = node_text(child, source);
            if txt == "const" || txt == "constexpr" {
                return true;
            }
        }
    }
    false
}

fn contains_function_declarator(node: Node<'_>) -> bool {
    if node.kind() == "function_declarator" {
        return true;
    }
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if contains_function_declarator(child) {
            return true;
        }
    }
    false
}

fn extract_c_type_name(node: Node<'_>, source: &[u8]) -> String {
    extract_c_type_name_and_node(node, source).0
}

fn extract_c_type_name_and_node<'a>(node: Node<'a>, source: &[u8]) -> (String, Node<'a>) {
    if node.kind() == "qualified_identifier" {
        if let Some(inner) = node.child_by_field_name("name") {
            return extract_c_type_name_and_node(inner, source);
        }
    }
    (node_text(node, source).to_owned(), node)
}

/// Unwraps C/C++ declarators to `(symbol_name, name_node, optional_qualified_scope)`.
fn extract_c_declarator_name<'a>(
    node: Node<'a>,
    source: &[u8],
) -> Option<(String, Node<'a>, Option<String>)> {
    match node.kind() {
        "identifier" | "type_identifier" | "field_identifier" | "destructor_name" => {
            Some((node_text(node, source).to_owned(), node, None))
        }
        "qualified_identifier" => {
            let scope = node
                .child_by_field_name("scope")
                .map(|s| node_text(s, source).to_owned());
            let inner = node.child_by_field_name("name")?;
            let (name, leaf, nested_scope) = extract_c_declarator_name(inner, source)?;
            Some((name, leaf, nested_scope.or(scope)))
        }
        "function_declarator"
        | "pointer_declarator"
        | "array_declarator"
        | "init_declarator"
        | "attributed_declarator" => {
            let inner = node.child_by_field_name("declarator")?;
            extract_c_declarator_name(inner, source)
        }
        "reference_declarator" | "parenthesized_declarator" => {
            let mut cursor = node.walk();
            for child in node.named_children(&mut cursor) {
                if let Some(found) = extract_c_declarator_name(child, source) {
                    return Some(found);
                }
            }
            None
        }
        "template_function" => {
            let inner = node.child_by_field_name("name")?;
            extract_c_declarator_name(inner, source)
        }
        _ => None,
    }
}

// ============================================================================
// Reference & Call-Site Extraction (skipping comments & string literals!)
// ============================================================================

fn collect_refs(
    lang: Language,
    node: Node<'_>,
    source: &[u8],
    lines: &LineIndex<'_>,
    def_name_nodes: &HashSet<usize>,
    callee_nodes: &mut HashSet<usize>,
    refs: &mut Vec<ExtractedRef>,
) {
    let kind = node.kind();

    // Strictly skip comments and opaque string/char/regex literals.
    if is_comment_or_opaque_string(lang, kind) {
        return;
    }

    // For interpolated strings (Python f-strings, JS/TS template strings), ONLY descend into
    // executable code interpolation blocks, NEVER into literal string text.
    if is_interpolated_string_container(lang, kind) {
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            if is_interpolation_node(lang, child.kind()) {
                collect_refs(
                    lang,
                    child,
                    source,
                    lines,
                    def_name_nodes,
                    callee_nodes,
                    refs,
                );
            }
        }
        return;
    }

    // Mark callee identifier node IDs for call expressions / invocations / constructors.
    mark_call_targets(lang, node, source, callee_nodes);

    if is_reference_identifier(lang, node, source) {
        if !def_name_nodes.contains(&node.id()) {
            let raw = node_text(node, source);
            let name = raw.strip_prefix("r#").unwrap_or(raw);
            if !name.is_empty() {
                let line = lines.line_for_byte(node.start_byte());
                let is_call = callee_nodes.contains(&node.id());
                let snippet = lines.snippet_for_line(line);
                refs.push(ExtractedRef {
                    name: name.to_owned(),
                    line,
                    is_call,
                    snippet,
                });
            }
        }
        return;
    }

    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        collect_refs(
            lang,
            child,
            source,
            lines,
            def_name_nodes,
            callee_nodes,
            refs,
        );
    }
}

fn is_comment_or_opaque_string(lang: Language, kind: &str) -> bool {
    match lang {
        Language::Rust => matches!(
            kind,
            "line_comment"
                | "block_comment"
                | "string_literal"
                | "raw_string_literal"
                | "char_literal"
                | "byte_string_literal"
                | "raw_byte_string_literal"
                | "byte_literal"
                | "c_string_literal"
                | "raw_c_string_literal"
                | "string_content"
        ),
        Language::Python => matches!(
            kind,
            "comment" | "string_start" | "string_content" | "string_end" | "escape_sequence"
        ),
        Language::TypeScript | Language::Tsx | Language::JavaScript => matches!(
            kind,
            "comment"
                | "html_comment"
                | "hash_bang_line"
                | "string"
                | "string_fragment"
                | "regex"
                | "regex_pattern"
                | "jsx_text"
                | "jsx_closing_element"
                | "escape_sequence"
        ),
        Language::Go => matches!(
            kind,
            "comment"
                | "interpreted_string_literal"
                | "raw_string_literal"
                | "rune_literal"
                | "interpreted_string_literal_content"
                | "raw_string_literal_content"
        ),
        Language::C | Language::Cpp => matches!(
            kind,
            "comment"
                | "string_literal"
                | "raw_string_literal"
                | "char_literal"
                | "system_lib_string"
                | "string_content"
                | "raw_string_content"
                | "concatenated_string"
        ),
    }
}

fn is_interpolated_string_container(lang: Language, kind: &str) -> bool {
    match lang {
        Language::Python => matches!(kind, "string" | "concatenated_string"),
        Language::TypeScript | Language::Tsx | Language::JavaScript => kind == "template_string",
        _ => false,
    }
}

fn is_interpolation_node(lang: Language, kind: &str) -> bool {
    match lang {
        Language::Python => matches!(kind, "interpolation" | "string"),
        Language::TypeScript | Language::Tsx | Language::JavaScript => {
            kind == "template_substitution"
        }
        _ => false,
    }
}

fn mark_call_targets(
    lang: Language,
    node: Node<'_>,
    source: &[u8],
    callee_nodes: &mut HashSet<usize>,
) {
    match lang {
        Language::Rust => match node.kind() {
            "call_expression" => {
                if let Some(func) = node.child_by_field_name("function") {
                    if let Some(id) = resolve_rust_callee(func) {
                        callee_nodes.insert(id);
                    }
                }
            }
            "macro_invocation" => {
                if let Some(mac) = node.child_by_field_name("macro") {
                    if let Some(id) = resolve_rust_callee(mac) {
                        callee_nodes.insert(id);
                    }
                }
            }
            "token_tree" => {
                // Inside macro invocations (e.g. `assert_eq!(compute(x), 1)`), recognize
                // `ident(...)` and `ident!(...)` patterns as call sites.
                let mut cursor = node.walk();
                let children: Vec<Node<'_>> = node.children(&mut cursor).collect();
                for pair in children.windows(2) {
                    let (a, b) = (pair[0], pair[1]);
                    if a.kind() == "identifier"
                        && ((b.kind() == "token_tree"
                            && source.get(b.start_byte()) == Some(&b'('))
                            || b.kind() == "!")
                    {
                        callee_nodes.insert(a.id());
                    }
                }
            }
            _ => {}
        },
        Language::Python => {
            if node.kind() == "call" {
                if let Some(func) = node.child_by_field_name("function") {
                    if let Some(id) = resolve_python_callee(func) {
                        callee_nodes.insert(id);
                    }
                }
            }
        }
        Language::TypeScript | Language::Tsx | Language::JavaScript => match node.kind() {
            "call_expression" => {
                if let Some(func) = node.child_by_field_name("function") {
                    if let Some(id) = resolve_js_ts_callee(func) {
                        callee_nodes.insert(id);
                    }
                }
            }
            "new_expression" => {
                if let Some(ctor) = node.child_by_field_name("constructor") {
                    if let Some(id) = resolve_js_ts_callee(ctor) {
                        callee_nodes.insert(id);
                    }
                }
            }
            _ => {}
        },
        Language::Go => match node.kind() {
            "call_expression" => {
                if let Some(func) = node.child_by_field_name("function") {
                    if let Some(id) = resolve_go_callee(func) {
                        callee_nodes.insert(id);
                    }
                }
            }
            "type_conversion_expression" => {
                // In Go's grammar, single-arg generic function calls like `MapSlice[int](xs)`
                // parse as `type_conversion_expression` with a `generic_type` target.
                if let Some(ty) = node.child_by_field_name("type") {
                    if ty.kind() == "generic_type" {
                        if let Some(id) = resolve_go_callee(ty) {
                            callee_nodes.insert(id);
                        }
                    }
                }
            }
            _ => {}
        },
        Language::C | Language::Cpp => match node.kind() {
            "call_expression" => {
                if let Some(func) = node.child_by_field_name("function") {
                    if let Some(id) = resolve_c_cpp_callee(func) {
                        callee_nodes.insert(id);
                    }
                }
            }
            "new_expression" => {
                if let Some(ty) = node.child_by_field_name("type") {
                    if let Some(id) = resolve_c_cpp_callee(ty) {
                        callee_nodes.insert(id);
                    }
                }
            }
            _ => {}
        },
    }
}

fn resolve_rust_callee(node: Node<'_>) -> Option<usize> {
    match node.kind() {
        "identifier" | "field_identifier" | "type_identifier" => Some(node.id()),
        "scoped_identifier" => node
            .child_by_field_name("name")
            .and_then(resolve_rust_callee),
        "field_expression" => node
            .child_by_field_name("field")
            .and_then(resolve_rust_callee),
        "generic_function" => node
            .child_by_field_name("function")
            .and_then(resolve_rust_callee),
        "parenthesized_expression" => node.named_child(0).and_then(resolve_rust_callee),
        _ => None,
    }
}

fn resolve_python_callee(node: Node<'_>) -> Option<usize> {
    match node.kind() {
        "identifier" => Some(node.id()),
        "attribute" => node
            .child_by_field_name("attribute")
            .and_then(resolve_python_callee),
        "parenthesized_expression" => node.named_child(0).and_then(resolve_python_callee),
        _ => None,
    }
}

fn resolve_js_ts_callee(node: Node<'_>) -> Option<usize> {
    match node.kind() {
        "identifier" | "property_identifier" | "type_identifier" | "private_property_identifier" => {
            Some(node.id())
        }
        "member_expression" => node
            .child_by_field_name("property")
            .and_then(resolve_js_ts_callee),
        "non_null_expression" | "parenthesized_expression" | "as_expression" => {
            node.named_child(0).and_then(resolve_js_ts_callee)
        }
        _ => None,
    }
}

fn resolve_go_callee(node: Node<'_>) -> Option<usize> {
    match node.kind() {
        "identifier" | "field_identifier" | "type_identifier" => Some(node.id()),
        "selector_expression" => node
            .child_by_field_name("field")
            .and_then(resolve_go_callee),
        "qualified_type" => node
            .child_by_field_name("name")
            .and_then(resolve_go_callee),
        "generic_type" => node
            .child_by_field_name("type")
            .and_then(resolve_go_callee),
        "index_expression" | "index_list_expression" | "type_instantiation_expression" => {
            node.child_by_field_name("operand")
                .or_else(|| node.child_by_field_name("type"))
                .or_else(|| node.named_child(0))
                .and_then(resolve_go_callee)
        }
        "parenthesized_expression" => node.named_child(0).and_then(resolve_go_callee),
        _ => None,
    }
}

fn resolve_c_cpp_callee(node: Node<'_>) -> Option<usize> {
    match node.kind() {
        "identifier" | "field_identifier" | "type_identifier" | "destructor_name" => {
            Some(node.id())
        }
        "field_expression" => node
            .child_by_field_name("field")
            .and_then(resolve_c_cpp_callee),
        "qualified_identifier" => node
            .child_by_field_name("name")
            .and_then(resolve_c_cpp_callee),
        "template_function" | "template_type" => node
            .child_by_field_name("name")
            .and_then(resolve_c_cpp_callee),
        "parenthesized_expression" => node.named_child(0).and_then(resolve_c_cpp_callee),
        _ => None,
    }
}

fn is_reference_identifier(lang: Language, node: Node<'_>, source: &[u8]) -> bool {
    match lang {
        Language::Rust => matches!(
            node.kind(),
            "identifier" | "type_identifier" | "field_identifier"
        ),
        Language::Python => node.kind() == "identifier",
        Language::TypeScript | Language::Tsx | Language::JavaScript => match node.kind() {
            "identifier"
            | "type_identifier"
            | "property_identifier"
            | "shorthand_property_identifier"
            | "shorthand_property_identifier_pattern" => true,
            // In JSX/TSX, keep component references (starting with uppercase) and skip HTML tags like `<div>`.
            "jsx_identifier" => node_text(node, source)
                .bytes()
                .next()
                .is_some_and(|b| b.is_ascii_uppercase()),
            _ => false,
        },
        Language::Go => matches!(
            node.kind(),
            "identifier" | "type_identifier" | "field_identifier"
        ),
        Language::C | Language::Cpp => matches!(
            node.kind(),
            "identifier" | "type_identifier" | "field_identifier" | "namespace_identifier"
        ),
    }
}

fn find_child_by_kind<'a>(node: Node<'a>, kind: &str) -> Option<Node<'a>> {
    let mut cursor = node.walk();
    let found = node
        .children(&mut cursor)
        .find(|child| child.kind() == kind);
    found
}

fn find_first_identifier<'a>(node: Node<'a>) -> Option<Node<'a>> {
    if node.kind() == "identifier" {
        return Some(node);
    }
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if let Some(found) = find_first_identifier(child) {
            return Some(found);
        }
    }
    None
}
