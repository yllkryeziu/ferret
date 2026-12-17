use std::collections::{BTreeMap, HashMap};

use ferret_proto::{BlobId, SymbolKind};
use serde::{Deserialize, Serialize};

use crate::lang::Language;

/// A symbol definition extracted from a single content-addressed blob.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractedDef {
    /// Simple identifier name of the symbol (e.g., `"parse_index"`).
    pub name: String,
    /// Kind of definition (`Function`, `Method`, `Struct`, `Class`, etc.).
    pub kind: SymbolKind,
    /// Enclosing container name when applicable (e.g., impl type, trait, class, or namespace).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub container: Option<String>,
    /// 1-based inclusive start line of the enclosing definition.
    pub start_line: u32,
    /// 1-based inclusive end line of the enclosing definition.
    pub end_line: u32,
    /// 1-based line number of the symbol's name identifier.
    pub name_line: u32,
    /// Clean single-line signature summary.
    pub signature: String,
    /// Byte range `(start, end)` in the blob for slicing the full enclosing definition body.
    pub byte_range: (usize, usize),
}

/// A symbol reference or call site extracted from a single content-addressed blob.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractedRef {
    /// Referenced identifier name.
    pub name: String,
    /// 1-based line number where the reference occurs.
    pub line: u32,
    /// `true` when the identifier is invoked as a function, method, constructor, or macro call.
    pub is_call: bool,
    /// Single-line trimmed source snippet containing the reference.
    pub snippet: String,
}

/// All definitions and non-comment/non-string references extracted from one blob.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlobSymbols {
    pub language: Language,
    pub defs: Vec<ExtractedDef>,
    pub refs: Vec<ExtractedRef>,
}

/// Trait abstracting a worktree's mapping of relative file paths to content-addressed `BlobId`s.
///
/// Implemented for [`WorktreeView`], slices/vectors of `(path, BlobId)`, and standard maps so
/// callers such as `ferret-daemon` can pass either a full worktree snapshot or a trigram-filtered
/// candidate subset directly into [`crate::SymbolIndex::query`].
pub trait WorktreeFiles {
    fn for_each_file(&self, f: &mut dyn FnMut(&str, BlobId));

    fn len_hint(&self) -> usize {
        0
    }
}

/// Concrete snapshot of a worktree's `rel_path -> BlobId` mapping.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WorktreeView {
    files: Vec<(String, BlobId)>,
}

impl WorktreeView {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_entries(entries: impl IntoIterator<Item = (String, BlobId)>) -> Self {
        Self {
            files: entries.into_iter().collect(),
        }
    }

    pub fn insert(&mut self, path: impl Into<String>, blob_id: BlobId) {
        let path = path.into();
        if let Some(existing) = self.files.iter_mut().find(|(p, _)| p == &path) {
            existing.1 = blob_id;
        } else {
            self.files.push((path, blob_id));
        }
    }

    pub fn remove(&mut self, path: &str) -> Option<BlobId> {
        let idx = self.files.iter().position(|(p, _)| p == path)?;
        Some(self.files.swap_remove(idx).1)
    }

    pub fn len(&self) -> usize {
        self.files.len()
    }

    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    pub fn files(&self) -> &[(String, BlobId)] {
        &self.files
    }
}

impl WorktreeFiles for WorktreeView {
    fn for_each_file(&self, f: &mut dyn FnMut(&str, BlobId)) {
        for (path, blob_id) in &self.files {
            f(path.as_str(), *blob_id);
        }
    }

    fn len_hint(&self) -> usize {
        self.files.len()
    }
}

impl WorktreeFiles for [(String, BlobId)] {
    fn for_each_file(&self, f: &mut dyn FnMut(&str, BlobId)) {
        for (path, blob_id) in self {
            f(path.as_str(), *blob_id);
        }
    }

    fn len_hint(&self) -> usize {
        self.len()
    }
}

impl WorktreeFiles for Vec<(String, BlobId)> {
    fn for_each_file(&self, f: &mut dyn FnMut(&str, BlobId)) {
        self.as_slice().for_each_file(f);
    }

    fn len_hint(&self) -> usize {
        self.len()
    }
}

impl WorktreeFiles for [(&str, BlobId)] {
    fn for_each_file(&self, f: &mut dyn FnMut(&str, BlobId)) {
        for &(path, blob_id) in self {
            f(path, blob_id);
        }
    }

    fn len_hint(&self) -> usize {
        self.len()
    }
}

impl WorktreeFiles for Vec<(&str, BlobId)> {
    fn for_each_file(&self, f: &mut dyn FnMut(&str, BlobId)) {
        self.as_slice().for_each_file(f);
    }

    fn len_hint(&self) -> usize {
        self.len()
    }
}

impl<S> WorktreeFiles for HashMap<String, BlobId, S> {
    fn for_each_file(&self, f: &mut dyn FnMut(&str, BlobId)) {
        for (path, blob_id) in self {
            f(path.as_str(), *blob_id);
        }
    }

    fn len_hint(&self) -> usize {
        self.len()
    }
}

impl WorktreeFiles for BTreeMap<String, BlobId> {
    fn for_each_file(&self, f: &mut dyn FnMut(&str, BlobId)) {
        for (path, blob_id) in self {
            f(path.as_str(), *blob_id);
        }
    }

    fn len_hint(&self) -> usize {
        self.len()
    }
}

/// Static ranking tier for file paths (`Source < Test < Docs < Generated`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PathTier {
    Source = 0,
    Test = 1,
    Docs = 2,
    Generated = 3,
}

impl PathTier {
    /// Classifies a relative path into `Source`, `Test`, `Docs`, or `Generated`.
    pub fn classify(path: &str) -> Self {
        let normalized = path.replace('\\', "/");
        let parts: Vec<&str> = normalized
            .split('/')
            .filter(|s| !s.is_empty() && *s != ".")
            .collect();

        if parts.is_empty() {
            return Self::Source;
        }

        let file_name = parts[parts.len() - 1].to_ascii_lowercase();
        let dir_parts = &parts[..parts.len() - 1];

        // 1. Generated / vendored directories and filenames.
        for dir in dir_parts {
            let d = dir.to_ascii_lowercase();
            if matches!(
                d.as_str(),
                "vendor"
                    | "third_party"
                    | "third-party"
                    | "node_modules"
                    | "dist"
                    | "build"
                    | "target"
                    | "generated"
                    | "__pycache__"
                    | ".venv"
                    | "venv"
            ) {
                return Self::Generated;
            }
        }
        if file_name.ends_with(".min.js")
            || file_name.ends_with(".min.ts")
            || file_name.ends_with(".pb.go")
            || file_name.ends_with(".pb.rs")
            || file_name.ends_with(".generated.ts")
            || file_name.ends_with(".generated.rs")
            || file_name.ends_with("_generated.go")
        {
            return Self::Generated;
        }

        // 2. Docs / examples / benches.
        for dir in dir_parts {
            let d = dir.to_ascii_lowercase();
            if matches!(
                d.as_str(),
                "docs" | "doc" | "documentation" | "examples" | "example" | "samples" | "benches" | "bench" | "benchmarks"
            ) {
                return Self::Docs;
            }
        }
        if file_name.ends_with(".md")
            || file_name.ends_with(".rst")
            || file_name.ends_with(".txt")
        {
            return Self::Docs;
        }

        // 3. Tests / specs / fixtures.
        for dir in dir_parts {
            let d = dir.to_ascii_lowercase();
            if matches!(
                d.as_str(),
                "tests"
                    | "test"
                    | "__tests__"
                    | "spec"
                    | "specs"
                    | "fixtures"
                    | "testdata"
                    | "mocks"
                    | "mock"
            ) || d.ends_with("-tests")
                || d.ends_with("_tests")
            {
                return Self::Test;
            }
        }

        if is_test_filename(&file_name) {
            return Self::Test;
        }

        Self::Source
    }
}

fn is_test_filename(file_name: &str) -> bool {
    if file_name == "tests.rs" || file_name == "test.rs" || file_name == "conftest.py" {
        return true;
    }
    if file_name.starts_with("test_")
        && (file_name.ends_with(".py")
            || file_name.ends_with(".c")
            || file_name.ends_with(".cc")
            || file_name.ends_with(".cpp")
            || file_name.ends_with(".rs"))
    {
        return true;
    }
    let stem_suffixes = [
        "_test.rs",
        "_tests.rs",
        "_test.py",
        "_test.go",
        "_test.c",
        "_test.cc",
        "_test.cpp",
        ".test.ts",
        ".spec.ts",
        ".test.tsx",
        ".spec.tsx",
        ".test.js",
        ".spec.js",
        ".test.jsx",
        ".spec.jsx",
        ".test.mjs",
        ".spec.mjs",
    ];
    stem_suffixes.iter().any(|sfx| file_name.ends_with(sfx))
}

/// Slices a definition's full enclosing body from `source` at `byte_range`, cleanly truncating
/// at `body_max_lines` with a `... (+N lines)` footer without ever cutting mid-line.
///
/// Returns `(body, truncated_lines)`.
pub fn slice_definition_body(
    source: &[u8],
    byte_range: (usize, usize),
    body_max_lines: usize,
) -> (String, usize) {
    let start = byte_range.0.min(source.len());
    let end = byte_range.1.min(source.len()).max(start);
    let raw = String::from_utf8_lossy(&source[start..end]);
    let trimmed_end = raw.trim_end_matches(['\r', '\n']);

    if trimmed_end.is_empty() {
        return (String::new(), 0);
    }

    let lines: Vec<&str> = trimmed_end
        .split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .collect();
    let total = lines.len();

    if body_max_lines == 0 {
        return (String::new(), total);
    }
    if total <= body_max_lines {
        return (lines.join("\n"), 0);
    }

    let omitted = total - body_max_lines;
    let mut out = lines[..body_max_lines].join("\n");
    out.push_str(&format!("\n... (+{omitted} lines)"));
    (out, omitted)
}
