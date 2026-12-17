use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use ferret_proto::{BlobId, WorktreeId};

const WORKTREE_SHARDS: usize = 64;

/// Static file ranking tier (`Source > Test > Docs > Vendored > Generated`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum FileTier {
    Generated = 0,
    Vendored = 1,
    Docs = 2,
    Test = 3,
    Source = 4,
}

impl FileTier {
    /// Base static rank score for each tier.
    #[inline]
    pub const fn base_score(self) -> u32 {
        match self {
            FileTier::Source => 4000,
            FileTier::Test => 2500,
            FileTier::Docs => 1500,
            FileTier::Vendored => 500,
            FileTier::Generated => 100,
        }
    }
}

/// Classifies a worktree-relative path into its static ranking [`FileTier`].
pub fn classify_tier(rel_path: &str) -> FileTier {
    let lower = rel_path.to_ascii_lowercase();
    let basename = lower.rsplit('/').next().unwrap_or(&lower);

    // 1. Generated / lockfiles / minified artifacts
    if is_generated_path(&lower, basename) {
        return FileTier::Generated;
    }

    // 2. Vendored / third-party directories
    if has_dir_component(
        &lower,
        &[
            "vendor",
            "third_party",
            "third-party",
            "thirdparty",
            "node_modules",
            "extern",
            "external",
            "deps",
            "bower_components",
            "site-packages",
        ],
    ) {
        return FileTier::Vendored;
    }

    // 3. Documentation
    if is_docs_path(&lower, basename) {
        return FileTier::Docs;
    }

    // 4. Tests
    if is_test_path(&lower, basename) {
        return FileTier::Test;
    }

    // 5. Primary source files
    FileTier::Source
}

fn is_generated_path(lower: &str, basename: &str) -> bool {
    if matches!(
        basename,
        "cargo.lock"
            | "package-lock.json"
            | "yarn.lock"
            | "pnpm-lock.yaml"
            | "poetry.lock"
            | "composer.lock"
            | "gemfile.lock"
            | "flake.lock"
            | "go.sum"
    ) {
        return true;
    }
    if basename.ends_with(".pb.go")
        || basename.ends_with(".pb.rs")
        || basename.ends_with("_pb2.py")
        || basename.ends_with("_pb2.pyi")
        || basename.ends_with(".pb.cc")
        || basename.ends_with(".pb.h")
        || basename.ends_with(".min.js")
        || basename.ends_with(".min.css")
        || basename.ends_with(".bundle.js")
        || basename.ends_with(".d.ts.map")
        || basename.ends_with(".js.map")
        || basename.contains(".generated.")
        || basename.contains("_generated.")
        || basename.ends_with(".g.dart")
        || basename.ends_with(".snap")
    {
        return true;
    }
    has_dir_component(
        lower,
        &[
            "generated",
            "gen",
            "dist",
            "build",
            "target",
            "__pycache__",
            ".next",
        ],
    )
}

fn is_docs_path(lower: &str, basename: &str) -> bool {
    if has_dir_component(lower, &["docs", "doc", "documentation", "man"]) {
        return true;
    }
    if basename.starts_with("readme")
        || basename.starts_with("changelog")
        || basename.starts_with("license")
        || basename.starts_with("contributing")
        || basename.starts_with("history")
        || basename.starts_with("authors")
    {
        return true;
    }
    matches!(
        extension_of(basename),
        Some("md" | "markdown" | "mdx" | "rst" | "adoc" | "asciidoc" | "txt" | "org" | "tex")
    )
}

fn is_test_path(lower: &str, basename: &str) -> bool {
    if has_dir_component(
        lower,
        &[
            "test",
            "tests",
            "__tests__",
            "spec",
            "specs",
            "testdata",
            "fixtures",
            "benches",
            "bench",
            "e2e",
            "integration",
        ],
    ) {
        return true;
    }
    basename.starts_with("test_")
        || basename.ends_with("_test.rs")
        || basename.ends_with("_test.go")
        || basename.ends_with("_test.py")
        || basename.ends_with("_test.c")
        || basename.ends_with("_test.cc")
        || basename.ends_with("_test.cpp")
        || basename.ends_with("_tests.rs")
        || basename.ends_with(".test.ts")
        || basename.ends_with(".test.tsx")
        || basename.ends_with(".test.js")
        || basename.ends_with(".test.jsx")
        || basename.ends_with(".spec.ts")
        || basename.ends_with(".spec.tsx")
        || basename.ends_with(".spec.js")
        || basename.ends_with(".spec.jsx")
        || basename.ends_with("_spec.rb")
        || basename.ends_with("test.java")
}

fn has_dir_component(lower_path: &str, names: &[&str]) -> bool {
    // Check directory components only (exclude the final filename segment).
    let mut parts = lower_path.split('/');
    let mut prev = match parts.next() {
        Some(p) => p,
        None => return false,
    };
    for next in parts {
        if names.contains(&prev) {
            return true;
        }
        prev = next;
    }
    false
}

#[inline]
fn extension_of(basename: &str) -> Option<&str> {
    let dot = basename.rfind('.')?;
    if dot == 0 || dot + 1 >= basename.len() {
        return None;
    }
    Some(&basename[dot + 1..])
}

/// Returns `true` if `rel_path` has a source-code file extension (used by exact top-K
/// code-token upper-bound calculation).
pub fn is_code_file(rel_path: &str) -> bool {
    let lower = rel_path.to_ascii_lowercase();
    let basename = lower.rsplit('/').next().unwrap_or(&lower);
    matches!(
        extension_of(basename),
        Some(
            "rs" | "py"
                | "pyi"
                | "ts"
                | "tsx"
                | "mts"
                | "cts"
                | "js"
                | "jsx"
                | "mjs"
                | "cjs"
                | "go"
                | "c"
                | "h"
                | "cc"
                | "cpp"
                | "cxx"
                | "hh"
                | "hpp"
                | "hxx"
                | "java"
                | "kt"
                | "kts"
                | "swift"
                | "rb"
                | "php"
                | "cs"
                | "scala"
                | "zig"
                | "lua"
                | "sh"
                | "bash"
                | "zsh"
                | "ex"
                | "exs"
                | "hs"
                | "ml"
                | "mli"
                | "clj"
                | "dart"
                | "r"
                | "sql"
                | "proto"
                | "nix"
        )
    )
}

/// Computes static prior score for a file based on tier, directory depth, and byte size.
pub fn compute_static_prior(rel_path: &str, size_bytes: usize) -> (FileTier, bool, u16, u32) {
    let tier = classify_tier(rel_path);
    let is_code = is_code_file(rel_path);
    let depth = rel_path.bytes().filter(|&b| b == b'/').count().min(u16::MAX as usize) as u16;
    let depth_penalty = ((depth as u32) * 40).min(400);
    let size_penalty = ((size_bytes / 8192) as u32).saturating_mul(5).min(200);
    let prior = tier
        .base_score()
        .saturating_sub(depth_penalty)
        .saturating_sub(size_penalty);
    (tier, is_code, depth, prior)
}

/// Per-file metadata cached inside a [`WorktreeView`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorktreeFile {
    pub path: Arc<str>,
    pub blob_id: BlobId,
    pub tier: FileTier,
    pub is_code: bool,
    pub path_depth: u16,
    pub size_bytes: u32,
    pub static_prior: u32,
}

impl WorktreeFile {
    pub fn new(path: impl Into<Arc<str>>, blob_id: BlobId, size_bytes: usize) -> Self {
        let path: Arc<str> = path.into();
        let (tier, is_code, path_depth, static_prior) = compute_static_prior(&path, size_bytes);
        Self {
            path,
            blob_id,
            tier,
            is_code,
            path_depth,
            size_bytes: size_bytes.min(u32::MAX as usize) as u32,
            static_prior,
        }
    }
}

/// Incremental file change applied to a [`WorktreeView`] via [`WorktreeView::apply_deltas`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PathDelta {
    /// Insert or update a worktree-relative path to point at `blob_id`.
    Upsert {
        path: String,
        blob_id: BlobId,
        size_bytes: usize,
    },
    /// Remove a deleted or newly-ignored worktree-relative path.
    Remove { path: String },
}

impl PathDelta {
    pub fn upsert(path: impl Into<String>, blob_id: BlobId, size_bytes: usize) -> Self {
        Self::Upsert {
            path: path.into(),
            blob_id,
            size_bytes,
        }
    }

    pub fn remove(path: impl Into<String>) -> Self {
        Self::Remove { path: path.into() }
    }
}

/// Summary of blob reference transitions caused by [`WorktreeView::apply_deltas`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DeltaSummary {
    /// Blob references added (may contain duplicates if multiple paths point to the same blob).
    pub added_blobs: Vec<BlobId>,
    /// Blob references removed (may contain duplicates if multiple paths stopped referencing a blob).
    pub removed_blobs: Vec<BlobId>,
    /// Number of paths that actually changed (added, updated, or removed).
    pub changed_paths: usize,
}

/// Copy-on-write, 64-shard `WorktreeView` mapping `rel_path -> WorktreeFile` and
/// reverse-mapping `BlobId -> Vec<Arc<str>>` for O(1) candidate lookup and microsecond
/// incremental edits even while concurrent searches hold immutable [`WorktreeSnapshot`]s.
#[derive(Debug, Clone)]
pub struct WorktreeView {
    worktree_id: WorktreeId,
    generation: u64,
    file_count: usize,
    path_shards: [Arc<BTreeMap<Arc<str>, WorktreeFile>>; WORKTREE_SHARDS],
    blob_shards: [Arc<HashMap<BlobId, Vec<Arc<str>>>>; WORKTREE_SHARDS],
}

impl WorktreeView {
    pub fn new(worktree_id: impl Into<WorktreeId>) -> Self {
        Self {
            worktree_id: worktree_id.into(),
            generation: 0,
            file_count: 0,
            path_shards: std::array::from_fn(|_| Arc::new(BTreeMap::new())),
            blob_shards: std::array::from_fn(|_| Arc::new(HashMap::new())),
        }
    }

    /// Constructs a `WorktreeView` from an iterator of `(rel_path, blob_id, size_bytes)`.
    pub fn from_entries(
        worktree_id: impl Into<WorktreeId>,
        entries: impl IntoIterator<Item = (String, BlobId, usize)>,
    ) -> Self {
        let mut view = Self::new(worktree_id);
        let mut path_maps: Vec<BTreeMap<Arc<str>, WorktreeFile>> =
            (0..WORKTREE_SHARDS).map(|_| BTreeMap::new()).collect();
        let mut blob_maps: Vec<HashMap<BlobId, Vec<Arc<str>>>> =
            (0..WORKTREE_SHARDS).map(|_| HashMap::new()).collect();

        for (raw_path, blob_id, size_bytes) in entries {
            let norm = normalize_rel_path(&raw_path);
            let path: Arc<str> = Arc::from(norm);
            let p_shard = path_shard_idx(&path);
            let b_shard = blob_shard_idx(&blob_id);

            if let Some(prev) = path_maps[p_shard].insert(
                Arc::clone(&path),
                WorktreeFile::new(Arc::clone(&path), blob_id, size_bytes),
            ) {
                let old_b_shard = blob_shard_idx(&prev.blob_id);
                remove_path_from_blob_map(&mut blob_maps[old_b_shard], &prev.blob_id, &path);
            } else {
                view.file_count += 1;
            }
            blob_maps[b_shard].entry(blob_id).or_default().push(path);
        }

        // Keep per-blob path vectors sorted for deterministic output order.
        for map in &mut blob_maps {
            for paths in map.values_mut() {
                paths.sort_unstable();
            }
        }

        view.path_shards = path_maps
            .into_iter()
            .map(Arc::new)
            .collect::<Vec<_>>()
            .try_into()
            .expect("shard count matches");
        view.blob_shards = blob_maps
            .into_iter()
            .map(Arc::new)
            .collect::<Vec<_>>()
            .try_into()
            .expect("shard count matches");
        view.generation = 1;
        view
    }

    #[inline]
    pub fn worktree_id(&self) -> &WorktreeId {
        &self.worktree_id
    }

    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.file_count
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.file_count == 0
    }

    /// Looks up the `BlobId` for a worktree-relative path.
    #[inline]
    pub fn get(&self, rel_path: &str) -> Option<BlobId> {
        self.get_file(rel_path).map(|f| f.blob_id)
    }

    /// Looks up the full [`WorktreeFile`] metadata for a worktree-relative path.
    #[inline]
    pub fn get_file(&self, rel_path: &str) -> Option<&WorktreeFile> {
        let norm = normalize_rel_path(rel_path);
        let shard = path_shard_idx(&norm);
        self.path_shards[shard].get(norm.as_str())
    }

    /// Returns all worktree-relative paths currently pointing to `blob_id`.
    #[inline]
    pub fn paths_for_blob(&self, blob_id: &BlobId) -> &[Arc<str>] {
        let shard = blob_shard_idx(blob_id);
        self.blob_shards[shard]
            .get(blob_id)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    /// Iterates over all files in this worktree (in shard order).
    pub fn iter(&self) -> impl Iterator<Item = &WorktreeFile> {
        self.path_shards.iter().flat_map(|shard| shard.values())
    }

    /// Applies incremental file updates/deletions in microseconds using per-shard
    /// copy-on-write (`Arc::make_mut` touches only the affected shards!).
    pub fn apply_deltas(&mut self, deltas: &[PathDelta]) -> DeltaSummary {
        let mut summary = DeltaSummary::default();

        for delta in deltas {
            match delta {
                PathDelta::Upsert {
                    path,
                    blob_id,
                    size_bytes,
                } => {
                    let norm = normalize_rel_path(path);
                    let arc_path: Arc<str> = Arc::from(norm);
                    let p_shard = path_shard_idx(&arc_path);

                    // Fast check: no-op if unchanged.
                    if let Some(existing) = self.path_shards[p_shard].get(&arc_path) {
                        if existing.blob_id == *blob_id
                            && existing.size_bytes == (*size_bytes).min(u32::MAX as usize) as u32
                        {
                            continue;
                        }
                    }

                    let new_file = WorktreeFile::new(Arc::clone(&arc_path), *blob_id, *size_bytes);
                    let p_map = Arc::make_mut(&mut self.path_shards[p_shard]);
                    let prev = p_map.insert(Arc::clone(&arc_path), new_file);

                    match prev {
                        Some(old) => {
                            if old.blob_id != *blob_id {
                                let old_b_shard = blob_shard_idx(&old.blob_id);
                                let old_b_map = Arc::make_mut(&mut self.blob_shards[old_b_shard]);
                                remove_path_from_blob_map(old_b_map, &old.blob_id, &arc_path);
                                summary.removed_blobs.push(old.blob_id);

                                let new_b_shard = blob_shard_idx(blob_id);
                                let new_b_map = Arc::make_mut(&mut self.blob_shards[new_b_shard]);
                                insert_path_into_blob_map(new_b_map, *blob_id, arc_path);
                                summary.added_blobs.push(*blob_id);
                            }
                        }
                        None => {
                            self.file_count += 1;
                            let new_b_shard = blob_shard_idx(blob_id);
                            let new_b_map = Arc::make_mut(&mut self.blob_shards[new_b_shard]);
                            insert_path_into_blob_map(new_b_map, *blob_id, arc_path);
                            summary.added_blobs.push(*blob_id);
                        }
                    }
                    summary.changed_paths += 1;
                }
                PathDelta::Remove { path } => {
                    let norm = normalize_rel_path(path);
                    let p_shard = path_shard_idx(&norm);
                    if !self.path_shards[p_shard].contains_key(norm.as_str()) {
                        continue;
                    }
                    let p_map = Arc::make_mut(&mut self.path_shards[p_shard]);
                    if let Some(old) = p_map.remove(norm.as_str()) {
                        self.file_count = self.file_count.saturating_sub(1);
                        let old_b_shard = blob_shard_idx(&old.blob_id);
                        let old_b_map = Arc::make_mut(&mut self.blob_shards[old_b_shard]);
                        remove_path_from_blob_map(old_b_map, &old.blob_id, &old.path);
                        summary.removed_blobs.push(old.blob_id);
                        summary.changed_paths += 1;
                    }
                }
            }
        }

        if summary.changed_paths > 0 {
            self.generation = self.generation.saturating_add(1);
        }
        summary
    }

    /// Takes an O(1) immutable copy-on-write snapshot for concurrent searches.
    pub fn snapshot(&self) -> WorktreeSnapshot {
        WorktreeSnapshot {
            worktree_id: self.worktree_id.clone(),
            generation: self.generation,
            file_count: self.file_count,
            path_shards: std::array::from_fn(|i| Arc::clone(&self.path_shards[i])),
            blob_shards: std::array::from_fn(|i| Arc::clone(&self.blob_shards[i])),
        }
    }
}

/// Immutable, `Send + Sync` snapshot of a [`WorktreeView`].
#[derive(Debug, Clone)]
pub struct WorktreeSnapshot {
    worktree_id: WorktreeId,
    generation: u64,
    file_count: usize,
    path_shards: [Arc<BTreeMap<Arc<str>, WorktreeFile>>; WORKTREE_SHARDS],
    blob_shards: [Arc<HashMap<BlobId, Vec<Arc<str>>>>; WORKTREE_SHARDS],
}

impl WorktreeSnapshot {
    #[inline]
    pub fn worktree_id(&self) -> &WorktreeId {
        &self.worktree_id
    }

    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.file_count
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.file_count == 0
    }

    #[inline]
    pub fn get_file(&self, rel_path: &str) -> Option<&WorktreeFile> {
        let shard = path_shard_idx(rel_path);
        self.path_shards[shard].get(rel_path)
    }

    #[inline]
    pub fn paths_for_blob(&self, blob_id: &BlobId) -> &[Arc<str>] {
        let shard = blob_shard_idx(blob_id);
        self.blob_shards[shard]
            .get(blob_id)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    pub fn iter(&self) -> impl Iterator<Item = &WorktreeFile> {
        self.path_shards.iter().flat_map(|shard| shard.values())
    }
}

#[inline]
fn path_shard_idx(path: &str) -> usize {
    // FNV-1a 64-bit hash -> bottom 6 bits
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in path.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    ((h ^ (h >> 32)) as usize) & (WORKTREE_SHARDS - 1)
}

#[inline]
fn blob_shard_idx(blob_id: &BlobId) -> usize {
    (blob_id.0[0] as usize) & (WORKTREE_SHARDS - 1)
}

fn insert_path_into_blob_map(
    map: &mut HashMap<BlobId, Vec<Arc<str>>>,
    blob_id: BlobId,
    path: Arc<str>,
) {
    let vec = map.entry(blob_id).or_default();
    if let Err(pos) = vec.binary_search(&path) {
        vec.insert(pos, path);
    }
}

fn remove_path_from_blob_map(
    map: &mut HashMap<BlobId, Vec<Arc<str>>>,
    blob_id: &BlobId,
    path: &Arc<str>,
) {
    if let Some(vec) = map.get_mut(blob_id) {
        if let Ok(pos) = vec.binary_search(path) {
            vec.remove(pos);
        }
        if vec.is_empty() {
            map.remove(blob_id);
        }
    }
}

/// Normalizes a worktree-relative path (strips leading `./` or `/` and normalizes `\` to `/`).
pub fn normalize_rel_path(path: &str) -> String {
    let mut s = path.replace('\\', "/");
    while let Some(rest) = s.strip_prefix("./") {
        s = rest.to_owned();
    }
    while let Some(rest) = s.strip_prefix('/') {
        s = rest.to_owned();
    }
    s
}
