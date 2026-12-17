use std::env;
use std::ffi::OsStr;
use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use ferret_proto::cache_root_dir;
use thiserror::Error;

use crate::client::is_truthy_str;
use crate::git_resolve::{canonicalize_best_effort, repo_relative_path, resolve_repo, RepoLocation};
use crate::rg_args::ParsedRgArgs;
use crate::sigpipe::restore_default_sigpipe;

/// Default threshold for treating an explicit subdirectory as "tiny" (leaf dir with no
/// subdirectories and at most this many files -> bypass to real `rg`).
pub const DEFAULT_TINY_DIR_LIMIT: usize = 4;

/// Environment guard set before `exec`ing real `rg` to guarantee infinite recursion is
/// impossible even under misconfigured wrapper scripts.
pub const BYPASS_GUARD_ENV: &str = "_FERRET_RG_BYPASS_ACTIVE";

/// Errors returned when locating or executing the real `rg` binary.
#[derive(Debug, Error)]
pub enum BypassError {
    #[error("could not find real `rg` binary on PATH (set FERRET_REAL_RG to override)")]
    RealRgNotFound,

    #[error("FERRET_REAL_RG ({0}) points to ferret-rg itself; refusing to recurse")]
    RealRgPointsToSelf(PathBuf),

    #[error("recursive ferret-rg invocation detected via {BYPASS_GUARD_ENV}; refusing to loop")]
    RecursionDetected,

    #[error("failed to exec real `rg` ({bin}): {source}")]
    ExecFailed {
        bin: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

/// Reason why `ferret-rg` decided to bypass `ferretd` and `exec` real `rg` directly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BypassReason {
    EnvBypass,
    RecursionGuard,
    UnsupportedFlag(String),
    NoIgnore,
    PipedStdin,
    MissingPath(String),
    SingleFile,
    TinyDirectory,
    NotAGitRepo,
    MultiWorktree,
    DaemonNotRunning,
}

/// Maps daemon repo-relative match paths back into the exact display paths real `rg` prints
/// (accounting for subdirectory CWD, `.`, `./sub`, `sub/`, `..`, or absolute path args).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathMapper {
    cwd_rel_prefix: Option<String>,
    explicit_rules: Vec<PathRule>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PathRule {
    /// Repo-relative path without leading/trailing slash (`""` for repo root).
    rel_prefix: String,
    /// User-supplied display prefix with trailing `/` trimmed (except `"/"`).
    display_prefix: String,
}

impl PathMapper {
    /// Builds a `PathMapper` when no explicit path args were given (searching `cwd`).
    pub fn from_cwd(cwd_rel: String) -> Self {
        Self {
            cwd_rel_prefix: if cwd_rel.is_empty() {
                None
            } else {
                Some(cwd_rel)
            },
            explicit_rules: Vec::new(),
        }
    }

    /// Builds a `PathMapper` for explicit `(rel_prefix, raw_user_arg)` pairs.
    pub fn from_explicit(pairs: Vec<(String, String)>) -> Self {
        let mut rules: Vec<PathRule> = pairs
            .into_iter()
            .map(|(rel_prefix, raw)| {
                let display_prefix = if raw == "/" {
                    "/".to_string()
                } else {
                    let trimmed = raw.trim_end_matches('/');
                    if trimmed.is_empty() {
                        "/".to_string()
                    } else {
                        trimmed.to_string()
                    }
                };
                PathRule {
                    rel_prefix,
                    display_prefix,
                }
            })
            .collect();
        // Sort longest `rel_prefix` first so the most specific explicit path wins.
        rules.sort_by(|a, b| b.rel_prefix.len().cmp(&a.rel_prefix.len()));
        Self {
            cwd_rel_prefix: None,
            explicit_rules: rules,
        }
    }

    /// Converts a repo-relative path emitted by `ferretd` into the `rg`-compatible display path.
    pub fn display(&self, match_rel: &str) -> String {
        let clean = match_rel.trim_start_matches("./");
        if self.explicit_rules.is_empty() {
            if let Some(ref cwd_prefix) = self.cwd_rel_prefix {
                if clean == cwd_prefix {
                    return ".".to_string();
                }
                if let Some(rest) = clean
                    .strip_prefix(cwd_prefix.as_str())
                    .and_then(|r| r.strip_prefix('/'))
                {
                    return rest.to_string();
                }
            }
            return clean.to_string();
        }

        for rule in &self.explicit_rules {
            if rule.rel_prefix.is_empty() {
                return join_display_prefix(&rule.display_prefix, clean);
            }
            if clean == rule.rel_prefix {
                return rule.display_prefix.clone();
            }
            if let Some(rest) = clean
                .strip_prefix(rule.rel_prefix.as_str())
                .and_then(|r| r.strip_prefix('/'))
            {
                return join_display_prefix(&rule.display_prefix, rest);
            }
        }

        clean.to_string()
    }
}

fn join_display_prefix(prefix: &str, suffix: &str) -> String {
    if suffix.is_empty() {
        prefix.to_string()
    } else if prefix == "/" {
        format!("/{suffix}")
    } else {
        format!("{prefix}/{suffix}")
    }
}

/// Resolved execution plan when `ferret-rg` chooses to query `ferretd`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DaemonRoute {
    pub repo: RepoLocation,
    /// Repo-relative directory/file prefixes to pass in `SearchFlags.paths` (empty = whole repo).
    pub search_paths: Vec<String>,
    pub path_mapper: PathMapper,
}

/// Decision produced by [`decide_route`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RouteDecision {
    UseDaemon(DaemonRoute),
    Bypass(BypassReason),
}

/// Inputs to the pure routing decision function (making it 100% deterministic to unit test).
#[derive(Debug, Clone)]
pub struct RouteContext<'a> {
    pub cwd: &'a Path,
    pub readable_stdin: bool,
    pub bypass_env: Option<&'a str>,
    pub recursion_guard_set: bool,
    pub tiny_dir_limit: usize,
}

impl<'a> RouteContext<'a> {
    pub fn from_process(cwd: &'a Path) -> Self {
        let tiny_dir_limit = env::var("FERRET_TINY_DIR_LIMIT")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_TINY_DIR_LIMIT);
        Self {
            cwd,
            readable_stdin: crate::sigpipe::is_readable_stdin(),
            bypass_env: None,
            recursion_guard_set: env::var_os(BYPASS_GUARD_ENV).is_some(),
            tiny_dir_limit,
        }
    }
}

/// Decides whether `ferret-rg` should query `ferretd` or bypass directly to real `rg`.
pub fn decide_route(parsed: &ParsedRgArgs, ctx: &RouteContext<'_>) -> RouteDecision {
    if ctx.recursion_guard_set {
        return RouteDecision::Bypass(BypassReason::RecursionGuard);
    }

    if let Some(val) = ctx.bypass_env {
        if is_truthy_str(val) {
            return RouteDecision::Bypass(BypassReason::EnvBypass);
        }
    }

    // `--no-ignore` / `-u` / `-uu` requests searching `.gitignore`d files which are
    // intentionally excluded from the daemon index -> bypass to real `rg` for 100% parity.
    if parsed.no_ignore {
        return RouteDecision::Bypass(BypassReason::NoIgnore);
    }

    // Stdin piped with no explicit path arguments -> bypass to real `rg`.
    if parsed.paths.is_empty() && ctx.readable_stdin {
        return RouteDecision::Bypass(BypassReason::PipedStdin);
    }

    // Explicit `-` path argument means stdin -> bypass.
    if parsed.paths.iter().any(|p| p == "-") {
        return RouteDecision::Bypass(BypassReason::PipedStdin);
    }

    // Case 1: No explicit path arguments -> search `cwd`.
    if parsed.paths.is_empty() {
        let Some(repo) = resolve_repo(ctx.cwd) else {
            return RouteDecision::Bypass(BypassReason::NotAGitRepo);
        };
        let cwd_rel = repo_relative_path(&repo.worktree_root, ctx.cwd).unwrap_or_default();
        let search_paths = if cwd_rel.is_empty() {
            Vec::new()
        } else {
            vec![cwd_rel.clone()]
        };
        return RouteDecision::UseDaemon(DaemonRoute {
            repo,
            search_paths,
            path_mapper: PathMapper::from_cwd(cwd_rel),
        });
    }

    // Case 2: Explicit path arguments.
    let mut resolved_targets: Vec<(PathBuf, fs::Metadata, String)> =
        Vec::with_capacity(parsed.paths.len());
    for raw in &parsed.paths {
        let candidate = if Path::new(raw).is_absolute() {
            PathBuf::from(raw)
        } else {
            ctx.cwd.join(raw)
        };
        // Follow symlinks via `metadata` (matching `rg` explicit-arg behavior); if missing,
        // bypass so real `rg` prints its exact OS error and exits 2.
        let Ok(meta) = fs::metadata(&candidate) else {
            return RouteDecision::Bypass(BypassReason::MissingPath(raw.clone()));
        };
        resolved_targets.push((candidate, meta, raw.clone()));
    }

    // If every explicit target is a regular file (e.g., single file `rg foo a.rs`), bypass!
    if resolved_targets.iter().all(|(_, meta, _)| meta.is_file()) {
        return RouteDecision::Bypass(BypassReason::SingleFile);
    }

    // Resolve git repository for every target; all must belong to the same worktree.
    let mut common_repo: Option<RepoLocation> = None;
    let mut search_paths: Vec<String> = Vec::new();
    let mut mapper_pairs: Vec<(String, String)> = Vec::new();
    let mut all_dirs_are_tiny_subdirs = ctx.tiny_dir_limit > 0;
    let mut any_root_search = false;

    for (abs_path, meta, raw) in &resolved_targets {
        let Some(repo) = resolve_repo(abs_path) else {
            return RouteDecision::Bypass(BypassReason::NotAGitRepo);
        };
        match &common_repo {
            None => common_repo = Some(repo.clone()),
            Some(prev) if prev.worktree_root != repo.worktree_root => {
                return RouteDecision::Bypass(BypassReason::MultiWorktree);
            }
            Some(_) => {}
        }

        let Some(rel) = repo_relative_path(&repo.worktree_root, abs_path) else {
            return RouteDecision::Bypass(BypassReason::NotAGitRepo);
        };

        if rel.is_empty() {
            any_root_search = true;
            all_dirs_are_tiny_subdirs = false;
        } else {
            search_paths.push(rel.clone());
            if meta.is_dir()
                && all_dirs_are_tiny_subdirs
                && !is_tiny_leaf_dir(abs_path, ctx.tiny_dir_limit)
            {
                all_dirs_are_tiny_subdirs = false;
            }
        }
        mapper_pairs.push((rel, raw.clone()));
    }

    if all_dirs_are_tiny_subdirs {
        return RouteDecision::Bypass(BypassReason::TinyDirectory);
    }

    if any_root_search {
        // Searching the repo root covers all files; keep `search_paths` empty for `ferretd`.
        search_paths.clear();
    }

    let repo = common_repo.expect("resolved_targets is non-empty");
    RouteDecision::UseDaemon(DaemonRoute {
        repo,
        search_paths,
        path_mapper: PathMapper::from_explicit(mapper_pairs),
    })
}

/// Returns `true` if `dir` is a tiny leaf directory containing zero subdirectories (ignoring
/// `.git`) and at most `limit` regular files.
pub fn is_tiny_leaf_dir(dir: &Path, limit: usize) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    let mut files = 0usize;
    for entry in entries {
        let Ok(entry) = entry else {
            return false;
        };
        if entry.file_name() == ".git" {
            continue;
        }
        let Ok(ft) = entry.file_type() else {
            return false;
        };
        if ft.is_dir() {
            return false;
        }
        files += 1;
        if files > limit {
            return false;
        }
    }
    true
}

/// Finds the real `rg` executable using process environment variables and `current_exe()`.
pub fn find_real_rg() -> Result<PathBuf, BypassError> {
    let override_rg = env::var("FERRET_REAL_RG").ok();
    let path_env = env::var_os("PATH");
    let self_exe = env::current_exe().ok();
    let mut skip_dirs = vec![cache_root_dir().join("shims")];
    if let Ok(shim_dir) = env::var("FERRET_SHIM_DIR") {
        let trimmed = shim_dir.trim();
        if !trimmed.is_empty() {
            skip_dirs.push(PathBuf::from(trimmed));
        }
    }
    find_real_rg_with_env(
        override_rg.as_deref(),
        path_env.as_deref(),
        self_exe.as_deref(),
        &skip_dirs,
    )
}

/// Pure, testable resolver for locating the real `rg` binary while guaranteeing we NEVER
/// select ourselves, a symlink/hardlink to `ferret-rg`, or any binary inside our shim dir.
pub fn find_real_rg_with_env(
    ferret_real_rg: Option<&str>,
    path_env: Option<&OsStr>,
    self_exe: Option<&Path>,
    skip_dirs: &[PathBuf],
) -> Result<PathBuf, BypassError> {
    let self_identity = self_exe.and_then(FileIdentity::from_path);
    let canon_skip_dirs: Vec<PathBuf> = skip_dirs
        .iter()
        .map(|d| canonicalize_best_effort(d))
        .collect();

    // 1. Explicit `FERRET_REAL_RG` override.
    if let Some(raw) = ferret_real_rg.map(str::trim).filter(|s| !s.is_empty()) {
        let p = PathBuf::from(raw);
        if is_self_or_ferret_shim(&p, self_identity.as_ref(), &canon_skip_dirs) {
            return Err(BypassError::RealRgPointsToSelf(p));
        }
        if is_executable_file(&p) {
            return Ok(p);
        }
        return Err(BypassError::RealRgNotFound);
    }

    // 2. Walk `PATH` entries in order, skipping any shim directory or link to `ferret-rg`.
    let Some(path_var) = path_env else {
        return Err(BypassError::RealRgNotFound);
    };

    for dir in env::split_paths(path_var) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        let canon_dir = canonicalize_best_effort(&dir);
        if canon_skip_dirs.iter().any(|s| s == &canon_dir) {
            continue;
        }

        let candidate = dir.join("rg");
        if !is_executable_file(&candidate) {
            continue;
        }
        if is_self_or_ferret_shim(&candidate, self_identity.as_ref(), &canon_skip_dirs) {
            continue;
        }
        return Ok(candidate);
    }

    Err(BypassError::RealRgNotFound)
}

#[derive(Debug, Clone)]
struct FileIdentity {
    canon_path: PathBuf,
    dev: u64,
    ino: u64,
}

impl FileIdentity {
    fn from_path(path: &Path) -> Option<Self> {
        let meta = fs::metadata(path).ok()?;
        let canon_path = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        Some(Self {
            canon_path,
            dev: meta.dev(),
            ino: meta.ino(),
        })
    }
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    meta.is_file() && (meta.permissions().mode() & 0o111 != 0)
}

fn is_self_or_ferret_shim(
    candidate: &Path,
    self_id: Option<&FileIdentity>,
    canon_skip_dirs: &[PathBuf],
) -> bool {
    if let Some(parent) = candidate.parent() {
        let canon_parent = canonicalize_best_effort(parent);
        if canon_skip_dirs.iter().any(|s| s == &canon_parent) {
            return true;
        }
    }

    let canon = fs::canonicalize(candidate).ok();
    if let Some(ref cp) = canon {
        // Never exec a symlink/binary whose canonical target is named `ferret-rg`.
        if cp.file_name().and_then(|n| n.to_str()) == Some("ferret-rg") {
            return true;
        }
        if let Some(parent) = cp.parent() {
            if canon_skip_dirs.iter().any(|s| s == parent) {
                return true;
            }
        }
        if let Some(self_id) = self_id {
            if cp == &self_id.canon_path {
                return true;
            }
        }
    }

    if let (Some(self_id), Ok(meta)) = (self_id, fs::metadata(candidate)) {
        if meta.dev() == self_id.dev && meta.ino() == self_id.ino {
            return true;
        }
    }

    false
}

/// Replaces the current process with real `rg`, passing `raw_args` untouched.
///
/// Only returns on failure (e.g. real `rg` not found or `execve` error).
pub fn exec_real_rg(raw_args: &[String]) -> BypassError {
    if env::var_os(BYPASS_GUARD_ENV).is_some() {
        return BypassError::RecursionDetected;
    }
    let real_rg = match find_real_rg() {
        Ok(p) => p,
        Err(e) => return e,
    };

    restore_default_sigpipe();
    let err = Command::new(&real_rg)
        .args(raw_args)
        .env(BYPASS_GUARD_ENV, "1")
        .exec();
    BypassError::ExecFailed {
        bin: real_rg,
        source: err,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rg_args::{parse_rg_args, ParseOutcome};
    use std::os::unix::fs as unix_fs;

    fn make_executable(path: &Path) {
        fs::write(path, "#!/bin/sh\nexit 0\n").unwrap();
        let mut perms = fs::metadata(path).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(path, perms).unwrap();
    }

    fn init_fake_git_repo(root: &Path) {
        fs::create_dir_all(root.join(".git")).unwrap();
    }

    fn parsed(args: &[&str]) -> ParsedRgArgs {
        match parse_rg_args(args) {
            ParseOutcome::Supported(p) => p,
            ParseOutcome::Bypass(r) => panic!("unexpected bypass: {r}"),
        }
    }

    #[test]
    fn real_rg_resolution_skips_shim_symlink_hardlink_and_ferret_rg() {
        let tmp = tempfile::tempdir().unwrap();
        let bin_dir = tmp.path().join("bin");
        let shim_dir = tmp.path().join("shims");
        let alt_shim_dir = tmp.path().join("alt_shims");
        let real_dir = tmp.path().join("real_bin");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&shim_dir).unwrap();
        fs::create_dir_all(&alt_shim_dir).unwrap();
        fs::create_dir_all(&real_dir).unwrap();

        let self_bin = bin_dir.join("ferret-rg");
        make_executable(&self_bin);

        // 1. Symlink `shims/rg -> bin/ferret-rg`
        unix_fs::symlink(&self_bin, shim_dir.join("rg")).unwrap();

        // 2. Hardlink `alt_shims/rg` to `bin/ferret-rg` (not even in skip_dirs!)
        fs::hard_link(&self_bin, alt_shim_dir.join("rg")).unwrap();

        // 3. Real `rg` further down PATH
        let real_rg = real_dir.join("rg");
        make_executable(&real_rg);

        let path_env =
            env::join_paths([&shim_dir, &alt_shim_dir, &real_dir]).unwrap();
        let found = find_real_rg_with_env(None, Some(&path_env), Some(&self_bin), &[shim_dir.clone()])
            .unwrap();
        assert_eq!(found, real_rg);

        // If PATH contains ONLY shims, returns RealRgNotFound instead of looping!
        let only_shims = env::join_paths([&shim_dir, &alt_shim_dir]).unwrap();
        let err = find_real_rg_with_env(None, Some(&only_shims), Some(&self_bin), &[shim_dir.clone()])
            .unwrap_err();
        assert!(matches!(err, BypassError::RealRgNotFound));

        // FERRET_REAL_RG pointing to real_rg works
        let overridden = find_real_rg_with_env(
            real_rg.to_str(),
            Some(&only_shims),
            Some(&self_bin),
            &[shim_dir.clone()],
        )
        .unwrap();
        assert_eq!(overridden, real_rg);

        // FERRET_REAL_RG pointing to self or symlink to self is rejected!
        let self_override = find_real_rg_with_env(
            shim_dir.join("rg").to_str(),
            Some(&path_env),
            Some(&self_bin),
            &[shim_dir],
        )
        .unwrap_err();
        assert!(matches!(self_override, BypassError::RealRgPointsToSelf(_)));
    }

    #[test]
    fn bypass_decision_covers_env_stdin_single_file_tiny_dir_and_non_git() {
        let tmp = tempfile::tempdir().unwrap();
        let repo = tmp.path().join("repo");
        init_fake_git_repo(&repo);
        fs::write(repo.join("a.rs"), "fn a() {}\n").unwrap();

        // Tiny leaf subdir (2 files, 0 subdirs)
        let tiny = repo.join("tiny");
        fs::create_dir_all(&tiny).unwrap();
        fs::write(tiny.join("x.rs"), "fn x() {}\n").unwrap();
        fs::write(tiny.join("y.rs"), "fn y() {}\n").unwrap();

        // Larger subdir (6 files -> NOT tiny)
        let big = repo.join("src");
        fs::create_dir_all(&big).unwrap();
        for n in 0..6 {
            fs::write(big.join(format!("f{n}.rs")), "fn f() {}\n").unwrap();
        }

        // Plain non-git dir
        let non_git = tmp.path().join("outside");
        fs::create_dir_all(&non_git).unwrap();
        fs::write(non_git.join("z.rs"), "fn z() {}\n").unwrap();

        let base_ctx = RouteContext {
            cwd: &repo,
            readable_stdin: false,
            bypass_env: None,
            recursion_guard_set: false,
            tiny_dir_limit: 4,
        };

        // 1. FERRET_BYPASS=1
        let mut env_ctx = base_ctx.clone();
        env_ctx.bypass_env = Some("1");
        assert_eq!(
            decide_route(&parsed(&["foo"]), &env_ctx),
            RouteDecision::Bypass(BypassReason::EnvBypass)
        );

        // 2. Piped stdin with no path args
        let mut stdin_ctx = base_ctx.clone();
        stdin_ctx.readable_stdin = true;
        assert_eq!(
            decide_route(&parsed(&["foo"]), &stdin_ctx),
            RouteDecision::Bypass(BypassReason::PipedStdin)
        );
        // Piped stdin WITH explicit directory arg -> still uses daemon!
        assert!(matches!(
            decide_route(&parsed(&["foo", "src"]), &stdin_ctx),
            RouteDecision::UseDaemon(_)
        ));

        // 3. Explicit `-` path -> PipedStdin
        assert_eq!(
            decide_route(&parsed(&["foo", "-"]), &base_ctx),
            RouteDecision::Bypass(BypassReason::PipedStdin)
        );

        // 4. Single file target -> SingleFile
        assert_eq!(
            decide_route(&parsed(&["foo", "a.rs"]), &base_ctx),
            RouteDecision::Bypass(BypassReason::SingleFile)
        );

        // 5. Tiny leaf subdir -> TinyDirectory
        assert_eq!(
            decide_route(&parsed(&["foo", "tiny"]), &base_ctx),
            RouteDecision::Bypass(BypassReason::TinyDirectory)
        );

        // 6. Larger subdir -> UseDaemon with path prefix "src"
        match decide_route(&parsed(&["foo", "src"]), &base_ctx) {
            RouteDecision::UseDaemon(r) => {
                assert_eq!(r.search_paths, vec!["src"]);
                assert_eq!(r.path_mapper.display("src/f0.rs"), "src/f0.rs");
            }
            other => panic!("expected UseDaemon, got {other:?}"),
        }

        // 7. Repo root (no path args) -> UseDaemon even if repo has few root files!
        match decide_route(&parsed(&["foo"]), &base_ctx) {
            RouteDecision::UseDaemon(r) => {
                assert!(r.search_paths.is_empty());
                assert_eq!(r.path_mapper.display("src/f0.rs"), "src/f0.rs");
            }
            other => panic!("expected UseDaemon, got {other:?}"),
        }

        // 8. Repo root with `.` -> display paths prefixed with `./`
        match decide_route(&parsed(&["foo", "."]), &base_ctx) {
            RouteDecision::UseDaemon(r) => {
                assert!(r.search_paths.is_empty());
                assert_eq!(r.path_mapper.display("src/f0.rs"), "./src/f0.rs");
            }
            other => panic!("expected UseDaemon, got {other:?}"),
        }

        // 9. Running from subdir `src/` with no path args -> scoped to `src`, strips prefix
        let sub_ctx = RouteContext {
            cwd: &big,
            ..base_ctx.clone()
        };
        match decide_route(&parsed(&["foo"]), &sub_ctx) {
            RouteDecision::UseDaemon(r) => {
                assert_eq!(r.search_paths, vec!["src"]);
                assert_eq!(r.path_mapper.display("src/f0.rs"), "f0.rs");
            }
            other => panic!("expected UseDaemon, got {other:?}"),
        }

        // 10. Running from subdir `src/` with `..` -> display paths prefixed with `../`
        match decide_route(&parsed(&["foo", ".."]), &sub_ctx) {
            RouteDecision::UseDaemon(r) => {
                assert!(r.search_paths.is_empty());
                assert_eq!(r.path_mapper.display("a.rs"), "../a.rs");
                assert_eq!(r.path_mapper.display("src/f0.rs"), "../src/f0.rs");
            }
            other => panic!("expected UseDaemon, got {other:?}"),
        }

        // 11. Non-git directory -> NotAGitRepo
        let non_git_ctx = RouteContext {
            cwd: &non_git,
            ..base_ctx.clone()
        };
        assert_eq!(
            decide_route(&parsed(&["foo"]), &non_git_ctx),
            RouteDecision::Bypass(BypassReason::NotAGitRepo)
        );

        // 12. Missing explicit path -> MissingPath
        assert_eq!(
            decide_route(&parsed(&["foo", "does_not_exist"]), &base_ctx),
            RouteDecision::Bypass(BypassReason::MissingPath("does_not_exist".into()))
        );

        // 13. --no-ignore / -u / -uu bypasses so gitignored files are searched by real rg,
        // while --hidden alone uses daemon!
        assert_eq!(
            decide_route(&parsed(&["--no-ignore", "foo"]), &base_ctx),
            RouteDecision::Bypass(BypassReason::NoIgnore)
        );
        assert_eq!(
            decide_route(&parsed(&["-u", "foo"]), &base_ctx),
            RouteDecision::Bypass(BypassReason::NoIgnore)
        );
        assert!(matches!(
            decide_route(&parsed(&["--hidden", "foo"]), &base_ctx),
            RouteDecision::UseDaemon(_)
        ));
    }
}
