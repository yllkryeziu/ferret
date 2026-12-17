//! Shared harness for Ferret v2 end-to-end, differential, multi-worktree,
//! symbol, and benchmark verification suites.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::OnceLock;
use std::thread;
use std::time::{Duration, Instant};

use ferret_proto::{RegisterResponse, StatusResponse, SymbolResponse};
use tempfile::TempDir;

/// Canonical path to real ripgrep on macOS Homebrew (falls back to PATH lookup).
pub fn real_rg_bin() -> PathBuf {
    let homebrew = PathBuf::from("/opt/homebrew/bin/rg");
    if homebrew.is_file() {
        return homebrew;
    }
    if let Ok(explicit) = env::var("FERRET_REAL_RG") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return p;
        }
    }
    PathBuf::from("rg")
}

/// Paths to the compiled Ferret workspace binaries.
#[derive(Debug, Clone)]
pub struct FerretBins {
    pub ferretd: PathBuf,
    pub ferret: PathBuf,
    pub ferret_rg: PathBuf,
    pub fsym: PathBuf,
    pub real_rg: PathBuf,
}

static BUILT_BINS: OnceLock<FerretBins> = OnceLock::new();

impl FerretBins {
    /// Locates (and if missing, builds once) the workspace binaries matching the
    /// active Cargo build profile (`debug` or `release`).
    pub fn locate() -> &'static Self {
        BUILT_BINS.get_or_init(|| {
            let profile_dir = find_profile_dir();
            let ferretd = profile_dir.join("ferretd");
            let ferret = profile_dir.join("ferret");
            let ferret_rg = profile_dir.join("ferret-rg");
            let fsym = profile_dir.join("fsym");

            if !(ferretd.is_file() && ferret.is_file() && ferret_rg.is_file() && fsym.is_file()) {
                let workspace_root = workspace_root();
                let is_release = profile_dir
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| n == "release")
                    .unwrap_or(false);

                let mut cmd = Command::new(env::var("CARGO").unwrap_or_else(|_| "cargo".into()));
                cmd.current_dir(&workspace_root).args([
                    "build",
                    "--bin",
                    "ferretd",
                    "--bin",
                    "ferret",
                    "--bin",
                    "ferret-rg",
                    "--bin",
                    "fsym",
                ]);
                if is_release {
                    cmd.arg("--release");
                }
                let status = cmd
                    .status()
                    .expect("failed to invoke cargo build for ferret workspace binaries");
                assert!(
                    status.success(),
                    "cargo build of ferret binaries failed with status {status}"
                );
            }

            assert!(ferretd.is_file(), "missing binary: {}", ferretd.display());
            assert!(ferret.is_file(), "missing binary: {}", ferret.display());
            assert!(
                ferret_rg.is_file(),
                "missing binary: {}",
                ferret_rg.display()
            );
            assert!(fsym.is_file(), "missing binary: {}", fsym.display());

            let real_rg = real_rg_bin();
            assert!(
                real_rg.is_file(),
                "real rg binary not found at {}",
                real_rg.display()
            );

            FerretBins {
                ferretd,
                ferret,
                ferret_rg,
                fsym,
                real_rg,
            }
        })
    }
}

/// Returns the Ferret workspace root directory.
pub fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("ferret-tests must live under <workspace>/crates/ferret-tests")
        .to_path_buf()
}

fn find_profile_dir() -> PathBuf {
    if let Ok(exe) = env::current_exe() {
        if let Some(parent) = exe.parent() {
            if parent.file_name().and_then(|n| n.to_str()) == Some("deps") {
                if let Some(profile) = parent.parent() {
                    return profile.to_path_buf();
                }
            } else {
                return parent.to_path_buf();
            }
        }
    }
    let root = workspace_root();
    if let Ok(target_dir) = env::var("CARGO_TARGET_DIR") {
        PathBuf::from(target_dir).join("debug")
    } else {
        root.join("target").join("debug")
    }
}

/// Runs a `git` command in `dir` with deterministic author/config and asserts success.
pub fn run_git(dir: &Path, args: &[&str]) -> Output {
    let output = Command::new("git")
        .current_dir(dir)
        .env("GIT_TERMINAL_PROMPT", "0")
        .args([
            "-c",
            "user.name=Ferret Test",
            "-c",
            "user.email=ferret-test@example.com",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.autocrlf=false",
            "-c",
            "init.defaultBranch=main",
        ])
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to run git {:?} in {}: {e}", args, dir.display()));
    assert!(
        output.status.success(),
        "git {:?} failed in {} (status {:?}):\nstdout: {}\nstderr: {}",
        args,
        dir.display(),
        output.status.code(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    output
}

/// Writes a file inside `root`, automatically creating parent directories.
pub fn write_repo_file(root: &Path, rel: &str, content: impl AsRef<[u8]>) {
    let full = root.join(rel);
    if let Some(parent) = full.parent() {
        fs::create_dir_all(parent).unwrap_or_else(|e| {
            panic!("failed to create parent dir {}: {e}", parent.display());
        });
    }
    fs::write(&full, content.as_ref())
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", full.display()));
}

/// Isolated test environment with its own socket directory, cache directory,
/// anti-bypass sentinel script, and automatic daemon teardown on `Drop`.
pub struct TestEnv {
    _root: TempDir,
    pub sock_dir: PathBuf,
    pub cache_dir: PathBuf,
    pub fail_rg_sentinel: PathBuf,
    pub bins: &'static FerretBins,
    managed_repos: Vec<PathBuf>,
}

impl TestEnv {
    pub fn new() -> Self {
        let bins = FerretBins::locate();
        // Use `/tmp` so Unix socket paths stay well below macOS's 104-byte `sun_path` cap.
        let root = tempfile::Builder::new()
            .prefix("frt-")
            .tempdir_in("/tmp")
            .expect("failed to create temp dir in /tmp");
        let root_canon = fs::canonicalize(root.path()).unwrap_or_else(|_| root.path().to_path_buf());
        let sock_dir = root_canon.join("s");
        let cache_dir = root_canon.join("c");
        fs::create_dir_all(&sock_dir).expect("create sock_dir");
        fs::create_dir_all(&cache_dir).expect("create cache_dir");

        // Sentinel script that fails loudly with exit code 99 if `ferret-rg` unexpectedly
        // falls back to real `rg` on a test case that must go through `ferretd`.
        let fail_rg_sentinel = root_canon.join("fail_rg.sh");
        fs::write(
            &fail_rg_sentinel,
            "#!/bin/sh\necho \"SENTINEL_UNEXPECTED_BYPASS_TO_REAL_RG: $*\" >&2\nexit 99\n",
        )
        .expect("write fail_rg sentinel");
        let mut perms = fs::metadata(&fail_rg_sentinel).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&fail_rg_sentinel, perms).expect("chmod fail_rg sentinel");

        Self {
            _root: root,
            sock_dir,
            cache_dir,
            fail_rg_sentinel,
            bins,
            managed_repos: Vec::new(),
        }
    }

    /// Registers a repo/worktree path for automatic `ferret stop` on Drop.
    pub fn track_repo(&mut self, repo_path: impl AsRef<Path>) {
        let canon = fs::canonicalize(repo_path.as_ref())
            .unwrap_or_else(|_| repo_path.as_ref().to_path_buf());
        if !self.managed_repos.contains(&canon) {
            self.managed_repos.push(canon);
        }
    }

    /// Applies isolated Ferret environment variables to a `Command`.
    pub fn apply_env<'a>(&self, cmd: &'a mut Command) -> &'a mut Command {
        cmd.env("FERRET_SOCKET_DIR", &self.sock_dir)
            .env("XDG_CACHE_HOME", &self.cache_dir)
            .env("FERRET_DAEMON_BIN", &self.bins.ferretd)
            .env_remove("FERRET_BYPASS")
            .env_remove("_FERRET_RG_BYPASS_ACTIVE")
            .env_remove("FERRET_NO_AUTOSTART")
            .env_remove("FERRET_TINY_DIR_LIMIT")
            .env_remove("RIPGREP_CONFIG_PATH")
    }

    /// Builds a `ferret` CLI command with isolated daemon env.
    pub fn cmd_ferret(&self) -> Command {
        let mut cmd = Command::new(&self.bins.ferret);
        self.apply_env(&mut cmd);
        cmd.stdin(Stdio::null());
        cmd
    }

    /// Builds a `ferret-rg` command configured with `FERRET_REAL_RG = fail_rg_sentinel`
    /// so any silent fallback to real `rg` immediately fails with exit code 99.
    pub fn cmd_ferret_rg_daemon_only(&self) -> Command {
        let mut cmd = Command::new(&self.bins.ferret_rg);
        self.apply_env(&mut cmd);
        cmd.env("FERRET_REAL_RG", &self.fail_rg_sentinel)
            .env("FERRET_NO_AUTOSTART", "1")
            .env("FERRET_TINY_DIR_LIMIT", "0")
            .stdin(Stdio::null());
        cmd
    }

    /// Builds a `ferret-rg` command with real `/opt/homebrew/bin/rg` configured for bypass tests.
    pub fn cmd_ferret_rg_with_bypass(&self) -> Command {
        let mut cmd = Command::new(&self.bins.ferret_rg);
        self.apply_env(&mut cmd);
        cmd.env("FERRET_REAL_RG", &self.bins.real_rg)
            .stdin(Stdio::null());
        cmd
    }

    /// Builds a `fsym` command with isolated daemon env.
    pub fn cmd_fsym(&self) -> Command {
        let mut cmd = Command::new(&self.bins.fsym);
        self.apply_env(&mut cmd);
        cmd.stdin(Stdio::null());
        cmd
    }

    /// Builds a real `/opt/homebrew/bin/rg` command with clean env (no user ripgreprc).
    pub fn cmd_real_rg(&self) -> Command {
        let mut cmd = Command::new(&self.bins.real_rg);
        cmd.env_remove("RIPGREP_CONFIG_PATH")
            .arg("--no-config")
            .stdin(Stdio::null());
        cmd
    }

    /// Runs `ferret index <path> --json`, tracks the repo for cleanup, and parses `RegisterResponse`.
    pub fn index_worktree(&mut self, wt_path: &Path) -> RegisterResponse {
        self.track_repo(wt_path);
        let out = self
            .cmd_ferret()
            .args(["index", "--json"])
            .arg(wt_path)
            .output()
            .expect("spawn ferret index");
        assert!(
            out.status.success(),
            "ferret index failed for {} (status {:?}):\nstdout: {}\nstderr: {}",
            wt_path.display(),
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
            panic!(
                "failed to parse ferret index JSON: {e}\nraw: {}",
                String::from_utf8_lossy(&out.stdout)
            )
        })
    }

    /// Runs `ferret status <path> --json` and parses `StatusResponse`.
    pub fn status(&self, wt_path: &Path) -> StatusResponse {
        let out = self
            .cmd_ferret()
            .args(["status", "--json"])
            .arg(wt_path)
            .output()
            .expect("spawn ferret status");
        assert!(
            out.status.success(),
            "ferret status failed for {} (status {:?}):\nstdout: {}\nstderr: {}",
            wt_path.display(),
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
            panic!(
                "failed to parse ferret status JSON: {e}\nraw: {}",
                String::from_utf8_lossy(&out.stdout)
            )
        })
    }

    /// Runs `ferret notify <paths...>` in `wt_path` and asserts success.
    pub fn notify(&self, wt_path: &Path, paths: &[&str]) {
        let mut cmd = self.cmd_ferret();
        cmd.current_dir(wt_path).arg("notify");
        for p in paths {
            cmd.arg(p);
        }
        let out = cmd.output().expect("spawn ferret notify");
        assert!(
            out.status.success(),
            "ferret notify {:?} failed in {} (status {:?}):\nstdout: {}\nstderr: {}",
            paths,
            wt_path.display(),
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }

    /// Runs `fsym <args...> --json` in `cwd` and returns `(exit_code, Option<SymbolResponse>, stderr)`.
    pub fn fsym_json(&self, cwd: &Path, args: &[&str]) -> (i32, Option<SymbolResponse>, String) {
        let mut cmd = self.cmd_fsym();
        cmd.current_dir(cwd).args(args).arg("--json");
        let out = cmd.output().expect("spawn fsym");
        let code = out.status.code().unwrap_or(-1);
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        if out.stdout.is_empty() {
            return (code, None, stderr);
        }
        let parsed: SymbolResponse = serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
            panic!(
                "failed to parse fsym --json output (exit {code}): {e}\nstdout: {}\nstderr: {stderr}",
                String::from_utf8_lossy(&out.stdout),
            )
        });
        (code, Some(parsed), stderr)
    }

    /// Runs `ferret stop <path>` (best effort).
    pub fn stop_daemon(&self, repo_path: &Path) {
        let _ = self.cmd_ferret().arg("stop").arg(repo_path).output();
    }
}

impl Default for TestEnv {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for TestEnv {
    fn drop(&mut self) {
        for repo in &self.managed_repos {
            self.stop_daemon(repo);
        }
    }
}

/// Polls `cond` until it returns `true` or `timeout` expires.
pub fn wait_until<F>(timeout: Duration, interval: Duration, mut cond: F) -> bool
where
    F: FnMut() -> bool,
{
    let start = Instant::now();
    while start.elapsed() < timeout {
        if cond() {
            return true;
        }
        thread::sleep(interval);
    }
    cond()
}

/// Comparison mode for normalizing real `rg` vs `ferret-rg` stdout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffMode {
    /// Standard `path:line:text` or `path:text` (no context, no heading).
    /// Asserts identical matched file set AND identical intra-file line order!
    Standard,
    /// `-l` / `--files-with-matches`: identical sorted unique file set.
    FilesOnly,
    /// `-c` / `--count`: identical sorted `path:count` lines.
    Counts,
    /// Context output (`-A`/`-B`/`-C`) in non-heading piped mode:
    /// splits on `--` into per-file hunks, asserts identical per-file hunk sequences
    /// and identical `--` separator count.
    Context,
    /// `--heading` output: blocks separated by blank lines, first line is file path.
    Heading,
    /// `-I` / `--no-filename` or piped stdin (no file prefix): compares sorted line multisets.
    UnprefixedLines,
}

/// Runs BOTH real `/opt/homebrew/bin/rg` and `ferret-rg` with `args` in `cwd`,
/// and asserts exact equivalence of exit code, matched file sets, and matched lines.
pub fn assert_rg_differential(
    env: &TestEnv,
    cwd: &Path,
    args: &[&str],
    mode: DiffMode,
    expect_bypass: bool,
    stdin_data: Option<&[u8]>,
) {
    if let Err(msg) = check_rg_differential(env, cwd, args, mode, expect_bypass, stdin_data) {
        panic!("{msg}");
    }
}

/// Like [`assert_rg_differential`], but returns `Err(details)` on mismatch so a test
/// suite can report all divergences across a full matrix in a single run.
pub fn check_rg_differential(
    env: &TestEnv,
    cwd: &Path,
    args: &[&str],
    mode: DiffMode,
    expect_bypass: bool,
    stdin_data: Option<&[u8]>,
) -> Result<(), String> {
    let real_out = run_cmd_with_stdin(env.cmd_real_rg(), cwd, args, stdin_data);
    let ferret_cmd = if expect_bypass {
        env.cmd_ferret_rg_with_bypass()
    } else {
        env.cmd_ferret_rg_daemon_only()
    };
    let ferret_out = run_cmd_with_stdin(ferret_cmd, cwd, args, stdin_data);

    let real_code = real_out.status.code().unwrap_or(-1);
    let ferret_code = ferret_out.status.code().unwrap_or(-1);
    let real_stdout = String::from_utf8_lossy(&real_out.stdout);
    let ferret_stdout = String::from_utf8_lossy(&ferret_out.stdout);
    let real_stderr = String::from_utf8_lossy(&real_out.stderr);
    let ferret_stderr = String::from_utf8_lossy(&ferret_out.stderr);

    if ferret_code == 99 {
        return Err(format!(
            "UNEXPECTED BYPASS TO REAL RG for args {args:?} in {}!\nferret stderr: {ferret_stderr}",
            cwd.display()
        ));
    }

    if ferret_code != real_code {
        return Err(format!(
            "EXIT CODE MISMATCH for args {args:?} in {}:\n  real rg:   {real_code}\n  ferret-rg: {ferret_code}\n--- real stdout ---\n{real_stdout}\n--- ferret stdout ---\n{ferret_stdout}\n--- real stderr ---\n{real_stderr}\n--- ferret stderr ---\n{ferret_stderr}",
            cwd.display()
        ));
    }

    if real_code == 2 {
        if !ferret_stdout.is_empty() {
            return Err(format!(
                "expected empty stdout on exit 2 for {args:?}, got:\n{ferret_stdout}"
            ));
        }
        if ferret_stderr.trim().is_empty() {
            return Err(format!("expected non-empty stderr on exit 2 for {args:?}"));
        }
        return Ok(());
    }

    if real_code == 1 {
        if ferret_stdout != real_stdout {
            return Err(format!(
                "expected empty stdout on exit 1 for {args:?}, got:\n{ferret_stdout}"
            ));
        }
        return Ok(());
    }

    match mode {
        DiffMode::FilesOnly => {
            let mut r = split_lines_owned(&real_stdout);
            let mut f = split_lines_owned(&ferret_stdout);
            r.sort();
            f.sort();
            let r_dedup_len = {
                let mut tmp = r.clone();
                tmp.dedup();
                tmp.len()
            };
            let f_dedup_len = {
                let mut tmp = f.clone();
                tmp.dedup();
                tmp.len()
            };
            if f.len() != f_dedup_len {
                return Err(format!(
                    "duplicate files in ferret-rg -l for {args:?}: {f:?}"
                ));
            }
            if r.len() != r_dedup_len {
                return Err(format!(
                    "duplicate files in real rg -l for {args:?}: {r:?}"
                ));
            }
            if f != r {
                return Err(format!(
                    "FILES-ONLY MISMATCH for args {args:?}:\n  ferret-rg: {f:?}\n  real rg:   {r:?}"
                ));
            }
        }
        DiffMode::Counts => {
            let mut r = split_lines_owned(&real_stdout);
            let mut f = split_lines_owned(&ferret_stdout);
            r.sort();
            f.sort();
            if f != r {
                return Err(format!(
                    "COUNT MISMATCH for args {args:?}:\n  ferret-rg: {f:?}\n  real rg:   {r:?}"
                ));
            }
        }
        DiffMode::UnprefixedLines => {
            let mut r = split_lines_owned(&real_stdout);
            let mut f = split_lines_owned(&ferret_stdout);
            r.sort();
            f.sort();
            if f != r {
                return Err(format!(
                    "UNPREFIXED LINE MISMATCH for args {args:?}:\n  ferret-rg: {f:?}\n  real rg:   {r:?}"
                ));
            }
        }
        DiffMode::Standard => {
            let r_map = group_standard_lines(&real_stdout);
            let f_map = group_standard_lines(&ferret_stdout);
            let r_files: Vec<&String> = r_map.keys().collect();
            let f_files: Vec<&String> = f_map.keys().collect();
            if f_files != r_files {
                return Err(format!(
                    "MATCHED FILE SET MISMATCH for args {args:?} in {}:\n  ferret-rg files: {f_files:?}\n  real rg files:   {r_files:?}\n--- ferret stdout ---\n{ferret_stdout}\n--- real stdout ---\n{real_stdout}",
                    cwd.display()
                ));
            }
            if f_map != r_map {
                return Err(format!(
                    "MATCHED LINES MISMATCH for args {args:?} in {}:\n--- ferret stdout ---\n{ferret_stdout}\n--- real stdout ---\n{real_stdout}",
                    cwd.display()
                ));
            }
        }
        DiffMode::Context => {
            let (r_hunks, r_seps) = group_context_hunks(&real_stdout);
            let (f_hunks, f_seps) = group_context_hunks(&ferret_stdout);
            let r_files: Vec<&String> = r_hunks.keys().collect();
            let f_files: Vec<&String> = f_hunks.keys().collect();
            if f_files != r_files {
                return Err(format!(
                    "CONTEXT FILE SET MISMATCH for args {args:?}:\n  ferret: {f_files:?}\n  real:   {r_files:?}\n--- ferret stdout ---\n{ferret_stdout}\n--- real stdout ---\n{real_stdout}"
                ));
            }
            if f_hunks != r_hunks {
                return Err(format!(
                    "CONTEXT HUNKS MISMATCH for args {args:?}:\n--- ferret stdout ---\n{ferret_stdout}\n--- real stdout ---\n{real_stdout}"
                ));
            }
            if f_seps != r_seps {
                return Err(format!(
                    "CONTEXT `--` SEPARATOR COUNT MISMATCH for args {args:?} (ferret={f_seps}, real={r_seps}):\n--- ferret stdout ---\n{ferret_stdout}\n--- real stdout ---\n{real_stdout}"
                ));
            }
        }
        DiffMode::Heading => {
            let r_blocks = group_heading_blocks(&real_stdout);
            let f_blocks = group_heading_blocks(&ferret_stdout);
            if f_blocks != r_blocks {
                return Err(format!(
                    "HEADING OUTPUT MISMATCH for args {args:?}:\n--- ferret stdout ---\n{ferret_stdout}\n--- real stdout ---\n{real_stdout}"
                ));
            }
        }
    }
    Ok(())
}

fn run_cmd_with_stdin(
    mut cmd: Command,
    cwd: &Path,
    args: &[&str],
    stdin_data: Option<&[u8]>,
) -> Output {
    cmd.current_dir(cwd).args(args);
    if let Some(data) = stdin_data {
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = cmd.spawn().expect("spawn command with piped stdin");
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(data).expect("write piped stdin");
        }
        child.wait_with_output().expect("wait command with stdin")
    } else {
        cmd.output().expect("run command")
    }
}

fn split_lines_owned(s: &str) -> Vec<String> {
    s.lines().map(ToOwned::to_owned).collect()
}

/// Groups `path:line:text` (or `path:text`) lines by file path while preserving intra-file order.
fn group_standard_lines(stdout: &str) -> BTreeMap<String, Vec<String>> {
    let mut map: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for line in stdout.lines() {
        let path = line
            .split_once(':')
            .map(|(p, _)| p.to_owned())
            .unwrap_or_else(|| line.to_owned());
        map.entry(path).or_default().push(line.to_owned());
    }
    map
}

/// Extracts the file path from a context or match line:
/// - `<path>:<digits>:<text>` (match line with line number)
/// - `<path>-<digits>-<text>` (context line with line number)
/// - `<path>:<text>` / `<path>-<text>` (when `-N` is used without line numbers)
fn extract_context_line_path(line: &str) -> String {
    let bytes = line.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if (b == b':' || b == b'-') && idx > 0 {
            let rest = &bytes[idx + 1..];
            let digit_len = rest.iter().take_while(|c| c.is_ascii_digit()).count();
            if digit_len > 0 && rest.get(digit_len) == Some(&b) {
                return line[..idx].to_owned();
            }
        }
    }
    // Fallback for `-N` with context (no line numbers): split on first `:` or `-` after filename.
    if let Some((p, _)) = line.split_once(':') {
        return p.to_owned();
    }
    if let Some((p, _)) = line.split_once('-') {
        return p.to_owned();
    }
    line.to_owned()
}

/// Splits non-heading context output on `--` lines into per-file ordered hunk lists,
/// returning `(map[file] -> Vec<hunk_lines>, separator_count)`.
fn group_context_hunks(stdout: &str) -> (BTreeMap<String, Vec<Vec<String>>>, usize) {
    let mut map: BTreeMap<String, Vec<Vec<String>>> = BTreeMap::new();
    let mut current_hunk: Vec<String> = Vec::new();
    let mut current_file: Option<String> = None;
    let mut sep_count = 0usize;

    let flush = |map: &mut BTreeMap<String, Vec<Vec<String>>>,
                 cur_file: &mut Option<String>,
                 cur_hunk: &mut Vec<String>| {
        if let Some(file) = cur_file.take() {
            if !cur_hunk.is_empty() {
                map.entry(file).or_default().push(std::mem::take(cur_hunk));
            }
        }
    };

    for line in stdout.lines() {
        if line == "--" {
            sep_count += 1;
            flush(&mut map, &mut current_file, &mut current_hunk);
            continue;
        }
        let path = extract_context_line_path(line);
        if let Some(ref existing) = current_file {
            if existing != &path {
                // Separate file without `--` separator: flush so per-file hunks remain separated
                // (and sep_count difference will catch missing `--` if real rg emitted one).
                flush(&mut map, &mut current_file, &mut current_hunk);
                current_file = Some(path);
            }
        } else {
            current_file = Some(path);
        }
        current_hunk.push(line.to_owned());
    }
    flush(&mut map, &mut current_file, &mut current_hunk);

    (map, sep_count)
}

/// Groups `--heading` output (blocks separated by empty lines, header line = file path).
fn group_heading_blocks(stdout: &str) -> BTreeMap<String, Vec<String>> {
    let mut map: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut block: Vec<String> = Vec::new();

    let flush = |map: &mut BTreeMap<String, Vec<String>>, block: &mut Vec<String>| {
        if !block.is_empty() {
            let header = block[0].clone();
            let body = block[1..].to_vec();
            map.insert(header, body);
            block.clear();
        }
    };

    for line in stdout.lines() {
        if line.is_empty() {
            flush(&mut map, &mut block);
        } else {
            block.push(line.to_owned());
        }
    }
    flush(&mut map, &mut block);
    map
}
