use std::env;
use std::fs;
use std::io::{self, Write};
use std::os::unix::fs as unix_fs;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use ferret_proto::{
    cache_root_dir, NotifyRequest, RegisterRequest, Request, Response, ShutdownRequest,
    StatusRequest, StatusResponse,
};

use crate::client::{connect, ensure_daemon, send_request, DEFAULT_START_TIMEOUT};
use crate::git_resolve::{canonicalize_best_effort, repo_relative_path, resolve_repo, RepoLocation};
use crate::sigpipe::{ignore_sigpipe, is_broken_pipe};

pub const FERRET_USAGE: &str = "\
Usage: ferret <COMMAND> [ARGS]

Manage the Ferret multi-worktree code search & symbol daemon.

Commands:
  index [PATH] [--force] [--json]   Start ferretd and index the worktree synchronously
  status [PATH] [--json]            Show daemon PID, blobs, shared worktrees, and dirty count
  notify <PATH...> [--json]         Push modified file paths straight to ferretd (0 ms freshness)
  stop [PATH]                       Cleanly shut down ferretd for this repository
  shim-dir [--dir <DIR>]            Create/print a directory with symlink `rg -> ferret-rg`

Options:
  -h, --help                        Show this help message
  -V, --version                     Show version";

/// Entrypoint for the `ferret` management binary.
pub fn run_ferret(raw_args: &[String]) -> i32 {
    ignore_sigpipe();

    let Some(cmd) = raw_args.first().map(String::as_str) else {
        let _ = writeln!(io::stderr(), "{FERRET_USAGE}");
        return 2;
    };

    let rest = &raw_args[1..];
    match cmd {
        "-h" | "--help" | "help" => {
            let _ = writeln!(io::stdout(), "{FERRET_USAGE}");
            0
        }
        "-V" | "--version" => {
            let _ = writeln!(io::stdout(), "ferret {}", env!("CARGO_PKG_VERSION"));
            0
        }
        "index" => cmd_index(rest),
        "status" => cmd_status(rest),
        "notify" => cmd_notify(rest),
        "stop" => cmd_stop(rest),
        "shim-dir" => cmd_shim_dir(rest),
        other => {
            eprintln!("ferret: unknown subcommand `{other}`\n\n{FERRET_USAGE}");
            2
        }
    }
}

fn resolve_target_repo(path_arg: Option<&str>) -> Result<RepoLocation, String> {
    let target = match path_arg {
        Some(p) => PathBuf::from(p),
        None => env::current_dir().map_err(|e| format!("cannot get current dir: {e}"))?,
    };
    resolve_repo(&target).ok_or_else(|| format!("not inside a git repository: {}", target.display()))
}

fn cmd_index(args: &[String]) -> i32 {
    let mut path: Option<String> = None;
    let mut force_reindex = false;
    let mut json = false;

    for arg in args {
        match arg.as_str() {
            "-h" | "--help" => {
                let _ = writeln!(
                    io::stdout(),
                    "Usage: ferret index [PATH] [--force] [--json]"
                );
                return 0;
            }
            "--force" | "-f" => force_reindex = true,
            "--json" => json = true,
            other if other.starts_with('-') => {
                eprintln!("ferret index: unknown option `{other}`");
                return 2;
            }
            other => {
                if path.is_some() {
                    eprintln!("ferret index: unexpected extra argument `{other}`");
                    return 2;
                }
                path = Some(other.to_string());
            }
        }
    }

    let repo = match resolve_target_repo(path.as_deref()) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("ferret index: {e}");
            return 2;
        }
    };

    // Do NOT pass `--register` during auto-start here: `cmd_index` immediately issues a
    // synchronous `Request::Register` right after connecting, so passing `--register` would
    // race a background warmup thread indexing the exact same worktree simultaneously.
    let mut stream = match ensure_daemon(&repo.git_common_dir, None, DEFAULT_START_TIMEOUT) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("ferret index: {e}");
            return 2;
        }
    };

    let req = Request::Register(RegisterRequest {
        worktree_root: repo.worktree_root_string(),
        force_reindex,
    });

    match send_request(&mut stream, &req) {
        Ok(Response::Register(reg)) => {
            let mut out = io::stdout().lock();
            let res = if json {
                serde_json::to_writer_pretty(&mut out, &reg)
                    .map_err(io::Error::other)
                    .and_then(|()| writeln!(out))
            } else {
                writeln!(
                    out,
                    "Indexed {} in {} ms\n  files: {} | new blobs: {} | reused blobs: {} | dirty: {}",
                    reg.worktree_id,
                    reg.elapsed_ms,
                    reg.total_files,
                    reg.newly_indexed_blobs,
                    reg.reused_blobs,
                    reg.dirty_files
                )
            };
            if let Err(err) = res {
                if !is_broken_pipe(&err) {
                    eprintln!("ferret index: write error: {err}");
                    return 2;
                }
            }
            0
        }
        Ok(Response::Error { message, .. }) => {
            eprintln!("ferret index: {message}");
            2
        }
        Ok(other) => {
            eprintln!("ferret index: unexpected response: {other:?}");
            2
        }
        Err(e) => {
            eprintln!("ferret index: {e}");
            2
        }
    }
}

fn cmd_status(args: &[String]) -> i32 {
    let mut path: Option<String> = None;
    let mut json = false;

    for arg in args {
        match arg.as_str() {
            "-h" | "--help" => {
                let _ = writeln!(io::stdout(), "Usage: ferret status [PATH] [--json]");
                return 0;
            }
            "--json" => json = true,
            other if other.starts_with('-') => {
                eprintln!("ferret status: unknown option `{other}`");
                return 2;
            }
            other => {
                if path.is_some() {
                    eprintln!("ferret status: unexpected extra argument `{other}`");
                    return 2;
                }
                path = Some(other.to_string());
            }
        }
    }

    let repo = match resolve_target_repo(path.as_deref()) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("ferret status: {e}");
            return 2;
        }
    };

    let mut stream = match connect(&repo.git_common_dir) {
        Ok(s) => s,
        Err(e) if e.is_not_running() => {
            if json {
                let _ = writeln!(
                    io::stdout(),
                    "{{\"running\":false,\"git_common_dir\":{}}}",
                    serde_json::to_string(&repo.git_common_dir_string()).unwrap_or_default()
                );
            } else {
                let _ = writeln!(
                    io::stdout(),
                    "ferretd is not running for {}",
                    repo.git_common_dir.display()
                );
            }
            return 1;
        }
        Err(e) => {
            eprintln!("ferret status: {e}");
            return 2;
        }
    };

    let req = Request::Status(StatusRequest {
        worktree_root: Some(repo.worktree_root_string()),
    });

    match send_request(&mut stream, &req) {
        Ok(Response::Status(st)) => {
            let mut out = io::stdout().lock();
            let res = if json {
                serde_json::to_writer_pretty(&mut out, &st)
                    .map_err(io::Error::other)
                    .and_then(|()| writeln!(out))
            } else {
                format_status(&mut out, &st, Some(&repo.worktree_root_string()))
            };
            if let Err(err) = res {
                if !is_broken_pipe(&err) {
                    eprintln!("ferret status: write error: {err}");
                    return 2;
                }
            }
            0
        }
        Ok(Response::Error { message, .. }) => {
            eprintln!("ferret status: {message}");
            2
        }
        Ok(other) => {
            eprintln!("ferret status: unexpected response: {other:?}");
            2
        }
        Err(e) => {
            eprintln!("ferret status: {e}");
            2
        }
    }
}

/// Formats `StatusResponse` cleanly for human operators.
pub fn format_status<W: Write>(
    out: &mut W,
    st: &StatusResponse,
    current_worktree: Option<&str>,
) -> io::Result<()> {
    writeln!(
        out,
        "ferretd running (pid {}, uptime {}s, protocol v{})",
        st.pid, st.uptime_secs, st.protocol_version
    )?;
    writeln!(out, "  repo:      {}", st.git_common_dir)?;
    writeln!(out, "  socket:    {}", st.socket_path)?;
    writeln!(
        out,
        "  blobs:     {} unique ({} chunks, {} index, {} symbol blobs)",
        st.unique_blobs,
        st.total_chunks,
        format_bytes(st.index_bytes),
        st.cached_symbol_blobs
    )?;
    writeln!(out, "  worktrees ({}):", st.worktrees.len())?;
    for wt in &st.worktrees {
        let marker = if current_worktree == Some(wt.worktree_id.as_str()) {
            "*"
        } else {
            " "
        };
        writeln!(
            out,
            "    {marker} {} (files: {}, dirty: {}, gen: {})",
            wt.worktree_id, wt.file_count, wt.dirty_count, wt.generation
        )?;
    }
    Ok(())
}

/// Human-readable byte formatter (`B`, `KiB`, `MiB`, `GiB`).
pub fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.2} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

fn cmd_notify(args: &[String]) -> i32 {
    let mut worktree_override: Option<String> = None;
    let mut json = false;
    let mut raw_paths: Vec<String> = Vec::new();

    let mut i = 0;
    let mut positional_only = false;
    while i < args.len() {
        let arg = &args[i];
        i += 1;
        if positional_only {
            raw_paths.push(arg.clone());
            continue;
        }
        match arg.as_str() {
            "--" => positional_only = true,
            "-h" | "--help" => {
                let _ = writeln!(
                    io::stdout(),
                    "Usage: ferret notify [--worktree <ROOT>] [--json] <PATH...>"
                );
                return 0;
            }
            "--json" => json = true,
            "--worktree" => {
                if i < args.len() {
                    worktree_override = Some(args[i].clone());
                    i += 1;
                } else {
                    eprintln!("ferret notify: missing value for --worktree");
                    return 2;
                }
            }
            other if other.starts_with("--worktree=") => {
                worktree_override = Some(other["--worktree=".len()..].to_string());
            }
            other if other.starts_with('-') => {
                eprintln!("ferret notify: unknown option `{other}`");
                return 2;
            }
            other => raw_paths.push(other.to_string()),
        }
    }

    if raw_paths.is_empty() {
        eprintln!("ferret notify: expected at least one <PATH>");
        return 2;
    }

    let cwd = match env::current_dir() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("ferret notify: cannot get current dir: {e}");
            return 2;
        }
    };

    // Group notified paths by their resolved worktree so a single `ferret notify` call works
    // cleanly whether given relative paths, absolute paths, or paths across worktrees.
    let mut groups: Vec<(RepoLocation, Vec<String>)> = Vec::new();
    let explicit_repo = match worktree_override.as_deref() {
        Some(wt) => match resolve_target_repo(Some(wt)) {
            Ok(r) => Some(r),
            Err(e) => {
                eprintln!("ferret notify: {e}");
                return 2;
            }
        },
        None => None,
    };

    for raw in &raw_paths {
        let abs = if Path::new(raw).is_absolute() {
            canonicalize_best_effort(Path::new(raw))
        } else {
            canonicalize_best_effort(&cwd.join(raw))
        };

        let repo = if let Some(ref r) = explicit_repo {
            r.clone()
        } else if let Some(r) = resolve_repo(&abs) {
            r
        } else if let Some(r) = resolve_repo(&cwd) {
            r
        } else {
            eprintln!("ferret notify: not inside a git repository: {raw}");
            return 2;
        };

        let rel = repo_relative_path(&repo.worktree_root, &abs)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| raw.trim_start_matches("./").to_string());

        if let Some((_, list)) = groups
            .iter_mut()
            .find(|(r, _)| r.worktree_root == repo.worktree_root)
        {
            list.push(rel);
        } else {
            groups.push((repo, vec![rel]));
        }
    }

    let mut total_accepted = 0usize;
    let mut last_dirty = 0usize;

    for (repo, paths) in groups {
        let mut stream = match connect(&repo.git_common_dir) {
            Ok(s) => s,
            Err(e) if e.is_not_running() => {
                eprintln!(
                    "ferret notify: ferretd is not running for {}",
                    repo.git_common_dir.display()
                );
                return 1;
            }
            Err(e) => {
                eprintln!("ferret notify: {e}");
                return 2;
            }
        };

        let req = Request::Notify(NotifyRequest {
            worktree_root: repo.worktree_root_string(),
            paths,
        });

        match send_request(&mut stream, &req) {
            Ok(Response::Notify(n)) => {
                total_accepted += n.accepted_paths;
                last_dirty = n.dirty_count;
            }
            Ok(Response::Error { message, .. }) => {
                eprintln!("ferret notify: {message}");
                return 2;
            }
            Ok(other) => {
                eprintln!("ferret notify: unexpected response: {other:?}");
                return 2;
            }
            Err(e) => {
                eprintln!("ferret notify: {e}");
                return 2;
            }
        }
    }

    let mut out = io::stdout().lock();
    let res = if json {
        writeln!(
            out,
            "{{\"accepted_paths\":{total_accepted},\"dirty_count\":{last_dirty}}}"
        )
    } else {
        writeln!(
            out,
            "notified {total_accepted} path(s) (dirty: {last_dirty})"
        )
    };
    if let Err(err) = res {
        if !is_broken_pipe(&err) {
            eprintln!("ferret notify: write error: {err}");
            return 2;
        }
    }
    0
}

fn cmd_stop(args: &[String]) -> i32 {
    let mut path: Option<String> = None;
    for arg in args {
        match arg.as_str() {
            "-h" | "--help" => {
                let _ = writeln!(io::stdout(), "Usage: ferret stop [PATH]");
                return 0;
            }
            other if other.starts_with('-') => {
                eprintln!("ferret stop: unknown option `{other}`");
                return 2;
            }
            other => {
                if path.is_some() {
                    eprintln!("ferret stop: unexpected extra argument `{other}`");
                    return 2;
                }
                path = Some(other.to_string());
            }
        }
    }

    let repo = match resolve_target_repo(path.as_deref()) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("ferret stop: {e}");
            return 2;
        }
    };

    let mut stream = match connect(&repo.git_common_dir) {
        Ok(s) => s,
        Err(e) if e.is_not_running() => {
            let _ = writeln!(
                io::stdout(),
                "ferretd is not running for {}",
                repo.git_common_dir.display()
            );
            return 0;
        }
        Err(e) => {
            eprintln!("ferret stop: {e}");
            return 2;
        }
    };

    let req = Request::Shutdown(ShutdownRequest {
        reason: Some("ferret stop".into()),
    });

    match send_request(&mut stream, &req) {
        Ok(Response::Shutdown(_)) => {
            drop(stream);
            // Wait briefly for ferretd to close its listener socket so immediate restarts never race.
            let deadline = Instant::now() + Duration::from_secs(3);
            while Instant::now() < deadline {
                if connect(&repo.git_common_dir).is_err() {
                    break;
                }
                thread::sleep(Duration::from_millis(15));
            }
            let _ = writeln!(
                io::stdout(),
                "Stopped ferretd for {}",
                repo.git_common_dir.display()
            );
            0
        }
        Ok(Response::Error { message, .. }) => {
            eprintln!("ferret stop: {message}");
            2
        }
        Ok(other) => {
            eprintln!("ferret stop: unexpected response: {other:?}");
            2
        }
        Err(e) => {
            eprintln!("ferret stop: {e}");
            2
        }
    }
}

fn cmd_shim_dir(args: &[String]) -> i32 {
    let mut custom_dir: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        i += 1;
        match arg.as_str() {
            "-h" | "--help" => {
                let _ = writeln!(io::stdout(), "Usage: ferret shim-dir [--dir <DIR>]");
                return 0;
            }
            "--dir" => {
                if i < args.len() {
                    custom_dir = Some(PathBuf::from(&args[i]));
                    i += 1;
                } else {
                    eprintln!("ferret shim-dir: missing value for --dir");
                    return 2;
                }
            }
            other if other.starts_with("--dir=") => {
                custom_dir = Some(PathBuf::from(&other["--dir=".len()..]));
            }
            other => {
                eprintln!("ferret shim-dir: unknown argument `{other}`");
                return 2;
            }
        }
    }

    let shim_dir = custom_dir.unwrap_or_else(default_shim_dir);
    let ferret_rg = match find_ferret_rg_bin() {
        Ok(p) => p,
        Err(msg) => {
            eprintln!("ferret shim-dir: {msg}");
            return 2;
        }
    };

    if let Err(e) = ensure_shim_dir(&shim_dir, &ferret_rg) {
        eprintln!("ferret shim-dir: {e}");
        return 2;
    }

    let mut out = io::stdout().lock();
    if let Err(err) = writeln!(out, "{}", shim_dir.display()) {
        if !is_broken_pipe(&err) {
            eprintln!("ferret shim-dir: write error: {err}");
            return 2;
        }
    }
    0
}

/// Default shim directory (`FERRET_SHIM_DIR` or `<cache_root_dir>/shims`).
pub fn default_shim_dir() -> PathBuf {
    if let Ok(d) = env::var("FERRET_SHIM_DIR") {
        let trimmed = d.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    cache_root_dir().join("shims")
}

/// Locates the `ferret-rg` binary next to `current_exe()` (or on `PATH`).
pub fn find_ferret_rg_bin() -> Result<PathBuf, String> {
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("ferret-rg");
            if sibling.is_file() {
                return Ok(fs::canonicalize(&sibling).unwrap_or(sibling));
            }
            if dir.file_name().and_then(|n| n.to_str()) == Some("deps") {
                if let Some(parent) = dir.parent() {
                    let up = parent.join("ferret-rg");
                    if up.is_file() {
                        return Ok(fs::canonicalize(&up).unwrap_or(up));
                    }
                }
            }
        }
    }
    which::which("ferret-rg")
        .map(|p| fs::canonicalize(&p).unwrap_or(p))
        .map_err(|_| "could not locate `ferret-rg` binary next to `ferret` or on PATH".to_string())
}

/// Creates `shim_dir` and atomically installs symlink `<shim_dir>/rg -> ferret_rg_bin`.
pub fn ensure_shim_dir(shim_dir: &Path, ferret_rg_bin: &Path) -> io::Result<PathBuf> {
    fs::create_dir_all(shim_dir)?;
    let link_path = shim_dir.join("rg");

    // Atomic symlink replacement via temp symlink + rename so concurrent callers never race.
    let tmp_name = format!(".rg.tmp.{}", std::process::id());
    let tmp_link = shim_dir.join(tmp_name);
    let _ = fs::remove_file(&tmp_link);
    unix_fs::symlink(ferret_rg_bin, &tmp_link)?;
    fs::rename(&tmp_link, &link_path)?;
    Ok(link_path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferret_proto::{WorktreeId, WorktreeStatus, PROTOCOL_VERSION};

    #[test]
    fn formats_bytes_and_status_output() {
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(2048), "2.0 KiB");
        assert_eq!(format_bytes(1_048_576), "1.00 MiB");
        assert_eq!(format_bytes(2 * 1024 * 1024 * 1024), "2.00 GiB");

        let st = StatusResponse {
            pid: 1234,
            protocol_version: PROTOCOL_VERSION,
            git_common_dir: "/repo/.git".into(),
            socket_path: "/tmp/ferret/abc.sock".into(),
            uptime_secs: 77,
            unique_blobs: 420,
            total_chunks: 900,
            index_bytes: 2_097_152,
            cached_symbol_blobs: 200,
            worktrees: vec![
                WorktreeStatus {
                    worktree_id: WorktreeId::new("/repo"),
                    file_count: 420,
                    dirty_count: 0,
                    generation: 1,
                },
                WorktreeStatus {
                    worktree_id: WorktreeId::new("/repo-wt2"),
                    file_count: 420,
                    dirty_count: 3,
                    generation: 4,
                },
            ],
        };

        let mut buf = Vec::new();
        format_status(&mut buf, &st, Some("/repo-wt2")).unwrap();
        let text = String::from_utf8(buf).unwrap();
        assert!(text.contains("pid 1234"));
        assert!(text.contains("420 unique"));
        assert!(text.contains("2.00 MiB index"));
        assert!(text.contains("* /repo-wt2 (files: 420, dirty: 3, gen: 4)"));
        assert!(text.contains("  /repo (files: 420, dirty: 0, gen: 1)"));
    }

    #[test]
    fn ensure_shim_dir_creates_and_updates_rg_symlink() {
        let tmp = tempfile::tempdir().unwrap();
        let shim_dir = tmp.path().join("shims");
        let bin1 = tmp.path().join("ferret-rg-1");
        let bin2 = tmp.path().join("ferret-rg-2");
        fs::write(&bin1, "").unwrap();
        fs::write(&bin2, "").unwrap();

        let link = ensure_shim_dir(&shim_dir, &bin1).unwrap();
        assert_eq!(fs::read_link(&link).unwrap(), bin1);

        // Idempotent atomic update to new target
        let link2 = ensure_shim_dir(&shim_dir, &bin2).unwrap();
        assert_eq!(link2, link);
        assert_eq!(fs::read_link(&link2).unwrap(), bin2);
    }
}
