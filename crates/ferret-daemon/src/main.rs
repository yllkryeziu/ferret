use std::env;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use ferret_daemon::{
    default_max_workers, ignore_sigpipe_once, install_termination_signals, parse_idle_timeout,
    resolve_git_dirs, DaemonError, DaemonServer, DaemonState, RequestHandler, ServerConfig,
};
use ferret_proto::{RegisterRequest, PROTOCOL_VERSION};

struct CliArgs {
    repo: PathBuf,
    socket: Option<PathBuf>,
    cache_dir: Option<PathBuf>,
    idle_timeout: Option<Duration>,
    workers: usize,
    register: Vec<PathBuf>,
}

fn parse_args() -> Result<Option<CliArgs>, String> {
    let mut repo: Option<PathBuf> = None;
    let mut socket: Option<PathBuf> = None;
    let mut cache_dir: Option<PathBuf> = None;
    let mut idle_timeout: Option<Duration> = Some(Duration::from_secs(1800));
    let mut workers = default_max_workers();
    let mut register = Vec::new();

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(None);
            }
            "-V" | "--version" => {
                println!(
                    "ferretd {} (protocol v{})",
                    env!("CARGO_PKG_VERSION"),
                    PROTOCOL_VERSION
                );
                return Ok(None);
            }
            "--repo" => {
                let val = args.next().ok_or("--repo requires a path")?;
                repo = Some(PathBuf::from(val));
            }
            "--socket" => {
                let val = args.next().ok_or("--socket requires a path")?;
                socket = Some(PathBuf::from(val));
            }
            "--cache-dir" => {
                let val = args.next().ok_or("--cache-dir requires a path")?;
                cache_dir = Some(PathBuf::from(val));
            }
            "--idle-timeout" => {
                let val = args.next().ok_or("--idle-timeout requires a duration")?;
                idle_timeout = parse_idle_timeout(&val)?;
            }
            "--workers" => {
                let val = args.next().ok_or("--workers requires an integer")?;
                let n: usize = val
                    .parse()
                    .map_err(|_| format!("invalid --workers value: {val:?}"))?;
                if n == 0 {
                    return Err("--workers must be >= 1".into());
                }
                workers = n;
            }
            "--register" => {
                let val = args.next().ok_or("--register requires a worktree path")?;
                register.push(PathBuf::from(val));
            }
            other if other.starts_with("--idle-timeout=") => {
                let val = &other["--idle-timeout=".len()..];
                idle_timeout = parse_idle_timeout(val)?;
            }
            other if other.starts_with("--repo=") => {
                repo = Some(PathBuf::from(&other["--repo=".len()..]));
            }
            other if other.starts_with("--socket=") => {
                socket = Some(PathBuf::from(&other["--socket=".len()..]));
            }
            other if other.starts_with("--cache-dir=") => {
                cache_dir = Some(PathBuf::from(&other["--cache-dir=".len()..]));
            }
            other if other.starts_with("--workers=") => {
                let val = &other["--workers=".len()..];
                let n: usize = val
                    .parse()
                    .map_err(|_| format!("invalid --workers value: {val:?}"))?;
                if n == 0 {
                    return Err("--workers must be >= 1".into());
                }
                workers = n;
            }
            other if other.starts_with("--register=") => {
                register.push(PathBuf::from(&other["--register=".len()..]));
            }
            other => {
                return Err(format!("unknown argument: {other}"));
            }
        }
    }

    let repo = match repo {
        Some(p) => p,
        None => env::current_dir().map_err(|e| format!("failed to read cwd: {e}"))?,
    };

    Ok(Some(CliArgs {
        repo,
        socket,
        cache_dir,
        idle_timeout,
        workers,
        register,
    }))
}

fn print_usage() {
    println!(
        "ferretd — Shared per-repository multi-worktree code search daemon\n\
         \n\
         USAGE:\n\
           ferretd [OPTIONS]\n\
         \n\
         OPTIONS:\n\
           --repo <PATH>           Git repository or worktree path (default: cwd)\n\
           --socket <PATH>         Override Unix domain socket path\n\
           --cache-dir <PATH>      Override persistent index cache directory\n\
           --idle-timeout <DUR>    Idle auto-exit timeout, e.g. 1800s, 30m, 0 to disable (default: 1800s)\n\
           --workers <N>           Maximum concurrent client worker threads\n\
           --register <PATH>       Worktree to register in background after bind (repeatable)\n\
           -V, --version           Print version\n\
           -h, --help              Print help"
    );
}

fn main() -> ExitCode {
    ignore_sigpipe_once();

    let cli = match parse_args() {
        Ok(Some(c)) => c,
        Ok(None) => return ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("ferretd: {msg}");
            return ExitCode::from(2);
        }
    };

    let dirs = match resolve_git_dirs(&cli.repo) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("ferretd: {e}");
            return ExitCode::from(1);
        }
    };

    let mut cfg = ServerConfig::for_repo(&dirs.git_common_dir);
    if let Some(sock) = cli.socket {
        cfg.lock_path = sock.with_extension("lock");
        cfg.pid_path = sock.with_extension("pid");
        cfg.socket_path = sock;
    }
    cfg.idle_timeout = cli.idle_timeout;
    cfg.max_workers = cli.workers;

    let state = match DaemonState::open(
        &dirs.git_common_dir,
        cfg.socket_path.clone(),
        cli.cache_dir,
    ) {
        Ok(s) => Arc::new(s),
        Err(e) => {
            eprintln!("ferretd: failed to initialize repository state: {e}");
            return ExitCode::from(1);
        }
    };

    let server = match DaemonServer::bind(cfg, Arc::clone(&state)) {
        Ok(s) => s,
        Err(DaemonError::AlreadyRunning { .. }) => {
            // Another concurrent auto-start won the flock; exit cleanly so clients connect to it.
            return ExitCode::SUCCESS;
        }
        Err(e) => {
            eprintln!("ferretd: failed to start: {e}");
            return ExitCode::from(1);
        }
    };

    let shutdown_handle = server.shutdown_handle();
    let _sig_guard = install_termination_signals(shutdown_handle.clone());

    // Optionally warm-register worktrees in background AFTER socket bind so clients can
    // connect immediately without waiting on initial disk indexing.
    let warmup_handle = if !cli.register.is_empty() {
        let warmup_state = Arc::clone(&state);
        let to_register = cli.register;
        let stop = shutdown_handle;
        thread::Builder::new()
            .name("ferretd-warmup".into())
            .spawn(move || {
                for wt in to_register {
                    if stop.is_shutdown() {
                        break;
                    }
                    let _ = warmup_state.register(RegisterRequest {
                        worktree_root: wt.display().to_string(),
                        force_reindex: false,
                    });
                }
            })
            .ok()
    } else {
        None
    };

    let run_res = server.run();

    if let Some(h) = warmup_handle {
        let _ = h.join();
    }

    if let Err(e) = run_res {
        eprintln!("ferretd: server error: {e}");
        return ExitCode::from(1);
    }

    ExitCode::SUCCESS
}
