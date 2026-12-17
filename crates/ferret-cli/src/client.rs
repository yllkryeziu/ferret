use std::env;
use std::fs;
use std::io::{self, BufReader, BufWriter};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use ferret_proto::{
    read_frame, read_frame_into, socket_path_for_repo, write_frame_flush, ErrorCode, ProtoError,
    Request, Response, SearchEvent, SearchRequest,
};
use thiserror::Error;

/// Default maximum time to wait for an auto-started `ferretd` to accept connections.
pub const DEFAULT_START_TIMEOUT: Duration = Duration::from_secs(10);

/// Errors encountered when communicating with or launching `ferretd`.
#[derive(Debug, Error)]
pub enum ClientError {
    #[error("failed to connect to ferretd at {socket_path}: {source}")]
    Connect {
        socket_path: PathBuf,
        #[source]
        source: io::Error,
    },

    #[error("could not find `ferretd` binary (checked FERRET_DAEMON_BIN, sibling executable dir, and PATH)")]
    DaemonBinaryNotFound,

    #[error("failed to spawn `ferretd` ({bin}): {source}")]
    SpawnFailed {
        bin: PathBuf,
        #[source]
        source: io::Error,
    },

    #[error("timed out after {waited_ms} ms waiting for `ferretd` socket at {socket_path}")]
    StartTimeout {
        socket_path: PathBuf,
        waited_ms: u128,
    },

    #[error("protocol error: {0}")]
    Proto(#[from] ProtoError),

    #[error("ferretd returned unexpected response: {0}")]
    UnexpectedResponse(String),

    #[error("ferretd error ({code:?}): {message}")]
    DaemonError { code: ErrorCode, message: String },

    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
}

impl ClientError {
    /// Returns `true` if `ferretd` is simply not running / socket does not exist / connection refused.
    pub fn is_not_running(&self) -> bool {
        match self {
            ClientError::Connect { source, .. } => matches!(
                source.kind(),
                io::ErrorKind::NotFound
                    | io::ErrorKind::ConnectionRefused
                    | io::ErrorKind::ConnectionReset
                    | io::ErrorKind::BrokenPipe
            ),
            _ => false,
        }
    }
}

/// Connects to an already-running `ferretd` for `git_common_dir` without starting one.
pub fn connect(git_common_dir: &Path) -> Result<UnixStream, ClientError> {
    let socket_path = socket_path_for_repo(git_common_dir);
    UnixStream::connect(&socket_path).map_err(|source| ClientError::Connect {
        socket_path,
        source,
    })
}

/// Locates the `ferretd` binary:
/// 1. `FERRET_DAEMON_BIN` environment variable if set and non-empty
/// 2. Sibling `ferretd` next to `current_exe()` (or one level up when running under `deps/` in `cargo test`)
/// 3. `ferretd` on `PATH`
pub fn find_ferretd_bin() -> Result<PathBuf, ClientError> {
    if let Ok(explicit) = env::var("FERRET_DAEMON_BIN") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_file() {
                return Ok(p);
            }
        }
    }

    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("ferretd");
            if sibling.is_file() {
                return Ok(sibling);
            }
            // During `cargo test`, test binaries live in `target/debug/deps/`.
            if dir.file_name().and_then(|n| n.to_str()) == Some("deps") {
                if let Some(parent) = dir.parent() {
                    let up = parent.join("ferretd");
                    if up.is_file() {
                        return Ok(up);
                    }
                }
            }
        }
    }

    which::which("ferretd").map_err(|_| ClientError::DaemonBinaryNotFound)
}

/// Builds the command-line arguments passed to `ferretd` when auto-starting it.
///
/// Kept centralized so it stays cleanly aligned with `crates/ferret-daemon`.
pub fn ferretd_spawn_args(git_common_dir: &Path, worktree_root: Option<&Path>) -> Vec<String> {
    let mut args = vec![
        "--repo".to_string(),
        git_common_dir.to_string_lossy().into_owned(),
    ];
    if let Some(wt) = worktree_root {
        args.push("--register".to_string());
        args.push(wt.to_string_lossy().into_owned());
    }
    args
}

/// Spawns `ferretd` completely detached in the background (redirecting stdio to `/dev/null`
/// and calling `setsid()` so it never blocks caller subshells or holds stdout pipes open).
pub fn spawn_ferretd_background(
    git_common_dir: &Path,
    worktree_root: Option<&Path>,
) -> Result<(), ClientError> {
    let bin = find_ferretd_bin()?;
    let socket_path = socket_path_for_repo(git_common_dir);
    if let Some(parent) = socket_path.parent() {
        let _ = fs::create_dir_all(parent);
    }

    let mut cmd = Command::new(&bin);
    cmd.args(ferretd_spawn_args(git_common_dir, worktree_root))
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    // Detach into its own session so terminal signals / subshell pipes never couple to ferretd.
    unsafe {
        cmd.pre_exec(|| {
            libc::setsid();
            Ok(())
        });
    }

    // Spawn and immediately drop Child handle; the detached daemon runs independently.
    let _child = cmd.spawn().map_err(|source| ClientError::SpawnFailed {
        bin,
        source,
    })?;
    Ok(())
}

/// Best-effort non-blocking warmup of `ferretd` in the background (used by `ferret-rg`
/// when bypassing to real `rg` on a cold repository). Respects `FERRET_NO_AUTOSTART=1`.
pub fn trigger_background_warmup(git_common_dir: &Path, worktree_root: &Path) {
    if is_truthy_env("FERRET_NO_AUTOSTART") {
        return;
    }
    let _ = spawn_ferretd_background(git_common_dir, Some(worktree_root));
}

/// Ensures `ferretd` is running for `git_common_dir` (spawning it if needed) and returns
/// a connected `UnixStream` verified via `Request::Ping`.
pub fn ensure_daemon(
    git_common_dir: &Path,
    worktree_root: Option<&Path>,
    timeout: Duration,
) -> Result<UnixStream, ClientError> {
    // Fast path: already listening and responsive.
    if let Ok(mut stream) = connect(git_common_dir) {
        if ping(&mut stream).is_ok() {
            return Ok(stream);
        }
    }

    spawn_ferretd_background(git_common_dir, worktree_root)?;

    let socket_path = socket_path_for_repo(git_common_dir);
    let start = Instant::now();
    let mut backoff = Duration::from_millis(10);

    loop {
        if let Ok(mut stream) = UnixStream::connect(&socket_path) {
            if ping(&mut stream).is_ok() {
                return Ok(stream);
            }
        }
        if start.elapsed() >= timeout {
            return Err(ClientError::StartTimeout {
                socket_path,
                waited_ms: start.elapsed().as_millis(),
            });
        }
        thread::sleep(backoff);
        backoff = (backoff * 2).min(Duration::from_millis(100));
    }
}

/// Sends `Request::Ping` on an existing stream and confirms `Response::Pong`.
pub fn ping(stream: &mut UnixStream) -> Result<(u32, u32), ClientError> {
    match send_request(stream, &Request::Ping)? {
        Response::Pong {
            pid,
            protocol_version,
        } => Ok((pid, protocol_version)),
        Response::Error { code, message } => Err(ClientError::DaemonError { code, message }),
        other => Err(ClientError::UnexpectedResponse(format!("{other:?}"))),
    }
}

/// Sends a single non-streaming `Request` over `stream` and reads the corresponding `Response`.
pub fn send_request(stream: &mut UnixStream, req: &Request) -> Result<Response, ClientError> {
    {
        let mut writer = BufWriter::new(&*stream);
        write_frame_flush(&mut writer, req)?;
    }
    let mut reader = BufReader::new(&*stream);
    match read_frame::<_, Response>(&mut reader)? {
        Some(resp) => Ok(resp),
        None => Err(ClientError::Proto(ProtoError::UnexpectedEof)),
    }
}

/// Outcome returned by the per-event callback during streaming search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamControl {
    Continue,
    Stop,
}

/// Sends a `SearchRequest` over `stream` and streams `SearchEvent` frames to `on_event`
/// until `Done`, `Error`, EOF, or `StreamControl::Stop` (e.g. broken stdout pipe).
pub fn stream_search<F, E>(
    stream: UnixStream,
    req: &SearchRequest,
    mut on_event: F,
) -> Result<Result<(), E>, ClientError>
where
    F: FnMut(SearchEvent) -> Result<StreamControl, E>,
{
    {
        let mut writer = BufWriter::new(&stream);
        write_frame_flush(&mut writer, &Request::Search(req.clone()))?;
    }

    let mut reader = BufReader::with_capacity(64 * 1024, stream);
    let mut buf = Vec::with_capacity(4096);

    while let Some(ev) = read_frame_into::<_, SearchEvent>(&mut reader, &mut buf)? {
        let is_terminal = matches!(ev, SearchEvent::Done { .. } | SearchEvent::Error { .. });
        match on_event(ev) {
            Ok(StreamControl::Continue) => {
                if is_terminal {
                    break;
                }
            }
            Ok(StreamControl::Stop) => {
                // Drop `reader` immediately, closing the Unix socket so ferretd stops.
                drop(reader);
                break;
            }
            Err(e) => {
                drop(reader);
                return Ok(Err(e));
            }
        }
    }

    Ok(Ok(()))
}

/// Returns `true` if `var` is set in the environment to a truthy value (`1`, `true`, `yes`, `on`).
pub fn is_truthy_env(var: &str) -> bool {
    match env::var(var) {
        Ok(val) => is_truthy_str(&val),
        Err(_) => false,
    }
}

/// Parses a truthy boolean env string (`1`, `true`, `yes`, `on` case-insensitively).
pub fn is_truthy_str(val: &str) -> bool {
    matches!(
        val.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ferretd_spawn_args_omits_register_when_none_and_includes_when_some() {
        let common = Path::new("/repo/.git");
        let wt = Path::new("/repo/wt1");
        assert_eq!(
            ferretd_spawn_args(common, None),
            vec!["--repo".to_string(), "/repo/.git".to_string()]
        );
        assert_eq!(
            ferretd_spawn_args(common, Some(wt)),
            vec![
                "--repo".to_string(),
                "/repo/.git".to_string(),
                "--register".to_string(),
                "/repo/wt1".to_string(),
            ]
        );
    }
}
