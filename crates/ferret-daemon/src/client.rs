use std::env;
use std::io::{BufReader, BufWriter, Write};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use ferret_proto::{
    read_frame_into, socket_path_for_repo, write_frame_with_buf, NotifyRequest, NotifyResponse,
    RegisterRequest, RegisterResponse, Request, Response, SearchEvent, SearchRequest,
    ShutdownRequest, ShutdownResponse, StatusRequest, StatusResponse, SymbolRequest,
    SymbolResponse,
};

use crate::error::DaemonError;
use crate::git_resolve::{resolve_git_dirs, ResolvedGitDirs};

/// Synchronous client talking to `ferretd` over its Unix domain socket using `ferret-proto` frames.
pub struct DaemonClient {
    reader: BufReader<UnixStream>,
    writer: BufWriter<UnixStream>,
    read_buf: Vec<u8>,
    write_buf: Vec<u8>,
}

impl DaemonClient {
    /// Connects directly to an existing `ferretd` Unix domain socket.
    pub fn connect(socket_path: &Path) -> Result<Self, DaemonError> {
        let stream = UnixStream::connect(socket_path)?;
        let read_stream = stream.try_clone()?;
        Ok(Self {
            reader: BufReader::with_capacity(16 * 1024, read_stream),
            writer: BufWriter::with_capacity(8 * 1024, stream),
            read_buf: Vec::with_capacity(1024),
            write_buf: Vec::with_capacity(512),
        })
    }

    /// Connects to the deterministic `ferretd` socket for `git_common_dir`.
    pub fn connect_for_repo(git_common_dir: &Path) -> Result<Self, DaemonError> {
        let sock = socket_path_for_repo(git_common_dir);
        Self::connect(&sock)
    }

    /// Sets a read timeout on the underlying Unix stream.
    pub fn set_read_timeout(&self, dur: Option<Duration>) -> std::io::Result<()> {
        self.reader.get_ref().set_read_timeout(dur)
    }

    /// Sets a write timeout on the underlying Unix stream.
    pub fn set_write_timeout(&self, dur: Option<Duration>) -> std::io::Result<()> {
        self.writer.get_ref().set_write_timeout(dur)
    }

    /// Sends `Request::Ping` and returns `(pid, protocol_version)`.
    pub fn ping(&mut self) -> Result<(u32, u32), DaemonError> {
        match self.request_response(&Request::Ping)? {
            Response::Pong {
                pid,
                protocol_version,
            } => Ok((pid, protocol_version)),
            Response::Error { code, message } => Err(DaemonError::Remote { code, message }),
            other => Err(DaemonError::Internal(format!(
                "unexpected response to Ping: {other:?}"
            ))),
        }
    }

    /// Sends `Request::Register` and awaits completion.
    pub fn register(&mut self, req: RegisterRequest) -> Result<RegisterResponse, DaemonError> {
        match self.request_response(&Request::Register(req))? {
            Response::Register(resp) => Ok(resp),
            Response::Error { code, message } => Err(DaemonError::Remote { code, message }),
            other => Err(DaemonError::Internal(format!(
                "unexpected response to Register: {other:?}"
            ))),
        }
    }

    /// Sends `Request::Symbol` and returns the [`SymbolResponse`].
    pub fn symbol(&mut self, req: SymbolRequest) -> Result<SymbolResponse, DaemonError> {
        match self.request_response(&Request::Symbol(req))? {
            Response::Symbol(resp) => Ok(resp),
            Response::Error { code, message } => Err(DaemonError::Remote { code, message }),
            other => Err(DaemonError::Internal(format!(
                "unexpected response to Symbol: {other:?}"
            ))),
        }
    }

    /// Sends `Request::Notify` to mark edited paths dirty immediately.
    pub fn notify(&mut self, req: NotifyRequest) -> Result<NotifyResponse, DaemonError> {
        match self.request_response(&Request::Notify(req))? {
            Response::Notify(resp) => Ok(resp),
            Response::Error { code, message } => Err(DaemonError::Remote { code, message }),
            other => Err(DaemonError::Internal(format!(
                "unexpected response to Notify: {other:?}"
            ))),
        }
    }

    /// Sends `Request::Status` and returns daemon/worktree metrics.
    pub fn status(&mut self, req: StatusRequest) -> Result<StatusResponse, DaemonError> {
        match self.request_response(&Request::Status(req))? {
            Response::Status(resp) => Ok(resp),
            Response::Error { code, message } => Err(DaemonError::Remote { code, message }),
            other => Err(DaemonError::Internal(format!(
                "unexpected response to Status: {other:?}"
            ))),
        }
    }

    /// Sends `Request::Shutdown` to stop the daemon cleanly.
    pub fn shutdown(&mut self, req: ShutdownRequest) -> Result<ShutdownResponse, DaemonError> {
        match self.request_response(&Request::Shutdown(req))? {
            Response::Shutdown(resp) => Ok(resp),
            Response::Error { code, message } => Err(DaemonError::Remote { code, message }),
            other => Err(DaemonError::Internal(format!(
                "unexpected response to Shutdown: {other:?}"
            ))),
        }
    }

    /// Sends `Request::Search` and invokes `on_event` for each streamed [`SearchEvent`].
    ///
    /// If `on_event` returns `false`, streaming stops immediately (callers should drop the
    /// client to close the socket and trigger early server cancellation).
    /// Returns `Ok(matched)` when the stream reaches `SearchEvent::Done { matched }` or early
    /// cancellation (`Ok(true)` if any match was observed before cancelling).
    pub fn search<F>(&mut self, req: SearchRequest, mut on_event: F) -> Result<bool, DaemonError>
    where
        F: FnMut(SearchEvent) -> bool,
    {
        self.send_request(&Request::Search(req))?;
        let mut saw_match = false;
        loop {
            let Some(ev): Option<SearchEvent> =
                read_frame_into(&mut self.reader, &mut self.read_buf)?
            else {
                return Ok(saw_match);
            };
            match ev {
                SearchEvent::Done { matched } => {
                    let _ = on_event(SearchEvent::Done { matched });
                    return Ok(matched);
                }
                SearchEvent::Error { code, message } => {
                    return Err(DaemonError::Remote { code, message });
                }
                other => {
                    if matches!(
                        other,
                        SearchEvent::MatchFile { .. } | SearchEvent::MatchLine { .. }
                    ) {
                        saw_match = true;
                    }
                    if !on_event(other) {
                        // Immediately close socket so ferretd observes EPIPE and aborts search.
                        let _ = self.writer.get_ref().shutdown(std::net::Shutdown::Both);
                        return Ok(saw_match);
                    }
                }
            }
        }
    }

    /// Convenience helper collecting all streamed [`SearchEvent`] frames into a `Vec`.
    pub fn search_collect(&mut self, req: SearchRequest) -> Result<Vec<SearchEvent>, DaemonError> {
        let mut events = Vec::new();
        self.search(req, |ev| {
            events.push(ev);
            true
        })?;
        Ok(events)
    }

    fn send_request(&mut self, req: &Request) -> Result<(), DaemonError> {
        write_frame_with_buf(&mut self.writer, req, &mut self.write_buf)?;
        self.writer.flush()?;
        Ok(())
    }

    fn request_response(&mut self, req: &Request) -> Result<Response, DaemonError> {
        self.send_request(req)?;
        let resp: Option<Response> = read_frame_into(&mut self.reader, &mut self.read_buf)?;
        resp.ok_or(DaemonError::Proto(ferret_proto::ProtoError::UnexpectedEof))
    }
}

/// Resolves git directories for `path` (worktree root, git dir, shared common git dir).
pub fn resolve_repo(path: &Path) -> Result<ResolvedGitDirs, DaemonError> {
    resolve_git_dirs(path)
}

/// Locates the `ferretd` binary:
/// 1. `FERRET_DAEMON_BIN` environment variable (if set and existing)
/// 2. Sibling of the current executable (`<exe_dir>/ferretd`, or `<exe_dir>/../ferretd` for cargo test binaries)
/// 3. `PATH` lookup
pub fn find_ferretd_binary() -> Option<PathBuf> {
    if let Ok(explicit) = env::var("FERRET_DAEMON_BIN") {
        let p = PathBuf::from(explicit.trim());
        if !p.as_os_str().is_empty() && p.is_file() {
            return Some(p);
        }
    }

    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("ferretd");
            if sibling.is_file() {
                return Some(sibling);
            }
            // When running inside `target/{debug,release}/deps/<test-bin>`, `ferretd` sits in parent dir.
            if let Some(parent) = dir.parent() {
                let parent_bin = parent.join("ferretd");
                if parent_bin.is_file() {
                    return Some(parent_bin);
                }
            }
        }
    }

    if let Some(path_var) = env::var_os("PATH") {
        for dir in env::split_paths(&path_var) {
            let candidate = dir.join("ferretd");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    None
}

/// Spawns `ferretd` detached in its own session (`setsid`) for `git_common_dir` without blocking.
///
/// Safe to invoke concurrently from multiple clients: `ferretd`'s exclusive `flock` guarantees
/// only one daemon wins while any losing concurrent spawn exits cleanly.
pub fn spawn_daemon_detached(
    git_common_dir: &Path,
    ferretd_bin: Option<&Path>,
    idle_timeout_secs: Option<u64>,
    register_worktree: Option<&Path>,
) -> Result<(), DaemonError> {
    let bin = match ferretd_bin {
        Some(p) => p.to_path_buf(),
        None => find_ferretd_binary().ok_or(DaemonError::DaemonBinaryNotFound)?,
    };

    let mut cmd = Command::new(bin);
    cmd.arg("--repo").arg(git_common_dir);
    if let Some(secs) = idle_timeout_secs {
        cmd.arg("--idle-timeout").arg(secs.to_string());
    }
    if let Some(wt) = register_worktree {
        cmd.arg("--register").arg(wt);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    // Start in a new session so terminal signals / parent exit never kill the shared daemon.
    unsafe {
        cmd.pre_exec(|| {
            libc::setsid();
            Ok(())
        });
    }

    let _child = cmd.spawn()?;
    Ok(())
}

/// Connects to `ferretd` for `git_common_dir`, auto-starting it detached if not already running.
pub fn ensure_daemon(
    git_common_dir: &Path,
    timeout: Duration,
) -> Result<DaemonClient, DaemonError> {
    ensure_daemon_with_options(git_common_dir, None, None, None, timeout)
}

/// Configurable variant of [`ensure_daemon`] allowing an explicit `ferretd` path, idle timeout,
/// and optional initial worktree registration.
pub fn ensure_daemon_with_options(
    git_common_dir: &Path,
    ferretd_bin: Option<&Path>,
    idle_timeout_secs: Option<u64>,
    register_worktree: Option<&Path>,
    timeout: Duration,
) -> Result<DaemonClient, DaemonError> {
    let sock = socket_path_for_repo(git_common_dir);

    // Fast path: already running.
    if let Ok(client) = DaemonClient::connect(&sock) {
        return Ok(client);
    }

    spawn_daemon_detached(
        git_common_dir,
        ferretd_bin,
        idle_timeout_secs,
        register_worktree,
    )?;

    let deadline = Instant::now() + timeout;
    let mut backoff = Duration::from_millis(5);
    loop {
        if let Ok(client) = DaemonClient::connect(&sock) {
            return Ok(client);
        }
        if Instant::now() >= deadline {
            return Err(DaemonError::StartupTimeout {
                socket: sock,
                timeout_ms: timeout.as_millis() as u64,
            });
        }
        thread::sleep(backoff);
        backoff = (backoff * 2).min(Duration::from_millis(50));
    }
}
