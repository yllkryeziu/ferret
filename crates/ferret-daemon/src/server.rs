use std::collections::VecDeque;
use std::io::{self, BufReader, BufWriter, Write};
use std::os::unix::io::{AsRawFd, RawFd};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Once};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use ferret_proto::{
    read_frame_into, write_frame_flush, write_frame_with_buf, NotifyRequest, NotifyResponse,
    ProtoError, RegisterRequest, RegisterResponse, Request, Response, SearchEvent, SearchRequest,
    ShutdownResponse, StatusRequest, StatusResponse, SymbolRequest, SymbolResponse,
    PROTOCOL_VERSION,
};

use crate::error::DaemonError;
use crate::lock::DaemonLock;

const FLUSH_EVENT_THRESHOLD: usize = 8;
const FLUSH_BYTE_THRESHOLD: usize = 4096;

/// Sink used by [`RequestHandler::search`] to stream [`SearchEvent`] frames to a client.
///
/// Automatically detects client disconnect (`EPIPE` / `BrokenPipe` / `ConnectionReset`) and
/// flips its shared cancellation flag so search workers abort immediately.
pub trait SearchSink {
    /// Emits a single [`SearchEvent`]. Returns `false` if the client disconnected or
    /// cancellation was requested.
    fn emit(&mut self, event: SearchEvent) -> bool;

    /// Returns `true` if the client disconnected or cancellation was requested.
    fn is_cancelled(&self) -> bool;

    /// Returns a shared cancellation flag suitable for passing into parallel search workers.
    fn cancel_flag(&self) -> Arc<AtomicBool>;
}

/// Application logic backend invoked by [`DaemonServer`] for incoming requests.
pub trait RequestHandler: Send + Sync + 'static {
    fn ping(&self) -> Response {
        Response::Pong {
            pid: std::process::id(),
            protocol_version: PROTOCOL_VERSION,
        }
    }

    fn register(&self, req: RegisterRequest) -> Result<RegisterResponse, DaemonError>;

    fn search(&self, req: SearchRequest, sink: &mut dyn SearchSink) -> Result<(), DaemonError>;

    fn symbol(&self, req: SymbolRequest) -> Result<SymbolResponse, DaemonError>;

    fn notify(&self, req: NotifyRequest) -> Result<NotifyResponse, DaemonError>;

    fn status(&self, req: StatusRequest) -> Result<StatusResponse, DaemonError>;

    /// Invoked once during clean shutdown after all in-flight connections have drained.
    fn on_shutdown(&self) {}
}

/// Configuration for [`DaemonServer`].
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub socket_path: PathBuf,
    pub lock_path: PathBuf,
    pub pid_path: PathBuf,
    /// Optional idle auto-exit timeout (`None` disables idle exit).
    pub idle_timeout: Option<Duration>,
    /// Maximum number of concurrent client worker threads.
    pub max_workers: usize,
}

impl ServerConfig {
    pub fn for_repo(git_common_dir: &Path) -> Self {
        Self {
            socket_path: ferret_proto::socket_path_for_repo(git_common_dir),
            lock_path: ferret_proto::lock_path_for_repo(git_common_dir),
            pid_path: ferret_proto::pid_path_for_repo(git_common_dir),
            idle_timeout: Some(Duration::from_secs(1800)),
            max_workers: default_max_workers(),
        }
    }
}

pub fn default_max_workers() -> usize {
    thread::available_parallelism()
        .map(|n| (n.get() * 2).clamp(16, 64))
        .unwrap_or(32)
}

/// Self-pipe used as a one-shot shutdown broadcast across the accept loop and all idle workers.
///
/// Once a byte is written to `write_fd`, we intentionally do *not* drain `read_fd` so every
/// thread polling `read_fd` wakes up immediately without contention.
struct ShutdownPipe {
    read_fd: RawFd,
    write_fd: RawFd,
}

impl ShutdownPipe {
    fn new() -> io::Result<Self> {
        let mut fds = [0 as RawFd; 2];
        let rc = unsafe { libc::pipe(fds.as_mut_ptr()) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        set_nonblocking_cloexec(fds[0]);
        set_nonblocking_cloexec(fds[1]);
        Ok(Self {
            read_fd: fds[0],
            write_fd: fds[1],
        })
    }

    fn read_fd(&self) -> RawFd {
        self.read_fd
    }

    fn write_fd(&self) -> RawFd {
        self.write_fd
    }

    fn trigger(&self) {
        let byte = [1u8; 1];
        let _ = unsafe { libc::write(self.write_fd, byte.as_ptr().cast(), 1) };
    }
}

impl Drop for ShutdownPipe {
    fn drop(&mut self) {
        unsafe {
            libc::close(self.read_fd);
            libc::close(self.write_fd);
        }
    }
}

/// Handle allowing external callers (tests, signal handlers) to trigger clean daemon shutdown.
#[derive(Clone)]
pub struct ShutdownHandle {
    flag: Arc<AtomicBool>,
    pipe: Arc<ShutdownPipe>,
}

impl ShutdownHandle {
    /// Signals the server to stop accepting new connections, drain in-flight requests, and exit.
    pub fn shutdown(&self) {
        self.flag.store(true, Ordering::SeqCst);
        self.pipe.trigger();
    }

    pub fn is_shutdown(&self) -> bool {
        self.flag.load(Ordering::Acquire)
    }
}

/// Shared state across the accept loop and worker pool threads.
struct SharedServer<H: RequestHandler> {
    handler: Arc<H>,
    shutdown: ShutdownHandle,
    started_at: Instant,
    last_activity_ms: AtomicU64,
    active_requests: AtomicUsize,
}

impl<H: RequestHandler> SharedServer<H> {
    fn touch_activity(&self) {
        let ms = self.started_at.elapsed().as_millis() as u64;
        self.last_activity_ms.store(ms, Ordering::Release);
    }

    fn idle_duration(&self) -> Duration {
        let now_ms = self.started_at.elapsed().as_millis() as u64;
        let last_ms = self.last_activity_ms.load(Ordering::Acquire);
        Duration::from_millis(now_ms.saturating_sub(last_ms))
    }
}

struct PoolState {
    queue: VecDeque<UnixStream>,
    stopping: bool,
    spawned: usize,
    idle: usize,
}

/// Bounded lazy worker thread pool for concurrent Unix socket client connections.
struct WorkerPool<H: RequestHandler> {
    max_workers: usize,
    state: Arc<(Mutex<PoolState>, Condvar)>,
    shared: Arc<SharedServer<H>>,
    threads: Vec<JoinHandle<()>>,
}

impl<H: RequestHandler> WorkerPool<H> {
    fn new(max_workers: usize, shared: Arc<SharedServer<H>>) -> Self {
        Self {
            max_workers: max_workers.max(1),
            state: Arc::new((
                Mutex::new(PoolState {
                    queue: VecDeque::new(),
                    stopping: false,
                    spawned: 0,
                    idle: 0,
                }),
                Condvar::new(),
            )),
            shared,
            threads: Vec::new(),
        }
    }

    fn submit(&mut self, stream: UnixStream) {
        let mut need_spawn = false;
        {
            let (lock, cvar) = &*self.state;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            if guard.stopping {
                return;
            }
            guard.queue.push_back(stream);
            if guard.idle == 0 && guard.spawned < self.max_workers {
                guard.spawned += 1;
                need_spawn = true;
            }
            cvar.notify_one();
        }
        if need_spawn {
            let state = Arc::clone(&self.state);
            let shared = Arc::clone(&self.shared);
            let idx = self.threads.len();
            if let Ok(handle) = thread::Builder::new()
                .name(format!("ferretd-worker-{idx}"))
                .spawn(move || worker_loop(state, shared))
            {
                self.threads.push(handle);
            } else {
                let (lock, _) = &*self.state;
                let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                guard.spawned = guard.spawned.saturating_sub(1);
            }
        }
    }

    fn shutdown_and_join(self) {
        {
            let (lock, cvar) = &*self.state;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            guard.stopping = true;
            cvar.notify_all();
        }
        for handle in self.threads {
            let _ = handle.join();
        }
    }
}

/// Concurrent Unix domain socket server with exclusive PID/lockfile ownership and idle auto-exit.
pub struct DaemonServer<H: RequestHandler> {
    _lock: DaemonLock,
    listener: UnixListener,
    config: ServerConfig,
    shared: Arc<SharedServer<H>>,
}

impl<H: RequestHandler> DaemonServer<H> {
    /// Acquires the repository lockfile, removes any stale socket, and binds the Unix listener.
    ///
    /// As soon as `bind` returns `Ok`, clients can connect immediately.
    pub fn bind(config: ServerConfig, handler: Arc<H>) -> Result<Self, DaemonError> {
        ignore_sigpipe_once();

        let (lock, listener) = DaemonLock::acquire_and_bind(
            config.lock_path.clone(),
            config.pid_path.clone(),
            config.socket_path.clone(),
        )?;
        listener.set_nonblocking(true)?;

        let pipe = Arc::new(ShutdownPipe::new()?);
        let shutdown = ShutdownHandle {
            flag: Arc::new(AtomicBool::new(false)),
            pipe,
        };
        let shared = Arc::new(SharedServer {
            handler,
            shutdown,
            started_at: Instant::now(),
            last_activity_ms: AtomicU64::new(0),
            active_requests: AtomicUsize::new(0),
        });

        Ok(Self {
            _lock: lock,
            listener,
            config,
            shared,
        })
    }

    /// Returns a cloneable [`ShutdownHandle`] for triggering clean shutdown.
    pub fn shutdown_handle(&self) -> ShutdownHandle {
        self.shared.shutdown.clone()
    }

    /// Returns the bound Unix domain socket path.
    pub fn socket_path(&self) -> &Path {
        &self.config.socket_path
    }

    /// Runs the accept loop until shutdown is requested or the idle timeout expires.
    pub fn run(self) -> Result<(), DaemonError> {
        let mut pool = WorkerPool::new(self.config.max_workers, Arc::clone(&self.shared));
        let listener_fd = self.listener.as_raw_fd();
        let shutdown_fd = self.shared.shutdown.pipe.read_fd();

        loop {
            if self.shared.shutdown.is_shutdown() {
                break;
            }

            // Compute poll timeout for idle auto-exit.
            let poll_timeout_ms: libc::c_int = match self.config.idle_timeout {
                None => -1,
                Some(limit) => {
                    if self.shared.active_requests.load(Ordering::Acquire) > 0 {
                        // Requests are in flight; check back periodically.
                        1000
                    } else {
                        let idle = self.shared.idle_duration();
                        if idle >= limit {
                            break;
                        }
                        let rem = limit.saturating_sub(idle);
                        rem.as_millis().clamp(1, i32::MAX as u128) as libc::c_int
                    }
                }
            };

            let mut pollfds = [
                libc::pollfd {
                    fd: listener_fd,
                    events: libc::POLLIN,
                    revents: 0,
                },
                libc::pollfd {
                    fd: shutdown_fd,
                    events: libc::POLLIN,
                    revents: 0,
                },
            ];

            let rc = unsafe { libc::poll(pollfds.as_mut_ptr(), 2, poll_timeout_ms) };
            if rc < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(DaemonError::Io(err));
            }

            if self.shared.shutdown.is_shutdown() || (pollfds[1].revents & libc::POLLIN) != 0 {
                break;
            }

            if rc == 0 {
                // Poll timed out; loop top will evaluate idle timeout condition.
                continue;
            }

            if (pollfds[0].revents & libc::POLLIN) != 0 {
                // Drain all pending incoming connections without blocking.
                loop {
                    match self.listener.accept() {
                        Ok((stream, _addr)) => {
                            let _ = stream.set_nonblocking(false);
                            configure_client_socket(&stream);
                            self.shared.touch_activity();
                            pool.submit(stream);
                        }
                        Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                        Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                        Err(err) => {
                            if self.shared.shutdown.is_shutdown() {
                                break;
                            }
                            // Transient fd/resource error; don't crash the daemon.
                            let _ = err;
                            thread::sleep(Duration::from_millis(5));
                            break;
                        }
                    }
                }
            }
        }

        // Ensure all idle keepalive workers wake up immediately and drain cleanly.
        self.shared.shutdown.shutdown();
        pool.shutdown_and_join();
        self.shared.handler.on_shutdown();
        Ok(())
    }
}

fn worker_loop<H: RequestHandler>(
    state: Arc<(Mutex<PoolState>, Condvar)>,
    shared: Arc<SharedServer<H>>,
) {
    loop {
        let stream = {
            let (lock, cvar) = &*state;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(stream) = guard.queue.pop_front() {
                    break Some(stream);
                }
                if guard.stopping {
                    break None;
                }
                guard.idle += 1;
                guard = cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
                guard.idle = guard.idle.saturating_sub(1);
            }
        };

        let Some(stream) = stream else {
            return;
        };

        handle_connection(stream, &shared);
    }
}

fn handle_connection<H: RequestHandler>(stream: UnixStream, shared: &SharedServer<H>) {
    let Ok(read_stream) = stream.try_clone() else {
        return;
    };
    let mut write_stream = stream;
    let client_fd = read_stream.as_raw_fd();
    let shutdown_fd = shared.shutdown.pipe.read_fd();

    let mut reader = BufReader::with_capacity(8192, read_stream);
    let mut read_buf = Vec::with_capacity(512);

    loop {
        if shared.shutdown.is_shutdown() {
            break;
        }

        // Wait for either client data/EOF or daemon shutdown when buffer is empty.
        if reader.buffer().is_empty() && !wait_readable_or_shutdown(client_fd, shutdown_fd) {
            break;
        }

        let req: Request = match read_frame_into(&mut reader, &mut read_buf) {
            Ok(Some(req)) => req,
            Ok(None) => break, // Clean EOF at frame boundary.
            Err(err) if err.is_disconnect() => break,
            Err(err) => {
                let _ = write_frame_flush(
                    &mut write_stream,
                    &Response::Error {
                        code: ferret_proto::ErrorCode::InvalidRequest,
                        message: err.to_string(),
                    },
                );
                break;
            }
        };

        let _active_guard = ActiveRequestGuard::new(shared);
        shared.touch_activity();

        match req {
            Request::Ping => {
                let resp = shared.handler.ping();
                if write_frame_flush(&mut write_stream, &resp).is_err() {
                    break;
                }
            }
            Request::Register(reg_req) => {
                let resp = match shared.handler.register(reg_req) {
                    Ok(r) => Response::Register(r),
                    Err(e) => Response::Error {
                        code: e.error_code(),
                        message: e.to_string(),
                    },
                };
                if write_frame_flush(&mut write_stream, &resp).is_err() {
                    break;
                }
            }
            Request::Search(search_req) => {
                let mut sink = StreamSearchSink::new(&mut write_stream);
                let result = shared.handler.search(search_req, &mut sink);
                match result {
                    Ok(()) => {
                        if !sink.is_cancelled() && !sink.terminated {
                            sink.emit(SearchEvent::Done {
                                matched: sink.saw_match,
                            });
                        }
                        if sink.finish().is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        if !sink.is_cancelled() {
                            sink.emit(SearchEvent::Error {
                                code: e.error_code(),
                                message: e.to_string(),
                            });
                            if sink.finish().is_err() {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                }
            }
            Request::Symbol(sym_req) => {
                let resp = match shared.handler.symbol(sym_req) {
                    Ok(r) => Response::Symbol(r),
                    Err(e) => Response::Error {
                        code: e.error_code(),
                        message: e.to_string(),
                    },
                };
                if write_frame_flush(&mut write_stream, &resp).is_err() {
                    break;
                }
            }
            Request::Notify(notify_req) => {
                let resp = match shared.handler.notify(notify_req) {
                    Ok(r) => Response::Notify(r),
                    Err(e) => Response::Error {
                        code: e.error_code(),
                        message: e.to_string(),
                    },
                };
                if write_frame_flush(&mut write_stream, &resp).is_err() {
                    break;
                }
            }
            Request::Status(status_req) => {
                let resp = match shared.handler.status(status_req) {
                    Ok(r) => Response::Status(r),
                    Err(e) => Response::Error {
                        code: e.error_code(),
                        message: e.to_string(),
                    },
                };
                if write_frame_flush(&mut write_stream, &resp).is_err() {
                    break;
                }
            }
            Request::Shutdown(_shutdown_req) => {
                let _ = write_frame_flush(
                    &mut write_stream,
                    &Response::Shutdown(ShutdownResponse { ok: true }),
                );
                shared.shutdown.shutdown();
                break;
            }
        }
    }
}

struct ActiveRequestGuard<'a, H: RequestHandler> {
    shared: &'a SharedServer<H>,
}

impl<'a, H: RequestHandler> ActiveRequestGuard<'a, H> {
    fn new(shared: &'a SharedServer<H>) -> Self {
        shared.active_requests.fetch_add(1, Ordering::AcqRel);
        Self { shared }
    }
}

impl<H: RequestHandler> Drop for ActiveRequestGuard<'_, H> {
    fn drop(&mut self) {
        self.shared.touch_activity();
        self.shared.active_requests.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Streaming [`SearchSink`] writing length-prefixed [`SearchEvent`] frames to a `UnixStream`.
struct StreamSearchSink<'a> {
    writer: BufWriter<&'a mut UnixStream>,
    scratch: Vec<u8>,
    cancelled: Arc<AtomicBool>,
    events_since_flush: usize,
    bytes_since_flush: usize,
    saw_match: bool,
    terminated: bool,
}

impl<'a> StreamSearchSink<'a> {
    fn new(stream: &'a mut UnixStream) -> Self {
        Self {
            writer: BufWriter::with_capacity(8192, stream),
            scratch: Vec::with_capacity(512),
            cancelled: Arc::new(AtomicBool::new(false)),
            events_since_flush: 0,
            bytes_since_flush: 0,
            saw_match: false,
            terminated: false,
        }
    }

    fn finish(&mut self) -> Result<(), ProtoError> {
        if self.cancelled.load(Ordering::Relaxed) {
            return Err(ProtoError::UnexpectedEof);
        }
        if let Err(err) = self.writer.flush() {
            let pe = ProtoError::Io(err);
            if pe.is_disconnect() {
                self.cancelled.store(true, Ordering::Relaxed);
            }
            return Err(pe);
        }
        Ok(())
    }
}

impl SearchSink for StreamSearchSink<'_> {
    fn emit(&mut self, event: SearchEvent) -> bool {
        if self.cancelled.load(Ordering::Relaxed) {
            return false;
        }

        let is_terminal = matches!(event, SearchEvent::Done { .. } | SearchEvent::Error { .. });
        let is_summary = matches!(event, SearchEvent::Summary { .. });
        if matches!(
            event,
            SearchEvent::MatchFile { .. } | SearchEvent::MatchLine { .. }
        ) {
            self.saw_match = true;
        }
        if is_terminal {
            self.terminated = true;
        }

        if let Err(err) = write_frame_with_buf(&mut self.writer, &event, &mut self.scratch) {
            if err.is_disconnect() {
                self.cancelled.store(true, Ordering::Relaxed);
                return false;
            }
            self.cancelled.store(true, Ordering::Relaxed);
            return false;
        }

        self.events_since_flush += 1;
        self.bytes_since_flush += self.scratch.len();

        if is_terminal
            || is_summary
            || self.events_since_flush >= FLUSH_EVENT_THRESHOLD
            || self.bytes_since_flush >= FLUSH_BYTE_THRESHOLD
        {
            self.events_since_flush = 0;
            self.bytes_since_flush = 0;
            if let Err(err) = self.writer.flush() {
                let pe = ProtoError::Io(err);
                if pe.is_disconnect() {
                    self.cancelled.store(true, Ordering::Relaxed);
                    return false;
                }
                self.cancelled.store(true, Ordering::Relaxed);
                return false;
            }
        }

        true
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    fn cancel_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancelled)
    }
}

fn wait_readable_or_shutdown(client_fd: RawFd, shutdown_fd: RawFd) -> bool {
    loop {
        let mut fds = [
            libc::pollfd {
                fd: client_fd,
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: shutdown_fd,
                events: libc::POLLIN,
                revents: 0,
            },
        ];
        let rc = unsafe { libc::poll(fds.as_mut_ptr(), 2, -1) };
        if rc < 0 {
            if io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return false;
        }
        if (fds[1].revents & libc::POLLIN) != 0 {
            return false;
        }
        if fds[0].revents != 0 {
            return true;
        }
    }
}

fn set_nonblocking_cloexec(fd: RawFd) {
    unsafe {
        let flags = libc::fcntl(fd, libc::F_GETFL);
        if flags >= 0 {
            libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK);
        }
        let fd_flags = libc::fcntl(fd, libc::F_GETFD);
        if fd_flags >= 0 {
            libc::fcntl(fd, libc::F_SETFD, fd_flags | libc::FD_CLOEXEC);
        }
    }
}

fn configure_client_socket(stream: &UnixStream) {
    #[cfg(target_os = "macos")]
    unsafe {
        let one: libc::c_int = 1;
        libc::setsockopt(
            stream.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_NOSIGPIPE,
            (&one as *const libc::c_int).cast(),
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        );
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = stream;
    }
}

/// Ignores `SIGPIPE` process-wide so broken client pipes surface cleanly as `EPIPE`.
pub fn ignore_sigpipe_once() {
    static INIT: Once = Once::new();
    INIT.call_once(|| unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_IGN);
    });
}

// Global async-signal-safe shutdown target for `ferretd` binary's SIGINT/SIGTERM handler.
static SIGNAL_PIPE_FD: AtomicI32 = AtomicI32::new(-1);
static SIGNAL_SHUTDOWN_FLAG: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_termination_signal(_sig: libc::c_int) {
    SIGNAL_SHUTDOWN_FLAG.store(true, Ordering::SeqCst);
    let fd = SIGNAL_PIPE_FD.load(Ordering::Acquire);
    if fd >= 0 {
        let byte = [1u8; 1];
        unsafe {
            libc::write(fd, byte.as_ptr().cast(), 1);
        }
    }
}

/// Installs `SIGINT` and `SIGTERM` handlers wired to trigger clean shutdown of `handle`.
///
/// Intended for use by the `ferretd` binary entrypoint (not library unit tests).
/// Keeps a guard alive that unregisters the raw pipe fd before the handle is dropped.
pub struct SignalGuard {
    _handle: ShutdownHandle,
}

impl Drop for SignalGuard {
    fn drop(&mut self) {
        SIGNAL_PIPE_FD.store(-1, Ordering::Release);
    }
}

pub fn install_termination_signals(handle: ShutdownHandle) -> SignalGuard {
    ignore_sigpipe_once();
    SIGNAL_SHUTDOWN_FLAG.store(false, Ordering::SeqCst);
    SIGNAL_PIPE_FD.store(handle.pipe.write_fd(), Ordering::Release);
    unsafe {
        libc::signal(
            libc::SIGINT,
            handle_termination_signal as *const () as libc::sighandler_t,
        );
        libc::signal(
            libc::SIGTERM,
            handle_termination_signal as *const () as libc::sighandler_t,
        );
    }
    SignalGuard { _handle: handle }
}
