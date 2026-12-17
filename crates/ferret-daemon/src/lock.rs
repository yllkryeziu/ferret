use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::io::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};

use crate::error::DaemonError;

/// Exclusive process lock + socket/PID lifecycle guard for a single `ferretd` instance.
///
/// Acquires an OS-level `flock(LOCK_EX | LOCK_NB)` on `lock_path` so concurrent auto-starts
/// can never race or unlink an active daemon's socket. The lockfile itself is intentionally
/// kept on disk across restarts to avoid the classic Unix unlink-while-flocked inode race.
/// On `Drop`, the socket and PID file are removed *before* the lock file descriptor is closed.
pub struct DaemonLock {
    lock_file: File,
    socket_path: PathBuf,
    pid_path: PathBuf,
    owns_socket: bool,
}

impl DaemonLock {
    /// Acquires the exclusive daemon lock, removes any stale socket file, binds the Unix
    /// domain socket listener, and writes the current PID atomically.
    pub fn acquire_and_bind(
        lock_path: PathBuf,
        pid_path: PathBuf,
        socket_path: PathBuf,
    ) -> Result<(Self, UnixListener), DaemonError> {
        ensure_parent_dir(&lock_path)?;
        ensure_parent_dir(&pid_path)?;
        ensure_parent_dir(&socket_path)?;

        let lock_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)?;

        try_flock_exclusive(&lock_file).map_err(|err| {
            if err.kind() == io::ErrorKind::WouldBlock {
                DaemonError::AlreadyRunning {
                    pid: read_pid(&pid_path),
                    socket: socket_path.clone(),
                }
            } else {
                DaemonError::Io(err)
            }
        })?;

        // We hold the exclusive flock. If a socket file still exists on disk, verify it is
        // not actively accepting connections (stale cleanup after SIGKILL/crash).
        if fs::symlink_metadata(&socket_path).is_ok() {
            match UnixStream::connect(&socket_path) {
                Ok(_) => {
                    return Err(DaemonError::AlreadyRunning {
                        pid: read_pid(&pid_path),
                        socket: socket_path,
                    });
                }
                Err(_) => {
                    match fs::remove_file(&socket_path) {
                        Ok(()) => {}
                        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                        Err(e) => return Err(DaemonError::Io(e)),
                    }
                }
            }
        }

        let listener = UnixListener::bind(&socket_path)?;
        // Restrict socket permissions to owner (0600); ignore if filesystem doesn't support it.
        let _ = fs::set_permissions(&socket_path, fs::Permissions::from_mode(0o600));

        // Write PID atomically via temp file + rename so concurrent readers never see partial PIDs.
        let pid = std::process::id();
        write_pid_atomic(&pid_path, pid)?;

        let guard = Self {
            lock_file,
            socket_path,
            pid_path,
            owns_socket: true,
        };
        Ok((guard, listener))
    }

    /// Returns the path of the bound Unix domain socket.
    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    /// Returns the path of the PID file.
    pub fn pid_path(&self) -> &Path {
        &self.pid_path
    }
}

impl Drop for DaemonLock {
    fn drop(&mut self) {
        if self.owns_socket {
            let _ = fs::remove_file(&self.socket_path);
            let _ = fs::remove_file(&self.pid_path);
            self.owns_socket = false;
        }
        // Explicitly release flock only after socket & pid files are removed.
        let _ = unsafe { libc::flock(self.lock_file.as_raw_fd(), libc::LOCK_UN) };
    }
}

/// Reads the PID from a daemon PID file if present and valid.
pub fn read_pid(pid_path: &Path) -> Option<u32> {
    let contents = fs::read_to_string(pid_path).ok()?;
    contents.trim().parse::<u32>().ok()
}

/// Checks if a process with `pid` currently exists (`kill(pid, 0)`).
pub fn is_pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    let res = unsafe { libc::kill(pid as libc::pid_t, 0) };
    if res == 0 {
        return true;
    }
    // EPERM means the process exists even though we don't have signal permission.
    io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

fn ensure_parent_dir(path: &Path) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            fs::create_dir_all(parent)?;
            let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
        }
    }
    Ok(())
}

fn try_flock_exclusive(file: &File) -> io::Result<()> {
    let fd = file.as_raw_fd();
    loop {
        let rc = unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) };
        if rc == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        return Err(err);
    }
}

fn write_pid_atomic(pid_path: &Path, pid: u32) -> io::Result<()> {
    let tmp_name = format!(
        ".{}.tmp.{}",
        pid_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("ferretd"),
        pid
    );
    let tmp_path = pid_path.with_file_name(tmp_name);
    {
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp_path)?;
        writeln!(f, "{pid}")?;
        f.flush()?;
    }
    fs::rename(&tmp_path, pid_path)?;
    Ok(())
}
