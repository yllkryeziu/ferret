use std::io;

/// Checks whether an `io::Error` is a broken pipe (`EPIPE`), indicating the downstream
/// consumer (e.g., `| head -n 20`) closed stdout early.
#[inline]
pub fn is_broken_pipe(err: &io::Error) -> bool {
    err.kind() == io::ErrorKind::BrokenPipe
}

/// Returns `true` if `fd` refers to a terminal (TTY).
#[cfg(unix)]
#[inline]
pub fn is_tty(fd: libc::c_int) -> bool {
    unsafe { libc::isatty(fd) != 0 }
}

#[cfg(not(unix))]
#[inline]
pub fn is_tty(_fd: i32) -> bool {
    false
}

/// Returns `true` if stdout is connected to a TTY.
#[inline]
pub fn stdout_is_tty() -> bool {
    #[cfg(unix)]
    {
        is_tty(libc::STDOUT_FILENO)
    }
    #[cfg(not(unix))]
    {
        false
    }
}

/// Returns `true` if stdin is a readable non-TTY stream (a pipe, redirected regular file,
/// or socket) matching ripgrep's `is_readable_stdin` behavior.
///
/// Crucially, `/dev/null` is a character device (`S_IFCHR`), NOT a pipe or regular file,
/// so `Command::output()` (which attaches `/dev/null` to stdin) returns `false` here,
/// allowing directory search to proceed instead of mistakenly bypassing to stdin search.
#[cfg(unix)]
pub fn is_readable_stdin() -> bool {
    if is_tty(libc::STDIN_FILENO) {
        return false;
    }
    let mut stat: libc::stat = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::fstat(libc::STDIN_FILENO, &mut stat) };
    if rc != 0 {
        return false;
    }
    let ft = stat.st_mode & libc::S_IFMT;
    ft == libc::S_IFIFO || ft == libc::S_IFREG || ft == libc::S_IFSOCK
}

#[cfg(not(unix))]
pub fn is_readable_stdin() -> bool {
    false
}

/// Restores `SIGPIPE` to `SIG_DFL` right before `exec`ing an external process (like real `rg`)
/// so the child inherits standard Unix signal semantics rather than Rust's `SIG_IGN`.
#[cfg(unix)]
#[inline]
pub fn restore_default_sigpipe() {
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
}

#[cfg(not(unix))]
#[inline]
pub fn restore_default_sigpipe() {}

/// Ensures `SIGPIPE` is ignored in the current process so `write()` on a closed stdout pipe
/// or closed Unix domain socket returns `EPIPE` (`ErrorKind::BrokenPipe`) instead of abruptly
/// killing the process mid-cleanup. Callers handle `BrokenPipe` explicitly by dropping the
/// daemon socket immediately and exiting silently without Rust panics.
#[cfg(unix)]
#[inline]
pub fn ignore_sigpipe() {
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_IGN);
    }
}

#[cfg(not(unix))]
#[inline]
pub fn ignore_sigpipe() {}
