use std::io;
use std::path::PathBuf;

use ferret_proto::{ErrorCode, ProtoError};
use thiserror::Error;

/// Errors produced by `ferret-daemon` server, state, lock, and client operations.
#[derive(Debug, Error)]
pub enum DaemonError {
    #[error("protocol error: {0}")]
    Proto(#[from] ProtoError),

    #[error("I/O error: {0}")]
    Io(#[from] io::Error),

    #[error("not a git repository: {0}")]
    NotAGitRepo(String),

    #[error("worktree not found or does not belong to this repository: {0}")]
    WorktreeNotFound(String),

    #[error("invalid regex: {0}")]
    InvalidRegex(String),

    #[error("invalid request: {0}")]
    InvalidRequest(String),

    #[error("daemon is already running for socket {} (pid: {:?})", socket.display(), pid)]
    AlreadyRunning {
        pid: Option<u32>,
        socket: PathBuf,
    },

    #[error("timed out waiting {timeout_ms}ms for ferretd socket {}", socket.display())]
    StartupTimeout {
        socket: PathBuf,
        timeout_ms: u64,
    },

    #[error("ferretd binary not found (set FERRET_DAEMON_BIN or add ferretd to PATH)")]
    DaemonBinaryNotFound,

    #[error("daemon returned error ({code:?}): {message}")]
    Remote {
        code: ErrorCode,
        message: String,
    },

    #[error("internal daemon error: {0}")]
    Internal(String),
}

impl DaemonError {
    /// Maps this error into the structured wire [`ErrorCode`] returned to clients.
    pub fn error_code(&self) -> ErrorCode {
        match self {
            DaemonError::NotAGitRepo(_) => ErrorCode::NotAGitRepo,
            DaemonError::WorktreeNotFound(_) => ErrorCode::WorktreeNotFound,
            DaemonError::InvalidRegex(_) => ErrorCode::InvalidRegex,
            DaemonError::InvalidRequest(_) => ErrorCode::InvalidRequest,
            DaemonError::Io(_) | DaemonError::Proto(_) => ErrorCode::IoError,
            DaemonError::Remote { code, .. } => *code,
            DaemonError::AlreadyRunning { .. }
            | DaemonError::StartupTimeout { .. }
            | DaemonError::DaemonBinaryNotFound
            | DaemonError::Internal(_) => ErrorCode::Internal,
        }
    }

    /// Returns true if this error represents a broken pipe / peer disconnect.
    pub fn is_disconnect(&self) -> bool {
        match self {
            DaemonError::Proto(err) => err.is_disconnect(),
            DaemonError::Io(err) => matches!(
                err.kind(),
                io::ErrorKind::BrokenPipe
                    | io::ErrorKind::ConnectionReset
                    | io::ErrorKind::ConnectionAborted
                    | io::ErrorKind::UnexpectedEof
            ),
            _ => false,
        }
    }
}
