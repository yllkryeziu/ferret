use std::path::PathBuf;

use ferret_proto::BlobId;
use thiserror::Error;

/// Result type used throughout `ferret-git`.
pub type Result<T> = std::result::Result<T, GitError>;

/// Errors returned by `ferret-git` operations.
#[derive(Debug, Error)]
pub enum GitError {
    #[error("path is not inside a git repository: {0}")]
    NotAGitRepo(PathBuf),

    #[error("worktree {worktree} belongs to a different repository (expected common dir {expected}, found {actual})")]
    RepoMismatch {
        worktree: PathBuf,
        expected: PathBuf,
        actual: PathBuf,
    },

    #[error("invalid .git pointer file {path}: {reason}")]
    InvalidGitFile { path: PathBuf, reason: String },

    #[error("invalid git index {path}: {reason}")]
    InvalidIndex { path: PathBuf, reason: String },

    #[error("unsupported git index version {0} (supported: 2, 3, 4)")]
    UnsupportedIndexVersion(u32),

    #[error("git blob object not found: {0}")]
    ObjectNotFound(BlobId),

    #[error("invalid git object {blob_id}: {reason}")]
    InvalidObject { blob_id: BlobId, reason: String },

    #[error("invalid git pack/idx {path}: {reason}")]
    InvalidPack { path: PathBuf, reason: String },

    #[error("filesystem watcher error: {0}")]
    Watcher(String),

    #[error("git command failed: {0}")]
    GitCommandFailed(String),

    #[error("I/O error{}: {source}", path.as_ref().map(|p| format!(" at {}", p.display())).unwrap_or_default())]
    Io {
        path: Option<PathBuf>,
        #[source]
        source: std::io::Error,
    },
}

impl From<std::io::Error> for GitError {
    fn from(source: std::io::Error) -> Self {
        Self::Io { path: None, source }
    }
}

impl GitError {
    pub(crate) fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::Io {
            path: Some(path.into()),
            source,
        }
    }
}
