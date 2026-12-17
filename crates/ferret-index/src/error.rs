use thiserror::Error;

/// Errors returned by `ferret-index` operations.
#[derive(Debug, Error)]
pub enum IndexError {
    #[error("invalid regex pattern: {0}")]
    InvalidRegex(String),

    #[error("unrecognized file type: {0}")]
    UnknownFileType(String),

    #[error("invalid glob pattern: {0}")]
    InvalidGlob(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("corrupt index data: {0}")]
    CorruptIndex(String),

    #[error("unsupported index format version: {0}")]
    UnsupportedVersion(u32),
}
