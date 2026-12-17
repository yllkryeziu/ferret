use std::io;
use thiserror::Error;

/// Errors produced by `ferret-proto` encoding, decoding, and framing operations.
#[derive(Debug, Error)]
pub enum ProtoError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("invalid hex BlobId: {0}")]
    InvalidHex(String),

    #[error("invalid symbol kind: {0}")]
    InvalidSymbolKind(String),

    #[error("frame length {len} exceeds maximum allowed {max} bytes")]
    FrameTooLarge { len: usize, max: usize },

    #[error("unexpected end of stream while reading frame")]
    UnexpectedEof,
}

impl ProtoError {
    /// Returns true if this error indicates the remote peer closed the connection
    /// (for example `EPIPE` when a downstream shell pipeline like `| head` exits early).
    pub fn is_disconnect(&self) -> bool {
        match self {
            ProtoError::UnexpectedEof => true,
            ProtoError::Io(err) => matches!(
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
