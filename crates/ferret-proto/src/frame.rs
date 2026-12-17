use std::io::{self, Read, Write};

use serde::de::DeserializeOwned;
use serde::Serialize;

use crate::error::ProtoError;

/// Maximum length of a single JSON frame payload (64 MiB).
pub const MAX_FRAME_LEN: usize = 64 * 1024 * 1024;

/// Writes a length-prefixed JSON frame (`[u32 big-endian length][UTF-8 JSON]`).
pub fn write_frame<W: Write, T: Serialize>(writer: &mut W, msg: &T) -> Result<(), ProtoError> {
    let mut scratch = Vec::with_capacity(256);
    write_frame_with_buf(writer, msg, &mut scratch)
}

/// Writes a length-prefixed JSON frame and flushes `writer`.
pub fn write_frame_flush<W: Write, T: Serialize>(writer: &mut W, msg: &T) -> Result<(), ProtoError> {
    write_frame(writer, msg)?;
    writer.flush()?;
    Ok(())
}

/// Writes a length-prefixed JSON frame reusing `scratch` to avoid per-frame allocations.
pub fn write_frame_with_buf<W: Write, T: Serialize>(
    writer: &mut W,
    msg: &T,
    scratch: &mut Vec<u8>,
) -> Result<(), ProtoError> {
    scratch.clear();
    scratch.extend_from_slice(&[0u8; 4]);
    serde_json::to_writer(&mut *scratch, msg)?;
    let payload_len = scratch.len() - 4;
    if payload_len > MAX_FRAME_LEN {
        return Err(ProtoError::FrameTooLarge {
            len: payload_len,
            max: MAX_FRAME_LEN,
        });
    }
    let header = (payload_len as u32).to_be_bytes();
    scratch[..4].copy_from_slice(&header);
    writer.write_all(scratch)?;
    Ok(())
}

/// Reads a single length-prefixed JSON frame.
///
/// Returns `Ok(None)` on a clean EOF at a frame boundary. Returns
/// `Err(ProtoError::UnexpectedEof)` if EOF occurs mid-header or mid-payload.
pub fn read_frame<R: Read, T: DeserializeOwned>(reader: &mut R) -> Result<Option<T>, ProtoError> {
    let mut scratch = Vec::new();
    read_frame_into(reader, &mut scratch)
}

/// Reads a single length-prefixed JSON frame reusing `scratch` to avoid per-frame allocations.
pub fn read_frame_into<R: Read, T: DeserializeOwned>(
    reader: &mut R,
    scratch: &mut Vec<u8>,
) -> Result<Option<T>, ProtoError> {
    let mut header = [0u8; 4];
    let mut read_so_far = 0usize;
    while read_so_far < 4 {
        match reader.read(&mut header[read_so_far..]) {
            Ok(0) => {
                if read_so_far == 0 {
                    return Ok(None);
                }
                return Err(ProtoError::UnexpectedEof);
            }
            Ok(n) => read_so_far += n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(ProtoError::Io(err)),
        }
    }

    let len = u32::from_be_bytes(header) as usize;
    if len > MAX_FRAME_LEN {
        return Err(ProtoError::FrameTooLarge {
            len,
            max: MAX_FRAME_LEN,
        });
    }

    scratch.resize(len, 0);
    if let Err(err) = reader.read_exact(scratch) {
        if err.kind() == io::ErrorKind::UnexpectedEof {
            return Err(ProtoError::UnexpectedEof);
        }
        return Err(ProtoError::Io(err));
    }

    let value = serde_json::from_slice(scratch)?;
    Ok(Some(value))
}
