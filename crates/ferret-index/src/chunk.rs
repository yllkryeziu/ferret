use memchr::memchr_iter;

/// Default target size for line-aligned blob chunks (8 KiB).
pub const CHUNK_TARGET_BYTES: usize = 8 * 1024;

/// A line-aligned byte span within a blob.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkSpan {
    /// Inclusive byte offset in the blob.
    pub byte_start: u32,
    /// Exclusive byte offset in the blob.
    pub byte_end: u32,
    /// 1-based line number of the first line in this chunk.
    pub start_line: u32,
    /// Number of lines contained in this chunk (always >= 1).
    pub line_count: u32,
}

/// Splits `bytes` into line-aligned chunks targeting `target_bytes` bytes each.
///
/// Invariants:
/// - Never splits a line across two chunks.
/// - Every byte of `bytes` is covered by exactly one chunk (for non-empty `bytes`).
/// - Empty `bytes` yields an empty `Vec`.
/// - A single line longer than `target_bytes` becomes its own chunk.
/// - `start_line` is 1-based and exact across all chunks.
pub fn split_into_line_chunks(bytes: &[u8], target_bytes: usize) -> Vec<ChunkSpan> {
    if bytes.is_empty() {
        return Vec::new();
    }
    let target = target_bytes.max(1);
    let est_chunks = (bytes.len() / target).saturating_add(1);
    let mut chunks = Vec::with_capacity(est_chunks);

    let mut chunk_start: usize = 0;
    let mut chunk_start_line: u32 = 1;
    let mut chunk_lines: u32 = 0;
    let mut current_line: u32 = 1;
    let mut prev_end: usize = 0;

    for nl_pos in memchr_iter(b'\n', bytes) {
        let line_end = nl_pos + 1;
        if chunk_lines > 0 && (line_end - chunk_start) > target {
            chunks.push(ChunkSpan {
                byte_start: chunk_start as u32,
                byte_end: prev_end as u32,
                start_line: chunk_start_line,
                line_count: chunk_lines,
            });
            chunk_start = prev_end;
            chunk_start_line = current_line;
            chunk_lines = 0;
        }
        chunk_lines += 1;
        current_line += 1;
        prev_end = line_end;

        // If this single line already meets/exceeds target, flush immediately so the
        // next line starts fresh in a new chunk.
        if (prev_end - chunk_start) >= target {
            chunks.push(ChunkSpan {
                byte_start: chunk_start as u32,
                byte_end: prev_end as u32,
                start_line: chunk_start_line,
                line_count: chunk_lines,
            });
            chunk_start = prev_end;
            chunk_start_line = current_line;
            chunk_lines = 0;
        }
    }

    // Handle trailing partial line without a final '\n'.
    if prev_end < bytes.len() {
        let tail_end = bytes.len();
        if chunk_lines > 0 && (tail_end - chunk_start) > target {
            chunks.push(ChunkSpan {
                byte_start: chunk_start as u32,
                byte_end: prev_end as u32,
                start_line: chunk_start_line,
                line_count: chunk_lines,
            });
            chunk_start = prev_end;
            chunk_start_line = current_line;
            chunk_lines = 0;
        }
        chunk_lines += 1;
        prev_end = tail_end;
    }

    if chunk_lines > 0 {
        chunks.push(ChunkSpan {
            byte_start: chunk_start as u32,
            byte_end: prev_end as u32,
            start_line: chunk_start_line,
            line_count: chunk_lines,
        });
    }

    chunks
}

/// Counts the number of lines in `bytes` using standard `rg` line semantics:
/// empty slice has 0 lines; trailing `\n` does not create an extra empty line.
pub fn count_lines(bytes: &[u8]) -> u32 {
    if bytes.is_empty() {
        return 0;
    }
    let newlines = memchr_iter(b'\n', bytes).count();
    let total = if bytes.last() == Some(&b'\n') {
        newlines
    } else {
        newlines + 1
    };
    total.min(u32::MAX as usize) as u32
}
