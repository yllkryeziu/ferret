use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

use ferret_proto::BlobId;

use crate::error::{GitError, Result};
use crate::repo::extract_stat;

const INDEX_SIGNATURE: &[u8; 4] = b"DIRC";
const INDEX_HEADER_LEN: usize = 12;
const ENTRY_FIXED_LEN: usize = 62;
const EXTENDED_FLAG_BIT: u16 = 0x4000;
const ASSUME_VALID_BIT: u16 = 0x8000;
const NAME_LEN_MASK: u16 = 0x0FFF;
const EXT_INTENT_TO_ADD_BIT: u16 = 0x2000;
const EXT_SKIP_WORKTREE_BIT: u16 = 0x4000;

/// Parsed binary `.git/index` (DIRC versions 2, 3, and 4).
#[derive(Debug, Clone)]
pub struct GitIndex {
    /// Format version (`2`, `3`, or `4`).
    pub version: u32,
    /// Tracked index entries in on-disk order.
    pub entries: Vec<IndexEntry>,
    /// Modification time (seconds since epoch) of the `.git/index` file itself,
    /// used for racy-git stat-cache verification.
    pub index_mtime_sec: i64,
    /// Modification time (nanoseconds) of the `.git/index` file itself.
    pub index_mtime_nsec: u32,
}

impl GitIndex {
    /// Construct an empty index (e.g. a freshly `git init`'d repository with no commits yet).
    pub fn empty() -> Self {
        Self {
            version: 2,
            entries: Vec::new(),
            index_mtime_sec: 0,
            index_mtime_nsec: 0,
        }
    }
}

/// A single entry decoded from `.git/index`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexEntry {
    /// Repository-relative path using `/` separators.
    pub rel_path: String,
    pub ctime_sec: u32,
    pub ctime_nsec: u32,
    pub mtime_sec: u32,
    pub mtime_nsec: u32,
    pub dev: u32,
    pub ino: u32,
    pub mode: u32,
    pub uid: u32,
    pub gid: u32,
    pub file_size: u32,
    pub blob_id: BlobId,
    pub flags: u16,
    pub extended_flags: u16,
    /// Merge stage (`0` = normal, `1..=3` = merge conflict stages).
    pub stage: u8,
}

impl IndexEntry {
    /// True if mode indicates a regular file (`0100644` or `0100755`).
    #[inline]
    pub fn is_regular_file(&self) -> bool {
        (self.mode & 0o170000) == 0o100000
    }

    /// True if mode indicates a symbolic link (`0120000`).
    #[inline]
    pub fn is_symlink(&self) -> bool {
        (self.mode & 0o170000) == 0o120000
    }

    /// True if mode indicates a gitlink / submodule (`0160000`).
    #[inline]
    pub fn is_gitlink(&self) -> bool {
        (self.mode & 0o170000) == 0o160000
    }

    /// True if the `assume-valid` bit is set in `flags`.
    #[inline]
    pub fn is_assume_valid(&self) -> bool {
        (self.flags & ASSUME_VALID_BIT) != 0
    }

    /// True if the `skip-worktree` bit is set in `extended_flags` (sparse checkout).
    #[inline]
    pub fn is_skip_worktree(&self) -> bool {
        (self.extended_flags & EXT_SKIP_WORKTREE_BIT) != 0
    }

    /// True if the `intent-to-add` bit is set in `extended_flags` (`git add -N`).
    #[inline]
    pub fn is_intent_to_add(&self) -> bool {
        (self.extended_flags & EXT_INTENT_TO_ADD_BIT) != 0
    }
}

/// Parse a `.git/index` file from disk.
///
/// If the file does not exist (for example, right after `git init` before any `git add`),
/// returns an empty [`GitIndex`] cleanly instead of an error.
pub fn parse_git_index(path: &Path) -> Result<GitIndex> {
    let mut file = match File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(GitIndex::empty()),
        Err(e) => return Err(GitError::io(path, e)),
    };

    let meta = file.metadata().map_err(|e| GitError::io(path, e))?;
    let (index_mtime_sec, index_mtime_nsec, file_len, _) = extract_stat(&meta);

    let mut data = Vec::with_capacity(file_len as usize);
    file.read_to_end(&mut data)
        .map_err(|e| GitError::io(path, e))?;

    let mut parsed = parse_git_index_bytes_with_path(&data, path)?;
    parsed.index_mtime_sec = index_mtime_sec;
    parsed.index_mtime_nsec = index_mtime_nsec;
    Ok(parsed)
}

/// Parse raw `.git/index` bytes (DIRC versions 2, 3, and 4).
pub fn parse_git_index_bytes(data: &[u8]) -> Result<GitIndex> {
    parse_git_index_bytes_with_path(data, Path::new("<memory>"))
}

fn parse_git_index_bytes_with_path(data: &[u8], path: &Path) -> Result<GitIndex> {
    if data.len() < INDEX_HEADER_LEN {
        return Err(GitError::InvalidIndex {
            path: path.to_path_buf(),
            reason: format!("file too short ({} bytes, need at least 12)", data.len()),
        });
    }

    if &data[0..4] != INDEX_SIGNATURE {
        return Err(GitError::InvalidIndex {
            path: path.to_path_buf(),
            reason: format!("bad magic signature: {:?}", &data[0..4]),
        });
    }

    let version = read_u32_be(data, 4);
    if !matches!(version, 2..=4) {
        return Err(GitError::UnsupportedIndexVersion(version));
    }

    let entry_count = read_u32_be(data, 8) as usize;
    // Bound preallocation by minimum possible entry size so corrupt headers cannot OOM.
    let min_entry_bytes = ENTRY_FIXED_LEN + 2;
    let cap = entry_count.min(data.len() / min_entry_bytes);
    let mut entries = Vec::with_capacity(cap);

    let mut pos = INDEX_HEADER_LEN;
    let mut prev_path: Vec<u8> = Vec::new();

    for idx in 0..entry_count {
        let entry_start = pos;
        if pos + ENTRY_FIXED_LEN > data.len() {
            return Err(GitError::InvalidIndex {
                path: path.to_path_buf(),
                reason: format!("truncated entry {idx} header at offset {pos}"),
            });
        }

        let ctime_sec = read_u32_be(data, pos);
        let ctime_nsec = read_u32_be(data, pos + 4);
        let mtime_sec = read_u32_be(data, pos + 8);
        let mtime_nsec = read_u32_be(data, pos + 12);
        let dev = read_u32_be(data, pos + 16);
        let ino = read_u32_be(data, pos + 20);
        let mode = read_u32_be(data, pos + 24);
        let uid = read_u32_be(data, pos + 28);
        let gid = read_u32_be(data, pos + 32);
        let file_size = read_u32_be(data, pos + 36);

        let mut oid = [0u8; 20];
        oid.copy_from_slice(&data[pos + 40..pos + 60]);
        let blob_id = BlobId::from_bytes(oid);

        let flags = read_u16_be(data, pos + 60);
        pos += ENTRY_FIXED_LEN;

        let stage = ((flags >> 12) & 0x03) as u8;
        let has_extended = (flags & EXTENDED_FLAG_BIT) != 0;

        let extended_flags = if version >= 3 && has_extended {
            if pos + 2 > data.len() {
                return Err(GitError::InvalidIndex {
                    path: path.to_path_buf(),
                    reason: format!("truncated extended flags on entry {idx} at offset {pos}"),
                });
            }
            let ef = read_u16_be(data, pos);
            pos += 2;
            ef
        } else {
            0
        };

        let rel_path = if version < 4 {
            let name_len_hint = (flags & NAME_LEN_MASK) as usize;
            let name_len = if name_len_hint < (NAME_LEN_MASK as usize)
                && pos + name_len_hint < data.len()
                && data[pos + name_len_hint] == 0
            {
                name_len_hint
            } else {
                memchr::memchr(0, &data[pos..]).ok_or_else(|| GitError::InvalidIndex {
                    path: path.to_path_buf(),
                    reason: format!("unterminated path on entry {idx} at offset {pos}"),
                })?
            };

            let path_bytes = &data[pos..pos + name_len];
            let s = bytes_to_path_string(path_bytes);

            // v2/v3 entries are padded with 1..=8 NUL bytes to an 8-byte boundary.
            let unpadded_len = (pos - entry_start) + name_len;
            let padded_len = (unpadded_len + 8) & !7;
            pos = entry_start + padded_len;
            if pos > data.len() {
                return Err(GitError::InvalidIndex {
                    path: path.to_path_buf(),
                    reason: format!("entry {idx} padding exceeds file length ({pos} > {})", data.len()),
                });
            }
            s
        } else {
            // v4 prefix-compressed path: Git bijective varint `strip_len` + NUL-terminated suffix,
            // with NO 8-byte padding.
            let (strip_len, next_pos) =
                decode_git_varint(data, pos).ok_or_else(|| GitError::InvalidIndex {
                    path: path.to_path_buf(),
                    reason: format!("invalid v4 strip_len varint on entry {idx} at offset {pos}"),
                })?;
            pos = next_pos;

            if strip_len > prev_path.len() {
                return Err(GitError::InvalidIndex {
                    path: path.to_path_buf(),
                    reason: format!(
                        "v4 strip_len {strip_len} exceeds previous path length {} on entry {idx}",
                        prev_path.len()
                    ),
                });
            }

            let suffix_len =
                memchr::memchr(0, &data[pos..]).ok_or_else(|| GitError::InvalidIndex {
                    path: path.to_path_buf(),
                    reason: format!("unterminated v4 path suffix on entry {idx} at offset {pos}"),
                })?;
            let suffix = &data[pos..pos + suffix_len];
            pos += suffix_len + 1;

            let keep_len = prev_path.len() - strip_len;
            prev_path.truncate(keep_len);
            prev_path.extend_from_slice(suffix);

            bytes_to_path_string(&prev_path)
        };

        entries.push(IndexEntry {
            rel_path,
            ctime_sec,
            ctime_nsec,
            mtime_sec,
            mtime_nsec,
            dev,
            ino,
            mode,
            uid,
            gid,
            file_size,
            blob_id,
            flags,
            extended_flags,
            stage,
        });
    }

    Ok(GitIndex {
        version,
        entries,
        index_mtime_sec: 0,
        index_mtime_nsec: 0,
    })
}

/// Decode Git's bijective offset/index-v4 variable-length integer (`varint.c:decode_varint`).
///
/// Unlike standard LEB128, each continuation byte adds `1` before shifting left by 7 bits.
#[inline]
pub(crate) fn decode_git_varint(data: &[u8], mut pos: usize) -> Option<(usize, usize)> {
    let mut c = *data.get(pos)?;
    pos += 1;
    let mut val = (c & 0x7f) as usize;
    while (c & 0x80) != 0 {
        val = val.checked_add(1)?;
        c = *data.get(pos)?;
        pos += 1;
        val = val.checked_shl(7)?.checked_add((c & 0x7f) as usize)?;
    }
    Some((val, pos))
}

#[inline]
fn bytes_to_path_string(bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(s) => s.to_owned(),
        Err(_) => String::from_utf8_lossy(bytes).into_owned(),
    }
}

#[inline]
fn read_u32_be(data: &[u8], offset: usize) -> u32 {
    u32::from_be_bytes([
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
    ])
}

#[inline]
fn read_u16_be(data: &[u8], offset: usize) -> u16 {
    u16::from_be_bytes([data[offset], data[offset + 1]])
}
