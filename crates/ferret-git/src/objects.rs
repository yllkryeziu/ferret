use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex, RwLock};

use ferret_proto::BlobId;
use flate2::read::ZlibDecoder;

use crate::error::{GitError, Result};

const IDX_V2_MAGIC: [u8; 4] = [0xff, 0x74, 0x4f, 0x63];
const IDX_FANOUT_OFFSET: usize = 8;
const IDX_OID_TABLE_OFFSET: usize = 8 + 256 * 4; // 1032
const MAX_DELTA_DEPTH: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PackObjType {
    Commit = 1,
    Tree = 2,
    Blob = 3,
    Tag = 4,
}

impl PackObjType {
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Commit),
            2 => Some(Self::Tree),
            3 => Some(Self::Blob),
            4 => Some(Self::Tag),
            _ => None,
        }
    }
}

/// Content-addressed reader for a repository's shared `.git/objects` store.
///
/// Lookup order:
/// 1. Loose zlib object (`<objects>/<hh>/<38-hex>`).
/// 2. Native `.idx` v2 + `.pack` reader (thread-safe concurrent `pread`, supports `OFS_DELTA` and `REF_DELTA`).
/// 3. Refresh pack list once if new packs appeared (e.g. after `git gc`).
/// 4. Lazily-spawned `git cat-file --batch` fallback worker (handles pack v1, alternates, etc.).
pub struct ObjectStore {
    git_common_dir: PathBuf,
    objects_dir: PathBuf,
    packs: RwLock<Vec<Arc<PackFile>>>,
    cat_file: Mutex<Option<CatFileWorker>>,
}

impl ObjectStore {
    /// Open an [`ObjectStore`] rooted at `git_common_dir` (the shared `.git` directory).
    pub fn open(git_common_dir: impl Into<PathBuf>) -> Self {
        let git_common_dir = git_common_dir.into();
        let objects_dir = git_common_dir.join("objects");
        let initial_packs = load_packs(&objects_dir);
        Self {
            git_common_dir,
            objects_dir,
            packs: RwLock::new(initial_packs),
            cat_file: Mutex::new(None),
        }
    }

    /// Read a blob object's raw bytes from `.git/objects`.
    pub fn read_blob(&self, blob_id: BlobId) -> Result<Vec<u8>> {
        // 1. Loose object fast path.
        if let Some(bytes) = self.read_loose_blob(blob_id)? {
            return Ok(bytes);
        }

        // 2. Native pack/idx lookup.
        if let Some((ty, bytes)) = self.read_from_loaded_packs(blob_id, 0)? {
            if ty != PackObjType::Blob {
                return Err(GitError::InvalidObject {
                    blob_id,
                    reason: format!("expected blob object, found {ty:?}"),
                });
            }
            return Ok(bytes);
        }

        // 3. Reload pack list in case `git gc` / `git repack` / `git fetch` created new packs.
        if self.refresh_packs() {
            if let Some((ty, bytes)) = self.read_from_loaded_packs(blob_id, 0)? {
                if ty != PackObjType::Blob {
                    return Err(GitError::InvalidObject {
                        blob_id,
                        reason: format!("expected blob object, found {ty:?}"),
                    });
                }
                return Ok(bytes);
            }
        }

        // 4. Pooled `git cat-file --batch` fallback (alternates, pack v1, etc.).
        self.read_blob_via_cat_file(blob_id)
    }

    /// Read a loose object directly from `<objects_dir>/<hh>/<38-hex>`.
    pub(crate) fn read_loose_blob(&self, blob_id: BlobId) -> Result<Option<Vec<u8>>> {
        match self.read_loose_raw(blob_id)? {
            Some((PackObjType::Blob, bytes)) => Ok(Some(bytes)),
            Some((other, _)) => Err(GitError::InvalidObject {
                blob_id,
                reason: format!("expected blob, found loose {other:?}"),
            }),
            None => Ok(None),
        }
    }

    fn read_loose_raw(&self, blob_id: BlobId) -> Result<Option<(PackObjType, Vec<u8>)>> {
        let hex = blob_id.to_hex();
        let path = self.objects_dir.join(&hex[..2]).join(&hex[2..]);
        let file = match File::open(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(GitError::io(path, e)),
        };

        let mut decoder = ZlibDecoder::new(BufReader::new(file));
        let mut raw = Vec::new();
        decoder.read_to_end(&mut raw).map_err(|e| GitError::InvalidObject {
            blob_id,
            reason: format!("zlib decompression failed: {e}"),
        })?;

        let nul = memchr::memchr(0, &raw).ok_or_else(|| GitError::InvalidObject {
            blob_id,
            reason: "missing NUL header terminator".into(),
        })?;

        let header = std::str::from_utf8(&raw[..nul]).map_err(|_| GitError::InvalidObject {
            blob_id,
            reason: "non-UTF-8 object header".into(),
        })?;
        let (kind_str, size_str) =
            header
                .split_once(' ')
                .ok_or_else(|| GitError::InvalidObject {
                    blob_id,
                    reason: format!("malformed object header: {header:?}"),
                })?;

        let obj_type = match kind_str {
            "commit" => PackObjType::Commit,
            "tree" => PackObjType::Tree,
            "blob" => PackObjType::Blob,
            "tag" => PackObjType::Tag,
            other => {
                return Err(GitError::InvalidObject {
                    blob_id,
                    reason: format!("unknown object type: {other:?}"),
                });
            }
        };

        let expected_len: usize = size_str.parse().map_err(|_| GitError::InvalidObject {
            blob_id,
            reason: format!("invalid object size: {size_str:?}"),
        })?;

        let content = raw[nul + 1..].to_vec();
        if content.len() != expected_len {
            return Err(GitError::InvalidObject {
                blob_id,
                reason: format!(
                    "object size mismatch (header={expected_len}, actual={})",
                    content.len()
                ),
            });
        }

        Ok(Some((obj_type, content)))
    }

    /// Read an object from the currently loaded packs.
    #[cfg(test)]
    pub(crate) fn read_packed_blob(&self, blob_id: BlobId) -> Result<Option<Vec<u8>>> {
        if let Some((ty, bytes)) = self.read_from_loaded_packs(blob_id, 0)? {
            if ty != PackObjType::Blob {
                return Err(GitError::InvalidObject {
                    blob_id,
                    reason: format!("expected blob, found packed {ty:?}"),
                });
            }
            return Ok(Some(bytes));
        }
        if self.refresh_packs() {
            if let Some((ty, bytes)) = self.read_from_loaded_packs(blob_id, 0)? {
                if ty != PackObjType::Blob {
                    return Err(GitError::InvalidObject {
                        blob_id,
                        reason: format!("expected blob, found packed {ty:?}"),
                    });
                }
                return Ok(Some(bytes));
            }
        }
        Ok(None)
    }

    fn read_from_loaded_packs(
        &self,
        oid: BlobId,
        depth: usize,
    ) -> Result<Option<(PackObjType, Vec<u8>)>> {
        let packs_snapshot: Vec<Arc<PackFile>> = {
            let guard = self.packs.read().unwrap_or_else(|e| e.into_inner());
            guard.clone()
        };

        for pack in &packs_snapshot {
            if let Some(offset) = pack.find_offset(oid.as_bytes()) {
                let obj = self.read_pack_object_at(pack, offset, oid, depth)?;
                return Ok(Some(obj));
            }
        }
        Ok(None)
    }

    fn read_any_object_raw(
        &self,
        oid: BlobId,
        depth: usize,
    ) -> Result<Option<(PackObjType, Vec<u8>)>> {
        if let Some(obj) = self.read_loose_raw(oid)? {
            return Ok(Some(obj));
        }
        self.read_from_loaded_packs(oid, depth)
    }

    fn read_pack_object_at(
        &self,
        pack: &PackFile,
        offset: u64,
        oid: BlobId,
        depth: usize,
    ) -> Result<(PackObjType, Vec<u8>)> {
        if depth > MAX_DELTA_DEPTH {
            return Err(GitError::InvalidPack {
                path: pack.pack_path.clone(),
                reason: format!("delta chain exceeded max depth {MAX_DELTA_DEPTH} for {oid}"),
            });
        }

        let mut reader = PackPosReader::new(&pack.file, offset);
        let first = reader.read_u8().map_err(|e| GitError::io(&pack.pack_path, e))?;
        let raw_type = (first >> 4) & 0x07;
        let mut uncompressed_size: u64 = (first & 0x0f) as u64;
        let mut shift = 4u32;
        let mut c = first;
        while (c & 0x80) != 0 {
            c = reader.read_u8().map_err(|e| GitError::io(&pack.pack_path, e))?;
            uncompressed_size |= ((c & 0x7f) as u64) << shift;
            shift += 7;
        }

        match raw_type {
            1..=4 => {
                let ty = PackObjType::from_u8(raw_type).unwrap();
                let data = decompress_pack_entry(&pack.file, reader.pos, uncompressed_size, &pack.pack_path)?;
                Ok((ty, data))
            }
            6 => {
                // OBJ_OFS_DELTA: negative offset encoded in Git bijective varint.
                let mut b = reader.read_u8().map_err(|e| GitError::io(&pack.pack_path, e))?;
                let mut neg_off: u64 = (b & 0x7f) as u64;
                while (b & 0x80) != 0 {
                    neg_off = neg_off.checked_add(1).ok_or_else(|| GitError::InvalidPack {
                        path: pack.pack_path.clone(),
                        reason: "OFS_DELTA offset overflow".into(),
                    })?;
                    b = reader.read_u8().map_err(|e| GitError::io(&pack.pack_path, e))?;
                    neg_off = neg_off
                        .checked_shl(7)
                        .and_then(|v| v.checked_add((b & 0x7f) as u64))
                        .ok_or_else(|| GitError::InvalidPack {
                            path: pack.pack_path.clone(),
                            reason: "OFS_DELTA offset overflow".into(),
                        })?;
                }
                let base_offset = offset.checked_sub(neg_off).ok_or_else(|| GitError::InvalidPack {
                    path: pack.pack_path.clone(),
                    reason: format!("OFS_DELTA negative offset {neg_off} exceeds offset {offset}"),
                })?;

                let delta = decompress_pack_entry(&pack.file, reader.pos, uncompressed_size, &pack.pack_path)?;
                let (base_ty, base_bytes) =
                    self.read_pack_object_at(pack, base_offset, oid, depth + 1)?;
                let patched = apply_git_delta(&base_bytes, &delta).map_err(|reason| {
                    GitError::InvalidPack {
                        path: pack.pack_path.clone(),
                        reason,
                    }
                })?;
                Ok((base_ty, patched))
            }
            7 => {
                // OBJ_REF_DELTA: 20-byte base OID.
                let mut base_oid_bytes = [0u8; 20];
                reader
                    .read_exact(&mut base_oid_bytes)
                    .map_err(|e| GitError::io(&pack.pack_path, e))?;
                let base_oid = BlobId::from_bytes(base_oid_bytes);
                let delta = decompress_pack_entry(&pack.file, reader.pos, uncompressed_size, &pack.pack_path)?;
                let (base_ty, base_bytes) = self
                    .read_any_object_raw(base_oid, depth + 1)?
                    .ok_or(GitError::ObjectNotFound(base_oid))?;
                let patched = apply_git_delta(&base_bytes, &delta).map_err(|reason| {
                    GitError::InvalidPack {
                        path: pack.pack_path.clone(),
                        reason,
                    }
                })?;
                Ok((base_ty, patched))
            }
            other => Err(GitError::InvalidPack {
                path: pack.pack_path.clone(),
                reason: format!("invalid pack object type {other} at offset {offset}"),
            }),
        }
    }

    /// Rescan `<objects_dir>/pack` and load any newly created packfiles.
    /// Returns `true` if the set of loaded packs changed.
    fn refresh_packs(&self) -> bool {
        let pack_dir = self.objects_dir.join("pack");
        let existing: HashSet<PathBuf> = {
            let guard = self.packs.read().unwrap_or_else(|e| e.into_inner());
            guard.iter().map(|p| p.idx_path.clone()).collect()
        };

        let mut disk_idxs = HashSet::new();
        let Ok(entries) = fs::read_dir(&pack_dir) else {
            return false;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) == Some("idx") {
                disk_idxs.insert(p);
            }
        }

        if disk_idxs == existing {
            return false;
        }

        let reloaded = load_packs(&self.objects_dir);
        let mut guard = self.packs.write().unwrap_or_else(|e| e.into_inner());
        *guard = reloaded;
        true
    }

    /// Read a blob via the lazily-spawned pooled `git cat-file --batch` worker.
    pub(crate) fn read_blob_via_cat_file(&self, blob_id: BlobId) -> Result<Vec<u8>> {
        let mut guard = self.cat_file.lock().unwrap_or_else(|e| e.into_inner());

        // Try once with existing worker (if any), and retry once with a fresh worker if pipe broke.
        for attempt in 0..2 {
            if guard.is_none() {
                *guard = Some(CatFileWorker::spawn(&self.git_common_dir)?);
            }
            let worker = guard.as_mut().unwrap();
            match worker.fetch_blob(blob_id) {
                Ok(bytes) => return Ok(bytes),
                Err(GitError::ObjectNotFound(id)) => return Err(GitError::ObjectNotFound(id)),
                Err(GitError::InvalidObject { blob_id, reason }) => {
                    return Err(GitError::InvalidObject { blob_id, reason });
                }
                Err(err) => {
                    // Worker may have died or exited; drop it and retry once.
                    *guard = None;
                    if attempt == 1 {
                        return Err(err);
                    }
                }
            }
        }
        Err(GitError::ObjectNotFound(blob_id))
    }
}

/// An open `.idx` v2 + `.pack` pair supporting lock-free concurrent positional reads.
struct PackFile {
    idx_path: PathBuf,
    pack_path: PathBuf,
    idx_data: Vec<u8>,
    object_count: usize,
    file: File,
}

impl PackFile {
    fn open(idx_path: PathBuf) -> Result<Self> {
        let pack_path = idx_path.with_extension("pack");
        let idx_data = fs::read(&idx_path).map_err(|e| GitError::io(&idx_path, e))?;

        if idx_data.len() < IDX_OID_TABLE_OFFSET + 40 {
            return Err(GitError::InvalidPack {
                path: idx_path,
                reason: "idx file too short".into(),
            });
        }
        if idx_data[0..4] != IDX_V2_MAGIC {
            return Err(GitError::InvalidPack {
                path: idx_path,
                reason: "not a v2 pack index".into(),
            });
        }
        let version = u32::from_be_bytes([idx_data[4], idx_data[5], idx_data[6], idx_data[7]]);
        if version != 2 {
            return Err(GitError::InvalidPack {
                path: idx_path,
                reason: format!("unsupported pack index version {version}"),
            });
        }

        let fanout_last = IDX_FANOUT_OFFSET + 255 * 4;
        let object_count = u32::from_be_bytes([
            idx_data[fanout_last],
            idx_data[fanout_last + 1],
            idx_data[fanout_last + 2],
            idx_data[fanout_last + 3],
        ]) as usize;

        let min_len = IDX_OID_TABLE_OFFSET
            .checked_add(object_count.checked_mul(28).unwrap_or(usize::MAX))
            .and_then(|v| v.checked_add(40))
            .unwrap_or(usize::MAX);
        if idx_data.len() < min_len {
            return Err(GitError::InvalidPack {
                path: idx_path,
                reason: format!("truncated idx file ({} < {min_len})", idx_data.len()),
            });
        }

        let file = File::open(&pack_path).map_err(|e| GitError::io(&pack_path, e))?;

        // Validate 12-byte PACK header.
        let mut hdr = [0u8; 12];
        read_at_exact(&file, 0, &mut hdr).map_err(|e| GitError::io(&pack_path, e))?;
        if &hdr[0..4] != b"PACK" {
            return Err(GitError::InvalidPack {
                path: pack_path,
                reason: "bad PACK magic".into(),
            });
        }

        Ok(Self {
            idx_path,
            pack_path,
            idx_data,
            object_count,
            file,
        })
    }

    /// Binary search the `.idx` v2 table for `oid`, returning its byte offset inside `.pack`.
    fn find_offset(&self, oid: &[u8; 20]) -> Option<u64> {
        let b = oid[0] as usize;
        let lo = if b == 0 {
            0
        } else {
            self.fanout(b - 1) as usize
        };
        let hi = self.fanout(b) as usize;
        if lo >= hi || hi > self.object_count {
            return None;
        }

        let mut left = lo;
        let mut right = hi;
        while left < right {
            let mid = left + (right - left) / 2;
            let entry_off = IDX_OID_TABLE_OFFSET + mid * 20;
            let entry = &self.idx_data[entry_off..entry_off + 20];
            match entry.cmp(oid.as_slice()) {
                std::cmp::Ordering::Equal => return self.offset_at(mid),
                std::cmp::Ordering::Less => left = mid + 1,
                std::cmp::Ordering::Greater => right = mid,
            }
        }
        None
    }

    #[inline]
    fn fanout(&self, idx: usize) -> u32 {
        let off = IDX_FANOUT_OFFSET + idx * 4;
        u32::from_be_bytes([
            self.idx_data[off],
            self.idx_data[off + 1],
            self.idx_data[off + 2],
            self.idx_data[off + 3],
        ])
    }

    fn offset_at(&self, index: usize) -> Option<u64> {
        let off32_table = IDX_OID_TABLE_OFFSET + self.object_count * 24;
        let p = off32_table + index * 4;
        let raw = u32::from_be_bytes([
            self.idx_data[p],
            self.idx_data[p + 1],
            self.idx_data[p + 2],
            self.idx_data[p + 3],
        ]);
        if (raw & 0x8000_0000) == 0 {
            Some(raw as u64)
        } else {
            let idx64 = (raw & 0x7FFF_FFFF) as usize;
            let off64_table = IDX_OID_TABLE_OFFSET + self.object_count * 28;
            let p64 = off64_table.checked_add(idx64.checked_mul(8)?)?;
            let slice = self.idx_data.get(p64..p64 + 8)?;
            Some(u64::from_be_bytes(slice.try_into().ok()?))
        }
    }
}

fn load_packs(objects_dir: &Path) -> Vec<Arc<PackFile>> {
    let pack_dir = objects_dir.join("pack");
    let Ok(entries) = fs::read_dir(&pack_dir) else {
        return Vec::new();
    };
    let mut packs = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) == Some("idx") {
            if let Ok(pack) = PackFile::open(path) {
                packs.push(Arc::new(pack));
            }
        }
    }
    packs
}

struct PackPosReader<'a> {
    file: &'a File,
    pos: u64,
}

impl<'a> PackPosReader<'a> {
    fn new(file: &'a File, pos: u64) -> Self {
        Self { file, pos }
    }

    fn read_u8(&mut self) -> io::Result<u8> {
        let mut buf = [0u8; 1];
        self.read_exact(&mut buf)?;
        Ok(buf[0])
    }
}

impl Read for PackPosReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = read_at(self.file, self.pos, buf)?;
        self.pos += n as u64;
        Ok(n)
    }
}

fn decompress_pack_entry(
    file: &File,
    offset: u64,
    expected_size: u64,
    pack_path: &Path,
) -> Result<Vec<u8>> {
    let pos_reader = PackPosReader::new(file, offset);
    let mut decoder = ZlibDecoder::new(BufReader::with_capacity(8192, pos_reader));
    let mut out = Vec::with_capacity((expected_size as usize).min(16 * 1024 * 1024));
    decoder
        .read_to_end(&mut out)
        .map_err(|e| GitError::InvalidPack {
            path: pack_path.to_path_buf(),
            reason: format!("zlib error at pack offset {offset}: {e}"),
        })?;
    if out.len() as u64 != expected_size {
        return Err(GitError::InvalidPack {
            path: pack_path.to_path_buf(),
            reason: format!(
                "decompressed size mismatch at offset {offset}: expected {expected_size}, got {}",
                out.len()
            ),
        });
    }
    Ok(out)
}

/// Apply a Git pack delta stream to `base`, returning the reconstructed target bytes.
pub(crate) fn apply_git_delta(base: &[u8], delta: &[u8]) -> std::result::Result<Vec<u8>, String> {
    let (src_size, mut pos) = read_delta_varint(delta, 0)?;
    if base.len() != src_size {
        return Err(format!(
            "delta base size mismatch (expected {src_size}, got {})",
            base.len()
        ));
    }
    let (dst_size, next_pos) = read_delta_varint(delta, pos)?;
    pos = next_pos;

    let mut out = Vec::with_capacity(dst_size);
    while pos < delta.len() {
        let cmd = delta[pos];
        pos += 1;

        if (cmd & 0x80) != 0 {
            let mut cp_off: usize = 0;
            let mut cp_size: usize = 0;

            if (cmd & 0x01) != 0 {
                cp_off |= *delta.get(pos).ok_or("truncated delta copy offset")? as usize;
                pos += 1;
            }
            if (cmd & 0x02) != 0 {
                cp_off |= (*delta.get(pos).ok_or("truncated delta copy offset")? as usize) << 8;
                pos += 1;
            }
            if (cmd & 0x04) != 0 {
                cp_off |= (*delta.get(pos).ok_or("truncated delta copy offset")? as usize) << 16;
                pos += 1;
            }
            if (cmd & 0x08) != 0 {
                cp_off |= (*delta.get(pos).ok_or("truncated delta copy offset")? as usize) << 24;
                pos += 1;
            }
            if (cmd & 0x10) != 0 {
                cp_size |= *delta.get(pos).ok_or("truncated delta copy size")? as usize;
                pos += 1;
            }
            if (cmd & 0x20) != 0 {
                cp_size |= (*delta.get(pos).ok_or("truncated delta copy size")? as usize) << 8;
                pos += 1;
            }
            if (cmd & 0x40) != 0 {
                cp_size |= (*delta.get(pos).ok_or("truncated delta copy size")? as usize) << 16;
                pos += 1;
            }
            if cp_size == 0 {
                cp_size = 0x10000;
            }

            let end = cp_off
                .checked_add(cp_size)
                .ok_or("delta copy range overflow")?;
            let slice = base
                .get(cp_off..end)
                .ok_or("delta copy range out of bounds")?;
            out.extend_from_slice(slice);
        } else if cmd != 0 {
            let len = cmd as usize;
            let end = pos.checked_add(len).ok_or("delta insert overflow")?;
            let slice = delta
                .get(pos..end)
                .ok_or("truncated delta insert literal")?;
            out.extend_from_slice(slice);
            pos = end;
        } else {
            return Err("reserved delta opcode 0x00".into());
        }
    }

    if out.len() != dst_size {
        return Err(format!(
            "delta result size mismatch (expected {dst_size}, got {})",
            out.len()
        ));
    }
    Ok(out)
}

/// Standard LSB-first LEB128 varint used by Git delta headers (`get_delta_hdr_size`).
fn read_delta_varint(data: &[u8], mut pos: usize) -> std::result::Result<(usize, usize), String> {
    let mut size: usize = 0;
    let mut shift: u32 = 0;
    loop {
        let b = *data.get(pos).ok_or("truncated delta header varint")?;
        pos += 1;
        size |= ((b & 0x7f) as usize) << shift;
        if (b & 0x80) == 0 {
            return Ok((size, pos));
        }
        shift += 7;
        if shift >= usize::BITS {
            return Err("delta header varint overflow".into());
        }
    }
}

fn read_at(file: &File, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_at(buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        file.seek_read(buf, offset)
    }
}

fn read_at_exact(file: &File, mut offset: u64, mut buf: &mut [u8]) -> io::Result<()> {
    while !buf.is_empty() {
        let n = read_at(file, offset, buf)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected EOF reading packfile",
            ));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

/// Persistent `git cat-file --batch` worker used as a fallback for exotic object layouts.
struct CatFileWorker {
    child: Child,
    stdin: BufWriter<ChildStdin>,
    stdout: BufReader<ChildStdout>,
}

impl CatFileWorker {
    fn spawn(git_common_dir: &Path) -> Result<Self> {
        let mut child = Command::new("git")
            .arg("--git-dir")
            .arg(git_common_dir)
            .arg("cat-file")
            .arg("--batch")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| GitError::GitCommandFailed(format!("failed to spawn git cat-file: {e}")))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| GitError::GitCommandFailed("failed to capture cat-file stdin".into()))?;
        let stdout = child.stdout.take().ok_or_else(|| {
            GitError::GitCommandFailed("failed to capture cat-file stdout".into())
        })?;

        Ok(Self {
            child,
            stdin: BufWriter::new(stdin),
            stdout: BufReader::new(stdout),
        })
    }

    fn fetch_blob(&mut self, blob_id: BlobId) -> Result<Vec<u8>> {
        let hex = blob_id.to_hex();
        writeln!(self.stdin, "{hex}")
            .and_then(|()| self.stdin.flush())
            .map_err(|e| GitError::GitCommandFailed(format!("cat-file write failed: {e}")))?;

        let mut header = String::new();
        let n = self
            .stdout
            .read_line(&mut header)
            .map_err(|e| GitError::GitCommandFailed(format!("cat-file read failed: {e}")))?;
        if n == 0 {
            return Err(GitError::GitCommandFailed(
                "git cat-file closed stdout unexpectedly".into(),
            ));
        }

        let trimmed = header.trim_end_matches(['\r', '\n']);
        let parts: Vec<&str> = trimmed.split(' ').collect();
        if parts.len() == 2 && parts[1] == "missing" {
            return Err(GitError::ObjectNotFound(blob_id));
        }
        if parts.len() != 3 {
            return Err(GitError::GitCommandFailed(format!(
                "unexpected cat-file header: {trimmed:?}"
            )));
        }

        let obj_type = parts[1];
        let size: usize = parts[2].parse().map_err(|_| {
            GitError::GitCommandFailed(format!("invalid cat-file size in header: {trimmed:?}"))
        })?;

        let mut buf = vec![0u8; size];
        self.stdout
            .read_exact(&mut buf)
            .map_err(|e| GitError::GitCommandFailed(format!("cat-file body read failed: {e}")))?;

        // Consume trailing LF written by `git cat-file --batch`.
        let mut lf = [0u8; 1];
        self.stdout
            .read_exact(&mut lf)
            .map_err(|e| GitError::GitCommandFailed(format!("cat-file trailer read failed: {e}")))?;

        if obj_type != "blob" {
            return Err(GitError::InvalidObject {
                blob_id,
                reason: format!("expected blob, git cat-file returned {obj_type:?}"),
            });
        }
        Ok(buf)
    }
}

impl Drop for CatFileWorker {
    fn drop(&mut self) {
        let _ = self.stdin.flush();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
