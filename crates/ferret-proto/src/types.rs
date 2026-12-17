use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use serde::de::{self, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha1::{Digest, Sha1};

use crate::error::ProtoError;

/// Current wire protocol version spoken between `ferretd` and clients.
pub const PROTOCOL_VERSION: u32 = 1;

/// Content-addressed 20-byte Git blob SHA-1 identifier (`SHA1("blob <len>\0<bytes>")`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct BlobId(pub [u8; 20]);

impl BlobId {
    /// All-zero sentinel blob ID.
    pub const ZERO: Self = Self([0u8; 20]);

    #[inline]
    pub const fn from_bytes(bytes: [u8; 20]) -> Self {
        Self(bytes)
    }

    #[inline]
    pub const fn as_bytes(&self) -> &[u8; 20] {
        &self.0
    }

    /// Computes the standard Git blob SHA-1 for `content`: `SHA1("blob <len>\0" || content)`.
    pub fn hash_git_blob(content: &[u8]) -> Self {
        let mut hasher = Sha1::new();
        hasher.update(format!("blob {}\0", content.len()).as_bytes());
        hasher.update(content);
        let digest: [u8; 20] = hasher.finalize().into();
        Self(digest)
    }

    /// Formats this `BlobId` as a 40-character lowercase hexadecimal string.
    pub fn to_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(40);
        for &b in &self.0 {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
        out
    }

    /// Parses a 40-character hexadecimal string (case-insensitive) into a `BlobId`.
    pub fn from_hex(s: &str) -> Result<Self, ProtoError> {
        let bytes = s.as_bytes();
        if bytes.len() != 40 {
            return Err(ProtoError::InvalidHex(format!(
                "expected 40 hex chars, got {}",
                bytes.len()
            )));
        }
        let mut out = [0u8; 20];
        for i in 0..20 {
            let hi = decode_nibble(bytes[2 * i])
                .ok_or_else(|| ProtoError::InvalidHex(format!("invalid hex char in {s:?}")))?;
            let lo = decode_nibble(bytes[2 * i + 1])
                .ok_or_else(|| ProtoError::InvalidHex(format!("invalid hex char in {s:?}")))?;
            out[i] = (hi << 4) | lo;
        }
        Ok(Self(out))
    }
}

#[inline]
fn decode_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

impl fmt::Display for BlobId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

impl fmt::Debug for BlobId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BlobId({})", self.to_hex())
    }
}

impl FromStr for BlobId {
    type Err = ProtoError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_hex(s)
    }
}

impl From<[u8; 20]> for BlobId {
    fn from(bytes: [u8; 20]) -> Self {
        Self(bytes)
    }
}

impl AsRef<[u8]> for BlobId {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl Serialize for BlobId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        if serializer.is_human_readable() {
            serializer.serialize_str(&self.to_hex())
        } else {
            serializer.serialize_bytes(&self.0)
        }
    }
}

impl<'de> Deserialize<'de> for BlobId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct BlobIdVisitor;

        impl<'de> Visitor<'de> for BlobIdVisitor {
            type Value = BlobId;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a 40-character hex string or 20 raw bytes")
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                BlobId::from_hex(v).map_err(E::custom)
            }

            fn visit_bytes<E>(self, v: &[u8]) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                let arr: [u8; 20] = v
                    .try_into()
                    .map_err(|_| E::invalid_length(v.len(), &self))?;
                Ok(BlobId(arr))
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: de::SeqAccess<'de>,
            {
                let mut arr = [0u8; 20];
                for (i, slot) in arr.iter_mut().enumerate() {
                    *slot = seq
                        .next_element()?
                        .ok_or_else(|| de::Error::invalid_length(i, &self))?;
                }
                Ok(BlobId(arr))
            }
        }

        if deserializer.is_human_readable() {
            deserializer.deserialize_str(BlobIdVisitor)
        } else {
            deserializer.deserialize_bytes(BlobIdVisitor)
        }
    }
}

/// Canonical identifier for a registered git worktree (its canonical root path).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct WorktreeId(pub String);

impl WorktreeId {
    pub fn new(root: impl Into<String>) -> Self {
        Self(root.into())
    }

    pub fn from_path(path: &Path) -> Self {
        Self(path.to_string_lossy().into_owned())
    }

    #[inline]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    #[inline]
    pub fn as_path(&self) -> &Path {
        Path::new(&self.0)
    }
}

impl fmt::Display for WorktreeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for WorktreeId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl AsRef<Path> for WorktreeId {
    fn as_ref(&self) -> &Path {
        Path::new(&self.0)
    }
}

impl From<String> for WorktreeId {
    fn from(s: String) -> Self {
        Self(s)
    }
}

impl From<&str> for WorktreeId {
    fn from(s: &str) -> Self {
        Self(s.to_owned())
    }
}

impl From<PathBuf> for WorktreeId {
    fn from(p: PathBuf) -> Self {
        Self::from_path(&p)
    }
}

impl From<&Path> for WorktreeId {
    fn from(p: &Path) -> Self {
        Self::from_path(p)
    }
}

/// Structured error codes returned by `ferretd`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCode {
    InvalidRequest,
    InvalidRegex,
    WorktreeNotFound,
    NotAGitRepo,
    IoError,
    Internal,
}

/// Flags controlling search matching, filtering, context, and limits.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SearchFlags {
    pub case_insensitive: bool,
    pub smart_case: bool,
    pub fixed_strings: bool,
    pub word_regexp: bool,
    pub files_with_matches: bool,
    pub count_only: bool,
    pub line_number: bool,
    pub include_hidden: bool,
    pub no_ignore: bool,
    pub globs: Vec<String>,
    pub types: Vec<String>,
    pub types_not: Vec<String>,
    pub before_context: usize,
    pub after_context: usize,
    pub max_count: Option<usize>,
    pub max_files: Option<usize>,
    pub paths: Vec<String>,
}

/// Streaming search query sent to `ferretd`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchRequest {
    pub worktree_root: String,
    pub pattern: String,
    /// Additional patterns passed via repeated `-e/--regexp` flags.
    #[serde(default)]
    pub extra_patterns: Vec<String>,
    #[serde(default)]
    pub flags: SearchFlags,
    /// Optional ranked top-K limit; when `None`, streams all matches in `rg` mode.
    #[serde(default)]
    pub top_k: Option<usize>,
}

/// Streamed event frames returned by `ferretd` in response to `Request::Search`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SearchEvent {
    /// Emitted for `-l` (`files_with_matches`) or `-c` (`count_only`).
    MatchFile {
        path: String,
        #[serde(default)]
        match_count: usize,
    },
    /// A matching line within a file (`line` excludes trailing newline).
    MatchLine {
        path: String,
        line_number: u32,
        line: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        match_ranges: Vec<(usize, usize)>,
    },
    /// A surrounding context line (`-A`, `-B`, `-C`).
    ContextLine {
        path: String,
        line_number: u32,
        line: String,
    },
    /// Search execution summary emitted before `Done`.
    Summary {
        matched_files: usize,
        matched_lines: usize,
        total_matches: usize,
        candidate_files: usize,
        elapsed_us: u64,
        #[serde(default)]
        truncated: bool,
    },
    /// Terminal event indicating the search completed cleanly.
    Done { matched: bool },
    /// Terminal error event (identical JSON shape to `Response::Error`).
    Error { code: ErrorCode, message: String },
}

/// Kind of symbol definition extracted via Tree-sitter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SymbolKind {
    Function,
    Method,
    Struct,
    Class,
    Enum,
    Trait,
    Interface,
    Type,
    Const,
    Macro,
    Module,
    Variable,
}

impl fmt::Display for SymbolKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            SymbolKind::Function => "fn",
            SymbolKind::Method => "method",
            SymbolKind::Struct => "struct",
            SymbolKind::Class => "class",
            SymbolKind::Enum => "enum",
            SymbolKind::Trait => "trait",
            SymbolKind::Interface => "interface",
            SymbolKind::Type => "type",
            SymbolKind::Const => "const",
            SymbolKind::Macro => "macro",
            SymbolKind::Module => "mod",
            SymbolKind::Variable => "var",
        };
        f.write_str(s)
    }
}

impl FromStr for SymbolKind {
    type Err = ProtoError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fn" | "func" | "function" => Ok(SymbolKind::Function),
            "method" => Ok(SymbolKind::Method),
            "struct" => Ok(SymbolKind::Struct),
            "class" => Ok(SymbolKind::Class),
            "enum" => Ok(SymbolKind::Enum),
            "trait" => Ok(SymbolKind::Trait),
            "interface" => Ok(SymbolKind::Interface),
            "type" | "typedef" | "type_alias" => Ok(SymbolKind::Type),
            "const" | "constant" | "static" => Ok(SymbolKind::Const),
            "macro" => Ok(SymbolKind::Macro),
            "mod" | "module" | "namespace" => Ok(SymbolKind::Module),
            "var" | "variable" => Ok(SymbolKind::Variable),
            other => Err(ProtoError::InvalidSymbolKind(other.to_owned())),
        }
    }
}

const fn default_max_defs() -> usize {
    10
}

const fn default_max_call_sites() -> usize {
    50
}

const fn default_body_max_lines() -> usize {
    120
}

/// Tree-sitter symbol & call-site lookup request (`fsym`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymbolRequest {
    pub worktree_root: String,
    pub name: String,
    #[serde(default)]
    pub path_prefix: Option<String>,
    #[serde(default)]
    pub kind_filter: Option<SymbolKind>,
    #[serde(default = "default_max_defs")]
    pub max_defs: usize,
    #[serde(default = "default_max_call_sites")]
    pub max_call_sites: usize,
    #[serde(default = "default_body_max_lines")]
    pub body_max_lines: usize,
}

impl SymbolRequest {
    pub fn new(worktree_root: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            worktree_root: worktree_root.into(),
            name: name.into(),
            path_prefix: None,
            kind_filter: None,
            max_defs: default_max_defs(),
            max_call_sites: default_max_call_sites(),
            body_max_lines: default_body_max_lines(),
        }
    }
}

/// A symbol definition with its full enclosing body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymbolDef {
    pub name: String,
    pub kind: SymbolKind,
    pub path: String,
    /// 1-based inclusive start line.
    pub start_line: u32,
    /// 1-based inclusive end line.
    pub end_line: u32,
    pub signature: String,
    pub body: String,
    #[serde(default)]
    pub truncated_lines: usize,
}

/// A call site or identifier reference to a symbol.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymbolRef {
    pub path: String,
    /// 1-based line number.
    pub line: u32,
    pub is_call: bool,
    pub snippet: String,
}

/// Response returned for `Request::Symbol`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymbolResponse {
    pub query: String,
    pub defs: Vec<SymbolDef>,
    pub refs: Vec<SymbolRef>,
    #[serde(default)]
    pub total_defs: usize,
    #[serde(default)]
    pub total_refs: usize,
    #[serde(default)]
    pub elapsed_us: u64,
}

/// Explicit edit-hook notification pushing modified paths to `ferretd`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NotifyRequest {
    pub worktree_root: String,
    pub paths: Vec<String>,
}

/// Acknowledgement for `Request::Notify`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NotifyResponse {
    pub accepted_paths: usize,
    pub dirty_count: usize,
}

/// Registers (or refreshes) a worktree with the shared repo daemon.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegisterRequest {
    pub worktree_root: String,
    #[serde(default)]
    pub force_reindex: bool,
}

/// Result of registering/indexing a worktree.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegisterResponse {
    pub worktree_id: WorktreeId,
    pub total_files: usize,
    pub newly_indexed_blobs: usize,
    pub reused_blobs: usize,
    pub dirty_files: usize,
    pub elapsed_ms: u64,
}

/// Requests daemon health, index metrics, and registered worktree stats.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatusRequest {
    #[serde(default)]
    pub worktree_root: Option<String>,
}

/// Per-worktree status snapshot inside `StatusResponse`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorktreeStatus {
    pub worktree_id: WorktreeId,
    pub file_count: usize,
    pub dirty_count: usize,
    pub generation: u64,
}

/// Daemon status response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatusResponse {
    pub pid: u32,
    pub protocol_version: u32,
    pub git_common_dir: String,
    pub socket_path: String,
    pub uptime_secs: u64,
    pub unique_blobs: usize,
    pub total_chunks: usize,
    pub index_bytes: u64,
    pub cached_symbol_blobs: usize,
    pub worktrees: Vec<WorktreeStatus>,
}

/// Clean shutdown request sent by `ferret stop`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShutdownRequest {
    #[serde(default)]
    pub reason: Option<String>,
}

/// Acknowledgement for `Request::Shutdown`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShutdownResponse {
    pub ok: bool,
}

/// Top-level client-to-daemon request envelope.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Request {
    Ping,
    Register(RegisterRequest),
    Search(SearchRequest),
    Symbol(SymbolRequest),
    Notify(NotifyRequest),
    Status(StatusRequest),
    Shutdown(ShutdownRequest),
}

/// Top-level daemon-to-client response envelope for non-streaming requests.
///
/// Note: `Request::Search` streams zero or more `SearchEvent` frames directly instead of
/// `Response`, terminating with `SearchEvent::Done` or `SearchEvent::Error`. Because
/// `Response::Error` and `SearchEvent::Error` share the exact same JSON wire schema,
/// error responses remain mutually decodable across both framing modes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Response {
    Pong { pid: u32, protocol_version: u32 },
    Register(RegisterResponse),
    Symbol(SymbolResponse),
    Notify(NotifyResponse),
    Status(StatusResponse),
    Shutdown(ShutdownResponse),
    Error { code: ErrorCode, message: String },
}
