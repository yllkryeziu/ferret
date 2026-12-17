use std::env;
use std::path::{Component, Path, PathBuf};

use sha1::{Digest, Sha1};

/// Computes a deterministic 16-character lowercase hex identifier for a repository's
/// `git_common_dir`.
///
/// The path is canonicalized via `std::fs::canonicalize` when it exists on disk, falling
/// back to lexical normalization so callers (and unit tests) get deterministic hashes even
/// for virtual paths. Using 16 hex characters (64 bits) keeps Unix domain socket paths
/// well below macOS's 104-byte `sun_path` limit even under long temporary directories.
pub fn repo_hash(git_common_dir: &Path) -> String {
    let normalized = std::fs::canonicalize(git_common_dir).unwrap_or_else(|_| {
        let lex = lexical_normalize(git_common_dir);
        std::fs::canonicalize(&lex).unwrap_or(lex)
    });
    let mut hasher = Sha1::new();
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        hasher.update(normalized.as_os_str().as_bytes());
    }
    #[cfg(not(unix))]
    {
        hasher.update(normalized.to_string_lossy().as_bytes());
    }
    let digest = hasher.finalize();
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(16);
    for &b in &digest[..8] {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Returns the root Ferret cache directory, respecting `XDG_CACHE_HOME` and `HOME`.
pub fn cache_root_dir() -> PathBuf {
    let xdg = env::var("XDG_CACHE_HOME").ok();
    let home = env::var("HOME").ok();
    cache_root_dir_with_env(xdg.as_deref(), home.as_deref())
}

/// Pure, testable variant of [`cache_root_dir`] taking explicit environment values.
pub fn cache_root_dir_with_env(xdg_cache_home: Option<&str>, home: Option<&str>) -> PathBuf {
    if let Some(xdg) = non_empty(xdg_cache_home) {
        return PathBuf::from(xdg).join("ferret");
    }
    if let Some(home) = non_empty(home) {
        return PathBuf::from(home).join(".cache").join("ferret");
    }
    env::temp_dir().join("ferret")
}

/// Returns the directory containing Ferret Unix domain sockets, respecting
/// `FERRET_SOCKET_DIR` -> `XDG_CACHE_HOME` -> `~/.cache/ferret`.
pub fn socket_dir() -> PathBuf {
    let sock_dir = env::var("FERRET_SOCKET_DIR").ok();
    let xdg = env::var("XDG_CACHE_HOME").ok();
    let home = env::var("HOME").ok();
    socket_dir_with_env(sock_dir.as_deref(), xdg.as_deref(), home.as_deref())
}

/// Pure, testable variant of [`socket_dir`] taking explicit environment values.
pub fn socket_dir_with_env(
    ferret_socket_dir: Option<&str>,
    xdg_cache_home: Option<&str>,
    home: Option<&str>,
) -> PathBuf {
    if let Some(dir) = non_empty(ferret_socket_dir) {
        return PathBuf::from(dir);
    }
    cache_root_dir_with_env(xdg_cache_home, home)
}

/// Computes the deterministic Unix domain socket path for a repository's `git_common_dir`:
/// `<socket_dir>/<repo_hash>.sock`.
pub fn socket_path_for_repo(git_common_dir: &Path) -> PathBuf {
    socket_dir().join(format!("{}.sock", repo_hash(git_common_dir)))
}

/// Pure, testable variant of [`socket_path_for_repo`] taking explicit environment values.
pub fn socket_path_for_repo_with_env(
    git_common_dir: &Path,
    ferret_socket_dir: Option<&str>,
    xdg_cache_home: Option<&str>,
    home: Option<&str>,
) -> PathBuf {
    socket_dir_with_env(ferret_socket_dir, xdg_cache_home, home)
        .join(format!("{}.sock", repo_hash(git_common_dir)))
}

/// Computes the startup lockfile path corresponding to `git_common_dir`.
pub fn lock_path_for_repo(git_common_dir: &Path) -> PathBuf {
    socket_dir().join(format!("{}.lock", repo_hash(git_common_dir)))
}

/// Computes the PID file path corresponding to `git_common_dir`.
pub fn pid_path_for_repo(git_common_dir: &Path) -> PathBuf {
    socket_dir().join(format!("{}.pid", repo_hash(git_common_dir)))
}

/// Computes the persistent on-disk cache directory for index segments and symbol caches:
/// `<cache_root_dir>/<repo_hash>/`.
pub fn repo_cache_dir(git_common_dir: &Path) -> PathBuf {
    cache_root_dir().join(repo_hash(git_common_dir))
}

#[inline]
fn non_empty(val: Option<&str>) -> Option<&str> {
    val.map(str::trim).filter(|s| !s.is_empty())
}

fn lexical_normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}
