use std::fs;
use std::path::{Component, Path, PathBuf};

use ferret_proto::WorktreeId;

use crate::error::{GitError, Result};

/// Resolved filesystem paths for a Git working tree (normal repo or linked worktree).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RepoPaths {
    /// Canonical path to the root directory of this working tree.
    pub worktree_root: PathBuf,
    /// Canonical path to this worktree's git directory
    /// (`.git` for normal repos, or `<common>/worktrees/<name>` for linked worktrees).
    pub git_dir: PathBuf,
    /// Canonical path to the shared common git directory (`.git`).
    pub git_common_dir: PathBuf,
}

/// Lightweight stat fingerprint of a file (`index`, `HEAD`, etc.) used to detect
/// git metadata changes in ~2 microseconds without reading file contents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct FileStamp {
    pub exists: bool,
    pub mtime_sec: i64,
    pub mtime_nsec: u32,
    pub size: u64,
    pub ino: u64,
}

impl FileStamp {
    /// Stat `path` and return its [`FileStamp`]. Missing files yield `exists = false`.
    pub fn from_path(path: &Path) -> Self {
        match fs::metadata(path) {
            Ok(meta) => {
                let (mtime_sec, mtime_nsec, size, ino) = extract_stat(&meta);
                Self {
                    exists: true,
                    mtime_sec,
                    mtime_nsec,
                    size,
                    ino,
                }
            }
            Err(_) => Self::default(),
        }
    }
}

/// Combined stat fingerprint of `<git_dir>/index` and `<git_dir>/HEAD`.
///
/// Git atomically replaces `index` and `HEAD` via lockfile-and-rename, so even
/// sub-millisecond `git checkout`, `git reset`, `git add`, `git rm`, or `git stash`
/// operations change `ino`, `mtime`, or `size`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct GitMetaStamp {
    pub index: FileStamp,
    pub head: FileStamp,
}

/// Extract `(mtime_sec, mtime_nsec, size, ino)` from filesystem metadata.
pub(crate) fn extract_stat(meta: &fs::Metadata) -> (i64, u32, u64, u64) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        (
            meta.mtime(),
            meta.mtime_nsec().clamp(0, 999_999_999) as u32,
            meta.len(),
            meta.ino(),
        )
    }
    #[cfg(not(unix))]
    {
        use std::time::UNIX_EPOCH;
        let (sec, nsec) = match meta.modified() {
            Ok(t) => match t.duration_since(UNIX_EPOCH) {
                Ok(d) => (d.as_secs() as i64, d.subsec_nanos()),
                Err(e) => {
                    let d = e.duration();
                    (-(d.as_secs() as i64), d.subsec_nanos())
                }
            },
            Err(_) => (0, 0),
        };
        (sec, nsec, meta.len(), 0)
    }
}

/// Resolve the Git repository and worktree paths containing `path`.
///
/// Pure filesystem walk + `.git` file / `commondir` parsing — never spawns a `git` subprocess.
pub fn resolve_repo(path: impl AsRef<Path>) -> Result<RepoPaths> {
    RepoPaths::resolve(path)
}

impl RepoPaths {
    /// Resolve `{ worktree_root, git_dir, git_common_dir }` for any path inside
    /// a normal Git repository or linked Git worktree.
    pub fn resolve(path: impl AsRef<Path>) -> Result<Self> {
        let input = path.as_ref();
        let abs = if input.is_absolute() {
            input.to_path_buf()
        } else {
            std::env::current_dir()?.join(input)
        };

        // Find the nearest existing ancestor so deleted file paths inside a repo still resolve.
        let existing = find_existing_ancestor(&abs)
            .ok_or_else(|| GitError::NotAGitRepo(input.to_path_buf()))?;
        let canonical = fs::canonicalize(&existing).map_err(|e| GitError::io(&existing, e))?;

        let start_dir = if canonical.is_dir() {
            canonical.as_path()
        } else {
            canonical
                .parent()
                .ok_or_else(|| GitError::NotAGitRepo(input.to_path_buf()))?
        };

        for dir in start_dir.ancestors() {
            let dot_git = dir.join(".git");
            let meta = match fs::metadata(&dot_git) {
                Ok(m) => m,
                Err(_) => continue,
            };

            if meta.is_dir() {
                // Confirm it is a git directory (has HEAD or objects/) to avoid false positives.
                if !dot_git.join("HEAD").exists() && !dot_git.join("objects").is_dir() {
                    continue;
                }
                let worktree_root = fs::canonicalize(dir).map_err(|e| GitError::io(dir, e))?;
                let git_dir = fs::canonicalize(&dot_git).map_err(|e| GitError::io(&dot_git, e))?;
                let git_common_dir = resolve_common_dir(&git_dir)?;
                return Ok(Self {
                    worktree_root,
                    git_dir,
                    git_common_dir,
                });
            }

            if meta.is_file() {
                let git_dir = parse_gitdir_file(&dot_git, dir)?;
                let worktree_root = fs::canonicalize(dir).map_err(|e| GitError::io(dir, e))?;
                let git_common_dir = resolve_common_dir(&git_dir)?;
                return Ok(Self {
                    worktree_root,
                    git_dir,
                    git_common_dir,
                });
            }
        }

        Err(GitError::NotAGitRepo(input.to_path_buf()))
    }

    /// Path to this worktree's `.git/index` (or `<common>/worktrees/<name>/index`).
    #[inline]
    pub fn index_path(&self) -> PathBuf {
        self.git_dir.join("index")
    }

    /// Path to this worktree's `HEAD`.
    #[inline]
    pub fn head_path(&self) -> PathBuf {
        self.git_dir.join("HEAD")
    }

    /// Path to the shared `.git/objects` directory.
    #[inline]
    pub fn objects_dir(&self) -> PathBuf {
        self.git_common_dir.join("objects")
    }

    /// Path to the shared `.git/info/exclude` file.
    #[inline]
    pub fn info_exclude_path(&self) -> PathBuf {
        self.git_common_dir.join("info").join("exclude")
    }

    /// Stable [`WorktreeId`] derived from canonical `worktree_root`.
    #[inline]
    pub fn worktree_id(&self) -> WorktreeId {
        WorktreeId::from_path(&self.worktree_root)
    }

    /// Returns `true` if this is a linked worktree (`git_dir != git_common_dir`).
    #[inline]
    pub fn is_linked_worktree(&self) -> bool {
        self.git_dir != self.git_common_dir
    }

    /// Capture current stat fingerprints of `<git_dir>/index` and `<git_dir>/HEAD`.
    pub fn git_meta_stamp(&self) -> GitMetaStamp {
        GitMetaStamp {
            index: FileStamp::from_path(&self.index_path()),
            head: FileStamp::from_path(&self.head_path()),
        }
    }

    /// Convert an absolute or worktree-relative path into a normalized git-style
    /// `/`-separated relative path inside this worktree.
    ///
    /// Returns `None` if the path escapes `worktree_root`, points to `worktree_root`
    /// itself, or lies inside `.git`.
    pub fn relative_path(&self, path: &Path) -> Option<String> {
        let rel = if path.is_absolute() {
            if let Ok(stripped) = path.strip_prefix(&self.worktree_root) {
                stripped.to_path_buf()
            } else {
                // Handle symlinked ancestors (e.g. /var -> /private/var on macOS),
                // including paths that no longer exist on disk.
                let canonical = canonicalize_best_effort(path)?;
                canonical.strip_prefix(&self.worktree_root).ok()?.to_path_buf()
            }
        } else {
            path.to_path_buf()
        };

        normalize_rel_path(&rel)
    }

    /// Returns `true` if `path` refers to `<git_dir>/index` or `<git_dir>/HEAD`
    /// (or relative `.git/index` / `.git/HEAD`).
    pub fn is_git_state_file(&self, path: &Path) -> bool {
        if path.is_absolute() {
            let candidate = canonicalize_best_effort(path).unwrap_or_else(|| path.to_path_buf());
            if let Ok(rel) = candidate.strip_prefix(&self.git_dir) {
                return matches!(rel.to_str(), Some("index") | Some("HEAD"));
            }
            if let Ok(rel) = candidate.strip_prefix(&self.worktree_root) {
                return matches!(rel.to_str(), Some(".git/index") | Some(".git/HEAD"));
            }
            return false;
        }
        let norm = normalize_rel_path_allow_git(path);
        matches!(norm.as_deref(), Some(".git/index") | Some(".git/HEAD"))
    }
}

/// Normalize a relative path to git-style `/`-separated segments, rejecting `.git` and escapes.
pub(crate) fn normalize_rel_path(rel: &Path) -> Option<String> {
    let norm = normalize_rel_path_allow_git(rel)?;
    if norm == ".git" || norm.starts_with(".git/") {
        return None;
    }
    Some(norm)
}

fn normalize_rel_path_allow_git(rel: &Path) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(s) => {
                let s = s.to_str()?;
                if !s.is_empty() {
                    parts.push(s.to_string());
                }
            }
            Component::ParentDir => {
                parts.pop()?;
            }
            Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    if parts.is_empty() {
        return None;
    }
    Some(parts.join("/"))
}

/// Canonicalize `path`, or if it doesn't exist (e.g., deleted file), canonicalize
/// its deepest existing ancestor and re-attach the remaining tail components.
pub(crate) fn canonicalize_best_effort(path: &Path) -> Option<PathBuf> {
    if let Ok(c) = fs::canonicalize(path) {
        return Some(c);
    }
    let mut tail = Vec::new();
    let mut cur = path;
    while !cur.exists() {
        let name = cur.file_name()?;
        tail.push(name.to_os_string());
        cur = cur.parent()?;
    }
    let mut base = fs::canonicalize(cur).ok()?;
    for part in tail.into_iter().rev() {
        base.push(part);
    }
    Some(base)
}

fn find_existing_ancestor(path: &Path) -> Option<PathBuf> {
    let mut cur = Some(path);
    while let Some(p) = cur {
        if p.exists() {
            return Some(p.to_path_buf());
        }
        cur = p.parent();
    }
    None
}

fn parse_gitdir_file(dot_git: &Path, worktree_dir: &Path) -> Result<PathBuf> {
    let content = fs::read_to_string(dot_git).map_err(|e| GitError::io(dot_git, e))?;
    let line = content
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .ok_or_else(|| GitError::InvalidGitFile {
            path: dot_git.to_path_buf(),
            reason: "empty .git file".into(),
        })?;

    let raw = line
        .strip_prefix("gitdir:")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| GitError::InvalidGitFile {
            path: dot_git.to_path_buf(),
            reason: format!("expected 'gitdir: <path>', got {line:?}"),
        })?;

    let raw_path = PathBuf::from(raw);
    let resolved = if raw_path.is_absolute() {
        raw_path
    } else {
        worktree_dir.join(raw_path)
    };

    fs::canonicalize(&resolved).map_err(|e| GitError::InvalidGitFile {
        path: dot_git.to_path_buf(),
        reason: format!("gitdir target {} could not be resolved: {e}", resolved.display()),
    })
}

fn resolve_common_dir(git_dir: &Path) -> Result<PathBuf> {
    let commondir_file = git_dir.join("commondir");
    if !commondir_file.is_file() {
        return Ok(git_dir.to_path_buf());
    }
    let content = fs::read_to_string(&commondir_file).map_err(|e| GitError::io(&commondir_file, e))?;
    let trimmed = content.trim();
    if trimmed.is_empty() {
        return Err(GitError::InvalidGitFile {
            path: commondir_file,
            reason: "empty commondir file".into(),
        });
    }
    let raw = PathBuf::from(trimmed);
    let resolved = if raw.is_absolute() {
        raw
    } else {
        git_dir.join(raw)
    };
    fs::canonicalize(&resolved).map_err(|e| GitError::io(&resolved, e))
}
