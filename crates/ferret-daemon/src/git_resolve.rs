use std::fs;
use std::path::{Path, PathBuf};

use crate::error::DaemonError;

/// Resolved Git directories for a worktree or repository path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedGitDirs {
    /// Canonical root directory of the working tree (`None` only if resolved directly from a bare/common `.git` dir).
    pub worktree_root: Option<PathBuf>,
    /// Canonical per-worktree git directory (`.git` or `.git/worktrees/<name>`).
    pub git_dir: PathBuf,
    /// Canonical shared common git directory (identical across all linked worktrees).
    pub git_common_dir: PathBuf,
}

/// Fast pure-filesystem resolution of `{ worktree_root, git_dir, git_common_dir }` for any
/// path inside a git repository, linked git worktree, or `.git` directory itself.
///
/// Spawns zero subprocesses on the hot path.
pub fn resolve_git_dirs(path: &Path) -> Result<ResolvedGitDirs, DaemonError> {
    let start = if path.exists() {
        fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
    } else {
        path.to_path_buf()
    };

    let start_dir = if start.is_file() {
        start
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| start.clone())
    } else {
        start
    };

    // Case 1: Caller passed a `.git` or bare git directory directly.
    if is_git_dir(&start_dir) {
        let git_dir = canonicalize_or_keep(&start_dir);
        let git_common_dir = resolve_common_dir(&git_dir);
        let worktree_root = if git_dir.file_name().and_then(|s| s.to_str()) == Some(".git") {
            git_dir.parent().map(canonicalize_or_keep)
        } else {
            // Check `.git/worktrees/<name>/gitdir` back-pointer if present.
            read_worktree_root_from_gitdir(&git_dir)
        };
        return Ok(ResolvedGitDirs {
            worktree_root,
            git_dir,
            git_common_dir,
        });
    }

    // Case 2: Walk ancestors looking for `.git` directory or `.git` gitdir pointer file.
    for ancestor in start_dir.ancestors() {
        let dot_git = ancestor.join(".git");
        let Ok(meta) = fs::symlink_metadata(&dot_git) else {
            continue;
        };

        if meta.is_dir() {
            let worktree_root = canonicalize_or_keep(ancestor);
            let git_dir = canonicalize_or_keep(&dot_git);
            let git_common_dir = resolve_common_dir(&git_dir);
            return Ok(ResolvedGitDirs {
                worktree_root: Some(worktree_root),
                git_dir,
                git_common_dir,
            });
        }

        if meta.is_file() || meta.file_type().is_symlink() {
            // Symlink to directory vs regular gitfile.
            if let Ok(target_meta) = fs::metadata(&dot_git) {
                if target_meta.is_dir() {
                    let worktree_root = canonicalize_or_keep(ancestor);
                    let git_dir = canonicalize_or_keep(&dot_git);
                    let git_common_dir = resolve_common_dir(&git_dir);
                    return Ok(ResolvedGitDirs {
                        worktree_root: Some(worktree_root),
                        git_dir,
                        git_common_dir,
                    });
                }
            }
            if let Some(git_dir) = parse_gitdir_file(&dot_git, ancestor) {
                let worktree_root = canonicalize_or_keep(ancestor);
                let git_dir = canonicalize_or_keep(&git_dir);
                let git_common_dir = resolve_common_dir(&git_dir);
                return Ok(ResolvedGitDirs {
                    worktree_root: Some(worktree_root),
                    git_dir,
                    git_common_dir,
                });
            }
        }
    }

    Err(DaemonError::NotAGitRepo(path.display().to_string()))
}

fn is_git_dir(dir: &Path) -> bool {
    dir.join("HEAD").is_file()
        && (dir.join("objects").is_dir() || dir.join("commondir").is_file())
}

fn parse_gitdir_file(dot_git_file: &Path, worktree_root: &Path) -> Option<PathBuf> {
    let contents = fs::read_to_string(dot_git_file).ok()?;
    for line in contents.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("gitdir:") {
            let raw = rest.trim();
            if raw.is_empty() {
                return None;
            }
            let p = Path::new(raw);
            return Some(if p.is_absolute() {
                p.to_path_buf()
            } else {
                worktree_root.join(p)
            });
        }
    }
    None
}

fn resolve_common_dir(git_dir: &Path) -> PathBuf {
    let commondir_file = git_dir.join("commondir");
    if let Ok(contents) = fs::read_to_string(&commondir_file) {
        let rel = contents.trim();
        if !rel.is_empty() {
            let p = Path::new(rel);
            let resolved = if p.is_absolute() {
                p.to_path_buf()
            } else {
                git_dir.join(p)
            };
            return canonicalize_or_keep(&resolved);
        }
    }
    git_dir.to_path_buf()
}

fn read_worktree_root_from_gitdir(git_dir: &Path) -> Option<PathBuf> {
    let gitdir_back = git_dir.join("gitdir");
    let contents = fs::read_to_string(gitdir_back).ok()?;
    let raw = contents.trim();
    if raw.is_empty() {
        return None;
    }
    let p = Path::new(raw);
    let dot_git = if p.is_absolute() {
        p.to_path_buf()
    } else {
        git_dir.join(p)
    };
    dot_git.parent().map(canonicalize_or_keep)
}

fn canonicalize_or_keep(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}
