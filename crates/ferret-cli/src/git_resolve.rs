use std::fs;
use std::path::{Component, Path, PathBuf};

/// Resolved repository and worktree directories for a path inside a git repository
/// or linked git worktree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepoLocation {
    /// Canonical path to the working tree root (parent of `.git`).
    pub worktree_root: PathBuf,
    /// Canonical path to this worktree's git directory (`.git` or `.git/worktrees/<name>`).
    pub git_dir: PathBuf,
    /// Canonical path to the shared common git directory (`.git`), identical across all
    /// linked worktrees of the same repository.
    pub git_common_dir: PathBuf,
}

impl RepoLocation {
    /// Returns `worktree_root` as a UTF-8 string (lossy only for non-UTF-8 OS paths).
    pub fn worktree_root_string(&self) -> String {
        self.worktree_root.to_string_lossy().into_owned()
    }

    /// Returns `git_common_dir` as a UTF-8 string.
    pub fn git_common_dir_string(&self) -> String {
        self.git_common_dir.to_string_lossy().into_owned()
    }
}

/// Pure-filesystem git repository and linked-worktree resolver.
///
/// Walks upward from `start` looking for `.git` (directory or `gitdir:` pointer file)
/// and resolves `commondir` without spawning any `git` subprocess.
pub fn resolve_repo(start: &Path) -> Option<RepoLocation> {
    let abs = make_absolute(start)?;
    let canon = canonicalize_best_effort(&abs);

    // If `canon` is an existing regular file (or doesn't exist), start walking from its
    // nearest existing directory ancestor.
    let mut cur = if canon.is_dir() {
        canon
    } else {
        let mut parent = canon.parent()?;
        while !parent.exists() {
            parent = parent.parent()?;
        }
        if parent.is_dir() {
            parent.to_path_buf()
        } else {
            return None;
        }
    };

    loop {
        let dot_git = cur.join(".git");
        if let Ok(meta) = fs::symlink_metadata(&dot_git) {
            if meta.is_dir() {
                let worktree_root = fs::canonicalize(&cur).unwrap_or_else(|_| cur.clone());
                let git_dir = fs::canonicalize(&dot_git).unwrap_or(dot_git);
                let git_common_dir = resolve_common_dir(&git_dir);
                return Some(RepoLocation {
                    worktree_root,
                    git_dir,
                    git_common_dir,
                });
            } else if meta.is_file() {
                if let Some(git_dir) = parse_gitdir_file(&cur, &dot_git) {
                    let worktree_root = fs::canonicalize(&cur).unwrap_or_else(|_| cur.clone());
                    let git_common_dir = resolve_common_dir(&git_dir);
                    return Some(RepoLocation {
                        worktree_root,
                        git_dir,
                        git_common_dir,
                    });
                }
            } else if meta.file_type().is_symlink() {
                // Symlinked `.git`: inspect target via `metadata`.
                if let Ok(target_meta) = fs::metadata(&dot_git) {
                    if target_meta.is_dir() {
                        let worktree_root = fs::canonicalize(&cur).unwrap_or_else(|_| cur.clone());
                        let git_dir = fs::canonicalize(&dot_git).unwrap_or(dot_git);
                        let git_common_dir = resolve_common_dir(&git_dir);
                        return Some(RepoLocation {
                            worktree_root,
                            git_dir,
                            git_common_dir,
                        });
                    } else if target_meta.is_file() {
                        if let Some(git_dir) = parse_gitdir_file(&cur, &dot_git) {
                            let worktree_root =
                                fs::canonicalize(&cur).unwrap_or_else(|_| cur.clone());
                            let git_common_dir = resolve_common_dir(&git_dir);
                            return Some(RepoLocation {
                                worktree_root,
                                git_dir,
                                git_common_dir,
                            });
                        }
                    }
                }
            }
        }

        if !cur.pop() {
            return None;
        }
    }
}

fn parse_gitdir_file(worktree_dir: &Path, dot_git_file: &Path) -> Option<PathBuf> {
    let content = fs::read_to_string(dot_git_file).ok()?;
    let first_line = content.lines().next()?.trim();
    let rest = first_line.strip_prefix("gitdir:")?.trim();
    if rest.is_empty() {
        return None;
    }
    let raw = Path::new(rest);
    let joined = if raw.is_absolute() {
        raw.to_path_buf()
    } else {
        worktree_dir.join(raw)
    };
    Some(fs::canonicalize(&joined).unwrap_or_else(|_| lexical_normalize(&joined)))
}

fn resolve_common_dir(git_dir: &Path) -> PathBuf {
    let commondir_path = git_dir.join("commondir");
    if let Ok(raw) = fs::read_to_string(&commondir_path) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let p = Path::new(trimmed);
            let joined = if p.is_absolute() {
                p.to_path_buf()
            } else {
                git_dir.join(p)
            };
            return fs::canonicalize(&joined).unwrap_or_else(|_| lexical_normalize(&joined));
        }
    }
    git_dir.to_path_buf()
}

/// Converts `path` into a canonical path if it exists, or canonicalizes its deepest existing
/// ancestor and re-appends the remaining lexical components (so deleted files still resolve
/// cleanly against a canonical `worktree_root`).
pub fn canonicalize_best_effort(path: &Path) -> PathBuf {
    if let Ok(canon) = fs::canonicalize(path) {
        return canon;
    }
    let normalized = lexical_normalize(path);
    if let Ok(canon) = fs::canonicalize(&normalized) {
        return canon;
    }

    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut cur = normalized.as_path();
    while let Some(name) = cur.file_name() {
        tail.push(name.to_os_string());
        match cur.parent() {
            Some(parent) => {
                cur = parent;
                if let Ok(mut base) = fs::canonicalize(cur) {
                    for seg in tail.into_iter().rev() {
                        base.push(seg);
                    }
                    return base;
                }
            }
            None => break,
        }
    }
    normalized
}

/// Resolves `path` against the current working directory if relative.
pub fn make_absolute(path: &Path) -> Option<PathBuf> {
    if path.is_absolute() {
        Some(path.to_path_buf())
    } else {
        std::env::current_dir().ok().map(|cwd| cwd.join(path))
    }
}

/// Computes the forward-slash-separated path of `target` relative to `worktree_root`.
///
/// Returns `Some("")` if `target == worktree_root`, and `None` if `target` lies outside
/// `worktree_root`.
pub fn repo_relative_path(worktree_root: &Path, target: &Path) -> Option<String> {
    let root = canonicalize_best_effort(worktree_root);
    let abs_target = if target.is_absolute() {
        canonicalize_best_effort(target)
    } else {
        canonicalize_best_effort(&root.join(target))
    };
    let rel = abs_target.strip_prefix(&root).ok()?;
    let mut parts = Vec::new();
    for comp in rel.components() {
        if let Component::Normal(s) = comp {
            parts.push(s.to_string_lossy().into_owned());
        }
    }
    Some(parts.join("/"))
}

/// Lexically normalizes `.` and `..` components without touching the filesystem.
pub fn lexical_normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(comp.as_os_str());
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn resolve_normal_repo_and_linked_worktree() {
        let tmp = tempfile::tempdir().unwrap();
        let main_wt = tmp.path().join("main-repo");
        fs::create_dir_all(main_wt.join("src/nested")).unwrap();
        fs::write(main_wt.join("src/nested/lib.rs"), "pub fn hi() {}\n").unwrap();

        let status = Command::new("git")
            .args(["init", "-q"])
            .current_dir(&main_wt)
            .status()
            .unwrap();
        assert!(status.success());

        // Commit so we can create a linked worktree
        let ok = Command::new("git")
            .args([
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.com",
                "add",
                ".",
            ])
            .current_dir(&main_wt)
            .status()
            .unwrap()
            .success();
        assert!(ok);
        let ok = Command::new("git")
            .args([
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.com",
                "commit",
                "-q",
                "-m",
                "init",
            ])
            .current_dir(&main_wt)
            .status()
            .unwrap()
            .success();
        assert!(ok);

        let wt2 = tmp.path().join("linked-wt2");
        let ok = Command::new("git")
            .args([
                "worktree",
                "add",
                "-q",
                "-b",
                "feat",
                wt2.to_str().unwrap(),
            ])
            .current_dir(&main_wt)
            .status()
            .unwrap()
            .success();
        assert!(ok);

        let loc_main = resolve_repo(&main_wt.join("src/nested/lib.rs")).unwrap();
        let loc_wt2 = resolve_repo(&wt2.join("src/nested")).unwrap();

        assert_eq!(loc_main.worktree_root, fs::canonicalize(&main_wt).unwrap());
        assert_eq!(loc_wt2.worktree_root, fs::canonicalize(&wt2).unwrap());
        assert_ne!(loc_main.worktree_root, loc_wt2.worktree_root);
        // Both worktrees share the exact same git_common_dir!
        assert_eq!(loc_main.git_common_dir, loc_wt2.git_common_dir);
        assert_eq!(
            ferret_proto::socket_path_for_repo(&loc_main.git_common_dir),
            ferret_proto::socket_path_for_repo(&loc_wt2.git_common_dir)
        );

        // Deleted file inside repo still resolves cleanly via ancestor
        let deleted = wt2.join("src/nested/deleted_file.rs");
        let loc_del = resolve_repo(&deleted).unwrap();
        assert_eq!(loc_del.worktree_root, loc_wt2.worktree_root);
        assert_eq!(
            repo_relative_path(&loc_del.worktree_root, &deleted).as_deref(),
            Some("src/nested/deleted_file.rs")
        );
    }

    #[test]
    fn resolve_non_git_dir_returns_none() {
        let tmp = tempfile::tempdir().unwrap();
        // Ensure temp dir itself isn't accidentally inside a git repo
        let isolated = tmp.path().join("plain");
        fs::create_dir_all(&isolated).unwrap();
        // If /tmp isn't a git repo (normal on macOS/Linux), resolve_repo returns None
        let loc = resolve_repo(&isolated);
        assert!(loc.is_none(), "expected None outside git repo, got {loc:?}");
    }
}
