//! Fast native `.git/index` parser (v2/v3/v4), repo & linked-worktree resolver,
//! content-addressed blob loader (loose + native pack/idx + `git cat-file --batch` fallback),
//! working-tree snapshotter, and cross-platform dirty-set watcher.

pub mod error;
pub mod index;
pub mod objects;
pub mod repo;
pub mod snapshot;
pub mod watcher;

pub use error::{GitError, Result};
pub use index::{parse_git_index, parse_git_index_bytes, GitIndex, IndexEntry};
pub use objects::ObjectStore;
pub use repo::{resolve_repo, FileStamp, GitMetaStamp, RepoPaths};
pub use snapshot::{
    diff_worktree_states, is_binary_content, FileMeta, PathDelta, RepoLoader, WorktreeSnapshot,
    WorktreeState, BINARY_CHECK_BYTES,
};
pub use watcher::{DirtySnapshot, DirtyTracker, WorktreeWatcher};

#[cfg(test)]
mod tests {
    use super::*;
    use ferret_proto::BlobId;
    use notify::event::{EventKind, Flag};
    use notify::Event;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    fn git(dir: &Path, args: &[&str]) -> String {
        let out = Command::new("git")
            .current_dir(dir)
            .args(args)
            .env("GIT_AUTHOR_NAME", "Ferret Test")
            .env("GIT_AUTHOR_EMAIL", "test@ferret.local")
            .env("GIT_COMMITTER_NAME", "Ferret Test")
            .env("GIT_COMMITTER_EMAIL", "test@ferret.local")
            .output()
            .expect("failed to execute git");
        assert!(
            out.status.success(),
            "git {:?} failed in {}:\nstdout: {}\nstderr: {}",
            args,
            dir.display(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).to_string()
    }

    fn init_repo(dir: &Path) {
        git(dir, &["init", "-b", "main"]);
        git(dir, &["config", "user.name", "Ferret Test"]);
        git(dir, &["config", "user.email", "test@ferret.local"]);
        // Disable core.autocrlf / global ignores interference if any.
        git(dir, &["config", "core.autocrlf", "false"]);
    }

    fn write(path: &Path, content: impl AsRef<[u8]>) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, content.as_ref()).unwrap();
    }

    #[test]
    fn resolve_normal_repo_and_linked_worktrees() {
        let tmp = tempfile::tempdir().unwrap();
        let main_dir = tmp.path().join("main-repo");
        fs::create_dir_all(&main_dir).unwrap();
        init_repo(&main_dir);

        write(&main_dir.join("src/lib.rs"), "pub fn hi() {}\n");
        git(&main_dir, &["add", "."]);
        git(&main_dir, &["commit", "-m", "initial"]);

        // Resolve from root, subdir, existing file, and non-existent file inside repo.
        let r_root = resolve_repo(&main_dir).unwrap();
        let r_sub = resolve_repo(main_dir.join("src")).unwrap();
        let r_file = resolve_repo(main_dir.join("src/lib.rs")).unwrap();
        let r_missing = resolve_repo(main_dir.join("src/does_not_exist.rs")).unwrap();

        assert_eq!(r_root, r_sub);
        assert_eq!(r_root, r_file);
        assert_eq!(r_root, r_missing);
        assert_eq!(r_root.git_dir, r_root.git_common_dir);
        assert!(!r_root.is_linked_worktree());

        // Add a linked worktree on a new branch.
        let wt2_dir = tmp.path().join("wt2");
        git(
            &main_dir,
            &["worktree", "add", "-b", "feat", wt2_dir.to_str().unwrap()],
        );

        let r_wt2 = resolve_repo(wt2_dir.join("src/lib.rs")).unwrap();
        assert!(r_wt2.is_linked_worktree());
        assert_eq!(r_wt2.worktree_root, fs::canonicalize(&wt2_dir).unwrap());
        assert_eq!(r_wt2.git_common_dir, r_root.git_common_dir);
        assert_ne!(r_wt2.git_dir, r_root.git_dir);
        assert!(r_wt2.git_dir.starts_with(r_root.git_common_dir.join("worktrees")));
        assert!(r_wt2.index_path().is_file());

        // Non-git directory returns NotAGitRepo.
        let non_git = tempfile::tempdir().unwrap();
        assert!(matches!(
            resolve_repo(non_git.path()),
            Err(GitError::NotAGitRepo(_))
        ));
    }

    #[test]
    fn parse_git_index_versions_2_3_and_4_including_deep_v4_varint() {
        let tmp = tempfile::tempdir().unwrap();
        let repo_dir = tmp.path().join("repo");
        fs::create_dir_all(&repo_dir).unwrap();
        init_repo(&repo_dir);

        // Fresh repo has no .git/index yet -> parses cleanly as empty.
        let repo = resolve_repo(&repo_dir).unwrap();
        let empty = parse_git_index(&repo.index_path()).unwrap();
        assert!(empty.entries.is_empty());

        // Create files including shared prefixes and >140-byte paths to force multi-byte v4 strip_len varint!
        let deep_prefix = "deep_directory_level_one/deep_directory_level_two/deep_directory_level_three/deep_directory_level_four/deep_directory_level_five";
        let deep_a = format!("{deep_prefix}/alpha_very_long_filename_to_push_strip_len_past_128_bytes_one.rs");
        let deep_b = format!("{deep_prefix}/beta_sibling.rs");
        let files = [
            ("a.txt", "alpha\n"),
            ("crates/core/src/lib.rs", "pub fn core() {}\n"),
            ("crates/core/src/util.rs", "pub fn util() {}\n"),
            ("crates/cli/src/main.rs", "fn main() {}\n"),
            (deep_a.as_str(), "pub const DEEP_A: usize = 1;\n"),
            (deep_b.as_str(), "pub const DEEP_B: usize = 2;\n"),
            ("z_after_deep.txt", "short path after very long path (strip_len > 128!)\n"),
        ];
        for (rel, content) in &files {
            write(&repo_dir.join(rel), content);
        }
        git(&repo_dir, &["add", "."]);
        git(&repo_dir, &["commit", "-m", "add files"]);

        // Ground truth from `git ls-files --stage`.
        let ls = git(&repo_dir, &["ls-files", "--stage"]);
        let mut expected: Vec<(String, BlobId)> = ls
            .lines()
            .map(|line| {
                let (meta, path) = line.split_once('\t').unwrap();
                let parts: Vec<&str> = meta.split_whitespace().collect();
                (path.to_string(), BlobId::from_hex(parts[1]).unwrap())
            })
            .collect();
        expected.sort_by(|a, b| a.0.cmp(&b.0));

        // Verify v2
        git(&repo_dir, &["update-index", "--index-version", "2"]);
        let idx2 = parse_git_index(&repo.index_path()).unwrap();
        assert_eq!(idx2.version, 2);
        let got2: Vec<(String, BlobId)> = idx2
            .entries
            .iter()
            .map(|e| (e.rel_path.clone(), e.blob_id))
            .collect();
        assert_eq!(got2, expected);

        // Verify v4 (prefix-compressed, including strip_len > 128 between deep_b and z_after_deep.txt!)
        git(&repo_dir, &["update-index", "--index-version", "4"]);
        let idx4 = parse_git_index(&repo.index_path()).unwrap();
        assert_eq!(idx4.version, 4);
        let got4: Vec<(String, BlobId)> = idx4
            .entries
            .iter()
            .map(|e| (e.rel_path.clone(), e.blob_id))
            .collect();
        assert_eq!(got4, expected);
        assert!(deep_b.len() > 128);

        // Verify v3 with extended flags (`git add -N` sets intent-to-add, forcing v3 extended flags).
        write(&repo_dir.join("intent_file.rs"), "// newly added with -N\n");
        git(&repo_dir, &["update-index", "--index-version", "3"]);
        git(&repo_dir, &["add", "-N", "intent_file.rs"]);
        git(&repo_dir, &["update-index", "--skip-worktree", "a.txt"]);
        let idx3 = parse_git_index(&repo.index_path()).unwrap();
        assert_eq!(idx3.version, 3);
        let intent = idx3
            .entries
            .iter()
            .find(|e| e.rel_path == "intent_file.rs")
            .unwrap();
        assert!(intent.is_intent_to_add());
        let skipped = idx3.entries.iter().find(|e| e.rel_path == "a.txt").unwrap();
        assert!(skipped.is_skip_worktree());

        // Error handling on invalid index bytes.
        assert!(matches!(
            parse_git_index_bytes(b"NOPE\x00\x00\x00\x02\x00\x00\x00\x00"),
            Err(GitError::InvalidIndex { .. })
        ));
        assert!(matches!(
            parse_git_index_bytes(b"DIRC\x00\x00\x00\x05\x00\x00\x00\x00"),
            Err(GitError::UnsupportedIndexVersion(5))
        ));
    }

    #[test]
    fn object_store_reads_loose_packed_deltas_and_cat_file_fallback() {
        let tmp = tempfile::tempdir().unwrap();
        let repo_dir = tmp.path().join("repo");
        fs::create_dir_all(&repo_dir).unwrap();
        init_repo(&repo_dir);

        // Create several large similar versions so `git gc --aggressive` produces OFS_DELTA chains.
        let mut versions: Vec<(BlobId, Vec<u8>)> = Vec::new();
        let base_body = "fn line_of_rust_code(x: usize) -> usize { x + 1 }\n".repeat(400);
        for rev in 0..6 {
            let content = format!("// revision {rev}\n{base_body}// footer {rev}\n").into_bytes();
            write(&repo_dir.join("big.rs"), &content);
            git(&repo_dir, &["add", "big.rs"]);
            git(&repo_dir, &["commit", "-m", &format!("rev {rev}")]);
            versions.push((BlobId::hash_git_blob(&content), content));
        }

        let repo = resolve_repo(&repo_dir).unwrap();
        let store = ObjectStore::open(&repo.git_common_dir);

        // Before `git gc`, objects are loose.
        for (id, expected) in &versions {
            assert_eq!(store.read_loose_blob(*id).unwrap().as_ref(), Some(expected));
            assert_eq!(&store.read_blob(*id).unwrap(), expected);
        }

        // Pack everything and prune loose objects!
        git(&repo_dir, &["gc", "--aggressive", "--prune=now"]);

        // Confirm loose objects are gone, and that the EXISTING ObjectStore automatically
        // reloads the newly created packfile and resolves all delta chains natively!
        for (id, expected) in &versions {
            assert!(
                store.read_loose_blob(*id).unwrap().is_none(),
                "expected loose object {id} to be packed after git gc"
            );
            assert_eq!(
                store.read_packed_blob(*id).unwrap().as_ref(),
                Some(expected),
                "native pack/idx reader failed for {id}"
            );
            assert_eq!(&store.read_blob(*id).unwrap(), expected);
        }

        // Also test pooled `git cat-file --batch` worker fallback directly.
        for (id, expected) in &versions {
            assert_eq!(&store.read_blob_via_cat_file(*id).unwrap(), expected);
        }
        let missing = BlobId::hash_git_blob(b"this blob definitely does not exist");
        assert!(matches!(
            store.read_blob_via_cat_file(missing),
            Err(GitError::ObjectNotFound(id)) if id == missing
        ));
    }

    #[test]
    fn worktree_snapshot_edits_gitignore_binary_and_dedup_across_worktrees() {
        let tmp = tempfile::tempdir().unwrap();
        let main_dir = tmp.path().join("main");
        fs::create_dir_all(&main_dir).unwrap();
        init_repo(&main_dir);

        write(
            &main_dir.join(".gitignore"),
            "*.log\nbuild/\n!important.log\n",
        );
        write(&main_dir.join("sub/.gitignore"), "*.tmp\n");
        write(&main_dir.join("src/lib.rs"), "pub fn v1() -> i32 { 1 }\n");
        write(&main_dir.join("src/same.rs"), "const SAME: u32 = 42;\n");
        write(&main_dir.join("assets/logo.bin"), b"\x89PNG\r\n\x1a\n\x00\x00binary");
        git(&main_dir, &["add", "."]);
        git(&main_dir, &["commit", "-m", "initial"]);

        // Also add a repo-local exclude rule in `.git/info/exclude`.
        let main_repo = resolve_repo(&main_dir).unwrap();
        write(&main_repo.info_exclude_path(), "*.local_secret\n");

        // Create a linked worktree wt2.
        let wt2_dir = tmp.path().join("wt2");
        git(
            &main_dir,
            &["worktree", "add", "-b", "wt2-branch", wt2_dir.to_str().unwrap()],
        );

        // Add untracked files (some ignored, some whitelisted, some binary) in wt2.
        write(&wt2_dir.join("notes.txt"), "untracked text\n");
        write(&wt2_dir.join("debug.log"), "ignored by *.log\n");
        write(&wt2_dir.join("important.log"), "whitelisted!\n");
        write(&wt2_dir.join("build/out.rs"), "ignored by build/\n");
        write(&wt2_dir.join("sub/cache.tmp"), "ignored by sub/.gitignore\n");
        write(&wt2_dir.join("sub/keep.rs"), "kept in sub\n");
        write(&wt2_dir.join("token.local_secret"), "ignored by info/exclude\n");
        write(&wt2_dir.join("untracked.dat"), b"hello\x00binary");

        // Apply IDENTICAL uncommitted edits to `src/lib.rs` in BOTH main and wt2!
        // Note: exact same length as original ("pub fn v1() -> i32 { 1 }\n" -> "pub fn v2() -> i32 { 2 }\n")
        // to exercise racy-git same-size detection too!
        let edited_content = b"pub fn v2() -> i32 { 2 }\n";
        write(&main_dir.join("src/lib.rs"), edited_content);
        write(&wt2_dir.join("src/lib.rs"), edited_content);

        // Verify SHA-1 matches real `git hash-object`.
        let git_sha = git(&main_dir, &["hash-object", "src/lib.rs"])
            .trim()
            .to_string();
        let expected_edited_id = BlobId::from_hex(&git_sha).unwrap();

        let loader = RepoLoader::new(&main_dir).unwrap();
        let state1 = loader.load_worktree(&main_dir).unwrap();
        let state2 = loader.load_worktree(&wt2_dir).unwrap();

        // Identical edits across two worktrees produce the exact same BlobId!
        let m1 = state1.get("src/lib.rs").unwrap();
        let m2 = state2.get("src/lib.rs").unwrap();
        assert_eq!(m1.blob_id, expected_edited_id);
        assert_eq!(m2.blob_id, expected_edited_id);
        assert!(m1.is_dirty);
        assert!(m2.is_dirty);
        assert!(!m1.is_untracked);

        // Unmodified shared files share identical BlobId across worktrees.
        assert_eq!(
            state1.get("src/same.rs").unwrap().blob_id,
            state2.get("src/same.rs").unwrap().blob_id
        );
        assert!(!state1.get("src/same.rs").unwrap().is_dirty);

        // Binary files (both tracked and untracked) are skipped cleanly.
        assert!(state1.get("assets/logo.bin").is_none());
        assert!(state2.get("assets/logo.bin").is_none());
        assert!(state2.get("untracked.dat").is_none());

        // Untracked non-ignored files are included; ignored files are excluded (including info/exclude in linked wt2!).
        assert!(state2.get("notes.txt").unwrap().is_untracked);
        assert!(state2.get("important.log").unwrap().is_untracked);
        assert!(state2.get("sub/keep.rs").unwrap().is_untracked);
        assert!(state2.get("debug.log").is_none());
        assert!(state2.get("build/out.rs").is_none());
        assert!(state2.get("sub/cache.tmp").is_none());
        assert!(state2.get("token.local_secret").is_none());

        // `read_blob` returns dirty content for new BlobId, and old committed content for old BlobId!
        assert_eq!(
            loader
                .read_blob(expected_edited_id, Some(&wt2_dir.join("src/lib.rs")))
                .unwrap(),
            edited_content
        );
        let committed_id = BlobId::hash_git_blob(b"pub fn v1() -> i32 { 1 }\n");
        assert_eq!(
            loader.read_blob(committed_id, None).unwrap(),
            b"pub fn v1() -> i32 { 1 }\n"
        );
    }

    #[test]
    fn refresh_paths_incremental_edits_deletes_gitignore_and_branch_switch() {
        let tmp = tempfile::tempdir().unwrap();
        let main_dir = tmp.path().join("main");
        fs::create_dir_all(&main_dir).unwrap();
        init_repo(&main_dir);

        write(&main_dir.join(".gitignore"), "*.log\nignored_dir/\n");
        write(&main_dir.join("a.rs"), "pub fn a() {}\n");
        write(&main_dir.join("b.rs"), "pub fn b() {}\n");
        git(&main_dir, &["add", "."]);
        git(&main_dir, &["commit", "-m", "main commit"]);

        // Create branch `feature` with different files.
        git(&main_dir, &["checkout", "-b", "feature"]);
        write(&main_dir.join("a.rs"), "pub fn a_feature() {}\n");
        write(&main_dir.join("c.rs"), "pub fn c_only_on_feature() {}\n");
        git(&main_dir, &["rm", "b.rs"]);
        git(&main_dir, &["add", "."]);
        git(&main_dir, &["commit", "-m", "feature commit"]);
        git(&main_dir, &["checkout", "main"]);

        // Linked worktree starts on `main` (detached or new branch).
        let wt2_dir = tmp.path().join("wt2");
        git(
            &main_dir,
            &["worktree", "add", "-b", "wt2-main", wt2_dir.to_str().unwrap(), "main"],
        );

        let loader = RepoLoader::new(&main_dir).unwrap();
        let _s1 = loader.load_worktree(&main_dir).unwrap();
        let s2 = loader.load_worktree(&wt2_dir).unwrap();
        assert!(s2.get("b.rs").is_some());
        assert!(s2.get("c.rs").is_none());

        // 1. Incremental edit to `a.rs`, new untracked `d.rs`, ignored `ignored_dir/x.rs`, and binary `bin.dat`.
        write(&wt2_dir.join("a.rs"), "pub fn a_edited() {}\n");
        write(&wt2_dir.join("d.rs"), "pub fn d() {}\n");
        write(&wt2_dir.join("ignored_dir/x.rs"), "should be ignored\n");
        write(&wt2_dir.join("bin.dat"), b"\x00\x01\x02");

        let deltas = loader
            .refresh_paths(
                &wt2_dir,
                &["a.rs", "d.rs", "ignored_dir/x.rs", "bin.dat"],
            )
            .unwrap();
        assert_eq!(deltas.len(), 2, "deltas: {deltas:?}");
        assert!(deltas.iter().any(|d| matches!(d, PathDelta::Upserted { path, old_blob_id: Some(_), .. } if path == "a.rs")));
        assert!(deltas.iter().any(|d| matches!(d, PathDelta::Upserted { path, old_blob_id: None, .. } if path == "d.rs")));

        // 2. Delete `d.rs` and turn `b.rs` into binary -> both produce Removed deltas.
        fs::remove_file(wt2_dir.join("d.rs")).unwrap();
        write(&wt2_dir.join("b.rs"), b"now\x00binary");
        let deltas2 = loader.refresh_paths(&wt2_dir, &["d.rs", "b.rs"]).unwrap();
        assert_eq!(deltas2.len(), 2, "deltas2: {deltas2:?}");
        assert!(deltas2.iter().all(|d| matches!(d, PathDelta::Removed { .. })));

        // Restore working tree in wt2 and switch branch to `feature`!
        git(&wt2_dir, &["checkout", "--", "a.rs", "b.rs"]);
        fs::remove_file(wt2_dir.join("bin.dat")).unwrap();
        git(&wt2_dir, &["checkout", "feature"]);

        // `has_git_state_changed` immediately detects the branch switch in ~2 µs!
        assert!(loader.has_git_state_changed(&wt2_dir).unwrap());
        assert!(!loader.has_git_state_changed(&main_dir).unwrap());

        // `refresh_paths` with empty slice still detects `git_stamp` change and rescans!
        let branch_deltas = loader.refresh_paths::<&str>(&wt2_dir, &[]).unwrap();
        assert!(
            branch_deltas
                .iter()
                .any(|d| matches!(d, PathDelta::Upserted { path, .. } if path == "c.rs")),
            "expected c.rs added on feature branch, got {branch_deltas:?}"
        );
        let after_wt2 = loader.worktree_state(&wt2_dir).unwrap();
        assert!(after_wt2.get("c.rs").is_some());
        assert!(after_wt2.get("b.rs").is_none());
        assert_eq!(
            after_wt2.get("a.rs").unwrap().blob_id,
            BlobId::hash_git_blob(b"pub fn a_feature() {}\n")
        );
        // Main worktree was NOT affected.
        let after_main = loader.worktree_state(&main_dir).unwrap();
        assert!(after_main.get("b.rs").is_some());
        assert!(after_main.get("c.rs").is_none());
    }

    #[test]
    fn dirty_tracker_fast_path_overflow_and_linked_git_dir_routing() {
        let tmp = tempfile::tempdir().unwrap();
        let main_dir = tmp.path().join("main");
        fs::create_dir_all(&main_dir).unwrap();
        init_repo(&main_dir);
        write(&main_dir.join("lib.rs"), "fn main() {}\n");
        git(&main_dir, &["add", "."]);
        git(&main_dir, &["commit", "-m", "init"]);

        let wt2_dir = tmp.path().join("wt2");
        git(
            &main_dir,
            &["worktree", "add", "-b", "b2", wt2_dir.to_str().unwrap()],
        );

        let r_main = resolve_repo(&main_dir).unwrap();
        let r_wt2 = resolve_repo(&wt2_dir).unwrap();

        let tracker = DirtyTracker::new();
        tracker.register_worktree(&r_main);
        tracker.register_worktree(&r_wt2);

        // Zero-cost clean fast path.
        assert!(tracker.is_clean(&r_main.worktree_root));
        assert!(tracker.take_dirty(&r_main.worktree_root).is_empty());
        assert_eq!(tracker.generation(&r_main.worktree_root), 0);

        // Explicit `mark_dirty` (works with uncanonicalized path aliases too, e.g. `/var/...` on macOS).
        let gen1 = tracker.mark_dirty(&wt2_dir, ["src/a.rs", "src/b.rs"]);
        assert_eq!(gen1, 1);
        assert!(!tracker.is_clean(&r_wt2.worktree_root));
        assert!(tracker.is_clean(&r_main.worktree_root));
        assert_eq!(tracker.dirty_count(&r_wt2.worktree_root), 2);

        let peek = tracker.peek_dirty(&r_wt2.worktree_root);
        assert_eq!(peek.paths, vec!["src/a.rs", "src/b.rs"]);
        assert!(!peek.needs_rescan);
        assert!(!tracker.is_clean(&r_wt2.worktree_root));

        let drained = tracker.take_dirty(&r_wt2.worktree_root);
        assert_eq!(drained.paths, vec!["src/a.rs", "src/b.rs"]);
        assert!(tracker.is_clean(&r_wt2.worktree_root));
        assert_eq!(tracker.dirty_count(&r_wt2.worktree_root), 0);

        // Synthetic `.git/worktrees/wt2/HEAD` event routes ONLY to wt2 (not main!) with needs_rescan.
        let head_event = Event::new(EventKind::Modify(notify::event::ModifyKind::Data(
            notify::event::DataChange::Any,
        )))
        .add_path(r_wt2.head_path());
        tracker.handle_notify_event(Ok(head_event));
        assert!(tracker.is_clean(&r_main.worktree_root));
        let wt2_snap = tracker.take_dirty(&r_wt2.worktree_root);
        assert!(wt2_snap.needs_rescan);

        // Noise inside `.git/objects/...` is ignored completely.
        let obj_event = Event::new(EventKind::Create(notify::event::CreateKind::File))
            .add_path(r_main.objects_dir().join("ab/cdef"));
        tracker.handle_notify_event(Ok(obj_event));
        assert!(tracker.is_clean(&r_main.worktree_root));

        // Watcher overflow / rescan flag marks affected worktree for rescan.
        let mut rescan_ev = Event::new(EventKind::Other).add_path(r_main.worktree_root.clone());
        rescan_ev = rescan_ev.set_flag(Flag::Rescan);
        tracker.handle_notify_event(Ok(rescan_ev));
        assert!(tracker.take_dirty(&r_main.worktree_root).needs_rescan);

        // Generic watcher error marks all worktrees for rescan.
        tracker.handle_notify_event(Err(notify::Error::generic("queue overflow")));
        assert!(tracker.take_dirty(&r_main.worktree_root).needs_rescan);
        assert!(tracker.take_dirty(&r_wt2.worktree_root).needs_rescan);
    }

    #[test]
    fn real_fs_watcher_detects_live_edit_in_linked_worktree() {
        let tmp = tempfile::tempdir().unwrap();
        let main_dir = tmp.path().join("main");
        fs::create_dir_all(&main_dir).unwrap();
        init_repo(&main_dir);
        write(&main_dir.join("src/hello.rs"), "pub fn hello() {}\n");
        git(&main_dir, &["add", "."]);
        git(&main_dir, &["commit", "-m", "init"]);

        let wt2_dir = tmp.path().join("wt2");
        git(
            &main_dir,
            &["worktree", "add", "-b", "watch-test", wt2_dir.to_str().unwrap()],
        );

        let r_main = resolve_repo(&main_dir).unwrap();
        let r_wt2 = resolve_repo(&wt2_dir).unwrap();

        let loader = RepoLoader::new(&main_dir).unwrap();
        loader.load_worktree(&main_dir).unwrap();
        loader.load_worktree(&wt2_dir).unwrap();

        let tracker = Arc::new(DirtyTracker::new());
        let mut watcher = WorktreeWatcher::new(Arc::clone(&tracker)).unwrap();
        watcher.watch_worktree(&r_main).unwrap();
        watcher.watch_worktree(&r_wt2).unwrap();
        assert_eq!(watcher.watched_count(), 2);

        // Give OS watcher a short moment to settle, then drain any initial mount/setup events.
        std::thread::sleep(Duration::from_millis(200));
        let _ = tracker.take_dirty(&r_main.worktree_root);
        let _ = tracker.take_dirty(&r_wt2.worktree_root);

        // Perform a live uncommitted edit in wt2 only.
        let edited = b"pub fn hello_updated_live() {}\n";
        write(&wt2_dir.join("src/hello.rs"), edited);

        // Wait for native OS watcher event (FSEvents / inotify).
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut saw_dirty = false;
        let mut collected_paths: Vec<PathBuf> = Vec::new();
        let mut saw_rescan = false;
        while Instant::now() < deadline {
            let snap = tracker.take_dirty(&r_wt2.worktree_root);
            if !snap.is_empty() {
                saw_dirty = true;
                saw_rescan |= snap.needs_rescan;
                for p in snap.paths {
                    collected_paths.push(PathBuf::from(p));
                }
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        }

        assert!(saw_dirty, "expected OS watcher to detect edit in wt2 within 5s");
        assert!(
            tracker.is_clean(&r_main.worktree_root),
            "main worktree should remain clean when only wt2 was edited"
        );

        // Feed watcher output into RepoLoader and verify exact updated BlobId!
        let deltas = if saw_rescan {
            loader.rescan_worktree(&wt2_dir).unwrap().1
        } else {
            loader.refresh_paths(&wt2_dir, &collected_paths).unwrap()
        };
        let expected_id = BlobId::hash_git_blob(edited);
        assert!(
            deltas.iter().any(|d| matches!(
                d,
                PathDelta::Upserted { path, meta, .. }
                if path == "src/hello.rs" && meta.blob_id == expected_id
            )),
            "expected src/hello.rs delta with updated BlobId, got {deltas:?}"
        );

        watcher.unwatch_worktree(&r_wt2.worktree_root).unwrap();
        assert_eq!(watcher.watched_count(), 1);
    }

    #[test]
    fn empty_packed_blob_and_concurrent_pack_reads() {
        let tmp = tempfile::tempdir().unwrap();
        let repo_dir = tmp.path().join("repo");
        fs::create_dir_all(&repo_dir).unwrap();
        init_repo(&repo_dir);

        // Include an empty blob plus several delta-compressed revisions.
        write(&repo_dir.join("empty.txt"), b"");
        let base = "pub const LINE: &str = \"ferret_git_pack_concurrency\";\n".repeat(200);
        let mut expected_blobs = vec![(BlobId::hash_git_blob(b""), Vec::new())];
        for i in 0..8 {
            let content = format!("// v{i}\n{base}// end {i}\n").into_bytes();
            write(&repo_dir.join("file.rs"), &content);
            git(&repo_dir, &["add", "."]);
            git(&repo_dir, &["commit", "-m", &format!("v{i}")]);
            expected_blobs.push((BlobId::hash_git_blob(&content), content));
        }
        git(&repo_dir, &["gc", "--aggressive", "--prune=now"]);

        let loader = Arc::new(RepoLoader::new(&repo_dir).unwrap());
        let expected = Arc::new(expected_blobs);

        std::thread::scope(|s| {
            for _ in 0..8 {
                let loader = Arc::clone(&loader);
                let expected = Arc::clone(&expected);
                s.spawn(move || {
                    for (id, bytes) in expected.iter() {
                        let got = loader.read_blob(*id, None).unwrap();
                        assert_eq!(&got, bytes);
                    }
                });
            }
        });
    }

    #[test]
    fn gitignore_edit_directory_deltas_symlinks_and_revert() {
        let tmp = tempfile::tempdir().unwrap();
        let repo_dir = tmp.path().join("repo");
        fs::create_dir_all(&repo_dir).unwrap();
        init_repo(&repo_dir);

        write(&repo_dir.join(".gitignore"), "*.tmp\n");
        write(&repo_dir.join("tracked.rs"), "pub fn orig() {}\n");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("tracked.rs", repo_dir.join("link.rs")).unwrap();
        }
        git(&repo_dir, &["add", "."]);
        git(&repo_dir, &["commit", "-m", "init"]);

        // Untracked ignored file + untracked symlink.
        write(&repo_dir.join("scratch.tmp"), "initially ignored\n");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("tracked.rs", repo_dir.join("untracked_link.rs")).unwrap();
        }

        let loader = RepoLoader::new(&repo_dir).unwrap();
        let s0 = loader.load_worktree(&repo_dir).unwrap();
        assert!(s0.get("tracked.rs").is_some());
        assert!(s0.get("scratch.tmp").is_none());
        assert!(s0.get("link.rs").is_none());
        assert!(s0.get("untracked_link.rs").is_none());

        // 1. Edit `.gitignore` to stop ignoring `*.tmp` -> `refresh_paths` rescans and discovers `scratch.tmp`.
        write(&repo_dir.join(".gitignore"), "");
        let d_gi = loader.refresh_paths(&repo_dir, &[".gitignore"]).unwrap();
        assert!(d_gi
            .iter()
            .any(|d| matches!(d, PathDelta::Upserted { path, .. } if path == "scratch.tmp")));

        // 2. Directory creation passed as directory path -> discovers children.
        write(&repo_dir.join("newdir/x.rs"), "pub fn x() {}\n");
        write(&repo_dir.join("newdir/sub/y.rs"), "pub fn y() {}\n");
        let d_dir_add = loader.refresh_paths(&repo_dir, &["newdir"]).unwrap();
        assert_eq!(d_dir_add.len(), 2, "got {d_dir_add:?}");
        assert!(loader.worktree_state(&repo_dir).unwrap().get("newdir/sub/y.rs").is_some());

        // 3. Directory deletion passed as directory path -> removes all children.
        fs::remove_dir_all(repo_dir.join("newdir")).unwrap();
        let d_dir_rm = loader.refresh_paths(&repo_dir, &["newdir"]).unwrap();
        assert_eq!(d_dir_rm.len(), 2, "got {d_dir_rm:?}");
        assert!(d_dir_rm.iter().all(|d| matches!(d, PathDelta::Removed { .. })));

        // 4. Delete tracked file, recreate modified, then revert back to original content.
        let orig_id = BlobId::hash_git_blob(b"pub fn orig() {}\n");
        fs::remove_file(repo_dir.join("tracked.rs")).unwrap();
        let d_rm = loader.refresh_paths(&repo_dir, &["tracked.rs"]).unwrap();
        assert!(matches!(
            d_rm.as_slice(),
            [PathDelta::Removed { path, old_blob_id }] if path == "tracked.rs" && *old_blob_id == orig_id
        ));

        write(&repo_dir.join("tracked.rs"), "pub fn changed() {}\n");
        let d_mod = loader.refresh_paths(&repo_dir, &["tracked.rs"]).unwrap();
        assert!(matches!(
            d_mod.as_slice(),
            [PathDelta::Upserted { path, meta, old_blob_id: None }]
            if path == "tracked.rs" && meta.is_dirty && !meta.is_untracked
        ));

        write(&repo_dir.join("tracked.rs"), "pub fn orig() {}\n");
        let d_rev = loader.refresh_paths(&repo_dir, &["tracked.rs"]).unwrap();
        assert!(matches!(
            d_rev.as_slice(),
            [PathDelta::Upserted { path, meta, old_blob_id: Some(_) }]
            if path == "tracked.rs" && meta.blob_id == orig_id && !meta.is_dirty
        ));
    }

    #[test]
    fn parallel_load_large_repo_and_shared_worktree_cache() {
        let tmp = tempfile::tempdir().unwrap();
        let main_dir = tmp.path().join("main");
        fs::create_dir_all(&main_dir).unwrap();
        init_repo(&main_dir);

        // 400 files > PARALLEL_STAT_THRESHOLD (256) to exercise parallel rayon load path.
        for i in 0..400 {
            let p = main_dir.join(format!("pkg_{:02}/mod_{:03}.rs", i / 40, i));
            write(&p, format!("pub fn func_{i}() -> usize {{ {i} }}\n"));
        }
        git(&main_dir, &["add", "."]);
        git(&main_dir, &["commit", "-m", "400 files"]);

        let wt2_dir = tmp.path().join("wt2");
        git(
            &main_dir,
            &["worktree", "add", "-b", "wt2", wt2_dir.to_str().unwrap()],
        );

        let loader = RepoLoader::new(&main_dir).unwrap();
        let s1 = loader.load_worktree(&main_dir).unwrap();
        let s2 = loader.load_worktree(&wt2_dir).unwrap();

        assert_eq!(s1.len(), 400);
        assert_eq!(s2.len(), 400);
        assert_eq!(s1.unique_blob_ids(), s2.unique_blob_ids());
        assert!(!loader.has_git_state_changed(&main_dir).unwrap());
        assert!(!loader.has_git_state_changed(&wt2_dir).unwrap());
    }

    #[test]
    fn send_sync_bounds() {
        fn assert_send<T: Send>() {}
        fn assert_send_sync<T: Send + Sync>() {}

        assert_send_sync::<RepoLoader>();
        assert_send_sync::<ObjectStore>();
        assert_send_sync::<DirtyTracker>();
        assert_send_sync::<WorktreeState>();
        assert_send_sync::<RepoPaths>();
        assert_send::<WorktreeWatcher>();
    }
}
