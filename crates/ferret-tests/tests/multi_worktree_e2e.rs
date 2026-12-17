use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Duration;

use ferret_tests::{
    assert_rg_differential, run_git, wait_until, write_repo_file, DiffMode, TestEnv,
};
use tempfile::TempDir;

struct FourWorktreeFixture {
    _root: TempDir,
    wt1: PathBuf,
    wt2: PathBuf,
    wt3: PathBuf,
    wt4: PathBuf,
}

fn create_four_worktree_fixture() -> FourWorktreeFixture {
    let root = tempfile::Builder::new()
        .prefix("frt-wt-")
        .tempdir_in("/tmp")
        .expect("create worktree fixture tempdir");
    let base = fs::canonicalize(root.path()).unwrap();
    let main_repo = base.join("origin");
    fs::create_dir_all(&main_repo).unwrap();

    run_git(&main_repo, &["init"]);
    write_repo_file(&main_repo, ".gitignore", "*.log\ntarget/\n");

    // 30 distinct source files on `main` (unique contents so blob counts are exact).
    for i in 1..=30 {
        write_repo_file(
            &main_repo,
            &format!("src/service_{i:02}.rs"),
            format!(
                "//! Service module {i:02}\n\
                 pub const SERVICE_ID_{i:02}: usize = {i};\n\
                 pub fn run_service_{i:02}() -> &'static str {{\n\
                     // SHARED_TOKEN_{i:02} COMMON_WORKTREE_MARKER\n\
                     \"service-{i:02}-ok\"\n\
                 }}\n"
            ),
        );
    }
    write_repo_file(
        &main_repo,
        "README.md",
        "# Multi-Worktree Repo\nCOMMON_WORKTREE_MARKER in docs.\n",
    );

    run_git(&main_repo, &["add", "-A"]);
    run_git(&main_repo, &["commit", "-m", "Base commit on main"]);

    // Create a divergent `feature-branch` for branch-switch testing in wt3.
    run_git(&main_repo, &["checkout", "-b", "feature-branch"]);
    write_repo_file(
        &main_repo,
        "src/feature_only.rs",
        "pub fn feature_entrypoint() -> &'static str {\n    \"FEATURE_BRANCH_ONLY_TOKEN\"\n}\n",
    );
    write_repo_file(
        &main_repo,
        "src/service_04.rs",
        "//! Modified on feature-branch\n\
         pub fn run_service_04() -> &'static str {\n\
             \"FEATURE_MODIFIED_04_TOKEN COMMON_WORKTREE_MARKER\"\n\
         }\n",
    );
    fs::remove_file(main_repo.join("src/service_05.rs")).unwrap();
    run_git(&main_repo, &["add", "-A"]);
    run_git(&main_repo, &["commit", "-m", "Feature branch changes"]);

    // Return origin to `main` and create 4 linked worktrees via `git worktree add`.
    run_git(&main_repo, &["checkout", "main"]);

    let wt1 = base.join("wt1");
    let wt2 = base.join("wt2");
    let wt3 = base.join("wt3");
    let wt4 = base.join("wt4");

    for (wt, branch) in [
        (&wt1, "wt-branch-1"),
        (&wt2, "wt-branch-2"),
        (&wt3, "wt-branch-3"),
        (&wt4, "wt-branch-4"),
    ] {
        run_git(
            &main_repo,
            &["worktree", "add", "-b", branch, wt.to_str().unwrap(), "main"],
        );
    }

    FourWorktreeFixture {
        _root: root,
        wt1,
        wt2,
        wt3,
        wt4,
    }
}

fn rg_matches_daemon(env: &TestEnv, cwd: &PathBuf, pattern: &str) -> (i32, String) {
    let out = env
        .cmd_ferret_rg_daemon_only()
        .current_dir(cwd)
        .args(["-n", pattern])
        .output()
        .expect("run ferret-rg");
    let code = out.status.code().unwrap_or(-1);
    assert_ne!(
        code,
        99,
        "unexpected bypass to real rg for {pattern:?} in {}: {}",
        cwd.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.stderr.is_empty(),
        "unexpected stderr from ferret-rg: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    (code, String::from_utf8_lossy(&out.stdout).into_owned())
}

#[test]
fn multi_worktree_blob_sharing_freshness_branch_switch_and_concurrency() {
    let fx = create_four_worktree_fixture();
    let mut env = TestEnv::new();

    // -------------------------------------------------------------------------
    // 1. Register worktree #1, then worktrees #2/#3/#4: verify zero duplicate blobs!
    // -------------------------------------------------------------------------
    let reg1 = env.index_worktree(&fx.wt1);
    assert_eq!(reg1.total_files, 32, "30 rust files + README.md + .gitignore");
    assert_eq!(
        reg1.newly_indexed_blobs, reg1.total_files,
        "first worktree should index all unique blobs"
    );
    assert_eq!(reg1.reused_blobs, 0);

    let status1 = env.status(&fx.wt1);
    let daemon_pid = status1.pid;
    let baseline_unique_blobs = status1.unique_blobs;
    assert_eq!(baseline_unique_blobs, reg1.total_files);
    assert_eq!(status1.worktrees.len(), 1);

    for (idx, wt) in [(2, &fx.wt2), (3, &fx.wt3), (4, &fx.wt4)] {
        let reg = env.index_worktree(wt);
        assert_eq!(
            reg.total_files, reg1.total_files,
            "wt#{idx} file count mismatch"
        );
        assert_eq!(
            reg.newly_indexed_blobs, 0,
            "wt#{idx} must reuse 100% of blobs (zero newly indexed blobs!)"
        );
        assert_eq!(
            reg.reused_blobs, reg1.total_files,
            "wt#{idx} must reuse all {} blobs",
            reg1.total_files
        );
    }

    let status_all = env.status(&fx.wt1);
    assert_eq!(status_all.pid, daemon_pid, "all 4 worktrees share one ferretd");
    assert_eq!(
        status_all.unique_blobs, baseline_unique_blobs,
        "ZERO duplicate blob storage across 4 linked worktrees!"
    );
    assert_eq!(
        status_all.worktrees.len(),
        4,
        "expected all 4 linked worktrees registered"
    );
    // Also check `ferret status` from wt4 resolves to the exact same daemon PID.
    assert_eq!(env.status(&fx.wt4).pid, daemon_pid);

    // -------------------------------------------------------------------------
    // 2A. Uncommitted edit in wt2 + explicit `ferret notify` freshness isolation
    // -------------------------------------------------------------------------
    let edited_01 = fs::read_to_string(fx.wt2.join("src/service_01.rs"))
        .unwrap()
        .replace("SHARED_TOKEN_01", "NOTIFY_ONLY_WT2_TOKEN");
    write_repo_file(&fx.wt2, "src/service_01.rs", &edited_01);

    env.notify(&fx.wt2, &["src/service_01.rs"]);

    // Immediately (0 ms sleep!) verify wt2 sees the edit while wt1/wt3/wt4 still see the old version.
    let (c_wt2_new, out_wt2_new) = rg_matches_daemon(&env, &fx.wt2, "NOTIFY_ONLY_WT2_TOKEN");
    assert_eq!(c_wt2_new, 0, "wt2 must immediately see notified edit");
    assert!(out_wt2_new.contains("src/service_01.rs:4:"));

    let (c_wt2_old, _) = rg_matches_daemon(&env, &fx.wt2, "SHARED_TOKEN_01");
    assert_eq!(c_wt2_old, 1, "wt2 must no longer see replaced token");

    for wt in [&fx.wt1, &fx.wt3, &fx.wt4] {
        let (c_new, _) = rg_matches_daemon(&env, wt, "NOTIFY_ONLY_WT2_TOKEN");
        assert_eq!(c_new, 1, "other worktree {} must NOT see wt2 edit", wt.display());
        let (c_old, out_old) = rg_matches_daemon(&env, wt, "SHARED_TOKEN_01");
        assert_eq!(c_old, 0, "other worktree {} must still see old token", wt.display());
        assert!(out_old.contains("src/service_01.rs:4:"));
    }

    // Cross-worktree dedup of identical uncommitted edits: apply the exact same edit in wt4.
    let blobs_after_wt2_edit = env.status(&fx.wt2).unique_blobs;
    assert_eq!(blobs_after_wt2_edit, baseline_unique_blobs + 1);
    write_repo_file(&fx.wt4, "src/service_01.rs", &edited_01);
    env.notify(&fx.wt4, &["src/service_01.rs"]);
    assert_eq!(rg_matches_daemon(&env, &fx.wt4, "NOTIFY_ONLY_WT2_TOKEN").0, 0);
    assert_eq!(
        env.status(&fx.wt4).unique_blobs,
        blobs_after_wt2_edit,
        "identical uncommitted edit in wt4 must deduplicate to the same BlobId!"
    );

    // -------------------------------------------------------------------------
    // 2B. Watcher-based freshness in wt2 (NO `ferret notify`!)
    // -------------------------------------------------------------------------
    let edited_02 = fs::read_to_string(fx.wt2.join("src/service_02.rs"))
        .unwrap()
        .replace("SHARED_TOKEN_02", "WATCHER_LIVE_WT2_TOKEN");
    write_repo_file(&fx.wt2, "src/service_02.rs", edited_02);
    write_repo_file(
        &fx.wt2,
        "src/watcher_created.rs",
        "pub fn created_live() { let _ = \"WATCHER_CREATED_FILE_TOKEN\"; }\n",
    );
    fs::remove_file(fx.wt2.join("src/service_03.rs")).unwrap();

    let watcher_ok = wait_until(Duration::from_secs(5), Duration::from_millis(50), || {
        let saw_edit = rg_matches_daemon(&env, &fx.wt2, "WATCHER_LIVE_WT2_TOKEN").0 == 0;
        let old_gone = rg_matches_daemon(&env, &fx.wt2, "SHARED_TOKEN_02").0 == 1;
        let saw_new = rg_matches_daemon(&env, &fx.wt2, "WATCHER_CREATED_FILE_TOKEN").0 == 0;
        let del_gone = rg_matches_daemon(&env, &fx.wt2, "SHARED_TOKEN_03").0 == 1;
        saw_edit && old_gone && saw_new && del_gone
    });
    assert!(
        watcher_ok,
        "OS filesystem watcher failed to pick up wt2 edit/create/delete within 5s"
    );

    // Verify wt1, wt3, wt4 were completely unaffected by wt2's watcher updates!
    for wt in [&fx.wt1, &fx.wt3, &fx.wt4] {
        assert_eq!(rg_matches_daemon(&env, wt, "WATCHER_LIVE_WT2_TOKEN").0, 1);
        assert_eq!(rg_matches_daemon(&env, wt, "WATCHER_CREATED_FILE_TOKEN").0, 1);
        assert_eq!(rg_matches_daemon(&env, wt, "SHARED_TOKEN_02").0, 0);
        assert_eq!(rg_matches_daemon(&env, wt, "SHARED_TOKEN_03").0, 0);
    }

    // -------------------------------------------------------------------------
    // 3. Branch switch in wt3 (`git checkout feature-branch`) — immediate freshness!
    // -------------------------------------------------------------------------
    run_git(&fx.wt3, &["checkout", "feature-branch"]);

    // Immediately (NO `ferret notify`, NO `ferret index`, NO sleep!) verify wt3 reflects the new branch.
    let (c_feat, out_feat) = rg_matches_daemon(&env, &fx.wt3, "FEATURE_BRANCH_ONLY_TOKEN");
    assert_eq!(c_feat, 0, "wt3 must immediately see feature-branch file after git checkout");
    assert!(out_feat.contains("src/feature_only.rs:2:"));

    let (c_mod, out_mod) = rg_matches_daemon(&env, &fx.wt3, "FEATURE_MODIFIED_04_TOKEN");
    assert_eq!(c_mod, 0, "wt3 must immediately see feature-branch modified file");
    assert!(out_mod.contains("src/service_04.rs:3:"));

    let (c_del, _) = rg_matches_daemon(&env, &fx.wt3, "SHARED_TOKEN_05");
    assert_eq!(c_del, 1, "wt3 must immediately drop file deleted on feature-branch");

    // Differential check against real `rg` across ALL 4 diverged worktrees!
    for wt in [&fx.wt1, &fx.wt2, &fx.wt3, &fx.wt4] {
        assert_rg_differential(
            &env,
            wt,
            &["-n", "COMMON_WORKTREE_MARKER"],
            DiffMode::Standard,
            false,
            None,
        );
        assert_rg_differential(
            &env,
            wt,
            &["-l", "SHARED_TOKEN_|FEATURE_|NOTIFY_|WATCHER_"],
            DiffMode::FilesOnly,
            false,
            None,
        );
    }

    // -------------------------------------------------------------------------
    // 4. Hammer the single shared `ferretd` from 8 concurrent `ferret-rg` processes!
    // -------------------------------------------------------------------------
    let worktrees = vec![
        fx.wt1.clone(),
        fx.wt2.clone(),
        fx.wt3.clone(),
        fx.wt4.clone(),
    ];
    let query_sets: Vec<Vec<&'static str>> = vec![
        vec!["-n", "COMMON_WORKTREE_MARKER"],
        vec!["-l", "pub fn run_service_"],
        vec!["-c", "service"],
        vec!["-n", "-C", "1", "SERVICE_ID_1[0-5]"],
    ];

    // Precompute ground-truth normalized output via real `rg` for every (worktree, query) pair.
    let mut expected: BTreeMap<(usize, usize), (i32, Vec<String>)> = BTreeMap::new();
    for (wt_idx, wt) in worktrees.iter().enumerate() {
        for (q_idx, q_args) in query_sets.iter().enumerate() {
            let out = env
                .cmd_real_rg()
                .current_dir(wt)
                .args(q_args)
                .output()
                .expect("run real rg reference");
            let code = out.status.code().unwrap_or(-1);
            let mut lines: Vec<String> = String::from_utf8_lossy(&out.stdout)
                .lines()
                .map(ToOwned::to_owned)
                .collect();
            lines.sort();
            expected.insert((wt_idx, q_idx), (code, lines));
        }
    }

    let expected = Arc::new(expected);
    let barrier = Arc::new(Barrier::new(8));
    let sock_dir = env.sock_dir.clone();
    let cache_dir = env.cache_dir.clone();
    let ferretd_bin = env.bins.ferretd.clone();
    let ferret_rg_bin = env.bins.ferret_rg.clone();
    let fail_sentinel = env.fail_rg_sentinel.clone();

    let mut handles = Vec::with_capacity(8);
    for worker_id in 0..8usize {
        let barrier = Arc::clone(&barrier);
        let expected = Arc::clone(&expected);
        let worktrees = worktrees.clone();
        let query_sets = query_sets.clone();
        let sock_dir = sock_dir.clone();
        let cache_dir = cache_dir.clone();
        let ferretd_bin = ferretd_bin.clone();
        let ferret_rg_bin = ferret_rg_bin.clone();
        let fail_sentinel = fail_sentinel.clone();

        handles.push(thread::spawn(move || {
            // Synchronize all 8 worker threads so they hit `ferretd` simultaneously.
            barrier.wait();
            for round in 0..query_sets.len() {
                let wt_idx = (worker_id + round) % worktrees.len();
                let q_idx = (worker_id + round) % query_sets.len();
                let wt = &worktrees[wt_idx];
                let q_args = &query_sets[q_idx];

                let out = Command::new(&ferret_rg_bin)
                    .current_dir(wt)
                    .env("FERRET_SOCKET_DIR", &sock_dir)
                    .env("XDG_CACHE_HOME", &cache_dir)
                    .env("FERRET_DAEMON_BIN", &ferretd_bin)
                    .env("FERRET_REAL_RG", &fail_sentinel)
                    .env("FERRET_NO_AUTOSTART", "1")
                    .env("FERRET_TINY_DIR_LIMIT", "0")
                    .env_remove("FERRET_BYPASS")
                    .env_remove("_FERRET_RG_BYPASS_ACTIVE")
                    .args(q_args)
                    .output()
                    .expect("spawn concurrent ferret-rg");

                let code = out.status.code().unwrap_or(-1);
                let stderr = String::from_utf8_lossy(&out.stderr);
                assert_ne!(
                    code, 99,
                    "worker {worker_id} round {round} unexpectedly bypassed to real rg: {stderr}"
                );
                assert!(
                    stderr.is_empty(),
                    "worker {worker_id} round {round} non-empty stderr: {stderr}"
                );

                let mut got_lines: Vec<String> = String::from_utf8_lossy(&out.stdout)
                    .lines()
                    .map(ToOwned::to_owned)
                    .collect();
                got_lines.sort();

                let (exp_code, exp_lines) = expected.get(&(wt_idx, q_idx)).unwrap();
                assert_eq!(
                    code, *exp_code,
                    "worker {worker_id} round {round} exit mismatch on wt{wt_idx} {q_args:?}"
                );
                assert_eq!(
                    &got_lines, exp_lines,
                    "worker {worker_id} round {round} output mismatch on wt{wt_idx} {q_args:?}"
                );
            }
        }));
    }

    for h in handles {
        h.join().expect("concurrent ferret-rg worker panicked");
    }

    // Daemon must still have the exact same PID and be healthy after 32 concurrent queries!
    let final_status = env.status(&fx.wt1);
    assert_eq!(final_status.pid, daemon_pid);
    assert_eq!(final_status.worktrees.len(), 4);

    // -------------------------------------------------------------------------
    // 5. Verify `ferret shim-dir` PATH drop-in (`rg -> ferret-rg`) without recursion
    // -------------------------------------------------------------------------
    let shim_dir = env.sock_dir.parent().unwrap().join("shim");
    let shim_out = env
        .cmd_ferret()
        .args(["shim-dir", "--dir"])
        .arg(&shim_dir)
        .output()
        .expect("run ferret shim-dir");
    assert!(shim_out.status.success());
    let printed_dir = String::from_utf8_lossy(&shim_out.stdout).trim().to_string();
    assert_eq!(PathBuf::from(&printed_dir), shim_dir);
    assert!(shim_dir.join("rg").exists());

    let shim_path_env = format!(
        "{}:{}:/usr/bin:/bin",
        shim_dir.display(),
        env.bins.real_rg.parent().unwrap().display()
    );
    // Daemon-served query through `rg` symlink:
    let mut shim_daemon_cmd = Command::new(shim_dir.join("rg"));
    env.apply_env(&mut shim_daemon_cmd);
    let shim_res = shim_daemon_cmd
        .current_dir(&fx.wt1)
        .env("PATH", &shim_path_env)
        .env("FERRET_REAL_RG", &env.fail_rg_sentinel)
        .env("FERRET_NO_AUTOSTART", "1")
        .args(["-n", "SHARED_TOKEN_06"])
        .output()
        .expect("run shimmed rg via daemon");
    assert_eq!(shim_res.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&shim_res.stdout).contains("src/service_06.rs:4:"));

    // Bypass query (`-v`) through `rg` symlink (resolves real `rg` via PATH without recursion!):
    let mut shim_bypass_cmd = Command::new(shim_dir.join("rg"));
    env.apply_env(&mut shim_bypass_cmd);
    let shim_bypass_res = shim_bypass_cmd
        .current_dir(&fx.wt1)
        .env("PATH", &shim_path_env)
        .env_remove("FERRET_REAL_RG")
        .args(["-v", "nonexistent_line", "README.md"])
        .output()
        .expect("run shimmed rg bypass");
    assert_eq!(shim_bypass_res.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&shim_bypass_res.stdout).contains("Multi-Worktree Repo"));

    // -------------------------------------------------------------------------
    // 6. Warm restart persistence: stop `ferretd`, restart via `ferret index`,
    //    verify cached blobs reload cleanly and queries still match real `rg`!
    // -------------------------------------------------------------------------
    env.stop_daemon(&fx.wt1);
    let stopped = wait_until(Duration::from_secs(5), Duration::from_millis(50), || {
        !env.cmd_ferret()
            .args(["status"])
            .arg(&fx.wt1)
            .output()
            .expect("poll status")
            .status
            .success()
    });
    assert!(stopped, "ferretd did not shut down cleanly after `ferret stop`");

    let reg_warm = env.index_worktree(&fx.wt1);
    assert_eq!(reg_warm.total_files, 32);
    assert_eq!(
        reg_warm.newly_indexed_blobs, 0,
        "warm restart should reload blobs from persisted disk cache (got newly_indexed={})",
        reg_warm.newly_indexed_blobs
    );
    assert_eq!(reg_warm.reused_blobs, 32);
    assert_ne!(
        env.status(&fx.wt1).pid,
        daemon_pid,
        "restarted daemon should have a new PID"
    );
    assert_rg_differential(
        &env,
        &fx.wt1,
        &["-n", "COMMON_WORKTREE_MARKER"],
        DiffMode::Standard,
        false,
        None,
    );
}

#[test]
fn cold_ferret_rg_bypasses_seamlessly_and_warms_daemon_in_background() {
    let fx = create_four_worktree_fixture();
    let mut env = TestEnv::new();
    env.track_repo(&fx.wt1);

    // First query when no daemon is running: must seamlessly return real `rg` output
    // AND kick off background `ferretd` warmup.
    let first = env
        .cmd_ferret_rg_with_bypass()
        .current_dir(&fx.wt1)
        .args(["-n", "SHARED_TOKEN_10"])
        .output()
        .expect("run cold ferret-rg");
    assert_eq!(first.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&first.stdout).contains("src/service_10.rs:4:"));

    // Wait briefly for background warmup daemon to bind and index wt1.
    let warm = wait_until(Duration::from_secs(5), Duration::from_millis(50), || {
        env.cmd_ferret_rg_daemon_only()
            .current_dir(&fx.wt1)
            .args(["-n", "SHARED_TOKEN_10"])
            .output()
            .map(|o| o.status.code() == Some(0))
            .unwrap_or(false)
    });
    assert!(
        warm,
        "background warmup triggered by cold ferret-rg did not become ready within 5s"
    );

    assert_rg_differential(
        &env,
        &fx.wt1,
        &["-n", "SHARED_TOKEN_10"],
        DiffMode::Standard,
        false,
        None,
    );
}
