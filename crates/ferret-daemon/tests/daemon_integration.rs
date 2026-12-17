use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

use ferret_daemon::{
    DaemonClient, DaemonError, DaemonServer, DaemonState, ServerConfig,
};
use ferret_proto::{
    ErrorCode, NotifyRequest, RegisterRequest, SearchEvent, SearchFlags, SearchRequest,
    ShutdownRequest, StatusRequest, SymbolKind, SymbolRequest, PROTOCOL_VERSION,
};

fn git(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .current_dir(dir)
        .args(args)
        .env("GIT_AUTHOR_NAME", "Ferret Daemon Test")
        .env("GIT_AUTHOR_EMAIL", "daemon@ferret.local")
        .env("GIT_COMMITTER_NAME", "Ferret Daemon Test")
        .env("GIT_COMMITTER_EMAIL", "daemon@ferret.local")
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
    fs::create_dir_all(dir).unwrap();
    git(dir, &["init", "-b", "main"]);
    git(dir, &["config", "user.name", "Ferret Daemon Test"]);
    git(dir, &["config", "user.email", "daemon@ferret.local"]);
    git(dir, &["config", "core.autocrlf", "false"]);
}

fn write_file(path: &Path, content: impl AsRef<[u8]>) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, content.as_ref()).unwrap();
}

struct RunningTestDaemon {
    sock: PathBuf,
    state: Arc<DaemonState>,
    handle: Option<thread::JoinHandle<()>>,
    shutdown: ferret_daemon::ShutdownHandle,
}

impl RunningTestDaemon {
    fn start(git_common_dir: &Path, runtime_dir: &Path, cache_dir: &Path) -> Self {
        let sock = runtime_dir.join("ferretd.sock");
        let cfg = ServerConfig {
            socket_path: sock.clone(),
            lock_path: runtime_dir.join("ferretd.lock"),
            pid_path: runtime_dir.join("ferretd.pid"),
            idle_timeout: None,
            max_workers: 16,
        };
        let state = Arc::new(
            DaemonState::open(git_common_dir, sock.clone(), Some(cache_dir.to_path_buf()))
                .expect("DaemonState::open failed"),
        );
        let server = DaemonServer::bind(cfg, Arc::clone(&state)).expect("DaemonServer::bind failed");
        let shutdown = server.shutdown_handle();
        let handle = thread::spawn(move || {
            server.run().expect("DaemonServer::run failed");
        });
        Self {
            sock,
            state,
            handle: Some(handle),
            shutdown,
        }
    }

    fn connect(&self) -> DaemonClient {
        DaemonClient::connect(&self.sock).expect("connect to test daemon")
    }

    fn stop(mut self) {
        self.shutdown.shutdown();
        if let Some(h) = self.handle.take() {
            h.join().expect("join daemon thread");
        }
    }
}

impl Drop for RunningTestDaemon {
    fn drop(&mut self) {
        self.shutdown.shutdown();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn search_match_paths(client: &mut DaemonClient, wt: &Path, pattern: &str) -> BTreeSet<String> {
    let events = client
        .search_collect(SearchRequest {
            worktree_root: wt.display().to_string(),
            pattern: pattern.into(),
            extra_patterns: vec![],
            flags: SearchFlags::default(),
            top_k: None,
        })
        .expect("search failed");
    events
        .into_iter()
        .filter_map(|ev| match ev {
            SearchEvent::MatchLine { path, .. } | SearchEvent::MatchFile { path, .. } => Some(path),
            _ => None,
        })
        .collect()
}

#[test]
fn multi_worktree_registration_shares_blobs_and_persists_warm_cache() {
    let tmp = tempfile::tempdir().unwrap();
    let main_dir = tmp.path().join("repo-main");
    let wt2_dir = tmp.path().join("repo-wt2");
    let wt3_dir = tmp.path().join("repo-wt3");
    let run_dir = tmp.path().join("run");
    let cache_dir = tmp.path().join("cache");
    fs::create_dir_all(&run_dir).unwrap();

    init_repo(&main_dir);
    write_file(&main_dir.join(".gitignore"), "*.log\nignored/\n");
    write_file(
        &main_dir.join("src/core.rs"),
        "pub struct SharedEngine;\nimpl SharedEngine {\n    pub fn compute_token(x: u32) -> u32 {\n        x * 2\n    }\n}\n",
    );
    write_file(
        &main_dir.join("src/main.rs"),
        "mod core;\nfn main() {\n    let v = core::SharedEngine::compute_token(21);\n    println!(\"{v}\");\n}\n",
    );
    for i in 0..20 {
        write_file(
            &main_dir.join(format!("src/mod_{i:02}.rs")),
            format!("pub fn helper_{i}() -> usize {{ {i} }}\n"),
        );
    }
    write_file(&main_dir.join("assets/bin.dat"), b"\x89PNG\x00\x00binary");
    git(&main_dir, &["add", "."]);
    git(&main_dir, &["commit", "-m", "initial"]);

    // Add two linked worktrees sharing the exact same git_common_dir.
    git(
        &main_dir,
        &["worktree", "add", "-b", "branch-wt2", wt2_dir.to_str().unwrap()],
    );
    git(
        &main_dir,
        &["worktree", "add", "-b", "branch-wt3", wt3_dir.to_str().unwrap()],
    );

    // Uncommitted edit in wt3 ONLY before registration.
    write_file(
        &wt3_dir.join("src/mod_00.rs"),
        "pub fn helper_0() -> usize { 9999 }\n// UNIQUE_WT3_MARKER\n",
    );

    let common_git = fs::canonicalize(main_dir.join(".git")).unwrap();
    let daemon = RunningTestDaemon::start(&common_git, &run_dir, &cache_dir);
    let mut client = daemon.connect();

    // 1. Register main worktree: indexes all unique text blobs (20 mods + core.rs + main.rs + .gitignore = 23).
    let reg1 = client
        .register(RegisterRequest {
            worktree_root: main_dir.display().to_string(),
            force_reindex: false,
        })
        .unwrap();
    assert_eq!(reg1.total_files, 23);
    assert_eq!(reg1.newly_indexed_blobs, 23);
    assert_eq!(reg1.reused_blobs, 0);

    // 2. Register wt2 (clean linked worktree): 0 newly indexed blobs, 100% shared!
    let reg2 = client
        .register(RegisterRequest {
            worktree_root: wt2_dir.display().to_string(),
            force_reindex: false,
        })
        .unwrap();
    assert_eq!(reg2.total_files, 23);
    assert_eq!(reg2.newly_indexed_blobs, 0);
    assert_eq!(reg2.reused_blobs, 23);

    // 3. Register wt3 (1 modified file): ONLY 1 new blob indexed, 22 reused!
    let reg3 = client
        .register(RegisterRequest {
            worktree_root: wt3_dir.display().to_string(),
            force_reindex: false,
        })
        .unwrap();
    assert_eq!(reg3.total_files, 23);
    assert_eq!(reg3.newly_indexed_blobs, 1);
    assert_eq!(reg3.reused_blobs, 22);
    assert_eq!(reg3.dirty_files, 1);

    // Search isolation across worktrees sharing one daemon.
    assert!(search_match_paths(&mut client, &main_dir, "UNIQUE_WT3_MARKER").is_empty());
    assert!(search_match_paths(&mut client, &wt2_dir, "UNIQUE_WT3_MARKER").is_empty());
    assert_eq!(
        search_match_paths(&mut client, &wt3_dir, "UNIQUE_WT3_MARKER"),
        BTreeSet::from(["src/mod_00.rs".to_string()])
    );

    // Symbol query across wt1 and wt2 shares Tree-sitter parses via BlobId!
    let sym1 = client
        .symbol(SymbolRequest::new(main_dir.display().to_string(), "compute_token"))
        .unwrap();
    assert_eq!(sym1.defs.len(), 1);
    assert_eq!(sym1.defs[0].path, "src/core.rs");
    assert_eq!(sym1.defs[0].kind, SymbolKind::Method);
    assert!(sym1.defs[0].body.contains("x * 2"));
    assert_eq!(sym1.refs.len(), 1);
    assert_eq!(sym1.refs[0].path, "src/main.rs");
    assert!(sym1.refs[0].is_call);
    let parses_after_wt1 = daemon.state.symbol_index().stats().parse_count;

    let sym2 = client
        .symbol(SymbolRequest::new(wt2_dir.display().to_string(), "compute_token"))
        .unwrap();
    assert_eq!(sym2.defs, sym1.defs);
    assert_eq!(
        daemon.state.symbol_index().stats().parse_count,
        parses_after_wt1,
        "identical blobs across linked worktrees must not re-parse symbols"
    );

    // Status shows all 3 worktrees and exactly 24 unique blobs (23 shared + 1 wt3 edit).
    let status = client.status(StatusRequest::default()).unwrap();
    assert_eq!(status.unique_blobs, 24);
    assert_eq!(status.worktrees.len(), 3);
    assert!(status.total_chunks >= 24);
    assert!(status.index_bytes > 0);
    assert!(status.cached_symbol_blobs >= 2);

    // Clean shutdown persists index + symbol caches to disk.
    let shut = client.shutdown(ShutdownRequest::default()).unwrap();
    assert!(shut.ok);
    daemon.stop();
    assert!(cache_dir.join("index.bin").is_file());
    assert!(cache_dir.join("symbols.v1.json").is_file());

    // Warm restart: Daemon #2 loads persisted segments -> registering main indexes 0 new blobs!
    let run_dir2 = tmp.path().join("run2");
    fs::create_dir_all(&run_dir2).unwrap();
    let daemon2 = RunningTestDaemon::start(&common_git, &run_dir2, &cache_dir);
    let mut client2 = daemon2.connect();
    let reg_warm = client2
        .register(RegisterRequest {
            worktree_root: main_dir.display().to_string(),
            force_reindex: false,
        })
        .unwrap();
    assert_eq!(reg_warm.newly_indexed_blobs, 0);
    assert_eq!(reg_warm.reused_blobs, 23);
    assert_eq!(
        search_match_paths(&mut client2, &main_dir, "SharedEngine"),
        BTreeSet::from(["src/core.rs".to_string(), "src/main.rs".to_string()])
    );
    daemon2.stop();
}

#[test]
fn live_edit_notify_and_watcher_freshness() {
    let tmp = tempfile::tempdir().unwrap();
    let main_dir = tmp.path().join("main");
    let wt2_dir = tmp.path().join("wt2");
    let run_dir = tmp.path().join("run");
    let cache_dir = tmp.path().join("cache");
    fs::create_dir_all(&run_dir).unwrap();

    init_repo(&main_dir);
    write_file(
        &main_dir.join("src/engine.rs"),
        "pub fn alpha_fn() -> i32 {\n    1\n}\n",
    );
    write_file(
        &main_dir.join("src/watched.rs"),
        "pub fn watched_initial() {}\n",
    );
    git(&main_dir, &["add", "."]);
    git(&main_dir, &["commit", "-m", "init"]);
    git(
        &main_dir,
        &["worktree", "add", "-b", "wt2", wt2_dir.to_str().unwrap()],
    );

    let common_git = fs::canonicalize(main_dir.join(".git")).unwrap();
    let daemon = RunningTestDaemon::start(&common_git, &run_dir, &cache_dir);
    let mut client = daemon.connect();

    client
        .register(RegisterRequest {
            worktree_root: main_dir.display().to_string(),
            force_reindex: false,
        })
        .unwrap();
    client
        .register(RegisterRequest {
            worktree_root: wt2_dir.display().to_string(),
            force_reindex: false,
        })
        .unwrap();

    // Let OS watcher settle, then confirm clean fast path.
    thread::sleep(Duration::from_millis(150));
    assert_eq!(
        search_match_paths(&mut client, &wt2_dir, "alpha_fn"),
        BTreeSet::from(["src/engine.rs".to_string()])
    );
    assert!(daemon.state.dirty_tracker().is_clean(&wt2_dir));

    // 1. Live uncommitted edit + new untracked file + explicit NotifyRequest (mix of relative & absolute).
    write_file(
        &wt2_dir.join("src/engine.rs"),
        "pub fn alpha_fn() -> i32 {\n    beta_live_edit()\n}\n",
    );
    let new_file = wt2_dir.join("src/new_helper.rs");
    write_file(
        &new_file,
        "pub fn beta_live_edit() -> i32 {\n    42\n}\n",
    );

    let notify_resp = client
        .notify(NotifyRequest {
            worktree_root: wt2_dir.display().to_string(),
            paths: vec!["src/engine.rs".into(), new_file.display().to_string()],
        })
        .unwrap();
    assert_eq!(notify_resp.accepted_paths, 2);
    assert!(notify_resp.dirty_count >= 2);

    // Immediate search & symbol query on wt2 reflect BOTH changes with 0 sleep!
    assert_eq!(
        search_match_paths(&mut client, &wt2_dir, "beta_live_edit"),
        BTreeSet::from([
            "src/engine.rs".to_string(),
            "src/new_helper.rs".to_string(),
        ])
    );
    let sym = client
        .symbol(SymbolRequest::new(wt2_dir.display().to_string(), "beta_live_edit"))
        .unwrap();
    assert_eq!(sym.defs.len(), 1);
    assert_eq!(sym.defs[0].path, "src/new_helper.rs");
    assert_eq!(sym.refs.len(), 1);
    assert_eq!(sym.refs[0].path, "src/engine.rs");
    assert!(sym.refs[0].is_call);

    // Main worktree is completely unaffected.
    assert!(search_match_paths(&mut client, &main_dir, "beta_live_edit").is_empty());

    // Delete `src/new_helper.rs` + notify -> immediately disappears.
    fs::remove_file(&new_file).unwrap();
    client
        .notify(NotifyRequest {
            worktree_root: wt2_dir.display().to_string(),
            paths: vec!["src/new_helper.rs".into()],
        })
        .unwrap();
    assert_eq!(
        search_match_paths(&mut client, &wt2_dir, "beta_live_edit"),
        BTreeSet::from(["src/engine.rs".to_string()])
    );

    // 2. OS filesystem watcher freshness WITHOUT calling NotifyRequest!
    write_file(
        &wt2_dir.join("src/watched.rs"),
        "pub fn watched_via_os_fsevents_or_inotify() {}\n",
    );
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut saw_watched = false;
    while Instant::now() < deadline {
        if search_match_paths(&mut client, &wt2_dir, "watched_via_os_fsevents_or_inotify")
            .contains("src/watched.rs")
        {
            saw_watched = true;
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }
    assert!(
        saw_watched,
        "expected OS watcher to propagate live edit in wt2 without NotifyRequest"
    );
    assert!(
        search_match_paths(&mut client, &main_dir, "watched_via_os_fsevents_or_inotify").is_empty()
    );

    daemon.stop();
}

#[test]
fn git_checkout_commit_and_reset_detected_immediately() {
    let tmp = tempfile::tempdir().unwrap();
    let main_dir = tmp.path().join("main");
    let wt2_dir = tmp.path().join("wt2");
    let run_dir = tmp.path().join("run");
    let cache_dir = tmp.path().join("cache");
    fs::create_dir_all(&run_dir).unwrap();

    init_repo(&main_dir);
    write_file(&main_dir.join("src/common.rs"), "pub fn on_main_branch() {}\n");
    write_file(&main_dir.join("src/main_only.rs"), "pub const MAIN_ONLY: u32 = 1;\n");
    git(&main_dir, &["add", "."]);
    git(&main_dir, &["commit", "-m", "main commit"]);

    git(&main_dir, &["checkout", "-b", "feature"]);
    write_file(&main_dir.join("src/common.rs"), "pub fn on_feature_branch() {}\n");
    write_file(&main_dir.join("src/feat_only.rs"), "pub fn feature_symbol() -> u32 { 7 }\n");
    git(&main_dir, &["rm", "src/main_only.rs"]);
    git(&main_dir, &["add", "."]);
    git(&main_dir, &["commit", "-m", "feature commit"]);
    git(&main_dir, &["checkout", "main"]);

    git(
        &main_dir,
        &["worktree", "add", "-b", "wt2-branch", wt2_dir.to_str().unwrap(), "main"],
    );

    let common_git = fs::canonicalize(main_dir.join(".git")).unwrap();
    let daemon = RunningTestDaemon::start(&common_git, &run_dir, &cache_dir);
    let mut client = daemon.connect();

    client
        .register(RegisterRequest {
            worktree_root: main_dir.display().to_string(),
            force_reindex: false,
        })
        .unwrap();
    client
        .register(RegisterRequest {
            worktree_root: wt2_dir.display().to_string(),
            force_reindex: false,
        })
        .unwrap();

    assert_eq!(
        search_match_paths(&mut client, &wt2_dir, "on_main_branch"),
        BTreeSet::from(["src/common.rs".to_string()])
    );
    assert!(search_match_paths(&mut client, &wt2_dir, "on_feature_branch").is_empty());

    // Switch wt2 to `feature` and query IMMEDIATELY with 0ms sleep (even if watcher coalesced!).
    git(&wt2_dir, &["checkout", "feature"]);
    assert_eq!(
        search_match_paths(&mut client, &wt2_dir, "on_feature_branch"),
        BTreeSet::from(["src/common.rs".to_string()])
    );
    assert_eq!(
        search_match_paths(&mut client, &wt2_dir, "feature_symbol"),
        BTreeSet::from(["src/feat_only.rs".to_string()])
    );
    assert!(search_match_paths(&mut client, &wt2_dir, "MAIN_ONLY").is_empty());

    // Symbol query also immediately reflects the checked-out branch!
    let sym = client
        .symbol(SymbolRequest::new(wt2_dir.display().to_string(), "feature_symbol"))
        .unwrap();
    assert_eq!(sym.defs.len(), 1);
    assert_eq!(sym.defs[0].path, "src/feat_only.rs");

    // Main worktree still sees `main` branch!
    assert_eq!(
        search_match_paths(&mut client, &main_dir, "MAIN_ONLY"),
        BTreeSet::from(["src/main_only.rs".to_string()])
    );
    assert!(search_match_paths(&mut client, &main_dir, "feature_symbol").is_empty());

    // Commit a new file on wt2, then `git reset --hard HEAD~1` -> immediately detected!
    write_file(&wt2_dir.join("src/ephemeral.rs"), "pub const EPHEMERAL_CONST: u32 = 99;\n");
    git(&wt2_dir, &["add", "src/ephemeral.rs"]);
    git(&wt2_dir, &["commit", "-m", "temp commit"]);
    assert_eq!(
        search_match_paths(&mut client, &wt2_dir, "EPHEMERAL_CONST"),
        BTreeSet::from(["src/ephemeral.rs".to_string()])
    );

    git(&wt2_dir, &["reset", "--hard", "HEAD~1"]);
    assert!(
        search_match_paths(&mut client, &wt2_dir, "EPHEMERAL_CONST").is_empty(),
        "git reset --hard must be detected immediately via .git/index stamp"
    );

    daemon.stop();
}

#[test]
fn eight_concurrent_clients_streaming_topk_and_trigram_prefiltered_symbols() {
    let tmp = tempfile::tempdir().unwrap();
    let main_dir = tmp.path().join("main");
    let wt2_dir = tmp.path().join("wt2");
    let run_dir = tmp.path().join("run");
    let cache_dir = tmp.path().join("cache");
    fs::create_dir_all(&run_dir).unwrap();

    init_repo(&main_dir);
    // Create 150 files (> 128 threshold) so symbol queries exercise trigram prefiltering!
    write_file(
        &main_dir.join("src/target_sym.rs"),
        "pub fn target_dispatch(x: usize) -> usize {\n    x + 100\n}\n",
    );
    for i in 0..150 {
        let body = if i % 25 == 0 {
            format!(
                "pub fn worker_{i}() -> usize {{\n    // SHARED_PATTERN_MATCH\n    crate::target_sym::target_dispatch({i})\n}}\n"
            )
        } else {
            format!("pub fn worker_{i}() -> usize {{ {i} }}\n")
        };
        write_file(&main_dir.join(format!("src/pkg_{:02}/w_{:03}.rs", i / 30, i)), body);
    }
    git(&main_dir, &["add", "."]);
    git(&main_dir, &["commit", "-m", "151 files"]);
    git(
        &main_dir,
        &["worktree", "add", "-b", "wt2", wt2_dir.to_str().unwrap()],
    );

    let common_git = fs::canonicalize(main_dir.join(".git")).unwrap();
    let daemon = RunningTestDaemon::start(&common_git, &run_dir, &cache_dir);

    {
        let mut c = daemon.connect();
        let r1 = c
            .register(RegisterRequest {
                worktree_root: main_dir.display().to_string(),
                force_reindex: false,
            })
            .unwrap();
        assert_eq!(r1.total_files, 151);
        let r2 = c
            .register(RegisterRequest {
                worktree_root: wt2_dir.display().to_string(),
                force_reindex: false,
            })
            .unwrap();
        assert_eq!(r2.newly_indexed_blobs, 0);
        assert_eq!(r2.reused_blobs, 151);
    }

    let n_threads = 8;
    let barrier = Arc::new(Barrier::new(n_threads));
    let mut joins = Vec::new();
    for tid in 0..n_threads {
        let sock = daemon.sock.clone();
        let wt = if tid % 2 == 0 {
            main_dir.clone()
        } else {
            wt2_dir.clone()
        };
        let barrier = Arc::clone(&barrier);
        joins.push(thread::spawn(move || {
            barrier.wait();
            let mut client = DaemonClient::connect(&sock).unwrap();

            for _ in 0..4 {
                // 1. Streaming search (expects 6 files: i = 0, 25, 50, 75, 100, 125).
                let paths = search_match_paths(&mut client, &wt, "SHARED_PATTERN_MATCH");
                assert_eq!(paths.len(), 6);

                // 2. Top-K search with k=3.
                let topk_events = client
                    .search_collect(SearchRequest {
                        worktree_root: wt.display().to_string(),
                        pattern: "SHARED_PATTERN_MATCH".into(),
                        extra_patterns: vec![],
                        flags: SearchFlags {
                            files_with_matches: true,
                            ..Default::default()
                        },
                        top_k: Some(3),
                    })
                    .unwrap();
                let match_files = topk_events
                    .iter()
                    .filter(|e| matches!(e, SearchEvent::MatchFile { .. }))
                    .count();
                assert_eq!(match_files, 3);

                // 3. Trigram-prefiltered symbol query (1 def + 6 call sites).
                let sym = client
                    .symbol(SymbolRequest::new(wt.display().to_string(), "target_dispatch"))
                    .unwrap();
                assert_eq!(sym.total_defs, 1);
                assert_eq!(sym.defs[0].path, "src/target_sym.rs");
                assert_eq!(sym.total_refs, 6);
                assert!(sym.refs.iter().all(|r| r.is_call));
            }
        }));
    }

    for j in joins {
        j.join().expect("client worker panicked");
    }

    // Also verify invalid regex error code through real DaemonState.
    let mut client = daemon.connect();
    let err = client
        .search_collect(SearchRequest {
            worktree_root: main_dir.display().to_string(),
            pattern: "(unclosed".into(),
            extra_patterns: vec![],
            flags: SearchFlags::default(),
            top_k: None,
        })
        .unwrap_err();
    assert!(matches!(
        err,
        DaemonError::Remote {
            code: ErrorCode::InvalidRegex,
            ..
        }
    ));

    daemon.stop();
}

#[test]
fn broken_pipe_early_cancellation_with_real_trigram_index() {
    let tmp = tempfile::tempdir().unwrap();
    let main_dir = tmp.path().join("main");
    let run_dir = tmp.path().join("run");
    let cache_dir = tmp.path().join("cache");
    fs::create_dir_all(&run_dir).unwrap();

    init_repo(&main_dir);
    // 100 files * 100 matching lines = 10,000 matching lines!
    let body: String = (0..100)
        .map(|l| format!("let match_line_{l} = \"FERRET_PIPE_CANCEL_TOKEN\";\n"))
        .collect();
    for i in 0..100 {
        write_file(
            &main_dir.join(format!("src/f_{i:03}.rs")),
            format!("// file {i}\n{body}"),
        );
    }
    git(&main_dir, &["add", "."]);
    git(&main_dir, &["commit", "-m", "100 heavy files"]);

    let common_git = fs::canonicalize(main_dir.join(".git")).unwrap();
    let daemon = RunningTestDaemon::start(&common_git, &run_dir, &cache_dir);

    {
        let mut reg_client = daemon.connect();
        let reg = reg_client
            .register(RegisterRequest {
                worktree_root: main_dir.display().to_string(),
                force_reindex: false,
            })
            .unwrap();
        assert_eq!(reg.total_files, 100);
    }

    // Client stops after 5 MatchLine frames and closes socket (simulating `ferret-rg ... | head -n 5`).
    {
        let mut client = daemon.connect();
        let mut seen = 0usize;
        let matched = client
            .search(
                SearchRequest {
                    worktree_root: main_dir.display().to_string(),
                    pattern: "FERRET_PIPE_CANCEL_TOKEN".into(),
                    extra_patterns: vec![],
                    flags: SearchFlags::default(),
                    top_k: None,
                },
                |ev| {
                    if matches!(ev, SearchEvent::MatchLine { .. }) {
                        seen += 1;
                    }
                    seen < 5
                },
            )
            .unwrap();
        assert!(matched);
        assert_eq!(seen, 5);
    }

    // Daemon must remain alive, responsive, and able to serve subsequent requests cleanly!
    let mut client2 = daemon.connect();
    let (pid, ver) = client2.ping().unwrap();
    assert_eq!(pid, std::process::id());
    assert_eq!(ver, PROTOCOL_VERSION);

    let full_count = client2
        .search_collect(SearchRequest {
            worktree_root: main_dir.display().to_string(),
            pattern: "FERRET_PIPE_CANCEL_TOKEN".into(),
            extra_patterns: vec![],
            flags: SearchFlags {
                files_with_matches: true,
                ..Default::default()
            },
            top_k: None,
        })
        .unwrap()
        .into_iter()
        .filter(|e| matches!(e, SearchEvent::MatchFile { .. }))
        .count();
    assert_eq!(full_count, 100);

    daemon.stop();
}

#[test]
fn ferretd_binary_concurrent_startup_lock_and_end_to_end_lifecycle() {
    let tmp = tempfile::tempdir().unwrap();
    let main_dir = tmp.path().join("repo");
    let sock = tmp.path().join("race.sock");
    let pid_file = tmp.path().join("race.pid");
    let cache_dir = tmp.path().join("cache");

    init_repo(&main_dir);
    write_file(
        &main_dir.join("src/lib.rs"),
        "pub fn ferretd_e2e_probe() -> &'static str {\n    \"ok\"\n}\n",
    );
    git(&main_dir, &["add", "."]);
    git(&main_dir, &["commit", "-m", "init"]);

    let ferretd_bin = env!("CARGO_BIN_EXE_ferretd");

    // Launch 4 concurrent `ferretd` processes racing for the exact same socket/lockfile!
    let mut children = Vec::new();
    for _ in 0..4 {
        let child = Command::new(ferretd_bin)
            .arg("--repo")
            .arg(&main_dir)
            .arg("--socket")
            .arg(&sock)
            .arg("--cache-dir")
            .arg(&cache_dir)
            .arg("--idle-timeout")
            .arg("60s")
            .arg("--register")
            .arg(&main_dir)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("failed to spawn ferretd");
        children.push(child);
    }

    // Wait for the winning ferretd to bind its socket.
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut client = loop {
        if let Ok(c) = DaemonClient::connect(&sock) {
            break c;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for ferretd to bind {}",
            sock.display()
        );
        thread::sleep(Duration::from_millis(15));
    };

    let (daemon_pid, proto) = client.ping().unwrap();
    assert_eq!(proto, PROTOCOL_VERSION);
    assert_eq!(ferret_daemon::read_pid(&pid_file), Some(daemon_pid));

    // Verify search & symbol work end-to-end against the live ferretd binary!
    assert_eq!(
        search_match_paths(&mut client, &main_dir, "ferretd_e2e_probe"),
        BTreeSet::from(["src/lib.rs".to_string()])
    );
    let sym = client
        .symbol(SymbolRequest::new(
            main_dir.display().to_string(),
            "ferretd_e2e_probe",
        ))
        .unwrap();
    assert_eq!(sym.defs.len(), 1);
    assert_eq!(sym.defs[0].path, "src/lib.rs");

    // Shut down the winning daemon cleanly.
    let shut = client.shutdown(ShutdownRequest {
        reason: Some("integration test finished".into()),
    })
    .unwrap();
    assert!(shut.ok);
    drop(client);

    // Every single one of the 4 ferretd processes (1 winner + 3 flock losers) must exit 0 cleanly!
    for mut child in children {
        let status = child.wait().expect("wait on ferretd");
        assert!(
            status.success(),
            "ferretd exited non-zero: {status:?}"
        );
    }

    // Socket and PID files must be cleanly removed after shutdown.
    assert!(!sock.exists());
    assert!(!pid_file.exists());
}

#[test]
fn auto_register_foreign_repo_rejection_and_sigterm_clean_exit() {
    let tmp = tempfile::tempdir().unwrap();
    let repo_a = tmp.path().join("repo-a");
    let wt_a2 = tmp.path().join("repo-a-wt2");
    let repo_b = tmp.path().join("repo-b");
    let sock = tmp.path().join("sigterm.sock");
    let pid_file = tmp.path().join("sigterm.pid");
    let cache_dir = tmp.path().join("cache-sigterm");

    init_repo(&repo_a);
    write_file(&repo_a.join("src/a.rs"), "pub fn auto_reg_fn() -> u32 { 123 }\n");
    git(&repo_a, &["add", "."]);
    git(&repo_a, &["commit", "-m", "init a"]);
    git(
        &repo_a,
        &["worktree", "add", "-b", "a2", wt_a2.to_str().unwrap()],
    );

    init_repo(&repo_b);
    write_file(&repo_b.join("src/b.rs"), "pub fn other_repo_fn() {}\n");
    git(&repo_b, &["add", "."]);
    git(&repo_b, &["commit", "-m", "init b"]);

    let ferretd_bin = env!("CARGO_BIN_EXE_ferretd");
    let mut child = Command::new(ferretd_bin)
        .arg("--repo")
        .arg(&repo_a)
        .arg("--socket")
        .arg(&sock)
        .arg("--cache-dir")
        .arg(&cache_dir)
        .arg("--idle-timeout")
        .arg("0")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn ferretd");

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut client = loop {
        if let Ok(c) = DaemonClient::connect(&sock) {
            break c;
        }
        assert!(Instant::now() < deadline, "timed out waiting for ferretd");
        thread::sleep(Duration::from_millis(15));
    };

    // Querying linked worktree wt_a2 WITHOUT prior RegisterRequest auto-registers it seamlessly!
    assert_eq!(
        search_match_paths(&mut client, &wt_a2, "auto_reg_fn"),
        BTreeSet::from(["src/a.rs".to_string()])
    );
    let sym = client
        .symbol(SymbolRequest::new(wt_a2.display().to_string(), "AUTO_REG_FN"))
        .unwrap();
    assert_eq!(sym.defs.len(), 1);
    assert_eq!(sym.defs[0].name, "auto_reg_fn");

    // Querying an unrelated git repository returns structured ErrorCode::WorktreeNotFound!
    let err = client
        .search_collect(SearchRequest {
            worktree_root: repo_b.display().to_string(),
            pattern: "other_repo_fn".into(),
            extra_patterns: vec![],
            flags: SearchFlags::default(),
            top_k: None,
        })
        .unwrap_err();
    assert!(matches!(
        err,
        DaemonError::Remote {
            code: ErrorCode::WorktreeNotFound,
            ..
        }
    ));

    drop(client);

    // Send SIGTERM to ferretd and verify clean exit 0, socket/pid cleanup, and cache flush!
    let pid = child.id() as libc::pid_t;
    unsafe {
        libc::kill(pid, libc::SIGTERM);
    }
    let status = child.wait().expect("wait on ferretd after SIGTERM");
    assert!(status.success(), "ferretd failed on SIGTERM: {status:?}");
    assert!(!sock.exists());
    assert!(!pid_file.exists());
    assert!(cache_dir.join("index.bin").is_file());
    assert!(cache_dir.join("symbols.v1.json").is_file());
}
