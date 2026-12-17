pub mod client;
pub mod error;
pub mod git_resolve;
pub mod lock;
pub mod server;
pub mod state;

pub use client::{
    ensure_daemon, ensure_daemon_with_options, find_ferretd_binary, resolve_repo,
    spawn_daemon_detached, DaemonClient,
};
pub use error::DaemonError;
pub use git_resolve::{resolve_git_dirs, ResolvedGitDirs};
pub use lock::{is_pid_alive, read_pid, DaemonLock};
pub use server::{
    default_max_workers, ignore_sigpipe_once, install_termination_signals, DaemonServer,
    RequestHandler, SearchSink, ServerConfig, ShutdownHandle, SignalGuard,
};
pub use state::DaemonState;

use std::time::Duration;

/// Parses an idle timeout string like `"1800"`, `"1800s"`, `"30m"`, `"1h"`, or `"0"` (disabled).
/// Returns `Ok(None)` when disabled (`0`), or `Ok(Some(Duration))`.
pub fn parse_idle_timeout(raw: &str) -> Result<Option<Duration>, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err("idle timeout cannot be empty".into());
    }
    let (num_part, multiplier) = if let Some(n) = s.strip_suffix("ms") {
        let ms: u64 = n
            .parse()
            .map_err(|_| format!("invalid idle timeout: {raw:?}"))?;
        return Ok(if ms == 0 {
            None
        } else {
            Some(Duration::from_millis(ms))
        });
    } else if let Some(n) = s.strip_suffix('s') {
        (n, 1u64)
    } else if let Some(n) = s.strip_suffix('m') {
        (n, 60u64)
    } else if let Some(n) = s.strip_suffix('h') {
        (n, 3600u64)
    } else {
        (s, 1u64)
    };

    let val: u64 = num_part
        .parse()
        .map_err(|_| format!("invalid idle timeout: {raw:?}"))?;
    if val == 0 {
        return Ok(None);
    }
    let secs = val
        .checked_mul(multiplier)
        .ok_or_else(|| format!("idle timeout overflow: {raw:?}"))?;
    Ok(Some(Duration::from_secs(secs)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::net::UnixStream;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};
    use std::thread;
    use std::time::Duration;

    use ferret_proto::{
        NotifyRequest, NotifyResponse, RegisterRequest, RegisterResponse, SearchEvent,
        SearchFlags, SearchRequest, ShutdownRequest, StatusRequest, StatusResponse, SymbolRequest,
        SymbolResponse, WorktreeId, PROTOCOL_VERSION,
    };

    struct MockHandler {
        search_events_to_emit: usize,
        emitted_before_cancel: Arc<AtomicUsize>,
        saw_cancel: Arc<AtomicBool>,
        shutdown_called: Arc<AtomicBool>,
        search_delay: Duration,
    }

    impl Default for MockHandler {
        fn default() -> Self {
            Self {
                search_events_to_emit: 5,
                emitted_before_cancel: Arc::new(AtomicUsize::new(0)),
                saw_cancel: Arc::new(AtomicBool::new(false)),
                shutdown_called: Arc::new(AtomicBool::new(false)),
                search_delay: Duration::ZERO,
            }
        }
    }

    impl RequestHandler for MockHandler {
        fn register(&self, req: RegisterRequest) -> Result<RegisterResponse, DaemonError> {
            Ok(RegisterResponse {
                worktree_id: WorktreeId::new(req.worktree_root),
                total_files: 10,
                newly_indexed_blobs: 10,
                reused_blobs: 0,
                dirty_files: 0,
                elapsed_ms: 1,
            })
        }

        fn search(&self, req: SearchRequest, sink: &mut dyn SearchSink) -> Result<(), DaemonError> {
            if req.pattern == "[invalid" {
                return Err(DaemonError::InvalidRegex("unclosed bracket".into()));
            }
            for i in 0..self.search_events_to_emit {
                if sink.is_cancelled() {
                    self.saw_cancel.store(true, Ordering::SeqCst);
                    return Ok(());
                }
                if !self.search_delay.is_zero() {
                    thread::sleep(self.search_delay);
                }
                let ok = sink.emit(SearchEvent::MatchLine {
                    path: format!("src/file_{i}.rs"),
                    line_number: (i + 1) as u32,
                    line: format!("match for {} #{i}", req.pattern),
                    match_ranges: vec![(0, 5)],
                });
                if !ok {
                    self.saw_cancel.store(true, Ordering::SeqCst);
                    return Ok(());
                }
                self.emitted_before_cancel.fetch_add(1, Ordering::SeqCst);
            }
            sink.emit(SearchEvent::Summary {
                matched_files: self.search_events_to_emit,
                matched_lines: self.search_events_to_emit,
                total_matches: self.search_events_to_emit,
                candidate_files: self.search_events_to_emit,
                elapsed_us: 10,
                truncated: false,
            });
            sink.emit(SearchEvent::Done {
                matched: self.search_events_to_emit > 0,
            });
            Ok(())
        }

        fn symbol(&self, req: SymbolRequest) -> Result<SymbolResponse, DaemonError> {
            Ok(SymbolResponse {
                query: req.name,
                defs: vec![],
                refs: vec![],
                total_defs: 0,
                total_refs: 0,
                elapsed_us: 5,
            })
        }

        fn notify(&self, req: NotifyRequest) -> Result<NotifyResponse, DaemonError> {
            Ok(NotifyResponse {
                accepted_paths: req.paths.len(),
                dirty_count: req.paths.len(),
            })
        }

        fn status(&self, _req: StatusRequest) -> Result<StatusResponse, DaemonError> {
            Ok(StatusResponse {
                pid: std::process::id(),
                protocol_version: PROTOCOL_VERSION,
                git_common_dir: "/tmp/mock/.git".into(),
                socket_path: "/tmp/mock.sock".into(),
                uptime_secs: 1,
                unique_blobs: 42,
                total_chunks: 100,
                index_bytes: 1024,
                cached_symbol_blobs: 12,
                worktrees: vec![],
            })
        }

        fn on_shutdown(&self) {
            self.shutdown_called.store(true, Ordering::SeqCst);
        }
    }

    fn temp_server_config(dir: &std::path::Path, idle_timeout: Option<Duration>) -> ServerConfig {
        ServerConfig {
            socket_path: dir.join("d.sock"),
            lock_path: dir.join("d.lock"),
            pid_path: dir.join("d.pid"),
            idle_timeout,
            max_workers: 16,
        }
    }

    #[test]
    fn parse_idle_timeout_formats() {
        assert_eq!(parse_idle_timeout("0").unwrap(), None);
        assert_eq!(parse_idle_timeout("0s").unwrap(), None);
        assert_eq!(
            parse_idle_timeout("1800").unwrap(),
            Some(Duration::from_secs(1800))
        );
        assert_eq!(
            parse_idle_timeout("1800s").unwrap(),
            Some(Duration::from_secs(1800))
        );
        assert_eq!(
            parse_idle_timeout("5m").unwrap(),
            Some(Duration::from_secs(300))
        );
        assert_eq!(
            parse_idle_timeout("2h").unwrap(),
            Some(Duration::from_secs(7200))
        );
        assert_eq!(
            parse_idle_timeout("250ms").unwrap(),
            Some(Duration::from_millis(250))
        );
        assert!(parse_idle_timeout("").is_err());
        assert!(parse_idle_timeout("abc").is_err());
    }

    #[test]
    fn lock_prevents_concurrent_bind_and_cleans_stale_socket() {
        let dir = tempfile::tempdir().unwrap();
        let lock_path = dir.path().join("t.lock");
        let pid_path = dir.path().join("t.pid");
        let sock_path = dir.path().join("t.sock");

        // Plant a stale socket file that nobody is listening on.
        fs::write(&sock_path, b"stale").unwrap();

        let (lock1, _listener1) =
            DaemonLock::acquire_and_bind(lock_path.clone(), pid_path.clone(), sock_path.clone())
                .expect("should clean stale socket and bind");
        assert_eq!(read_pid(&pid_path), Some(std::process::id()));

        // A second concurrent attempt must fail with AlreadyRunning and must NOT remove sock_path!
        let second =
            DaemonLock::acquire_and_bind(lock_path.clone(), pid_path.clone(), sock_path.clone());
        assert!(matches!(second, Err(DaemonError::AlreadyRunning { .. })));
        assert!(sock_path.exists());

        // Dropping lock1 removes socket & pid and allows a fresh daemon to bind.
        drop(lock1);
        assert!(!sock_path.exists());
        assert!(!pid_path.exists());

        let (lock2, _listener2) =
            DaemonLock::acquire_and_bind(lock_path, pid_path.clone(), sock_path.clone())
                .expect("rebind after drop should succeed");
        assert!(sock_path.exists());
        drop(lock2);
    }

    #[test]
    fn server_handles_all_requests_and_shutdown() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = temp_server_config(dir.path(), None);
        let sock = cfg.socket_path.clone();
        let handler = Arc::new(MockHandler::default());
        let shutdown_called = Arc::clone(&handler.shutdown_called);

        let server = DaemonServer::bind(cfg, handler).unwrap();
        let server_thread = thread::spawn(move || server.run().unwrap());

        let mut client = DaemonClient::connect(&sock).unwrap();
        let (pid, ver) = client.ping().unwrap();
        assert_eq!(pid, std::process::id());
        assert_eq!(ver, PROTOCOL_VERSION);

        let reg = client
            .register(RegisterRequest {
                worktree_root: "/repo/wt1".into(),
                force_reindex: false,
            })
            .unwrap();
        assert_eq!(reg.total_files, 10);

        let events = client
            .search_collect(SearchRequest {
                worktree_root: "/repo/wt1".into(),
                pattern: "hello".into(),
                extra_patterns: vec![],
                flags: SearchFlags::default(),
                top_k: None,
            })
            .unwrap();
        assert_eq!(events.len(), 7); // 5 MatchLine + Summary + Done

        // Invalid regex returns structured Remote error without breaking connection.
        let err = client
            .search_collect(SearchRequest {
                worktree_root: "/repo/wt1".into(),
                pattern: "[invalid".into(),
                extra_patterns: vec![],
                flags: SearchFlags::default(),
                top_k: None,
            })
            .unwrap_err();
        assert!(matches!(
            err,
            DaemonError::Remote {
                code: ferret_proto::ErrorCode::InvalidRegex,
                ..
            }
        ));

        let sym = client
            .symbol(SymbolRequest::new("/repo/wt1", "foo"))
            .unwrap();
        assert_eq!(sym.query, "foo");

        let notify = client
            .notify(NotifyRequest {
                worktree_root: "/repo/wt1".into(),
                paths: vec!["a.rs".into(), "b.rs".into()],
            })
            .unwrap();
        assert_eq!(notify.accepted_paths, 2);

        let st = client.status(StatusRequest::default()).unwrap();
        assert_eq!(st.unique_blobs, 42);

        let shut = client.shutdown(ShutdownRequest::default()).unwrap();
        assert!(shut.ok);

        server_thread.join().unwrap();
        assert!(shutdown_called.load(Ordering::SeqCst));
        assert!(!sock.exists());
    }

    #[test]
    fn server_handles_12_concurrent_client_threads() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = temp_server_config(dir.path(), None);
        let sock = cfg.socket_path.clone();
        let handler = Arc::new(MockHandler {
            search_events_to_emit: 20,
            ..Default::default()
        });

        let server = DaemonServer::bind(cfg, handler).unwrap();
        let handle = server.shutdown_handle();
        let server_thread = thread::spawn(move || server.run().unwrap());

        let n_threads = 12;
        let barrier = Arc::new(Barrier::new(n_threads));
        let mut joins = Vec::new();
        for tid in 0..n_threads {
            let sock = sock.clone();
            let barrier = Arc::clone(&barrier);
            joins.push(thread::spawn(move || {
                barrier.wait();
                let mut client = DaemonClient::connect(&sock).unwrap();
                for iter in 0..5 {
                    let events = client
                        .search_collect(SearchRequest {
                            worktree_root: format!("/wt/{tid}"),
                            pattern: format!("pat_{tid}_{iter}"),
                            extra_patterns: vec![],
                            flags: SearchFlags::default(),
                            top_k: None,
                        })
                        .unwrap();
                    assert_eq!(events.len(), 22);
                }
            }));
        }

        for j in joins {
            j.join().unwrap();
        }

        handle.shutdown();
        server_thread.join().unwrap();
    }

    #[test]
    fn server_cancels_search_early_on_broken_pipe() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = temp_server_config(dir.path(), None);
        let sock = cfg.socket_path.clone();
        let emitted = Arc::new(AtomicUsize::new(0));
        let saw_cancel = Arc::new(AtomicBool::new(false));
        let handler = Arc::new(MockHandler {
            search_events_to_emit: 20_000,
            emitted_before_cancel: Arc::clone(&emitted),
            saw_cancel: Arc::clone(&saw_cancel),
            shutdown_called: Arc::new(AtomicBool::new(false)),
            search_delay: Duration::from_micros(200),
        });

        let server = DaemonServer::bind(cfg, handler).unwrap();
        let handle = server.shutdown_handle();
        let server_thread = thread::spawn(move || server.run().unwrap());

        // Client reads just 5 events and immediately drops the Unix socket (simulating `| head -n 5`).
        {
            let mut client = DaemonClient::connect(&sock).unwrap();
            let mut count = 0usize;
            let matched = client
                .search(
                    SearchRequest {
                        worktree_root: "/repo".into(),
                        pattern: "heavy".into(),
                        extra_patterns: vec![],
                        flags: SearchFlags::default(),
                        top_k: None,
                    },
                    |_ev| {
                        count += 1;
                        count < 5
                    },
                )
                .unwrap();
            assert!(matched);
            assert_eq!(count, 5);
        } // socket closes here

        // Wait briefly for server worker to observe EPIPE and abort.
        for _ in 0..100 {
            if saw_cancel.load(Ordering::SeqCst) {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }

        assert!(
            saw_cancel.load(Ordering::SeqCst),
            "server should cancel search on broken pipe"
        );
        let total_emitted = emitted.load(Ordering::SeqCst);
        assert!(
            total_emitted < 5_000,
            "expected early cancellation well below 20_000, got {total_emitted}"
        );

        // Server must still be completely healthy after client broken pipe!
        let mut client2 = DaemonClient::connect(&sock).unwrap();
        assert_eq!(client2.ping().unwrap().0, std::process::id());

        handle.shutdown();
        server_thread.join().unwrap();
    }

    #[test]
    fn server_auto_exits_after_idle_timeout() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = temp_server_config(dir.path(), Some(Duration::from_millis(120)));
        let sock = cfg.socket_path.clone();
        let handler = Arc::new(MockHandler::default());
        let shutdown_called = Arc::clone(&handler.shutdown_called);

        let server = DaemonServer::bind(cfg, handler).unwrap();
        let server_thread = thread::spawn(move || server.run().unwrap());

        // Ping once, then go idle.
        {
            let mut client = DaemonClient::connect(&sock).unwrap();
            let _ = client.ping().unwrap();
        }

        server_thread.join().unwrap();
        assert!(shutdown_called.load(Ordering::SeqCst));
        assert!(UnixStream::connect(&sock).is_err());
    }

    #[test]
    fn resolve_git_dirs_handles_normal_and_linked_worktrees() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("main-repo");
        let common_git = repo.join(".git");
        fs::create_dir_all(common_git.join("objects")).unwrap();
        fs::write(common_git.join("HEAD"), "ref: refs/heads/main\n").unwrap();
        let sub = repo.join("src").join("nested");
        fs::create_dir_all(&sub).unwrap();

        let res_main = resolve_git_dirs(&sub).unwrap();
        assert_eq!(
            res_main.worktree_root.unwrap(),
            fs::canonicalize(&repo).unwrap()
        );
        assert_eq!(res_main.git_common_dir, fs::canonicalize(&common_git).unwrap());

        // Simulate a linked git worktree
        let wt_gitdir = common_git.join("worktrees").join("wt2");
        fs::create_dir_all(&wt_gitdir).unwrap();
        fs::write(wt_gitdir.join("HEAD"), "ref: refs/heads/feature\n").unwrap();
        fs::write(wt_gitdir.join("commondir"), "../..\n").unwrap();

        let wt2 = dir.path().join("wt2");
        fs::create_dir_all(wt2.join("pkg")).unwrap();
        fs::write(
            wt2.join(".git"),
            format!("gitdir: {}\n", wt_gitdir.display()),
        )
        .unwrap();

        let res_wt2 = resolve_git_dirs(&wt2.join("pkg")).unwrap();
        assert_eq!(res_wt2.worktree_root.unwrap(), fs::canonicalize(&wt2).unwrap());
        assert_eq!(res_wt2.git_dir, fs::canonicalize(&wt_gitdir).unwrap());
        assert_eq!(
            res_wt2.git_common_dir,
            res_main.git_common_dir,
            "linked worktree must share exact git_common_dir"
        );

        // Non-repo path returns NotAGitRepo
        let non_repo = dir.path().join("plain");
        fs::create_dir_all(&non_repo).unwrap();
        assert!(matches!(
            resolve_git_dirs(&non_repo),
            Err(DaemonError::NotAGitRepo(_))
        ));
    }
}
