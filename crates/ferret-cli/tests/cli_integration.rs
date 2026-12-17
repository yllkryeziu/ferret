use std::env;
use std::fs;
use std::io::{BufReader, BufWriter};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use ferret_proto::{
    read_frame, socket_path_for_repo_with_env, write_frame_flush, ErrorCode, NotifyResponse,
    RegisterResponse, Request, Response, SearchEvent, ShutdownResponse, StatusResponse, SymbolDef,
    SymbolKind, SymbolRef, SymbolResponse, WorktreeId, WorktreeStatus, PROTOCOL_VERSION,
};

fn bin_path(name: &str) -> PathBuf {
    match name {
        "ferret" => PathBuf::from(env!("CARGO_BIN_EXE_ferret")),
        "ferret-rg" => PathBuf::from(env!("CARGO_BIN_EXE_ferret-rg")),
        "fsym" => PathBuf::from(env!("CARGO_BIN_EXE_fsym")),
        other => panic!("unknown bin {other}"),
    }
}

fn init_test_repo(dir: &Path) -> PathBuf {
    fs::create_dir_all(dir.join(".git")).unwrap();
    fs::create_dir_all(dir.join("src")).unwrap();
    for i in 0..6 {
        fs::write(
            dir.join("src").join(format!("mod_{i}.rs")),
            format!("pub fn item_{i}() {{\n    let needle = {i};\n}}\n"),
        )
        .unwrap();
    }
    fs::write(dir.join("README.md"), "# Test Repo\nneedle in readme\n").unwrap();
    fs::canonicalize(dir.join(".git")).unwrap()
}

struct MockDaemon {
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
    requests: Arc<Mutex<Vec<Request>>>,
    search_streamed_events: Arc<AtomicUsize>,
}

impl MockDaemon {
    fn start<F>(git_common_dir: &Path, sock_dir: PathBuf, handler: F) -> Self
    where
        F: Fn(Request, &mut UnixStream, &Arc<AtomicUsize>, &Arc<AtomicBool>) + Send + Sync + 'static,
    {
        fs::create_dir_all(&sock_dir).unwrap();
        let sock_path = socket_path_for_repo_with_env(
            git_common_dir,
            Some(sock_dir.to_str().unwrap()),
            None,
            None,
        );
        let _ = fs::remove_file(&sock_path);
        let listener = UnixListener::bind(&sock_path).unwrap();
        listener.set_nonblocking(true).unwrap();

        let stop = Arc::new(AtomicBool::new(false));
        let requests = Arc::new(Mutex::new(Vec::new()));
        let streamed = Arc::new(AtomicUsize::new(0));

        let stop_bg = Arc::clone(&stop);
        let reqs_bg = Arc::clone(&requests);
        let streamed_bg = Arc::clone(&streamed);
        let handler = Arc::new(handler);

        let handle = thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let mut reader = BufReader::new(stream.try_clone().unwrap());
                        while let Ok(Some(req)) = read_frame::<_, Request>(&mut reader) {
                            reqs_bg.lock().unwrap().push(req.clone());
                            handler(req, &mut stream, &streamed_bg, &stop_bg);
                            if stop_bg.load(Ordering::Relaxed) {
                                break;
                            }
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
            let _ = fs::remove_file(&sock_path);
        });

        Self {
            stop,
            handle: Some(handle),
            requests,
            search_streamed_events: streamed,
        }
    }

    fn shutdown(mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for MockDaemon {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[test]
fn ferret_rg_streams_matches_context_counts_and_exit_codes_over_socket() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = tmp.path().join("repo");
    let git_common = init_test_repo(&repo);
    let sock_dir = tmp.path().join("sock");

    let daemon = MockDaemon::start(&git_common, sock_dir.clone(), |req, stream, _, _| {
        let mut w = BufWriter::new(&*stream);
        if let Request::Search(sr) = req {
            if sr.pattern == "[invalid" {
                let _ = write_frame_flush(
                    &mut w,
                    &SearchEvent::Error {
                        code: ErrorCode::InvalidRegex,
                        message: "regex parse error: unclosed character class".into(),
                    },
                );
            } else if sr.pattern == "no_hits" {
                let _ = write_frame_flush(&mut w, &SearchEvent::Done { matched: false });
            } else if sr.flags.files_with_matches || sr.flags.count_only {
                let _ = write_frame_flush(
                    &mut w,
                    &SearchEvent::MatchFile {
                        path: "src/mod_0.rs".into(),
                        match_count: 2,
                    },
                );
                let _ = write_frame_flush(
                    &mut w,
                    &SearchEvent::MatchFile {
                        path: "README.md".into(),
                        match_count: 1,
                    },
                );
                let _ = write_frame_flush(&mut w, &SearchEvent::Done { matched: true });
            } else if sr.flags.before_context > 0 || sr.flags.after_context > 0 {
                let _ = write_frame_flush(
                    &mut w,
                    &SearchEvent::ContextLine {
                        path: "src/mod_0.rs".into(),
                        line_number: 1,
                        line: "pub fn item_0() {".into(),
                    },
                );
                let _ = write_frame_flush(
                    &mut w,
                    &SearchEvent::MatchLine {
                        path: "src/mod_0.rs".into(),
                        line_number: 2,
                        line: "    let needle = 0;".into(),
                        match_ranges: vec![(8, 14)],
                    },
                );
                let _ = write_frame_flush(
                    &mut w,
                    &SearchEvent::ContextLine {
                        path: "src/mod_0.rs".into(),
                        line_number: 3,
                        line: "}".into(),
                    },
                );
                let _ = write_frame_flush(
                    &mut w,
                    &SearchEvent::MatchLine {
                        path: "README.md".into(),
                        line_number: 2,
                        line: "needle in readme".into(),
                        match_ranges: vec![(0, 6)],
                    },
                );
                let _ = write_frame_flush(&mut w, &SearchEvent::Done { matched: true });
            } else {
                let _ = write_frame_flush(
                    &mut w,
                    &SearchEvent::MatchLine {
                        path: "src/mod_0.rs".into(),
                        line_number: 2,
                        line: "    let needle = 0;".into(),
                        match_ranges: vec![(8, 14)],
                    },
                );
                let _ = write_frame_flush(&mut w, &SearchEvent::Done { matched: true });
            }
        }
    });

    // 1. Standard `-n` match (exit 0)
    let out = Command::new(bin_path("ferret-rg"))
        .args(["-n", "needle"])
        .current_dir(&repo)
        .env("FERRET_SOCKET_DIR", &sock_dir)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        "src/mod_0.rs:2:    let needle = 0;\n"
    );

    // 2. Without `-n` in piped mode (matches real rg: omits line number)
    let out = Command::new(bin_path("ferret-rg"))
        .args(["needle"])
        .current_dir(&repo)
        .env("FERRET_SOCKET_DIR", &sock_dir)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        "src/mod_0.rs:    let needle = 0;\n"
    );

    // 3. Subdirectory CWD strips relative prefix cleanly
    let out = Command::new(bin_path("ferret-rg"))
        .args(["-n", "needle"])
        .current_dir(repo.join("src"))
        .env("FERRET_SOCKET_DIR", &sock_dir)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        "mod_0.rs:2:    let needle = 0;\n"
    );

    // 4. Context lines `-C 1` with `--` file separator
    let out = Command::new(bin_path("ferret-rg"))
        .args(["-n", "-C", "1", "needle"])
        .current_dir(&repo)
        .env("FERRET_SOCKET_DIR", &sock_dir)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        "src/mod_0.rs-1-pub fn item_0() {\nsrc/mod_0.rs:2:    let needle = 0;\nsrc/mod_0.rs-3-}\n--\nREADME.md:2:needle in readme\n"
    );

    // 5. `-l` and `-c`
    let out_l = Command::new(bin_path("ferret-rg"))
        .args(["-l", "needle"])
        .current_dir(&repo)
        .env("FERRET_SOCKET_DIR", &sock_dir)
        .output()
        .unwrap();
    assert_eq!(out_l.status.code(), Some(0));
    assert_eq!(
        String::from_utf8(out_l.stdout).unwrap(),
        "src/mod_0.rs\nREADME.md\n"
    );

    let out_c = Command::new(bin_path("ferret-rg"))
        .args(["-c", "needle"])
        .current_dir(&repo)
        .env("FERRET_SOCKET_DIR", &sock_dir)
        .output()
        .unwrap();
    assert_eq!(out_c.status.code(), Some(0));
    assert_eq!(
        String::from_utf8(out_c.stdout).unwrap(),
        "src/mod_0.rs:2\nREADME.md:1\n"
    );

    // 6. Zero matches -> exit 1
    let out_miss = Command::new(bin_path("ferret-rg"))
        .args(["-n", "no_hits"])
        .current_dir(&repo)
        .env("FERRET_SOCKET_DIR", &sock_dir)
        .output()
        .unwrap();
    assert_eq!(out_miss.status.code(), Some(1));
    assert!(out_miss.stdout.is_empty());

    // 7. Invalid regex -> exit 2 + stderr error
    let out_err = Command::new(bin_path("ferret-rg"))
        .args(["-n", "[invalid"])
        .current_dir(&repo)
        .env("FERRET_SOCKET_DIR", &sock_dir)
        .output()
        .unwrap();
    assert_eq!(out_err.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out_err.stderr).contains("unclosed character class"));

    daemon.shutdown();
}

#[test]
fn ferret_rg_sigpipe_head_exits_cleanly_and_closes_socket_early() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = tmp.path().join("repo");
    let git_common = init_test_repo(&repo);
    let sock_dir = tmp.path().join("sock");

    let daemon = MockDaemon::start(&git_common, sock_dir.clone(), |req, stream, streamed, _| {
        let mut w = BufWriter::new(&*stream);
        if let Request::Search(_) = req {
            for line_no in 1u32..=20_000 {
                let ev = SearchEvent::MatchLine {
                    path: "src/mod_0.rs".into(),
                    line_number: line_no,
                    line: format!("needle line number {line_no} with padding text"),
                    match_ranges: vec![(0, 6)],
                };
                if write_frame_flush(&mut w, &ev).is_err() {
                    // Client closed socket early on SIGPIPE!
                    break;
                }
                streamed.fetch_add(1, Ordering::Relaxed);
            }
            let _ = write_frame_flush(&mut w, &SearchEvent::Done { matched: true });
        }
    });

    let rg_bin = bin_path("ferret-rg");
    let cmd = format!("'{}' -n needle | head -n 5", rg_bin.display());
    let out = Command::new("sh")
        .args(["-c", &cmd])
        .current_dir(&repo)
        .env("FERRET_SOCKET_DIR", &sock_dir)
        .output()
        .unwrap();

    assert_eq!(out.status.code(), Some(0));
    assert!(
        out.stderr.is_empty(),
        "expected silent SIGPIPE handling, got stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines: Vec<&str> = std::str::from_utf8(&out.stdout).unwrap().lines().collect();
    assert_eq!(lines.len(), 5);
    assert_eq!(
        lines[0],
        "src/mod_0.rs:1:needle line number 1 with padding text"
    );
    assert_eq!(
        lines[4],
        "src/mod_0.rs:5:needle line number 5 with padding text"
    );

    // Server must have stopped well short of streaming all 20,000 events!
    let sent = daemon.search_streamed_events.load(Ordering::Relaxed);
    assert!(
        sent < 10_000,
        "expected early socket close cancellation, but daemon streamed {sent} events"
    );

    daemon.shutdown();
}

#[test]
fn ferret_rg_shim_dir_bypass_never_recurses_infinitely() {
    if which::which("rg").is_err() {
        return;
    }

    let tmp = tempfile::tempdir().unwrap();
    let repo = tmp.path().join("repo");
    let _ = init_test_repo(&repo);
    let sock_dir = tmp.path().join("empty_sock");
    let shim_dir = tmp.path().join("shims");

    // Create shim dir using `ferret shim-dir --dir <shim_dir>`
    let out = Command::new(bin_path("ferret"))
        .args(["shim-dir", "--dir", shim_dir.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(
        String::from_utf8(out.stdout).unwrap().trim(),
        shim_dir.to_str().unwrap()
    );
    assert!(shim_dir.join("rg").exists());

    // Prepend shim_dir to PATH so invoking `rg` actually runs `ferret-rg`!
    let orig_path = env::var_os("PATH").unwrap_or_default();
    let mut paths = vec![shim_dir.clone()];
    paths.extend(env::split_paths(&orig_path));
    let shimmed_path = env::join_paths(paths).unwrap();

    // Cold daemon + FERRET_NO_AUTOSTART=1 -> must seamlessly bypass to real `rg` WITHOUT recursing!
    let out = Command::new(shim_dir.join("rg"))
        .args(["-n", "needle", "README.md"])
        .current_dir(&repo)
        .env("PATH", &shimmed_path)
        .env("FERRET_SOCKET_DIR", &sock_dir)
        .env("FERRET_NO_AUTOSTART", "1")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        "2:needle in readme\n"
    );

    // Unsupported flag (-v) + piped stdin bypasses cleanly via real `rg` too!
    let mut child = Command::new(shim_dir.join("rg"))
        .args(["-v", "skip"])
        .current_dir(&repo)
        .env("PATH", &shimmed_path)
        .env("FERRET_SOCKET_DIR", &sock_dir)
        .env("FERRET_NO_AUTOSTART", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    use std::io::Write;
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"keep me\nskip me\n")
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "keep me\n");
}

#[test]
fn fsym_and_ferret_management_subcommands_work_over_socket() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = tmp.path().join("repo");
    let git_common = init_test_repo(&repo);
    let sock_dir = tmp.path().join("sock");
    let canon_repo = fs::canonicalize(&repo).unwrap();
    let canon_repo_str = canon_repo.to_string_lossy().into_owned();
    let git_common_str = git_common.to_string_lossy().into_owned();

    let daemon = MockDaemon::start(&git_common, sock_dir.clone(), move |req, stream, _, stop| {
        let mut w = BufWriter::new(&*stream);
        match req {
            Request::Ping => {
                let _ = write_frame_flush(
                    &mut w,
                    &Response::Pong {
                        pid: 9999,
                        protocol_version: PROTOCOL_VERSION,
                    },
                );
            }
            Request::Register(r) => {
                let _ = write_frame_flush(
                    &mut w,
                    &Response::Register(RegisterResponse {
                        worktree_id: WorktreeId::new(r.worktree_root),
                        total_files: 7,
                        newly_indexed_blobs: 7,
                        reused_blobs: 0,
                        dirty_files: 0,
                        elapsed_ms: 12,
                    }),
                );
            }
            Request::Status(_) => {
                let _ = write_frame_flush(
                    &mut w,
                    &Response::Status(StatusResponse {
                        pid: 9999,
                        protocol_version: PROTOCOL_VERSION,
                        git_common_dir: git_common_str.clone(),
                        socket_path: "/tmp/mock.sock".into(),
                        uptime_secs: 42,
                        unique_blobs: 7,
                        total_chunks: 9,
                        index_bytes: 65_536,
                        cached_symbol_blobs: 6,
                        worktrees: vec![WorktreeStatus {
                            worktree_id: WorktreeId::new(canon_repo_str.clone()),
                            file_count: 7,
                            dirty_count: 1,
                            generation: 3,
                        }],
                    }),
                );
            }
            Request::Notify(n) => {
                let _ = write_frame_flush(
                    &mut w,
                    &Response::Notify(NotifyResponse {
                        accepted_paths: n.paths.len(),
                        dirty_count: n.paths.len(),
                    }),
                );
            }
            Request::Symbol(sym) => {
                let resp = if sym.name == "missing_sym" {
                    SymbolResponse {
                        query: sym.name,
                        defs: vec![],
                        refs: vec![],
                        total_defs: 0,
                        total_refs: 0,
                        elapsed_us: 50,
                    }
                } else {
                    SymbolResponse {
                        query: sym.name.clone(),
                        defs: vec![SymbolDef {
                            name: sym.name,
                            kind: SymbolKind::Function,
                            path: "src/mod_0.rs".into(),
                            start_line: 1,
                            end_line: 3,
                            signature: "pub fn item_0()".into(),
                            body: "pub fn item_0() {\n    let needle = 0;\n}".into(),
                            truncated_lines: 0,
                        }],
                        refs: vec![SymbolRef {
                            path: "src/mod_1.rs".into(),
                            line: 5,
                            is_call: true,
                            snippet: "    item_0();".into(),
                        }],
                        total_defs: 1,
                        total_refs: 1,
                        elapsed_us: 80,
                    }
                };
                let _ = write_frame_flush(&mut w, &Response::Symbol(resp));
            }
            Request::Shutdown(_) => {
                let _ = write_frame_flush(&mut w, &Response::Shutdown(ShutdownResponse { ok: true }));
                stop.store(true, Ordering::Relaxed);
            }
            _ => {}
        }
    });

    // 1. `ferret index`
    let out = Command::new(bin_path("ferret"))
        .args(["index"])
        .current_dir(&repo)
        .env("FERRET_SOCKET_DIR", &sock_dir)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    let idx_out = String::from_utf8(out.stdout).unwrap();
    assert!(idx_out.contains("files: 7 | new blobs: 7"));

    // 2. `ferret status`
    let out = Command::new(bin_path("ferret"))
        .args(["status"])
        .current_dir(&repo)
        .env("FERRET_SOCKET_DIR", &sock_dir)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    let st_out = String::from_utf8(out.stdout).unwrap();
    assert!(st_out.contains("pid 9999"));
    assert!(st_out.contains("7 unique"));
    assert!(st_out.contains("dirty: 1"));

    // 3. `ferret notify`
    let out = Command::new(bin_path("ferret"))
        .args(["notify", "src/mod_0.rs", "README.md"])
        .current_dir(&repo)
        .env("FERRET_SOCKET_DIR", &sock_dir)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert!(String::from_utf8(out.stdout)
        .unwrap()
        .contains("notified 2 path(s)"));

    // 4. `fsym` human mode & `--json` mode & missing symbol exit 1
    let out = Command::new(bin_path("fsym"))
        .args(["item_0", "--kind", "fn", "--max-defs", "5", "--max-calls", "20", "--body-lines", "80"])
        .current_dir(&repo)
        .env("FERRET_SOCKET_DIR", &sock_dir)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    let sym_out = String::from_utf8(out.stdout).unwrap();
    assert!(sym_out.contains("[fn] src/mod_0.rs:1-3"));
    assert!(sym_out.contains("5 [call]: item_0();"));

    let out_json = Command::new(bin_path("fsym"))
        .args(["item_0", "src", "--json"])
        .current_dir(&repo)
        .env("FERRET_SOCKET_DIR", &sock_dir)
        .output()
        .unwrap();
    assert_eq!(out_json.status.code(), Some(0));
    let decoded: SymbolResponse = serde_json::from_slice(&out_json.stdout).unwrap();
    assert_eq!(decoded.defs.len(), 1);
    assert_eq!(decoded.refs.len(), 1);

    let out_missing = Command::new(bin_path("fsym"))
        .args(["missing_sym"])
        .current_dir(&repo)
        .env("FERRET_SOCKET_DIR", &sock_dir)
        .output()
        .unwrap();
    assert_eq!(out_missing.status.code(), Some(1));

    // Verify `fsym item_0 src --json` sent `path_prefix = Some("src")`
    {
        let reqs = daemon.requests.lock().unwrap();
        let sym_req = reqs
            .iter()
            .find_map(|r| match r {
                Request::Symbol(s) if s.path_prefix.is_some() => Some(s),
                _ => None,
            })
            .expect("expected SymbolRequest with path_prefix");
        assert_eq!(sym_req.path_prefix.as_deref(), Some("src"));
    }

    // 5. `ferret stop` cleanly shuts down daemon
    let out = Command::new(bin_path("ferret"))
        .args(["stop"])
        .current_dir(&repo)
        .env("FERRET_SOCKET_DIR", &sock_dir)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert!(String::from_utf8(out.stdout)
        .unwrap()
        .contains("Stopped ferretd"));

    daemon.shutdown();
}

#[test]
fn ferret_rg_auto_registers_unknown_worktree_and_retries() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = tmp.path().join("repo");
    let git_common = init_test_repo(&repo);
    let sock_dir = tmp.path().join("sock");

    let registered = Arc::new(AtomicBool::new(false));
    let reg_flag = Arc::clone(&registered);

    let daemon = MockDaemon::start(&git_common, sock_dir.clone(), move |req, stream, _, _| {
        let mut w = BufWriter::new(&*stream);
        match req {
            Request::Search(_) => {
                if !reg_flag.load(Ordering::Acquire) {
                    let _ = write_frame_flush(
                        &mut w,
                        &SearchEvent::Error {
                            code: ErrorCode::WorktreeNotFound,
                            message: "worktree not registered yet".into(),
                        },
                    );
                } else {
                    let _ = write_frame_flush(
                        &mut w,
                        &SearchEvent::MatchLine {
                            path: "src/mod_0.rs".into(),
                            line_number: 2,
                            line: "    let needle = 0;".into(),
                            match_ranges: vec![(8, 14)],
                        },
                    );
                    let _ = write_frame_flush(&mut w, &SearchEvent::Done { matched: true });
                }
            }
            Request::Register(r) => {
                reg_flag.store(true, Ordering::Release);
                let _ = write_frame_flush(
                    &mut w,
                    &Response::Register(RegisterResponse {
                        worktree_id: WorktreeId::new(r.worktree_root),
                        total_files: 7,
                        newly_indexed_blobs: 0,
                        reused_blobs: 7,
                        dirty_files: 0,
                        elapsed_ms: 1,
                    }),
                );
            }
            _ => {}
        }
    });

    let out = Command::new(bin_path("ferret-rg"))
        .args(["-n", "needle"])
        .current_dir(&repo)
        .env("FERRET_SOCKET_DIR", &sock_dir)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        "src/mod_0.rs:2:    let needle = 0;\n"
    );
    assert!(registered.load(Ordering::Acquire));

    daemon.shutdown();
}

#[test]
fn ferret_rg_path_display_matches_real_rg_for_dot_subdir_and_parent() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = tmp.path().join("repo");
    let git_common = init_test_repo(&repo);
    let sock_dir = tmp.path().join("sock");

    let daemon = MockDaemon::start(&git_common, sock_dir.clone(), |req, stream, _, _| {
        let mut w = BufWriter::new(&*stream);
        if let Request::Search(_) = req {
            let _ = write_frame_flush(
                &mut w,
                &SearchEvent::MatchLine {
                    path: "src/mod_0.rs".into(),
                    line_number: 2,
                    line: "    let needle = 0;".into(),
                    match_ranges: vec![(8, 14)],
                },
            );
            let _ = write_frame_flush(&mut w, &SearchEvent::Done { matched: true });
        }
    });

    // `.` from repo root -> `./src/mod_0.rs`
    let out = Command::new(bin_path("ferret-rg"))
        .args(["-n", "needle", "."])
        .current_dir(&repo)
        .env("FERRET_SOCKET_DIR", &sock_dir)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        "./src/mod_0.rs:2:    let needle = 0;\n"
    );

    // `./src` from repo root -> `./src/mod_0.rs`
    let out = Command::new(bin_path("ferret-rg"))
        .args(["-n", "needle", "./src"])
        .current_dir(&repo)
        .env("FERRET_SOCKET_DIR", &sock_dir)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        "./src/mod_0.rs:2:    let needle = 0;\n"
    );

    // `..` from `src/` -> `../src/mod_0.rs`
    let out = Command::new(bin_path("ferret-rg"))
        .args(["-n", "needle", ".."])
        .current_dir(repo.join("src"))
        .env("FERRET_SOCKET_DIR", &sock_dir)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        "../src/mod_0.rs:2:    let needle = 0;\n"
    );

    daemon.shutdown();
}
