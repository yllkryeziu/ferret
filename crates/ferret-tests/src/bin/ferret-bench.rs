//! Release-mode benchmark comparing real `/opt/homebrew/bin/rg` against Ferret v2
//! (`ferret-rg`, `ferret index`, `fsym`, and direct `ferretd` IPC) on:
//! 1. A generated 10,000-file multi-language git repository with 4 linked worktrees
//! 2. The Ferret workspace repository itself

use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

use ferret_daemon::DaemonClient;
use ferret_proto::{SearchFlags, SearchRequest};
use ferret_tests::{run_git, workspace_root, TestEnv};

fn percentile_ms(samples: &[Duration], pct: f64) -> f64 {
    assert!(!samples.is_empty());
    let mut sorted: Vec<f64> = samples
        .iter()
        .map(|d| d.as_secs_f64() * 1000.0)
        .collect();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let idx = (((sorted.len() - 1) as f64) * pct).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn generate_10k_repo_with_4_worktrees() -> (tempfile::TempDir, PathBuf, Vec<PathBuf>, usize, u64) {
    let t0 = Instant::now();
    let root = tempfile::Builder::new()
        .prefix("frt-bench10k-")
        .tempdir_in("/tmp")
        .expect("create bench tempdir");
    let base = fs::canonicalize(root.path()).unwrap();
    let origin = base.join("origin");
    fs::create_dir_all(&origin).unwrap();

    run_git(&origin, &["init"]);
    fs::write(origin.join(".gitignore"), "target/\n*.log\nnode_modules/\n").unwrap();

    let mut total_files = 1usize; // .gitignore
    let mut total_bytes = 28u64;

    // 4,000 Rust files: crates/pkg_{00..39}/src/mod_{00..99}.rs
    for pkg in 0..40usize {
        let dir = origin.join(format!("crates/pkg_{pkg:02}/src"));
        fs::create_dir_all(&dir).unwrap();
        for m in 0..100usize {
            let id = pkg * 100 + m;
            let mut buf = String::with_capacity(4096);
            buf.push_str(&format!(
                "//! Auto-generated Rust module pkg_{pkg:02}::mod_{m:02}\n\
                 use std::collections::HashMap;\n\n\
                 pub struct Worker_{id} {{\n\
                     pub shard: usize,\n\
                     pub active: bool,\n\
                     pub metrics: HashMap<String, u64>,\n\
                 }}\n\n\
                 impl Worker_{id} {{\n\
                     pub fn new(shard: usize) -> Self {{\n\
                         Self {{ shard, active: true, metrics: HashMap::new() }}\n\
                     }}\n\n\
                     pub fn handle_request_{id}(&mut self, payload: &[u8]) -> Result<u64, &'static str> {{\n\
                         if payload.is_empty() {{ return Err(\"empty\"); }}\n\
                         let mut acc = self.shard as u64;\n\
                         for &b in payload {{ acc = acc.wrapping_mul(31).wrapping_add(b as u64); }}\n\
                         self.metrics.insert(\"last\".into(), acc);\n\
                         Ok(acc)\n\
                     }}\n\
                 }}\n\n"
            ));

            // Plant rare tokens (5 files each), medium tokens (~50 files), and symbol def + call sites.
            if id == 774 || id == 1548 || id == 2322 || id == 3096 || id == 3870 {
                buf.push_str("pub const RARE_A: &str = \"FERRET_RARE_NEEDLE_7742\";\n");
            }
            if id == 331 || id == 1331 || id == 2331 || id == 3331 {
                buf.push_str("pub const RARE_B: &str = \"FERRET_RARE_NEEDLE_3319\";\n");
            }
            if id % 80 == 7 {
                buf.push_str(&format!(
                    "pub fn emit_{id}() -> &'static str {{ \"dispatch_telemetry_event:{id}\" }}\n"
                ));
            }
            if id == 1234 {
                buf.push_str(
                    "pub fn compute_merkle_root(leaves: &[u64], salt: u64) -> u64 {\n\
                         let mut root = salt ^ 0x9e37_79b9_7f4a_7c15;\n\
                         for &leaf in leaves {\n\
                             root = root.rotate_left(7).wrapping_add(leaf);\n\
                         }\n\
                         root\n\
                     }\n",
                );
            } else if id % 250 == 42 {
                buf.push_str(&format!(
                    "pub fn verify_shard_{id}(xs: &[u64]) -> u64 {{\n\
                         // comment decoy: compute_merkle_root(xs, 0)\n\
                         let _s = \"compute_merkle_root(decoy)\";\n\
                         compute_merkle_root(xs, {id})\n\
                     }}\n"
                ));
            }

            // Realistic filler code (~65 more lines per file -> ~3.5 KiB/file)
            for line in 0..55usize {
                buf.push_str(&format!(
                    "pub fn helper_{id}_{line}(v: u64) -> u64 {{ v.wrapping_add({line}) ^ 0x{id:04x} }}\n"
                ));
            }

            let path = dir.join(format!("mod_{m:02}.rs"));
            total_bytes += buf.len() as u64;
            fs::write(&path, buf).unwrap();
            total_files += 1;
        }
    }

    // 2,000 Python files: services/svc_{00..19}/handler_{00..99}.py
    for svc in 0..20usize {
        let dir = origin.join(format!("services/svc_{svc:02}"));
        fs::create_dir_all(&dir).unwrap();
        for h in 0..100usize {
            let id = svc * 100 + h;
            let mut buf = String::with_capacity(3072);
            buf.push_str(&format!(
                "\"\"\"Service handler svc_{svc:02}.handler_{h:02}\"\"\"\n\
                 from typing import Dict, List\n\n\
                 class Handler_{id}:\n\
                     def __init__(self, concurrency: int = 4) -> None:\n\
                         self.concurrency = concurrency\n\
                         self.state: Dict[str, int] = {{}}\n\n\
                     def process(self, items: List[str]) -> int:\n\
                         return len(items) * self.concurrency\n\n"
            ));
            if id == 612 {
                buf.push_str(
                    "def process_order_batch(orders: List[str], limit: int) -> List[str]:\n\
                         out = []\n\
                         for order in orders[:limit]:\n\
                             out.append(order.strip().upper())\n\
                         return out\n\n",
                );
            } else if id % 180 == 11 {
                buf.push_str(&format!(
                    "def run_orders_{id}(rows: List[str]) -> List[str]:\n\
                         # decoy comment: process_order_batch(rows, 0)\n\
                         return process_order_batch(rows, {id})\n\n"
                ));
            }
            if id % 200 == 5 {
                buf.push_str("TELEMETRY = \"dispatch_telemetry_event\"\n");
            }
            for line in 0..45usize {
                buf.push_str(&format!(
                    "def step_{id}_{line}(x: int) -> int:\n    return (x + {line}) ^ {id}\n"
                ));
            }
            let path = dir.join(format!("handler_{h:02}.py"));
            total_bytes += buf.len() as u64;
            fs::write(&path, buf).unwrap();
            total_files += 1;
        }
    }

    // 2,000 TypeScript files: web/app_{00..19}/comp_{00..99}.ts
    for app in 0..20usize {
        let dir = origin.join(format!("web/app_{app:02}"));
        fs::create_dir_all(&dir).unwrap();
        for c in 0..100usize {
            let id = app * 100 + c;
            let mut buf = String::with_capacity(3072);
            buf.push_str(&format!(
                "export interface ViewState_{id} {{\n  id: number;\n  label: string;\n  ready: boolean;\n}}\n\n\
                 export function renderWidget_{id}(state: ViewState_{id}): string {{\n\
                   return `${{state.id}}:${{state.label}}:${{state.ready}}`;\n\
                 }}\n\n"
            ));
            for line in 0..40usize {
                buf.push_str(&format!(
                    "export const FLAG_{id}_{line} = {line} + {id};\n"
                ));
            }
            let path = dir.join(format!("comp_{c:02}.ts"));
            total_bytes += buf.len() as u64;
            fs::write(&path, buf).unwrap();
            total_files += 1;
        }
    }

    // 1,000 C files + 999 Go files (= 10,000 total including .gitignore!)
    for lib in 0..10usize {
        let c_dir = origin.join(format!("native/lib_{lib:02}"));
        let go_dir = origin.join(format!("go/pkg_{lib:02}"));
        fs::create_dir_all(&c_dir).unwrap();
        fs::create_dir_all(&go_dir).unwrap();
        for n in 0..100usize {
            let id = lib * 100 + n;
            let mut cbuf = String::with_capacity(2048);
            cbuf.push_str("#include <stdint.h>\n#include <stddef.h>\n\n");
            for line in 0..35usize {
                cbuf.push_str(&format!(
                    "static inline uint32_t mix_{id}_{line}(uint32_t x) {{ return (x * 33U) ^ {line}U; }}\n"
                ));
            }
            total_bytes += cbuf.len() as u64;
            fs::write(c_dir.join(format!("core_{n:02}.c")), cbuf).unwrap();
            total_files += 1;

            if !(lib == 9 && n == 99) {
                let mut gbuf = String::with_capacity(2048);
                gbuf.push_str(&format!("package pkg_{lib:02}\n\n"));
                for line in 0..35usize {
                    gbuf.push_str(&format!(
                        "func Eval_{id}_{line}(x int) int {{ return (x + {line}) ^ {id} }}\n"
                    ));
                }
                total_bytes += gbuf.len() as u64;
                fs::write(go_dir.join(format!("svc_{n:02}.go")), gbuf).unwrap();
                total_files += 1;
            }
        }
    }

    assert_eq!(total_files, 10_000);

    run_git(&origin, &["add", "-A"]);
    run_git(&origin, &["commit", "-q", "-m", "Initial 10,000-file repo"]);

    let mut worktrees = Vec::with_capacity(4);
    for idx in 1..=4usize {
        let wt = base.join(format!("wt{idx}"));
        run_git(
            &origin,
            &[
                "worktree",
                "add",
                "-q",
                "-b",
                &format!("bench-wt-{idx}"),
                wt.to_str().unwrap(),
                "main",
            ],
        );
        worktrees.push(wt);
    }

    println!(
        "Generated 10,000-file repo ({:.1} MiB per worktree, 4 linked worktrees) in {:.2}s",
        total_bytes as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );

    (root, origin, worktrees, total_files, total_bytes)
}

fn bench_solo_query(
    env: &TestEnv,
    wt: &Path,
    label: &str,
    args: &[&str],
    warmups: usize,
    iters: usize,
) {
    // Verify identical line counts & zero unexpected bypass first!
    let real_ref = env
        .cmd_real_rg()
        .current_dir(wt)
        .args(args)
        .output()
        .expect("real rg ref");
    let ferret_ref = env
        .cmd_ferret_rg_daemon_only()
        .current_dir(wt)
        .args(args)
        .output()
        .expect("ferret-rg ref");

    assert_eq!(
        ferret_ref.status.code(),
        real_ref.status.code(),
        "exit mismatch on bench query {label}: args={args:?}, stderr={}",
        String::from_utf8_lossy(&ferret_ref.stderr)
    );
    let mut r_lines: Vec<String> = String::from_utf8_lossy(&real_ref.stdout)
        .lines()
        .map(ToOwned::to_owned)
        .collect();
    let mut f_lines: Vec<String> = String::from_utf8_lossy(&ferret_ref.stdout)
        .lines()
        .map(ToOwned::to_owned)
        .collect();
    r_lines.sort();
    f_lines.sort();
    assert_eq!(
        f_lines, r_lines,
        "output mismatch on bench query {label}: args={args:?}"
    );
    let hits = r_lines.len();

    for _ in 0..warmups {
        let _ = env.cmd_real_rg().current_dir(wt).args(args).output().unwrap();
        let _ = env
            .cmd_ferret_rg_daemon_only()
            .current_dir(wt)
            .args(args)
            .output()
            .unwrap();
    }

    let mut rg_times = Vec::with_capacity(iters);
    let mut frt_times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = Instant::now();
        let o = env.cmd_real_rg().current_dir(wt).args(args).output().unwrap();
        rg_times.push(t.elapsed());
        assert_eq!(o.status.code(), real_ref.status.code());

        let t = Instant::now();
        let o = env
            .cmd_ferret_rg_daemon_only()
            .current_dir(wt)
            .args(args)
            .output()
            .unwrap();
        frt_times.push(t.elapsed());
        assert_eq!(o.status.code(), real_ref.status.code());
    }

    let rg_med = percentile_ms(&rg_times, 0.50);
    let rg_p95 = percentile_ms(&rg_times, 0.95);
    let frt_med = percentile_ms(&frt_times, 0.50);
    let frt_p95 = percentile_ms(&frt_times, 0.95);
    let speedup = rg_med / frt_med.max(0.001);

    println!(
        "  {label:<28} hits={hits:<4} | rg med={rg_med:6.2}ms (p95={rg_p95:6.2}ms) | ferret-rg med={frt_med:6.2}ms (p95={frt_p95:6.2}ms) | {speedup:5.2}x"
    );
}

fn bench_4_concurrent(
    env: &TestEnv,
    worktrees: &[PathBuf],
    label: &str,
    args: &[&'static str],
    rounds: usize,
) {
    let run_batch = |use_ferret: bool| -> Duration {
        let barrier = Arc::new(Barrier::new(4));
        let sock_dir = env.sock_dir.clone();
        let cache_dir = env.cache_dir.clone();
        let ferretd = env.bins.ferretd.clone();
        let ferret_rg = env.bins.ferret_rg.clone();
        let real_rg = env.bins.real_rg.clone();
        let sentinel = env.fail_rg_sentinel.clone();
        let args_owned: Vec<&'static str> = args.to_vec();

        let start = Instant::now();
        let mut handles = Vec::with_capacity(4);
        for wt in worktrees.iter().take(4) {
            let barrier = Arc::clone(&barrier);
            let wt = wt.clone();
            let sock_dir = sock_dir.clone();
            let cache_dir = cache_dir.clone();
            let ferretd = ferretd.clone();
            let ferret_rg = ferret_rg.clone();
            let real_rg = real_rg.clone();
            let sentinel = sentinel.clone();
            let args_owned = args_owned.clone();

            handles.push(thread::spawn(move || {
                barrier.wait();
                let out = if use_ferret {
                    Command::new(&ferret_rg)
                        .current_dir(&wt)
                        .env("FERRET_SOCKET_DIR", &sock_dir)
                        .env("XDG_CACHE_HOME", &cache_dir)
                        .env("FERRET_DAEMON_BIN", &ferretd)
                        .env("FERRET_REAL_RG", &sentinel)
                        .env("FERRET_NO_AUTOSTART", "1")
                        .env("FERRET_TINY_DIR_LIMIT", "0")
                        .env_remove("FERRET_BYPASS")
                        .args(&args_owned)
                        .output()
                        .expect("concurrent ferret-rg")
                } else {
                    Command::new(&real_rg)
                        .current_dir(&wt)
                        .env_remove("RIPGREP_CONFIG_PATH")
                        .arg("--no-config")
                        .args(&args_owned)
                        .output()
                        .expect("concurrent real rg")
                };
                assert_eq!(
                    out.status.code(),
                    Some(0),
                    "concurrent query failed: {}",
                    String::from_utf8_lossy(&out.stderr)
                );
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        start.elapsed()
    };

    // Warmup
    let _ = run_batch(false);
    let _ = run_batch(true);

    let mut rg_wall = Vec::with_capacity(rounds);
    let mut frt_wall = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        rg_wall.push(run_batch(false));
        frt_wall.push(run_batch(true));
    }

    let rg_med = percentile_ms(&rg_wall, 0.50);
    let rg_p95 = percentile_ms(&rg_wall, 0.95);
    let frt_med = percentile_ms(&frt_wall, 0.50);
    let frt_p95 = percentile_ms(&frt_wall, 0.95);
    let speedup = rg_med / frt_med.max(0.001);

    println!(
        "  {label:<28} 4x concurrent | rg wall med={rg_med:6.2}ms (p95={rg_p95:6.2}ms) | ferret-rg wall med={frt_med:6.2}ms (p95={frt_p95:6.2}ms) | {speedup:5.2}x"
    );
}

fn bench_direct_ipc(env: &TestEnv, origin_git_dir: &Path, wt: &Path) {
    let sock_path = ferret_proto::socket_path_for_repo_with_env(
        origin_git_dir,
        Some(env.sock_dir.to_str().unwrap()),
        None,
        None,
    );
    let mut client = DaemonClient::connect(&sock_path).expect("connect direct IPC");

    let queries = [
        ("ipc_rare_literal", "FERRET_RARE_NEEDLE_7742", SearchFlags::default()),
        ("ipc_medium_literal", "dispatch_telemetry_event", SearchFlags::default()),
        (
            "ipc_ci_rare",
            "ferret_rare_needle_7742",
            SearchFlags {
                case_insensitive: true,
                ..Default::default()
            },
        ),
        (
            "ipc_regex_alt",
            "FERRET_RARE_NEEDLE_7742|FERRET_RARE_NEEDLE_3319",
            SearchFlags::default(),
        ),
    ];

    println!("\n[Direct Daemon IPC Clean-Query Latency (no CLI fork/exec overhead, 30 iters)]");
    for (label, pat, flags) in queries {
        let req = SearchRequest {
            worktree_root: wt.to_string_lossy().into_owned(),
            pattern: pat.to_string(),
            extra_patterns: Vec::new(),
            flags,
            top_k: None,
        };
        for _ in 0..5 {
            let _ = client.search_collect(req.clone()).unwrap();
        }
        let mut times = Vec::with_capacity(30);
        let mut last_events = 0usize;
        for _ in 0..30 {
            let t = Instant::now();
            let evs = client.search_collect(req.clone()).unwrap();
            times.push(t.elapsed());
            last_events = evs.len();
        }
        println!(
            "  {label:<28} events={last_events:<4} | med={:6.3}ms | p95={:6.3}ms | min={:6.3}ms",
            percentile_ms(&times, 0.50),
            percentile_ms(&times, 0.95),
            percentile_ms(&times, 0.0)
        );
    }
}

fn bench_fsym(env: &TestEnv, wt: &Path) {
    println!("\n[fsym Latency on 10,000-file Repo]");
    for (sym, expected_def_file) in [
        ("compute_merkle_root", "crates/pkg_12/src/mod_34.rs"),
        ("process_order_batch", "services/svc_06/handler_12.py"),
    ] {
        let t_cold = Instant::now();
        let (code, resp, stderr) = env.fsym_json(wt, &[sym]);
        let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(code, 0, "fsym {sym} failed: {stderr}");
        let resp = resp.unwrap();
        assert!(
            resp.defs.iter().any(|d| d.path == expected_def_file),
            "expected def in {expected_def_file}, got {:?}",
            resp.defs
        );

        let mut warm_times = Vec::with_capacity(12);
        let mut daemon_us_samples = Vec::with_capacity(12);
        for _ in 0..12 {
            let t = Instant::now();
            let (c, r, _) = env.fsym_json(wt, &[sym]);
            warm_times.push(t.elapsed());
            assert_eq!(c, 0);
            daemon_us_samples.push(r.unwrap().elapsed_us);
        }
        daemon_us_samples.sort_unstable();
        let daemon_med_ms = daemon_us_samples[daemon_us_samples.len() / 2] as f64 / 1000.0;

        println!(
            "  fsym {sym:<22} defs={} refs={:<3} | cold CLI={cold_ms:6.2}ms | warm CLI med={:6.2}ms (p95={:6.2}ms) | daemon med={daemon_med_ms:6.3}ms",
            resp.defs.len(),
            resp.refs.len(),
            percentile_ms(&warm_times, 0.50),
            percentile_ms(&warm_times, 0.95),
        );
    }
}

fn bench_self_ferret_repo() {
    let repo = workspace_root();
    println!("\n============================================================");
    println!("Benchmark B: {} (real repo on disk)", repo.display());
    println!("============================================================");

    let mut env = TestEnv::new();
    let t0 = Instant::now();
    let reg = env.index_worktree(&repo);
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let st = env.status(&repo);
    println!(
        "  ferret index: files={} new_blobs={} reused={} | daemon={}ms (CLI wall={wall_ms:.2}ms) | index_bytes={}",
        reg.total_files, reg.newly_indexed_blobs, reg.reused_blobs, reg.elapsed_ms, st.index_bytes
    );

    bench_solo_query(&env, &repo, "ferret_self_trigram", &["-n", "TrigramIndex"], 3, 15);
    bench_solo_query(&env, &repo, "ferret_self_regex", &["-n", r"pub fn [a-z_]+_worktree"], 3, 15);

    let t = Instant::now();
    let (code, resp, stderr) = env.fsym_json(&repo, &["TrigramIndex"]);
    let cold_ms = t.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(code, 0, "fsym TrigramIndex failed: {stderr}");
    let resp = resp.unwrap();
    let mut warm = Vec::with_capacity(10);
    for _ in 0..10 {
        let t = Instant::now();
        let (c, _, _) = env.fsym_json(&repo, &["TrigramIndex"]);
        warm.push(t.elapsed());
        assert_eq!(c, 0);
    }
    println!(
        "  fsym TrigramIndex: defs={} refs={} | cold CLI={cold_ms:.2}ms | warm CLI med={:.2}ms (p95={:.2}ms)",
        resp.defs.len(),
        resp.refs.len(),
        percentile_ms(&warm, 0.50),
        percentile_ms(&warm, 0.95),
    );
}

fn main() {
    let profile = if cfg!(debug_assertions) {
        "DEBUG (run release binary for real benchmark numbers!)"
    } else {
        "RELEASE"
    };
    println!("============================================================");
    println!("Ferret v2 Benchmark Suite [{profile}]");
    println!("Binary: {}", env::current_exe().unwrap().display());
    println!("============================================================");
    let _ = std::io::stdout().flush();

    let (_dir, origin, worktrees, total_files, _total_bytes) = generate_10k_repo_with_4_worktrees();
    let origin_git_dir = fs::canonicalize(origin.join(".git")).unwrap();

    let mut env = TestEnv::new();

    println!("\n[Worktree Registration & Cross-Worktree Blob Deduplication (10,000 files x 4 worktrees)]");
    let mut wt1_elapsed_ms = 0u64;
    for (idx, wt) in worktrees.iter().enumerate() {
        let t0 = Instant::now();
        let reg = env.index_worktree(wt);
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(reg.total_files, total_files);
        if idx == 0 {
            wt1_elapsed_ms = reg.elapsed_ms;
            assert!(reg.newly_indexed_blobs > 0);
        } else {
            assert_eq!(
                reg.newly_indexed_blobs, 0,
                "wt{} must reuse 100% of blobs!",
                idx + 1
            );
            assert_eq!(reg.reused_blobs, total_files);
        }
        println!(
            "  wt#{}: files={} new_blobs={:<5} reused_blobs={:<5} | daemon={:4}ms | CLI wall={:7.2}ms",
            idx + 1,
            reg.total_files,
            reg.newly_indexed_blobs,
            reg.reused_blobs,
            reg.elapsed_ms,
            wall_ms
        );
    }

    let status = env.status(&worktrees[0]);
    println!(
        "  Shared daemon PID={} | worktrees={} | unique_blobs={} | chunks={} | index_bytes={:.2} MiB",
        status.pid,
        status.worktrees.len(),
        status.unique_blobs,
        status.total_chunks,
        status.index_bytes as f64 / (1024.0 * 1024.0)
    );
    assert_eq!(status.unique_blobs, total_files);
    let _ = wt1_elapsed_ms;

    println!("\n[Solo Clean-Query Latency on 10,000-file Repo (CLI apples-to-apples, 15 iters)]");
    bench_solo_query(&env, &worktrees[0], "rare_literal", &["-n", "FERRET_RARE_NEEDLE_7742"], 3, 15);
    bench_solo_query(&env, &worktrees[0], "medium_literal", &["-n", "dispatch_telemetry_event"], 3, 15);
    bench_solo_query(&env, &worktrees[0], "ci_rare_literal", &["-n", "-i", "ferret_rare_needle_7742"], 3, 15);
    bench_solo_query(
        &env,
        &worktrees[0],
        "regex_alternation",
        &["-n", "FERRET_RARE_NEEDLE_7742|FERRET_RARE_NEEDLE_3319"],
        3,
        15,
    );
    bench_solo_query(&env, &worktrees[0], "files_only_-l", &["-l", "dispatch_telemetry_event"], 3, 15);
    bench_solo_query(&env, &worktrees[0], "type_rust_-t", &["-n", "-t", "rust", "dispatch_telemetry_event"], 3, 15);
    bench_solo_query(&env, &worktrees[0], "count_only_-c", &["-c", "dispatch_telemetry_event"], 3, 15);

    println!("\n[4-Concurrent Queries Across 4 Linked Worktrees (10 rounds)]");
    bench_4_concurrent(&env, &worktrees, "4x_rare_literal", &["-n", "FERRET_RARE_NEEDLE_7742"], 10);
    bench_4_concurrent(&env, &worktrees, "4x_medium_literal", &["-n", "dispatch_telemetry_event"], 10);
    bench_4_concurrent(
        &env,
        &worktrees,
        "4x_regex_alternation",
        &["-n", "FERRET_RARE_NEEDLE_7742|FERRET_RARE_NEEDLE_3319"],
        10,
    );

    bench_direct_ipc(&env, &origin_git_dir, &worktrees[0]);
    bench_fsym(&env, &worktrees[0]);

    // Warm restart persistence benchmark on 10,000-file repo
    env.stop_daemon(&worktrees[0]);
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if !env
            .cmd_ferret()
            .args(["status"])
            .arg(&worktrees[0])
            .output()
            .unwrap()
            .status
            .success()
        {
            break;
        }
        thread::sleep(Duration::from_millis(50));
    }
    let t_warm = Instant::now();
    let reg_warm = env.index_worktree(&worktrees[0]);
    let warm_wall_ms = t_warm.elapsed().as_secs_f64() * 1000.0;
    println!(
        "\n[Warm Restart Persistence (10,000 files from disk cache)]\n  ferret index wt#1 after stop: new_blobs={} reused_blobs={} | daemon={}ms | CLI wall={warm_wall_ms:.2}ms",
        reg_warm.newly_indexed_blobs, reg_warm.reused_blobs, reg_warm.elapsed_ms
    );

    // Ensure 10k daemon stops before running self-repo benchmark
    drop(env);

    bench_self_ferret_repo();
}
