use std::env;
use std::io::{self, BufWriter, Write};
use std::os::unix::net::UnixStream;
use std::path::Path;

use ferret_proto::{ErrorCode, RegisterRequest, Request, Response, SearchRequest};

use crate::client::{
    connect, is_truthy_env, send_request, stream_search, trigger_background_warmup, StreamControl,
};
use crate::rg_args::{parse_rg_args, ParseOutcome};
use crate::rg_bypass::{
    decide_route, exec_real_rg, DaemonRoute, RouteContext, RouteDecision, BYPASS_GUARD_ENV,
};
use crate::rg_format::{FormatOptions, FormatOutcome, RgFormatter};
use crate::sigpipe::{ignore_sigpipe, is_broken_pipe, stdout_is_tty};

/// Entrypoint for the `ferret-rg` transparent drop-in `rg` shim binary.
///
/// Returns the desired Unix exit code (`0` matched, `1` no match, `2` error), or replaces
/// the process image directly via `exec` when bypassing to real `rg`.
pub fn run_ferret_rg(raw_args: &[String]) -> i32 {
    ignore_sigpipe();

    if env::var_os(BYPASS_GUARD_ENV).is_some() {
        eprintln!("ferret-rg: recursive invocation detected ({BYPASS_GUARD_ENV} is set)");
        return 2;
    }

    if is_truthy_env("FERRET_BYPASS") {
        return bypass_or_error(raw_args);
    }

    let parsed = match parse_rg_args(raw_args) {
        ParseOutcome::Supported(p) => p,
        ParseOutcome::Bypass(_) => return bypass_or_error(raw_args),
    };

    let cwd = match env::current_dir() {
        Ok(d) => d,
        Err(_) => return bypass_or_error(raw_args),
    };

    let bypass_env = env::var("FERRET_BYPASS").ok();
    let mut ctx = RouteContext::from_process(&cwd);
    ctx.bypass_env = bypass_env.as_deref();

    let route = match decide_route(&parsed, &ctx) {
        RouteDecision::UseDaemon(r) => r,
        RouteDecision::Bypass(_) => return bypass_or_error(raw_args),
    };

    let stream = match connect(&route.repo.git_common_dir) {
        Ok(s) => s,
        Err(_) => {
            // Daemon isn't reachable yet: kick off non-blocking background warmup and
            // fall back seamlessly to real `rg` so this query pays zero startup wait.
            trigger_background_warmup(&route.repo.git_common_dir, &route.repo.worktree_root);
            return bypass_or_error(raw_args);
        }
    };

    let is_tty = stdout_is_tty();
    let req = parsed.to_search_request(
        route.repo.worktree_root_string(),
        is_tty,
        route.search_paths.clone(),
    );
    let opts = FormatOptions::from_parsed(&parsed, is_tty);

    execute_daemon_search(stream, &route, &req, opts, raw_args, true)
}

fn execute_daemon_search(
    stream: UnixStream,
    route: &DaemonRoute,
    req: &SearchRequest,
    opts: FormatOptions,
    raw_args: &[String],
    allow_auto_register: bool,
) -> i32 {
    let stdout = io::stdout();
    let mut out = BufWriter::with_capacity(8 * 1024, stdout.lock());
    let mut formatter = RgFormatter::new(opts.clone(), route.path_mapper.clone());
    let mut terminal: Option<FormatOutcome> = None;
    let mut lines_since_flush = 0usize;
    let mut broken_pipe = false;

    let res = stream_search(stream, req, |ev| {
        match formatter.write_event(&mut out, ev) {
            Ok(Some(done)) => {
                terminal = Some(done);
                Ok(StreamControl::Stop)
            }
            Ok(None) => {
                lines_since_flush += 1;
                // Flush early batches promptly so `ferret-rg foo | head -n 5` closes the
                // pipe immediately and triggers instant cancellation on `ferretd`.
                if lines_since_flush >= 16 {
                    lines_since_flush = 0;
                    if let Err(err) = out.flush() {
                        if is_broken_pipe(&err) {
                            broken_pipe = true;
                            return Ok(StreamControl::Stop);
                        }
                        return Err(err);
                    }
                }
                Ok(StreamControl::Continue)
            }
            Err(err) if is_broken_pipe(&err) => {
                broken_pipe = true;
                Ok(StreamControl::Stop)
            }
            Err(err) => Err(err),
        }
    });

    if broken_pipe {
        return if formatter.has_matched() { 0 } else { 1 };
    }

    match res {
        Ok(Ok(())) => {
            if let Err(err) = formatter.finish(&mut out) {
                if is_broken_pipe(&err) {
                    return if formatter.has_matched() { 0 } else { 1 };
                }
                eprintln!("ferret-rg: write error: {err}");
                return 2;
            }
            if let Err(err) = out.flush() {
                if is_broken_pipe(&err) {
                    return if formatter.has_matched() { 0 } else { 1 };
                }
                eprintln!("ferret-rg: flush error: {err}");
                return 2;
            }
            drop(out);

            match terminal {
                Some(FormatOutcome::Done { matched }) => {
                    if matched {
                        0
                    } else {
                        1
                    }
                }
                Some(FormatOutcome::Error { code, message }) => {
                    // If the daemon doesn't know this linked worktree yet, register it once
                    // and transparently retry the search!
                    if code == ErrorCode::WorktreeNotFound
                        && allow_auto_register
                        && !formatter.has_written_output()
                    {
                        if let Some(new_stream) = try_register_and_reconnect(
                            &route.repo.git_common_dir,
                            &route.repo.worktree_root,
                        ) {
                            return execute_daemon_search(
                                new_stream,
                                route,
                                req,
                                opts,
                                raw_args,
                                false,
                            );
                        }
                    }

                    // Surface regex/request errors directly with exit code 2 (matching `rg`).
                    if matches!(code, ErrorCode::InvalidRegex | ErrorCode::InvalidRequest) {
                        eprintln!("rg: {message}");
                        return 2;
                    }

                    // For transient daemon/IO errors before any stdout was emitted, bypass cleanly.
                    if !formatter.has_written_output() {
                        return bypass_or_error(raw_args);
                    }
                    eprintln!("ferret-rg: {message}");
                    2
                }
                None => {
                    if formatter.has_matched() {
                        0
                    } else if !formatter.has_written_output() {
                        bypass_or_error(raw_args)
                    } else {
                        1
                    }
                }
            }
        }
        Ok(Err(io_err)) => {
            if is_broken_pipe(&io_err) {
                return if formatter.has_matched() { 0 } else { 1 };
            }
            eprintln!("ferret-rg: stdout error: {io_err}");
            2
        }
        Err(_) => {
            drop(out);
            if !formatter.has_written_output() {
                return bypass_or_error(raw_args);
            }
            2
        }
    }
}

fn try_register_and_reconnect(git_common_dir: &Path, worktree_root: &Path) -> Option<UnixStream> {
    let mut reg_stream = connect(git_common_dir).ok()?;
    let resp = send_request(
        &mut reg_stream,
        &Request::Register(RegisterRequest {
            worktree_root: worktree_root.to_string_lossy().into_owned(),
            force_reindex: false,
        }),
    )
    .ok()?;
    match resp {
        Response::Register(_) => connect(git_common_dir).ok(),
        _ => None,
    }
}

fn bypass_or_error(raw_args: &[String]) -> i32 {
    let err = exec_real_rg(raw_args);
    eprintln!("ferret-rg: {err}");
    2
}
