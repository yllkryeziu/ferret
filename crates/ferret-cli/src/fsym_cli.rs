use std::env;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;

use ferret_proto::{
    ErrorCode, RegisterRequest, Request, Response, SymbolKind, SymbolRef, SymbolRequest,
    SymbolResponse,
};

use crate::client::{ensure_daemon, send_request, DEFAULT_START_TIMEOUT};
use crate::git_resolve::{make_absolute, repo_relative_path, resolve_repo};
use crate::sigpipe::{ignore_sigpipe, is_broken_pipe};

pub const DEFAULT_MAX_DEFS: usize = 10;
pub const DEFAULT_MAX_CALLS: usize = 50;
pub const DEFAULT_BODY_LINES: usize = 120;

/// Parsed CLI options for `fsym`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FsymArgs {
    pub symbol: String,
    pub path: Option<String>,
    pub kind: Option<SymbolKind>,
    pub max_defs: usize,
    pub max_calls: usize,
    pub body_lines: usize,
    pub json: bool,
}

/// Outcome of parsing `fsym` CLI arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FsymParseOutcome {
    Run(FsymArgs),
    Help,
    Version,
    Error(String),
}

pub const FSYM_USAGE: &str = "\
Usage: fsym <SYMBOL> [PATH] [OPTIONS]

Query symbol definitions (with enclosing bodies) and call sites via ferretd.

Arguments:
  <SYMBOL>                  Symbol name to look up
  [PATH]                    Optional file or directory path prefix filter

Options:
  -k, --kind <KIND>         Filter by symbol kind: fn, method, struct, class,
                            enum, trait, interface, type, const, macro, mod, var
      --max-defs <N>        Maximum definitions to return [default: 10]
      --max-calls <N>       Maximum call sites / references to return [default: 50]
      --body-lines <N>      Maximum lines per definition body [default: 120]
      --json                Output raw SymbolResponse as JSON
  -h, --help                Show this help message
  -V, --version             Show version";

/// Parses `fsym` arguments (excluding `argv[0]`).
pub fn parse_fsym_args<I, S>(args: I) -> FsymParseOutcome
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let raw: Vec<String> = args.into_iter().map(|s| s.as_ref().to_owned()).collect();
    if raw.is_empty() {
        return FsymParseOutcome::Error("missing required <SYMBOL> argument\n\n".to_string() + FSYM_USAGE);
    }

    let mut positionals: Vec<String> = Vec::new();
    let mut kind: Option<SymbolKind> = None;
    let mut max_defs = DEFAULT_MAX_DEFS;
    let mut max_calls = DEFAULT_MAX_CALLS;
    let mut body_lines = DEFAULT_BODY_LINES;
    let mut json = false;

    let mut i = 0;
    let mut positional_only = false;

    while i < raw.len() {
        let arg = &raw[i];
        i += 1;

        if positional_only {
            positionals.push(arg.clone());
            continue;
        }
        if arg == "--" {
            positional_only = true;
            continue;
        }
        if arg == "-h" || arg == "--help" {
            return FsymParseOutcome::Help;
        }
        if arg == "-V" || arg == "--version" {
            return FsymParseOutcome::Version;
        }

        if let Some(long) = arg.strip_prefix("--") {
            let (name, attached) = match long.split_once('=') {
                Some((k, v)) => (k, Some(v)),
                None => (long, None),
            };
            let take_val = |attached: Option<&str>, idx: &mut usize| -> Result<String, String> {
                if let Some(v) = attached {
                    Ok(v.to_owned())
                } else if *idx < raw.len() {
                    let v = raw[*idx].clone();
                    *idx += 1;
                    Ok(v)
                } else {
                    Err(format!("missing value for --{name}"))
                }
            };

            match name {
                "json" => {
                    if attached.is_some() {
                        return FsymParseOutcome::Error("--json does not take a value".into());
                    }
                    json = true;
                }
                "kind" => match take_val(attached, &mut i) {
                    Ok(v) => match SymbolKind::from_str(&v) {
                        Ok(k) => kind = Some(k),
                        Err(e) => return FsymParseOutcome::Error(e.to_string()),
                    },
                    Err(e) => return FsymParseOutcome::Error(e),
                },
                "max-defs" => match take_val(attached, &mut i) {
                    Ok(v) => match v.parse::<usize>() {
                        Ok(n) => max_defs = n,
                        Err(_) => {
                            return FsymParseOutcome::Error(format!("invalid --max-defs value: {v}"))
                        }
                    },
                    Err(e) => return FsymParseOutcome::Error(e),
                },
                "max-calls" | "max-call-sites" => match take_val(attached, &mut i) {
                    Ok(v) => match v.parse::<usize>() {
                        Ok(n) => max_calls = n,
                        Err(_) => {
                            return FsymParseOutcome::Error(format!("invalid --max-calls value: {v}"))
                        }
                    },
                    Err(e) => return FsymParseOutcome::Error(e),
                },
                "body-lines" | "body-max-lines" => match take_val(attached, &mut i) {
                    Ok(v) => match v.parse::<usize>() {
                        Ok(n) => body_lines = n,
                        Err(_) => {
                            return FsymParseOutcome::Error(format!(
                                "invalid --body-lines value: {v}"
                            ))
                        }
                    },
                    Err(e) => return FsymParseOutcome::Error(e),
                },
                other => return FsymParseOutcome::Error(format!("unknown option --{other}")),
            }
            continue;
        }

        if let Some(short) = arg.strip_prefix('-') {
            if short == "k" {
                if i < raw.len() {
                    let v = &raw[i];
                    i += 1;
                    match SymbolKind::from_str(v) {
                        Ok(k) => kind = Some(k),
                        Err(e) => return FsymParseOutcome::Error(e.to_string()),
                    }
                    continue;
                } else {
                    return FsymParseOutcome::Error("missing value for -k".into());
                }
            }
            if let Some(rest) = short.strip_prefix('k') {
                match SymbolKind::from_str(rest) {
                    Ok(k) => kind = Some(k),
                    Err(e) => return FsymParseOutcome::Error(e.to_string()),
                }
                continue;
            }
            return FsymParseOutcome::Error(format!("unknown option -{short}"));
        }

        positionals.push(arg.clone());
    }

    if positionals.is_empty() {
        return FsymParseOutcome::Error("missing required <SYMBOL> argument".into());
    }
    if positionals.len() > 2 {
        return FsymParseOutcome::Error(format!(
            "unexpected extra positional arguments: {:?}",
            &positionals[2..]
        ));
    }

    let symbol = positionals.remove(0);
    let path = positionals.into_iter().next();

    FsymParseOutcome::Run(FsymArgs {
        symbol,
        path,
        kind,
        max_defs,
        max_calls,
        body_lines,
        json,
    })
}

/// Entrypoint for the `fsym` binary.
pub fn run_fsym(raw_args: &[String]) -> i32 {
    ignore_sigpipe();

    let args = match parse_fsym_args(raw_args) {
        FsymParseOutcome::Run(a) => a,
        FsymParseOutcome::Help => {
            let _ = writeln!(io::stdout(), "{FSYM_USAGE}");
            return 0;
        }
        FsymParseOutcome::Version => {
            let _ = writeln!(io::stdout(), "fsym {}", env!("CARGO_PKG_VERSION"));
            return 0;
        }
        FsymParseOutcome::Error(msg) => {
            eprintln!("fsym: {msg}");
            return 2;
        }
    };

    let cwd = match env::current_dir() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("fsym: cannot determine current directory: {e}");
            return 2;
        }
    };

    // Resolve repository from `[PATH]` if given and inside a repo, falling back to `cwd`.
    let (repo, path_prefix) = match resolve_fsym_target(&cwd, args.path.as_deref()) {
        Ok(pair) => pair,
        Err(msg) => {
            eprintln!("fsym: {msg}");
            return 2;
        }
    };

    // Do NOT pass `--register` during auto-start here: `Request::Symbol` auto-registers
    // synchronously on `ferretd`, avoiding a duplicate background registration race.
    let mut stream = match ensure_daemon(&repo.git_common_dir, None, DEFAULT_START_TIMEOUT) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("fsym: {e}");
            return 2;
        }
    };

    let req = SymbolRequest {
        worktree_root: repo.worktree_root_string(),
        name: args.symbol.clone(),
        path_prefix,
        kind_filter: args.kind,
        max_defs: args.max_defs,
        max_call_sites: args.max_calls,
        body_max_lines: args.body_lines,
    };

    let mut resp = send_request(&mut stream, &Request::Symbol(req.clone()));

    // If daemon hasn't registered this worktree yet, register and retry once cleanly.
    if let Ok(Response::Error {
        code: ErrorCode::WorktreeNotFound,
        ..
    }) = &resp
    {
        if let Ok(mut reg_stream) = ensure_daemon(&repo.git_common_dir, None, DEFAULT_START_TIMEOUT)
        {
            if let Ok(Response::Register(_)) = send_request(
                &mut reg_stream,
                &Request::Register(RegisterRequest {
                    worktree_root: repo.worktree_root_string(),
                    force_reindex: false,
                }),
            ) {
                if let Ok(mut retry_stream) =
                    ensure_daemon(&repo.git_common_dir, None, DEFAULT_START_TIMEOUT)
                {
                    resp = send_request(&mut retry_stream, &Request::Symbol(req));
                }
            }
        }
    }

    let sym_resp = match resp {
        Ok(Response::Symbol(s)) => s,
        Ok(Response::Error { message, .. }) => {
            eprintln!("fsym: {message}");
            return 2;
        }
        Ok(other) => {
            eprintln!("fsym: unexpected response from ferretd: {other:?}");
            return 2;
        }
        Err(e) => {
            eprintln!("fsym: {e}");
            return 2;
        }
    };

    let found = !sym_resp.defs.is_empty() || !sym_resp.refs.is_empty();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    let write_res = if args.json {
        serde_json::to_writer_pretty(&mut out, &sym_resp)
            .map_err(io::Error::other)
            .and_then(|()| out.write_all(b"\n"))
            .and_then(|()| out.flush())
    } else {
        format_symbol_response(&mut out, &sym_resp).and_then(|()| out.flush())
    };

    if let Err(err) = write_res {
        if is_broken_pipe(&err) {
            return if found { 0 } else { 1 };
        }
        eprintln!("fsym: write error: {err}");
        return 2;
    }

    if !found && !args.json {
        eprintln!("fsym: no definitions or references found for `{}`", sym_resp.query);
    }

    if found {
        0
    } else {
        1
    }
}

fn resolve_fsym_target(
    cwd: &Path,
    raw_path: Option<&str>,
) -> Result<(crate::git_resolve::RepoLocation, Option<String>), String> {
    if let Some(p_str) = raw_path {
        let candidate = if Path::new(p_str).is_absolute() {
            PathBuf::from(p_str)
        } else {
            cwd.join(p_str)
        };
        if let Some(repo) = resolve_repo(&candidate) {
            let rel = repo_relative_path(&repo.worktree_root, &candidate).unwrap_or_default();
            let prefix = if rel.is_empty() { None } else { Some(rel) };
            return Ok((repo, prefix));
        }
        // Fallback: maybe `p_str` is a repo-relative prefix string while `cwd` is in the repo.
        if let Some(repo) = resolve_repo(cwd) {
            let abs = make_absolute(&candidate).unwrap_or(candidate);
            let rel = repo_relative_path(&repo.worktree_root, &abs)
                .unwrap_or_else(|| p_str.trim_start_matches("./").trim_end_matches('/').to_string());
            let prefix = if rel.is_empty() { None } else { Some(rel) };
            return Ok((repo, prefix));
        }
        return Err(format!("not inside a git repository: {p_str}"));
    }

    let repo = resolve_repo(cwd)
        .ok_or_else(|| format!("not inside a git repository: {}", cwd.display()))?;
    Ok((repo, None))
}

/// Renders a compact, scannable representation of `SymbolResponse`:
/// each definition with `kind`, `path:start-end`, and line-numbered full enclosing body,
/// followed by call sites / references grouped by file in ranked order.
pub fn format_symbol_response<W: Write>(out: &mut W, resp: &SymbolResponse) -> io::Result<()> {
    if !resp.defs.is_empty() {
        let shown = resp.defs.len();
        let total = resp.total_defs.max(shown);
        if total > shown {
            writeln!(out, "=== defs ({shown} of {total}) ===")?;
        } else {
            writeln!(out, "=== defs ({shown}) ===")?;
        }

        for (idx, def) in resp.defs.iter().enumerate() {
            if idx > 0 {
                writeln!(out)?;
            }
            writeln!(
                out,
                "[{}] {}:{}-{}",
                def.kind, def.path, def.start_line, def.end_line
            )?;

            let body_lines: Vec<&str> = def.body.lines().collect();
            let max_line_no = def.start_line.saturating_add(body_lines.len() as u32);
            let gutter_width = max_line_no.to_string().len().max(3);

            let mut body_has_truncation_marker = false;
            for (offset, line) in body_lines.iter().enumerate() {
                if offset + 1 == body_lines.len() && line.trim_start().starts_with("... (+") {
                    body_has_truncation_marker = true;
                    writeln!(out, "{:>width$} | {line}", "", width = gutter_width)?;
                } else {
                    let line_no = def.start_line.saturating_add(offset as u32);
                    writeln!(out, "{line_no:>gutter_width$} | {line}")?;
                }
            }
            if def.truncated_lines > 0 && !body_has_truncation_marker {
                writeln!(
                    out,
                    "{:>width$} | ... (+{} lines)",
                    "",
                    def.truncated_lines,
                    width = gutter_width
                )?;
            }
        }
    }

    if !resp.refs.is_empty() {
        if !resp.defs.is_empty() {
            writeln!(out)?;
        }
        let shown = resp.refs.len();
        let total = resp.total_refs.max(shown);
        if total > shown {
            writeln!(out, "=== refs ({shown} of {total}) ===")?;
        } else {
            writeln!(out, "=== refs ({shown}) ===")?;
        }

        // Group references by file while preserving ranked first-appearance order.
        let mut grouped: Vec<(&str, Vec<&SymbolRef>)> = Vec::new();
        for sym_ref in &resp.refs {
            if let Some((_, list)) = grouped.iter_mut().find(|(p, _)| *p == sym_ref.path) {
                list.push(sym_ref);
            } else {
                grouped.push((sym_ref.path.as_str(), vec![sym_ref]));
            }
        }

        for (path, items) in grouped {
            writeln!(out, "{path}:")?;
            for item in items {
                let tag = if item.is_call { "call" } else { "ref" };
                let snippet = item.snippet.trim();
                writeln!(out, "  {} [{tag}]: {snippet}", item.line)?;
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferret_proto::SymbolDef;

    #[test]
    fn parses_fsym_flags_in_any_order() {
        let res = parse_fsym_args([
            "--kind",
            "fn",
            "parse_index",
            "crates/ferret-git",
            "--max-defs=3",
            "--max-calls",
            "25",
            "--body-lines=60",
            "--json",
        ]);
        assert_eq!(
            res,
            FsymParseOutcome::Run(FsymArgs {
                symbol: "parse_index".into(),
                path: Some("crates/ferret-git".into()),
                kind: Some(SymbolKind::Function),
                max_defs: 3,
                max_calls: 25,
                body_lines: 60,
                json: true,
            })
        );

        let short = parse_fsym_args(["-k", "struct", "BlobId"]);
        assert_eq!(
            short,
            FsymParseOutcome::Run(FsymArgs {
                symbol: "BlobId".into(),
                path: None,
                kind: Some(SymbolKind::Struct),
                max_defs: DEFAULT_MAX_DEFS,
                max_calls: DEFAULT_MAX_CALLS,
                body_lines: DEFAULT_BODY_LINES,
                json: false,
            })
        );

        assert!(matches!(parse_fsym_args(["--help"]), FsymParseOutcome::Help));
        assert!(matches!(
            parse_fsym_args(["--kind", "bogus", "foo"]),
            FsymParseOutcome::Error(_)
        ));
    }

    #[test]
    fn formats_defs_and_grouped_refs_cleanly() {
        let resp = SymbolResponse {
            query: "parse_index".into(),
            defs: vec![SymbolDef {
                name: "parse_index".into(),
                kind: SymbolKind::Function,
                path: "crates/ferret-git/src/index.rs".into(),
                start_line: 10,
                end_line: 12,
                signature: "pub fn parse_index(raw: &[u8])".into(),
                body: "pub fn parse_index(raw: &[u8]) {\n    do_work(raw)\n}".into(),
                truncated_lines: 0,
            }],
            refs: vec![
                SymbolRef {
                    path: "crates/ferret-daemon/src/state.rs".into(),
                    line: 42,
                    is_call: true,
                    snippet: "    let entries = parse_index(&bytes)?;".into(),
                },
                SymbolRef {
                    path: "crates/ferret-git/src/lib.rs".into(),
                    line: 5,
                    is_call: false,
                    snippet: "pub use index::parse_index;".into(),
                },
                SymbolRef {
                    path: "crates/ferret-daemon/src/state.rs".into(),
                    line: 99,
                    is_call: true,
                    snippet: "    parse_index(&other)".into(),
                },
            ],
            total_defs: 1,
            total_refs: 3,
            elapsed_us: 150,
        };

        let mut buf = Vec::new();
        format_symbol_response(&mut buf, &resp).unwrap();
        let text = String::from_utf8(buf).unwrap();

        let expected = "\
=== defs (1) ===
[fn] crates/ferret-git/src/index.rs:10-12
 10 | pub fn parse_index(raw: &[u8]) {
 11 |     do_work(raw)
 12 | }

=== refs (3) ===
crates/ferret-daemon/src/state.rs:
  42 [call]: let entries = parse_index(&bytes)?;
  99 [call]: parse_index(&other)
crates/ferret-git/src/lib.rs:
  5 [ref]: pub use index::parse_index;
";
        assert_eq!(text, expected);
    }
}
