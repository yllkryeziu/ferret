use std::io::{self, Write};

use ferret_proto::{ErrorCode, SearchEvent};

use crate::rg_args::{OutputMode, ParsedRgArgs};
use crate::rg_bypass::PathMapper;

const ANSI_RESET: &str = "\x1b[0m";
const ANSI_PATH: &str = "\x1b[0m\x1b[35m";
const ANSI_LINE_NO: &str = "\x1b[0m\x1b[32m";
const ANSI_MATCH: &str = "\x1b[0m\x1b[1m\x1b[31m";

/// Configuration controlling exact `rg`-compatible rendering of `SearchEvent` streams.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormatOptions {
    pub output_mode: OutputMode,
    pub show_filename: bool,
    pub show_line_number: bool,
    pub heading: bool,
    pub has_context: bool,
    pub use_color: bool,
}

impl FormatOptions {
    pub fn from_parsed(parsed: &ParsedRgArgs, stdout_is_tty: bool) -> Self {
        Self {
            output_mode: parsed.output_mode,
            show_filename: parsed.effective_with_filename(),
            show_line_number: parsed.effective_line_number(stdout_is_tty),
            heading: parsed.effective_heading(stdout_is_tty),
            has_context: parsed.has_context(),
            use_color: parsed.effective_color(stdout_is_tty),
        }
    }
}

/// Terminal outcome produced after consuming a stream of `SearchEvent`s.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FormatOutcome {
    /// Completed cleanly (`matched == true` => exit code 0, `false` => exit code 1).
    Done { matched: bool },
    /// Remote error from `ferretd` (exit code 2).
    Error { code: ErrorCode, message: String },
}

/// Stateful streaming formatter turning `ferret_proto::SearchEvent` frames into exact
/// `rg`-compatible output.
pub struct RgFormatter {
    opts: FormatOptions,
    mapper: PathMapper,
    current_file: Option<String>,
    last_line_number: Option<u32>,
    any_output: bool,
    any_match: bool,
    /// Fallback aggregation if a daemon streams `MatchLine`s when `-l`/`-c` is active.
    pending_file_count: Option<(String, usize)>,
}

impl RgFormatter {
    pub fn new(opts: FormatOptions, mapper: PathMapper) -> Self {
        Self {
            opts,
            mapper,
            current_file: None,
            last_line_number: None,
            any_output: false,
            any_match: false,
            pending_file_count: None,
        }
    }

    /// Returns `true` if any bytes have already been written to the output sink.
    #[inline]
    pub fn has_written_output(&self) -> bool {
        self.any_output
    }

    /// Returns `true` if any match has been observed so far.
    #[inline]
    pub fn has_matched(&self) -> bool {
        self.any_match
    }

    /// Formats a single `SearchEvent` into `out`.
    ///
    /// Returns `Ok(Some(outcome))` on a terminal event (`Done` or `Error`), or `Ok(None)`
    /// to keep reading frames. Propagates `io::Error` (including `BrokenPipe`) directly so
    /// callers can stop immediately on `| head`.
    pub fn write_event<W: Write>(
        &mut self,
        out: &mut W,
        event: SearchEvent,
    ) -> io::Result<Option<FormatOutcome>> {
        match event {
            SearchEvent::MatchFile { path, match_count } => {
                self.flush_pending_file_count(out)?;
                let dp = self.mapper.display(&path);
                match self.opts.output_mode {
                    OutputMode::FilesWithMatches => {
                        self.any_match = true;
                        self.write_path(out, &dp)?;
                        out.write_all(b"\n")?;
                        self.any_output = true;
                    }
                    OutputMode::Count => {
                        if match_count > 0 {
                            self.any_match = true;
                            if self.opts.show_filename {
                                self.write_path(out, &dp)?;
                                out.write_all(b":")?;
                            }
                            writeln!(out, "{match_count}")?;
                            self.any_output = true;
                        }
                    }
                    OutputMode::Standard => {
                        // Normally not emitted in standard mode, but handle defensively.
                        if match_count > 0 {
                            self.any_match = true;
                        }
                    }
                }
                Ok(None)
            }

            SearchEvent::MatchLine {
                path,
                line_number,
                line,
                match_ranges,
            } => {
                self.any_match = true;
                let dp = self.mapper.display(&path);

                // Defensive fallback in case a daemon sends MatchLine in `-l` or `-c` mode.
                match self.opts.output_mode {
                    OutputMode::FilesWithMatches => {
                        if self.current_file.as_deref() != Some(dp.as_str()) {
                            self.write_path(out, &dp)?;
                            out.write_all(b"\n")?;
                            self.current_file = Some(dp);
                            self.any_output = true;
                        }
                        return Ok(None);
                    }
                    OutputMode::Count => {
                        match &mut self.pending_file_count {
                            Some((cur, cnt)) if cur == &dp => *cnt += 1,
                            _ => {
                                self.flush_pending_file_count(out)?;
                                self.pending_file_count = Some((dp, 1));
                            }
                        }
                        return Ok(None);
                    }
                    OutputMode::Standard => {}
                }

                self.write_transition_if_needed(out, &dp, line_number)?;
                if !self.opts.heading && self.opts.show_filename {
                    self.write_path(out, &dp)?;
                    out.write_all(b":")?;
                }
                if self.opts.show_line_number {
                    self.write_line_number(out, line_number)?;
                    out.write_all(b":")?;
                }
                let text = strip_trailing_newline(&line);
                self.write_highlighted_line(out, text, &match_ranges)?;
                out.write_all(b"\n")?;
                self.last_line_number = Some(line_number);
                self.any_output = true;
                Ok(None)
            }

            SearchEvent::ContextLine {
                path,
                line_number,
                line,
            } => {
                if self.opts.output_mode != OutputMode::Standard {
                    return Ok(None);
                }
                let dp = self.mapper.display(&path);
                self.write_transition_if_needed(out, &dp, line_number)?;
                if !self.opts.heading && self.opts.show_filename {
                    self.write_path(out, &dp)?;
                    out.write_all(b"-")?;
                }
                if self.opts.show_line_number {
                    self.write_line_number(out, line_number)?;
                    out.write_all(b"-")?;
                }
                let text = strip_trailing_newline(&line);
                out.write_all(text.as_bytes())?;
                out.write_all(b"\n")?;
                self.last_line_number = Some(line_number);
                self.any_output = true;
                Ok(None)
            }

            SearchEvent::Summary { .. } => Ok(None),

            SearchEvent::Done { matched } => {
                self.flush_pending_file_count(out)?;
                self.any_match |= matched;
                Ok(Some(FormatOutcome::Done {
                    matched: self.any_match,
                }))
            }

            SearchEvent::Error { code, message } => {
                self.flush_pending_file_count(out)?;
                Ok(Some(FormatOutcome::Error { code, message }))
            }
        }
    }

    /// Flushes any pending `-c` count accumulation (e.g. if stream ends cleanly without `Done`).
    pub fn finish<W: Write>(&mut self, out: &mut W) -> io::Result<()> {
        self.flush_pending_file_count(out)
    }

    fn flush_pending_file_count<W: Write>(&mut self, out: &mut W) -> io::Result<()> {
        if let Some((dp, count)) = self.pending_file_count.take() {
            if count > 0 {
                if self.opts.show_filename {
                    self.write_path(out, &dp)?;
                    out.write_all(b":")?;
                }
                writeln!(out, "{count}")?;
                self.any_output = true;
            }
        }
        Ok(())
    }

    fn write_transition_if_needed<W: Write>(
        &mut self,
        out: &mut W,
        dp: &str,
        line_number: u32,
    ) -> io::Result<()> {
        let same_file = self.current_file.as_deref() == Some(dp);
        if !same_file {
            if self.any_output {
                if self.opts.heading {
                    out.write_all(b"\n")?;
                } else if self.opts.has_context {
                    out.write_all(b"--\n")?;
                }
            }
            if self.opts.heading && self.opts.show_filename {
                self.write_path(out, dp)?;
                out.write_all(b"\n")?;
            }
            self.current_file = Some(dp.to_string());
            self.last_line_number = None;
        } else if self.opts.has_context {
            if let Some(prev) = self.last_line_number {
                if line_number > prev.saturating_add(1) {
                    out.write_all(b"--\n")?;
                }
            }
        }
        Ok(())
    }

    fn write_path<W: Write>(&self, out: &mut W, path: &str) -> io::Result<()> {
        if self.opts.use_color {
            out.write_all(ANSI_PATH.as_bytes())?;
            out.write_all(path.as_bytes())?;
            out.write_all(ANSI_RESET.as_bytes())
        } else {
            out.write_all(path.as_bytes())
        }
    }

    fn write_line_number<W: Write>(&self, out: &mut W, line_number: u32) -> io::Result<()> {
        if self.opts.use_color {
            write!(out, "{ANSI_LINE_NO}{line_number}{ANSI_RESET}")
        } else {
            write!(out, "{line_number}")
        }
    }

    fn write_highlighted_line<W: Write>(
        &self,
        out: &mut W,
        text: &str,
        match_ranges: &[(usize, usize)],
    ) -> io::Result<()> {
        if !self.opts.use_color || match_ranges.is_empty() {
            return out.write_all(text.as_bytes());
        }

        let bytes = text.as_bytes();
        let mut cursor = 0usize;
        for &(start, end) in match_ranges {
            if start >= end || start < cursor || end > bytes.len() {
                continue;
            }
            if start > cursor {
                out.write_all(&bytes[cursor..start])?;
            }
            out.write_all(ANSI_MATCH.as_bytes())?;
            out.write_all(&bytes[start..end])?;
            out.write_all(ANSI_RESET.as_bytes())?;
            cursor = end;
        }
        if cursor < bytes.len() {
            out.write_all(&bytes[cursor..])?;
        }
        Ok(())
    }
}

#[inline]
fn strip_trailing_newline(line: &str) -> &str {
    let s = line.strip_suffix('\n').unwrap_or(line);
    s.strip_suffix('\r').unwrap_or(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rg_args::{parse_rg_args, ParseOutcome};

    fn run_format(args: &[&str], tty: bool, mapper: PathMapper, events: Vec<SearchEvent>) -> (String, Option<FormatOutcome>) {
        let parsed = match parse_rg_args(args) {
            ParseOutcome::Supported(p) => p,
            ParseOutcome::Bypass(r) => panic!("unexpected bypass: {r}"),
        };
        let opts = FormatOptions::from_parsed(&parsed, tty);
        let mut fmt = RgFormatter::new(opts, mapper);
        let mut buf = Vec::new();
        let mut outcome = None;
        for ev in events {
            if let Some(done) = fmt.write_event(&mut buf, ev).unwrap() {
                outcome = Some(done);
                break;
            }
        }
        fmt.finish(&mut buf).unwrap();
        (String::from_utf8(buf).unwrap(), outcome)
    }

    #[test]
    fn formats_standard_pipe_mode_with_and_without_line_numbers() {
        let events = vec![
            SearchEvent::MatchLine {
                path: "a.txt".into(),
                line_number: 3,
                line: "foo bar".into(),
                match_ranges: vec![(0, 3)],
            },
            SearchEvent::MatchLine {
                path: "sub/b.txt".into(),
                line_number: 2,
                line: "foo qux".into(),
                match_ranges: vec![(0, 3)],
            },
            SearchEvent::Done { matched: true },
        ];

        // With -n (piped)
        let (out, outcome) = run_format(&["-n", "foo"], false, PathMapper::from_cwd(String::new()), events.clone());
        assert_eq!(out, "a.txt:3:foo bar\nsub/b.txt:2:foo qux\n");
        assert_eq!(outcome, Some(FormatOutcome::Done { matched: true }));

        // Without -n (piped -> matches real rg: omits line numbers!)
        let (out, _) = run_format(&["foo"], false, PathMapper::from_cwd(String::new()), events.clone());
        assert_eq!(out, "a.txt:foo bar\nsub/b.txt:foo qux\n");

        // With -N explicitly (TTY enables heading & color by default unless disabled)
        let (out, _) = run_format(&["-N", "foo"], true, PathMapper::from_cwd(String::new()), events.clone());
        assert!(out.contains("foo\x1b[0m bar"));
        assert!(!out.contains(":3:"));
        let (out, _) = run_format(&["-N", "--no-heading", "--color=never", "foo"], true, PathMapper::from_cwd(String::new()), events.clone());
        assert_eq!(out, "a.txt:foo bar\nsub/b.txt:foo qux\n");

        // With -I (no filename) + -n
        let (out, _) = run_format(&["-n", "-I", "foo"], false, PathMapper::from_cwd(String::new()), events);
        assert_eq!(out, "3:foo bar\n2:foo qux\n");
    }

    #[test]
    fn formats_context_groups_and_separators_matching_real_rg() {
        let events = vec![
            SearchEvent::ContextLine { path: "a.txt".into(), line_number: 2, line: "two".into() },
            SearchEvent::MatchLine { path: "a.txt".into(), line_number: 3, line: "foo bar".into(), match_ranges: vec![] },
            SearchEvent::ContextLine { path: "a.txt".into(), line_number: 4, line: "four".into() },
            SearchEvent::ContextLine { path: "a.txt".into(), line_number: 6, line: "six".into() },
            SearchEvent::MatchLine { path: "a.txt".into(), line_number: 7, line: "foo baz".into(), match_ranges: vec![] },
            SearchEvent::ContextLine { path: "a.txt".into(), line_number: 8, line: "eight".into() },
            SearchEvent::ContextLine { path: "sub/b.txt".into(), line_number: 1, line: "alpha".into() },
            SearchEvent::MatchLine { path: "sub/b.txt".into(), line_number: 2, line: "foo qux".into(), match_ranges: vec![] },
            SearchEvent::ContextLine { path: "sub/b.txt".into(), line_number: 3, line: "omega".into() },
            SearchEvent::Done { matched: true },
        ];

        // Non-heading context mode: `--` between intra-file gaps AND between files!
        let (out, _) = run_format(&["-n", "-C", "1", "foo"], false, PathMapper::from_cwd(String::new()), events.clone());
        assert_eq!(
            out,
            "a.txt-2-two\na.txt:3:foo bar\na.txt-4-four\n--\na.txt-6-six\na.txt:7:foo baz\na.txt-8-eight\n--\nsub/b.txt-1-alpha\nsub/b.txt:2:foo qux\nsub/b.txt-3-omega\n"
        );

        // Heading context mode: `--` between intra-file gaps, blank line between files!
        let (out, _) = run_format(&["-n", "--heading", "-C", "1", "foo"], false, PathMapper::from_cwd(String::new()), events);
        assert_eq!(
            out,
            "a.txt\n2-two\n3:foo bar\n4-four\n--\n6-six\n7:foo baz\n8-eight\n\nsub/b.txt\n1-alpha\n2:foo qux\n3-omega\n"
        );
    }

    #[test]
    fn formats_files_with_matches_and_counts() {
        let events = vec![
            SearchEvent::MatchFile { path: "a.txt".into(), match_count: 2 },
            SearchEvent::MatchFile { path: "sub/b.txt".into(), match_count: 1 },
            SearchEvent::Done { matched: true },
        ];

        let (out_l, _) = run_format(&["-l", "foo"], false, PathMapper::from_cwd(String::new()), events.clone());
        assert_eq!(out_l, "a.txt\nsub/b.txt\n");

        let (out_c, _) = run_format(&["-c", "foo"], false, PathMapper::from_cwd(String::new()), events.clone());
        assert_eq!(out_c, "a.txt:2\nsub/b.txt:1\n");

        let (out_ci, _) = run_format(&["-c", "-I", "foo"], false, PathMapper::from_cwd(String::new()), events);
        assert_eq!(out_ci, "2\n1\n");
    }

    #[test]
    fn formats_ansi_colors_matching_ripgrep_escape_codes() {
        let events = vec![
            SearchEvent::MatchLine {
                path: "a.txt".into(),
                line_number: 1,
                line: "say foo ok".into(),
                match_ranges: vec![(4, 7)],
            },
            SearchEvent::Done { matched: true },
        ];
        let (out, _) = run_format(&["-n", "--color=always", "foo"], false, PathMapper::from_cwd(String::new()), events);
        assert_eq!(
            out,
            "\x1b[0m\x1b[35ma.txt\x1b[0m:\x1b[0m\x1b[32m1\x1b[0m:say \x1b[0m\x1b[1m\x1b[31mfoo\x1b[0m ok\n"
        );
    }

    #[test]
    fn propagates_error_and_zero_match_done() {
        let (out, outcome) = run_format(
            &["-n", "missing"],
            false,
            PathMapper::from_cwd(String::new()),
            vec![SearchEvent::Done { matched: false }],
        );
        assert!(out.is_empty());
        assert_eq!(outcome, Some(FormatOutcome::Done { matched: false }));

        let (_, outcome) = run_format(
            &["-n", "[bad"],
            false,
            PathMapper::from_cwd(String::new()),
            vec![SearchEvent::Error {
                code: ErrorCode::InvalidRegex,
                message: "unclosed group".into(),
            }],
        );
        assert_eq!(
            outcome,
            Some(FormatOutcome::Error {
                code: ErrorCode::InvalidRegex,
                message: "unclosed group".into(),
            })
        );
    }
}
