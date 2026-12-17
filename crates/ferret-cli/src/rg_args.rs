use ferret_proto::{SearchFlags, SearchRequest};

/// Output mode selected by `-l` / `-c` (or standard line output).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OutputMode {
    #[default]
    Standard,
    FilesWithMatches,
    Count,
}

/// Case-sensitivity mode selected by `-i` / `-s` / `-S` (last flag wins).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CaseMode {
    #[default]
    Sensitive,
    Insensitive,
    Smart,
}

/// Color mode selected by `--color`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorWhen {
    #[default]
    Auto,
    Never,
    Always,
    Ansi,
}

/// Parsed ripgrep arguments that `ferret-rg` natively accelerates via `ferretd`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedRgArgs {
    pub pattern: String,
    pub extra_patterns: Vec<String>,
    pub paths: Vec<String>,

    pub case_mode: CaseMode,
    pub fixed_strings: bool,
    pub word_regexp: bool,

    pub output_mode: OutputMode,
    pub line_number: Option<bool>,
    pub heading: Option<bool>,
    pub with_filename: Option<bool>,
    pub color: ColorWhen,

    pub include_hidden: bool,
    pub no_ignore: bool,
    pub globs: Vec<String>,
    pub types: Vec<String>,
    pub types_not: Vec<String>,

    pub before_context: usize,
    pub after_context: usize,
    pub max_count: Option<usize>,
}

impl ParsedRgArgs {
    /// Converts these parsed CLI flags into a `ferret_proto::SearchFlags`, resolving
    /// effective `line_number` using `stdout_is_tty` and setting `paths` to the
    /// repo-relative path prefixes computed by the router.
    pub fn to_search_flags(&self, stdout_is_tty: bool, repo_paths: Vec<String>) -> SearchFlags {
        SearchFlags {
            case_insensitive: self.case_mode == CaseMode::Insensitive,
            smart_case: self.case_mode == CaseMode::Smart,
            fixed_strings: self.fixed_strings,
            word_regexp: self.word_regexp,
            files_with_matches: self.output_mode == OutputMode::FilesWithMatches,
            count_only: self.output_mode == OutputMode::Count,
            line_number: self.effective_line_number(stdout_is_tty),
            include_hidden: self.include_hidden,
            no_ignore: self.no_ignore,
            globs: self.globs.clone(),
            types: self.types.clone(),
            types_not: self.types_not.clone(),
            before_context: self.before_context,
            after_context: self.after_context,
            max_count: self.max_count,
            max_files: None,
            paths: repo_paths,
        }
    }

    /// Builds the `SearchRequest` sent to `ferretd`.
    pub fn to_search_request(
        &self,
        worktree_root: String,
        stdout_is_tty: bool,
        repo_paths: Vec<String>,
    ) -> SearchRequest {
        SearchRequest {
            worktree_root,
            pattern: self.pattern.clone(),
            extra_patterns: self.extra_patterns.clone(),
            flags: self.to_search_flags(stdout_is_tty, repo_paths),
            top_k: None,
        }
    }

    /// Effective line-number setting matching ripgrep: enabled by default on a TTY,
    /// disabled by default when stdout is piped, overridden by `-n`/`-N`.
    #[inline]
    pub fn effective_line_number(&self, stdout_is_tty: bool) -> bool {
        self.line_number.unwrap_or(stdout_is_tty)
    }

    /// Effective heading setting matching ripgrep: enabled by default on a TTY in standard
    /// output mode, disabled when piped, overridden by `--heading`/`--no-heading`.
    #[inline]
    pub fn effective_heading(&self, stdout_is_tty: bool) -> bool {
        if self.output_mode != OutputMode::Standard {
            return false;
        }
        self.heading.unwrap_or(stdout_is_tty)
    }

    /// Effective filename display setting: defaults to `true` for directory/multi-file search,
    /// overridden by `-H`/`--with-filename` and `-I`/`--no-filename`.
    #[inline]
    pub fn effective_with_filename(&self) -> bool {
        self.with_filename.unwrap_or(true)
    }

    /// Effective ANSI color enablement.
    #[inline]
    pub fn effective_color(&self, stdout_is_tty: bool) -> bool {
        match self.color {
            ColorWhen::Always | ColorWhen::Ansi => true,
            ColorWhen::Never => false,
            ColorWhen::Auto => stdout_is_tty,
        }
    }

    /// Returns `true` if any context lines (`-A`, `-B`, `-C`) were requested.
    #[inline]
    pub fn has_context(&self) -> bool {
        self.before_context > 0 || self.after_context > 0
    }
}

/// Outcome of parsing `rg` command-line arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseOutcome {
    /// All flags are supported by `ferretd`; proceed with routing.
    Supported(ParsedRgArgs),
    /// An unsupported flag, malformed argument, or missing pattern requires bypassing
    /// directly to real `rg` for 100% fidelity.
    Bypass(String),
}

/// Parses real `rg` CLI arguments (excluding `argv[0]`).
///
/// Any unknown or unsupported flag (such as `-P`, `-U`, `--multiline`, `-z`, `--binary`,
/// `-a`, `--replace`, `--json`, `--vimgrep`, `-o`, `-v/--invert-match`, `--passthru`,
/// `-f/--file`, `--files`, `-uuu`, `--help`, `--version`, etc.) cleanly yields
/// `ParseOutcome::Bypass(reason)`.
pub fn parse_rg_args<I, S>(args: I) -> ParseOutcome
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let raw: Vec<String> = args.into_iter().map(|s| s.as_ref().to_owned()).collect();

    let mut regexps: Vec<String> = Vec::new();
    let mut positionals: Vec<String> = Vec::new();

    let mut case_mode = CaseMode::Sensitive;
    let mut fixed_strings = false;
    let mut word_regexp = false;
    let mut output_mode = OutputMode::Standard;
    let mut line_number: Option<bool> = None;
    let mut heading: Option<bool> = None;
    let mut with_filename: Option<bool> = None;
    let mut color = ColorWhen::Auto;
    let mut include_hidden = false;
    let mut no_ignore = false;
    let mut unrestricted_count: usize = 0;

    let mut globs: Vec<String> = Vec::new();
    let mut types: Vec<String> = Vec::new();
    let mut types_not: Vec<String> = Vec::new();

    let mut context_all: Option<usize> = None;
    let mut before_override: Option<usize> = None;
    let mut after_override: Option<usize> = None;
    let mut max_count: Option<usize> = None;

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

        // Single `-` is a positional argument (stdin path or literal pattern).
        if arg == "-" || !arg.starts_with('-') {
            positionals.push(arg.clone());
            continue;
        }

        // Long option: `--...`
        if let Some(long) = arg.strip_prefix("--") {
            let (name, attached_val) = match long.split_once('=') {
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

            let reject_attached = |attached: Option<&str>| -> Result<(), String> {
                if attached.is_some() {
                    Err(format!("unexpected value for --{name}"))
                } else {
                    Ok(())
                }
            };

            match name {
                "line-number" => {
                    if let Err(r) = reject_attached(attached_val) {
                        return ParseOutcome::Bypass(r);
                    }
                    line_number = Some(true);
                }
                "no-line-number" => {
                    if let Err(r) = reject_attached(attached_val) {
                        return ParseOutcome::Bypass(r);
                    }
                    line_number = Some(false);
                }
                "files-with-matches" => {
                    if let Err(r) = reject_attached(attached_val) {
                        return ParseOutcome::Bypass(r);
                    }
                    output_mode = OutputMode::FilesWithMatches;
                }
                "count" => {
                    if let Err(r) = reject_attached(attached_val) {
                        return ParseOutcome::Bypass(r);
                    }
                    output_mode = OutputMode::Count;
                }
                "ignore-case" => {
                    if let Err(r) = reject_attached(attached_val) {
                        return ParseOutcome::Bypass(r);
                    }
                    case_mode = CaseMode::Insensitive;
                }
                "case-sensitive" => {
                    if let Err(r) = reject_attached(attached_val) {
                        return ParseOutcome::Bypass(r);
                    }
                    case_mode = CaseMode::Sensitive;
                }
                "smart-case" => {
                    if let Err(r) = reject_attached(attached_val) {
                        return ParseOutcome::Bypass(r);
                    }
                    case_mode = CaseMode::Smart;
                }
                "fixed-strings" => {
                    if let Err(r) = reject_attached(attached_val) {
                        return ParseOutcome::Bypass(r);
                    }
                    fixed_strings = true;
                }
                "no-fixed-strings" => {
                    if let Err(r) = reject_attached(attached_val) {
                        return ParseOutcome::Bypass(r);
                    }
                    fixed_strings = false;
                }
                "word-regexp" => {
                    if let Err(r) = reject_attached(attached_val) {
                        return ParseOutcome::Bypass(r);
                    }
                    word_regexp = true;
                }
                "no-word-regexp" => {
                    if let Err(r) = reject_attached(attached_val) {
                        return ParseOutcome::Bypass(r);
                    }
                    word_regexp = false;
                }
                "heading" => {
                    if let Err(r) = reject_attached(attached_val) {
                        return ParseOutcome::Bypass(r);
                    }
                    heading = Some(true);
                }
                "no-heading" => {
                    if let Err(r) = reject_attached(attached_val) {
                        return ParseOutcome::Bypass(r);
                    }
                    heading = Some(false);
                }
                "with-filename" => {
                    if let Err(r) = reject_attached(attached_val) {
                        return ParseOutcome::Bypass(r);
                    }
                    with_filename = Some(true);
                }
                "no-filename" | "no-with-filename" => {
                    if let Err(r) = reject_attached(attached_val) {
                        return ParseOutcome::Bypass(r);
                    }
                    with_filename = Some(false);
                }
                "hidden" => {
                    if let Err(r) = reject_attached(attached_val) {
                        return ParseOutcome::Bypass(r);
                    }
                    include_hidden = true;
                }
                "no-hidden" => {
                    if let Err(r) = reject_attached(attached_val) {
                        return ParseOutcome::Bypass(r);
                    }
                    include_hidden = false;
                }
                "no-ignore" => {
                    if let Err(r) = reject_attached(attached_val) {
                        return ParseOutcome::Bypass(r);
                    }
                    no_ignore = true;
                }
                "ignore" => {
                    if let Err(r) = reject_attached(attached_val) {
                        return ParseOutcome::Bypass(r);
                    }
                    no_ignore = false;
                }
                "unrestricted" => {
                    if let Err(r) = reject_attached(attached_val) {
                        return ParseOutcome::Bypass(r);
                    }
                    unrestricted_count += 1;
                }
                "regexp" => match take_val(attached_val, &mut i) {
                    Ok(v) => regexps.push(v),
                    Err(r) => return ParseOutcome::Bypass(r),
                },
                "glob" => match take_val(attached_val, &mut i) {
                    Ok(v) => globs.push(v),
                    Err(r) => return ParseOutcome::Bypass(r),
                },
                "type" => match take_val(attached_val, &mut i) {
                    Ok(v) => types.push(v),
                    Err(r) => return ParseOutcome::Bypass(r),
                },
                "type-not" => match take_val(attached_val, &mut i) {
                    Ok(v) => types_not.push(v),
                    Err(r) => return ParseOutcome::Bypass(r),
                },
                "after-context" => match take_val(attached_val, &mut i) {
                    Ok(v) => match v.parse::<usize>() {
                        Ok(n) => after_override = Some(n),
                        Err(_) => return ParseOutcome::Bypass(format!("invalid --after-context={v}")),
                    },
                    Err(r) => return ParseOutcome::Bypass(r),
                },
                "before-context" => match take_val(attached_val, &mut i) {
                    Ok(v) => match v.parse::<usize>() {
                        Ok(n) => before_override = Some(n),
                        Err(_) => return ParseOutcome::Bypass(format!("invalid --before-context={v}")),
                    },
                    Err(r) => return ParseOutcome::Bypass(r),
                },
                "context" => match take_val(attached_val, &mut i) {
                    Ok(v) => match v.parse::<usize>() {
                        Ok(n) => context_all = Some(n),
                        Err(_) => return ParseOutcome::Bypass(format!("invalid --context={v}")),
                    },
                    Err(r) => return ParseOutcome::Bypass(r),
                },
                "max-count" => match take_val(attached_val, &mut i) {
                    Ok(v) => match v.parse::<usize>() {
                        Ok(n) => max_count = Some(n),
                        Err(_) => return ParseOutcome::Bypass(format!("invalid --max-count={v}")),
                    },
                    Err(r) => return ParseOutcome::Bypass(r),
                },
                "color" => match take_val(attached_val, &mut i) {
                    Ok(v) => match v.as_str() {
                        "never" => color = ColorWhen::Never,
                        "auto" => color = ColorWhen::Auto,
                        "always" => color = ColorWhen::Always,
                        "ansi" => color = ColorWhen::Ansi,
                        other => return ParseOutcome::Bypass(format!("invalid --color={other}")),
                    },
                    Err(r) => return ParseOutcome::Bypass(r),
                },
                // Explicitly known unsupported flags (and any unknown long flag) bypass cleanly.
                other => return ParseOutcome::Bypass(format!("unsupported flag --{other}")),
            }
            continue;
        }

        // Short option cluster: `-abc` or `-A2` or `-nF`
        let cluster = &arg[1..];
        for (byte_idx, ch) in cluster.char_indices() {
            let rest = &cluster[byte_idx + ch.len_utf8()..];
            let mut take_short_val = || -> Result<String, String> {
                if !rest.is_empty() {
                    Ok(rest.to_owned())
                } else if i < raw.len() {
                    let v = raw[i].clone();
                    i += 1;
                    Ok(v)
                } else {
                    Err(format!("missing value for -{ch}"))
                }
            };

            match ch {
                'n' => line_number = Some(true),
                'N' => line_number = Some(false),
                'l' => output_mode = OutputMode::FilesWithMatches,
                'c' => output_mode = OutputMode::Count,
                'i' => case_mode = CaseMode::Insensitive,
                's' => case_mode = CaseMode::Sensitive,
                'S' => case_mode = CaseMode::Smart,
                'F' => fixed_strings = true,
                'w' => word_regexp = true,
                'H' => with_filename = Some(true),
                'I' => with_filename = Some(false),
                '.' => include_hidden = true,
                'u' => unrestricted_count += 1,

                // Short flags taking a value consume the rest of the cluster (or next arg).
                'e' => {
                    match take_short_val() {
                        Ok(v) => regexps.push(v),
                        Err(r) => return ParseOutcome::Bypass(r),
                    }
                    break;
                }
                'g' => {
                    match take_short_val() {
                        Ok(v) => globs.push(v),
                        Err(r) => return ParseOutcome::Bypass(r),
                    }
                    break;
                }
                't' => {
                    match take_short_val() {
                        Ok(v) => types.push(v),
                        Err(r) => return ParseOutcome::Bypass(r),
                    }
                    break;
                }
                'T' => {
                    match take_short_val() {
                        Ok(v) => types_not.push(v),
                        Err(r) => return ParseOutcome::Bypass(r),
                    }
                    break;
                }
                'A' => {
                    match take_short_val() {
                        Ok(v) => match v.parse::<usize>() {
                            Ok(n) => after_override = Some(n),
                            Err(_) => return ParseOutcome::Bypass(format!("invalid -A {v}")),
                        },
                        Err(r) => return ParseOutcome::Bypass(r),
                    }
                    break;
                }
                'B' => {
                    match take_short_val() {
                        Ok(v) => match v.parse::<usize>() {
                            Ok(n) => before_override = Some(n),
                            Err(_) => return ParseOutcome::Bypass(format!("invalid -B {v}")),
                        },
                        Err(r) => return ParseOutcome::Bypass(r),
                    }
                    break;
                }
                'C' => {
                    match take_short_val() {
                        Ok(v) => match v.parse::<usize>() {
                            Ok(n) => context_all = Some(n),
                            Err(_) => return ParseOutcome::Bypass(format!("invalid -C {v}")),
                        },
                        Err(r) => return ParseOutcome::Bypass(r),
                    }
                    break;
                }
                'm' => {
                    match take_short_val() {
                        Ok(v) => match v.parse::<usize>() {
                            Ok(n) => max_count = Some(n),
                            Err(_) => return ParseOutcome::Bypass(format!("invalid -m {v}")),
                        },
                        Err(r) => return ParseOutcome::Bypass(r),
                    }
                    break;
                }

                // Unsupported short flags (-P, -U, -z, -a, -o, -v, -f, -r, -q, -L, etc.)
                other => return ParseOutcome::Bypass(format!("unsupported flag -{other}")),
            }
        }
    }

    // Apply `-u` / `--unrestricted` semantics matching ripgrep:
    //   -u   => --no-ignore
    //   -uu  => --no-ignore --hidden
    //   -uuu => --no-ignore --hidden --binary (unsupported -> bypass!)
    if unrestricted_count >= 3 {
        return ParseOutcome::Bypass("unsupported flag -uuu (--binary)".to_string());
    }
    if unrestricted_count >= 2 {
        include_hidden = true;
    }
    if unrestricted_count >= 1 {
        no_ignore = true;
    }

    let (pattern, extra_patterns, paths) = if !regexps.is_empty() {
        let mut it = regexps.into_iter();
        let first = it.next().unwrap();
        let rest: Vec<String> = it.collect();
        (first, rest, positionals)
    } else if !positionals.is_empty() {
        let mut it = positionals.into_iter();
        let first = it.next().unwrap();
        let rest: Vec<String> = it.collect();
        (first, Vec::new(), rest)
    } else {
        return ParseOutcome::Bypass("missing search pattern".to_string());
    };

    // In ripgrep, explicit `-A`/`-B` override `-C` regardless of argument order.
    let before_context = before_override.or(context_all).unwrap_or(0);
    let after_context = after_override.or(context_all).unwrap_or(0);

    ParseOutcome::Supported(ParsedRgArgs {
        pattern,
        extra_patterns,
        paths,
        case_mode,
        fixed_strings,
        word_regexp,
        output_mode,
        line_number,
        heading,
        with_filename,
        color,
        include_hidden,
        no_ignore,
        globs,
        types,
        types_not,
        before_context,
        after_context,
        max_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expect_supported(args: &[&str]) -> ParsedRgArgs {
        match parse_rg_args(args) {
            ParseOutcome::Supported(p) => p,
            ParseOutcome::Bypass(r) => panic!("expected Supported for {args:?}, got Bypass({r})"),
        }
    }

    fn expect_bypass(args: &[&str]) {
        match parse_rg_args(args) {
            ParseOutcome::Bypass(_) => {}
            ParseOutcome::Supported(p) => {
                panic!("expected Bypass for {args:?}, got Supported({p:?})")
            }
        }
    }

    #[test]
    fn parses_basic_pattern_and_paths() {
        let p = expect_supported(&["-n", "fn main", "crates/ferret-cli", "crates/ferret-proto"]);
        assert_eq!(p.pattern, "fn main");
        assert!(p.extra_patterns.is_empty());
        assert_eq!(p.paths, vec!["crates/ferret-cli", "crates/ferret-proto"]);
        assert_eq!(p.line_number, Some(true));
        assert!(p.effective_line_number(false));
    }

    #[test]
    fn parses_clustered_short_flags_and_attached_values() {
        let p = expect_supported(&[
            "-inwF",
            "-m5",
            "-g*.rs",
            "-trust",
            "-Tmd",
            "-A2",
            "-B1",
            "needle",
        ]);
        assert_eq!(p.case_mode, CaseMode::Insensitive);
        assert_eq!(p.line_number, Some(true));
        assert!(p.word_regexp);
        assert!(p.fixed_strings);
        assert_eq!(p.max_count, Some(5));
        assert_eq!(p.globs, vec!["*.rs"]);
        assert_eq!(p.types, vec!["rust"]);
        assert_eq!(p.types_not, vec!["md"]);
        assert_eq!(p.after_context, 2);
        assert_eq!(p.before_context, 1);
        assert_eq!(p.pattern, "needle");
    }

    #[test]
    fn parses_multiple_e_patterns_and_treats_all_positionals_as_paths() {
        let p = expect_supported(&["-e", "alpha", "--regexp=beta", "-egamma", "src", "tests"]);
        assert_eq!(p.pattern, "alpha");
        assert_eq!(p.extra_patterns, vec!["beta", "gamma"]);
        assert_eq!(p.paths, vec!["src", "tests"]);
    }

    #[test]
    fn flag_precedence_matches_ripgrep() {
        // -n vs -N: last wins
        assert_eq!(expect_supported(&["-n", "-N", "foo"]).line_number, Some(false));
        assert_eq!(expect_supported(&["-N", "-n", "foo"]).line_number, Some(true));

        // -i vs -s vs -S: last wins
        assert_eq!(expect_supported(&["-i", "-s", "foo"]).case_mode, CaseMode::Sensitive);
        assert_eq!(expect_supported(&["-s", "-S", "foo"]).case_mode, CaseMode::Smart);
        assert_eq!(expect_supported(&["-S", "-i", "foo"]).case_mode, CaseMode::Insensitive);

        // -l vs -c: last wins
        assert_eq!(
            expect_supported(&["-l", "-c", "foo"]).output_mode,
            OutputMode::Count
        );
        assert_eq!(
            expect_supported(&["-c", "-l", "foo"]).output_mode,
            OutputMode::FilesWithMatches
        );

        // -A / -B override -C regardless of order
        let p1 = expect_supported(&["-C", "3", "-A", "0", "foo"]);
        assert_eq!((p1.before_context, p1.after_context), (3, 0));
        let p2 = expect_supported(&["-A", "0", "-C", "3", "foo"]);
        assert_eq!((p2.before_context, p2.after_context), (3, 0));

        // --heading vs --no-heading & -H vs -I
        let p3 = expect_supported(&["--heading", "--no-heading", "-H", "-I", "foo"]);
        assert_eq!(p3.heading, Some(false));
        assert_eq!(p3.with_filename, Some(false));
    }

    #[test]
    fn double_dash_allows_hyphen_pattern_and_paths() {
        let p = expect_supported(&["-n", "--", "-weird-pattern", "-weird-dir"]);
        assert_eq!(p.pattern, "-weird-pattern");
        assert_eq!(p.paths, vec!["-weird-dir"]);
    }

    #[test]
    fn handles_unrestricted_and_color_flags() {
        let u1 = expect_supported(&["-u", "foo"]);
        assert!(u1.no_ignore);
        assert!(!u1.include_hidden);

        let u2 = expect_supported(&["-uu", "foo"]);
        assert!(u2.no_ignore);
        assert!(u2.include_hidden);

        // -uuu implies --binary -> bypass
        expect_bypass(&["-uuu", "foo"]);
        expect_bypass(&["-u", "-u", "-u", "foo"]);

        let c_never = expect_supported(&["--color=never", "foo"]);
        assert!(!c_never.effective_color(true));
        let c_always = expect_supported(&["--color", "always", "foo"]);
        assert!(c_always.effective_color(false));
        let c_auto = expect_supported(&["--color=auto", "foo"]);
        assert!(!c_auto.effective_color(false));
        assert!(c_auto.effective_color(true));
    }

    #[test]
    fn bypasses_on_unsupported_flags_and_missing_values() {
        for cmd in [
            &["-P", "foo"][..],
            &["--pcre2", "foo"],
            &["-U", "foo"],
            &["--multiline", "foo"],
            &["-z", "foo"],
            &["--binary", "foo"],
            &["-a", "foo"],
            &["--replace", "bar", "foo"],
            &["-r", "bar", "foo"],
            &["--json", "foo"],
            &["--vimgrep", "foo"],
            &["-o", "foo"],
            &["-v", "foo"],
            &["--invert-match", "foo"],
            &["--passthru", "foo"],
            &["-f", "patterns.txt"],
            &["--file=patterns.txt"],
            &["--files"],
            &["--help"],
            &["--version"],
            &["-n"],          // missing pattern
            &["-A", "foo"],   // non-numeric -A
            &["-C"],          // missing value
            &["--color=foo", "bar"],
            &["-nP", "foo"],  // unsupported inside short cluster
        ] {
            expect_bypass(cmd);
        }
    }

    #[test]
    fn converts_to_search_flags_accurately() {
        let p = expect_supported(&[
            "-n",
            "-S",
            "-F",
            "-w",
            "--hidden",
            "-g",
            "*.rs",
            "-g",
            "!target/**",
            "-t",
            "rust",
            "-T",
            "md",
            "-B",
            "1",
            "-A",
            "2",
            "-m",
            "10",
            "needle",
        ]);
        let f = p.to_search_flags(false, vec!["crates".into()]);
        assert!(!f.case_insensitive);
        assert!(f.smart_case);
        assert!(f.fixed_strings);
        assert!(f.word_regexp);
        assert!(f.line_number);
        assert!(f.include_hidden);
        assert!(!f.no_ignore);
        assert_eq!(f.globs, vec!["*.rs", "!target/**"]);
        assert_eq!(f.types, vec!["rust"]);
        assert_eq!(f.types_not, vec!["md"]);
        assert_eq!(f.before_context, 1);
        assert_eq!(f.after_context, 2);
        assert_eq!(f.max_count, Some(10));
        assert_eq!(f.paths, vec!["crates"]);
    }
}
