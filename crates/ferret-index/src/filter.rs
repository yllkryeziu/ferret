use ferret_proto::SearchFlags;
use globset::{GlobBuilder, GlobMatcher};

use crate::error::IndexError;
use crate::worktree::normalize_rel_path;

/// Compiled file filter matching `rg` semantics for path prefixes, `-g` globs,
/// `-t`/`-T` file types, and hidden-file visibility (`--hidden`).
#[derive(Debug, Clone)]
pub struct FileFilter {
    paths: Vec<String>,
    globs: Vec<CompiledGlob>,
    has_positive_glob: bool,
    type_includes: Vec<Vec<GlobMatcher>>,
    type_excludes: Vec<Vec<GlobMatcher>>,
    include_hidden: bool,
}

#[derive(Debug, Clone)]
struct CompiledGlob {
    negated: bool,
    dir_only: bool,
    match_basename_only: bool,
    matcher: GlobMatcher,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GlobOutcome {
    None,
    Whitelist,
    Ignore,
}

impl FileFilter {
    /// Compiles a [`FileFilter`] from [`SearchFlags`].
    pub fn from_flags(flags: &SearchFlags) -> Result<Self, IndexError> {
        let mut paths = Vec::with_capacity(flags.paths.len());
        for p in &flags.paths {
            let mut norm = normalize_rel_path(p);
            while norm.ends_with('/') {
                norm.pop();
            }
            if norm.is_empty() || norm == "." {
                // Searching "." or "" matches everything; clear path restriction.
                paths.clear();
                break;
            }
            paths.push(norm);
        }

        let mut globs = Vec::with_capacity(flags.globs.len());
        let mut has_positive_glob = false;
        for raw in &flags.globs {
            if raw.is_empty() {
                continue;
            }
            let (negated, pat) = match raw.strip_prefix('!') {
                Some(rest) => (true, rest),
                None => {
                    has_positive_glob = true;
                    (false, raw.as_str())
                }
            };
            let compiled = compile_rg_glob(pat, negated)?;
            globs.push(compiled);
        }

        let mut type_includes = Vec::with_capacity(flags.types.len());
        for t in &flags.types {
            type_includes.push(compile_file_type(t)?);
        }

        let mut type_excludes = Vec::with_capacity(flags.types_not.len());
        for t in &flags.types_not {
            type_excludes.push(compile_file_type(t)?);
        }

        Ok(Self {
            paths,
            globs,
            has_positive_glob,
            type_includes,
            type_excludes,
            include_hidden: flags.include_hidden,
        })
    }

    /// Returns `true` if `rel_path` passes all path-prefix, hidden, type, and glob filters.
    pub fn matches(&self, rel_path: &str) -> bool {
        // 1. Path prefix filter.
        if !self.paths.is_empty() && !matches_any_path_prefix(rel_path, &self.paths) {
            return false;
        }

        // 2. Hidden files/directories filter (matches `rg` default: skip dot-prefixed
        // components unless `--hidden` or explicitly targeted in `flags.paths`).
        if !self.include_hidden && is_hidden_unless_explicit(rel_path, &self.paths) {
            return false;
        }

        let basename = rel_path.rsplit('/').next().unwrap_or(rel_path);

        // 3. `-t` include types (file must match at least one included type if any specified).
        if !self.type_includes.is_empty() {
            let matched_type = self
                .type_includes
                .iter()
                .any(|matchers| matchers.iter().any(|m| m.is_match(basename)));
            if !matched_type {
                return false;
            }
        }

        // 4. `-T` exclude types (file must NOT match any excluded type).
        if !self.type_excludes.is_empty() {
            let excluded = self
                .type_excludes
                .iter()
                .any(|matchers| matchers.iter().any(|m| m.is_match(basename)));
            if excluded {
                return false;
            }
        }

        // 5. `-g` globs (exact `rg` / `ignore::overrides` semantics: check each ancestor
        // directory first with `is_dir = true` so negated directory globs like `!*test*`,
        // `!tests`, `!tests/` prune everything beneath them, then evaluate the file itself
        // with `is_dir = false`; last matching glob wins and positive globs whitelist files).
        if !self.globs.is_empty() {
            // Check every ancestor directory component from shallowest to deepest.
            for (slash_idx, &b) in rel_path.as_bytes().iter().enumerate() {
                if b == b'/' {
                    let dir_path = &rel_path[..slash_idx];
                    if self.eval_globs(dir_path, true) == GlobOutcome::Ignore {
                        return false;
                    }
                }
            }

            match self.eval_globs(rel_path, false) {
                GlobOutcome::Whitelist => {}
                GlobOutcome::Ignore => return false,
                GlobOutcome::None => {
                    if self.has_positive_glob {
                        return false;
                    }
                }
            }
        }

        true
    }

    fn eval_globs(&self, path: &str, is_dir: bool) -> GlobOutcome {
        let basename = path.rsplit('/').next().unwrap_or(path);
        let mut outcome = GlobOutcome::None;
        for g in &self.globs {
            if g.dir_only && !is_dir {
                continue;
            }
            let target = if g.match_basename_only { basename } else { path };
            if g.matcher.is_match(target) {
                outcome = if g.negated {
                    GlobOutcome::Ignore
                } else {
                    GlobOutcome::Whitelist
                };
            }
        }
        outcome
    }
}

fn matches_any_path_prefix(rel_path: &str, prefixes: &[String]) -> bool {
    for p in prefixes {
        if rel_path == p.as_str() {
            return true;
        }
        if rel_path.len() > p.len()
            && rel_path.starts_with(p.as_str())
            && rel_path.as_bytes()[p.len()] == b'/'
        {
            return true;
        }
    }
    false
}

fn is_hidden_unless_explicit(rel_path: &str, explicit_paths: &[String]) -> bool {
    let has_dot = rel_path
        .split('/')
        .any(|comp| comp.starts_with('.') && comp != "." && comp != "..");
    if !has_dot {
        return false;
    }
    // If an explicit path prefix itself names the hidden directory/file (e.g. `rg foo .github`),
    // only check hidden components BELOW that explicit prefix!
    for prefix in explicit_paths {
        if rel_path == prefix.as_str() {
            return false;
        }
        if rel_path.len() > prefix.len()
            && rel_path.starts_with(prefix.as_str())
            && rel_path.as_bytes()[prefix.len()] == b'/'
        {
            let tail = &rel_path[prefix.len() + 1..];
            return tail
                .split('/')
                .any(|comp| comp.starts_with('.') && comp != "." && comp != "..");
        }
    }
    true
}

fn compile_rg_glob(raw_pat: &str, negated: bool) -> Result<CompiledGlob, IndexError> {
    let mut pat = raw_pat.replace('\\', "/");
    let anchored = pat.starts_with('/');
    if anchored {
        pat = pat.trim_start_matches('/').to_owned();
    }
    let dir_only = pat.ends_with('/');
    if dir_only {
        pat = pat.trim_end_matches('/').to_owned();
    }

    let has_slash = pat.contains('/');
    let match_basename_only = !anchored && !has_slash;

    let matcher = GlobBuilder::new(&pat)
        .literal_separator(true)
        .build()
        .map_err(|e| IndexError::InvalidGlob(format!("{raw_pat}: {e}")))?
        .compile_matcher();

    Ok(CompiledGlob {
        negated,
        dir_only,
        match_basename_only,
        matcher,
    })
}

fn compile_file_type(type_name: &str) -> Result<Vec<GlobMatcher>, IndexError> {
    let patterns = file_type_globs(type_name)
        .ok_or_else(|| IndexError::UnknownFileType(type_name.to_owned()))?;
    let mut matchers = Vec::with_capacity(patterns.len());
    for pat in patterns {
        let m = GlobBuilder::new(pat)
            .build()
            .map_err(|e| IndexError::InvalidGlob(e.to_string()))?
            .compile_matcher();
        matchers.push(m);
    }
    Ok(matchers)
}

/// Built-in `rg`-compatible file type globs (matching `rg --type-list`).
pub fn file_type_globs(type_name: &str) -> Option<&'static [&'static str]> {
    match type_name.to_ascii_lowercase().as_str() {
        "rust" | "rs" => Some(&["*.rs"]),
        "py" | "python" => Some(&["*.py", "*.pyi"]),
        "ts" | "typescript" => Some(&["*.cts", "*.mts", "*.ts", "*.tsx"]),
        "js" | "javascript" => Some(&["*.cjs", "*.js", "*.jsx", "*.mjs", "*.vue"]),
        "go" => Some(&["*.go"]),
        "c" => Some(&["*.[chH]", "*.[chH].in", "*.cats"]),
        "cpp" | "cxx" => Some(&[
            "*.[ChH]",
            "*.[ChH].in",
            "*.[ch]pp",
            "*.[ch]pp.in",
            "*.[ch]xx",
            "*.[ch]xx.in",
            "*.cc",
            "*.cc.in",
            "*.hh",
            "*.hh.in",
            "*.inl",
        ]),
        "md" | "markdown" => Some(&[
            "*.markdown",
            "*.md",
            "*.mdown",
            "*.mdwn",
            "*.mdx",
            "*.mkd",
            "*.mkdn",
        ]),
        "json" => Some(&["*.json", "*.sarif", "composer.lock"]),
        "toml" => Some(&["*.toml", "Cargo.lock"]),
        "yaml" | "yml" => Some(&["*.yaml", "*.yml"]),
        "sh" | "bash" => Some(&[
            "*.bash",
            "*.bashrc",
            "*.csh",
            "*.cshrc",
            "*.env",
            "*.ksh",
            "*.kshrc",
            "*.sh",
            "*.tcsh",
            "*.zsh",
            ".bash_login",
            ".bash_logout",
            ".bash_profile",
            ".bashrc",
            ".profile",
            ".zshrc",
        ]),
        "zsh" => Some(&["*.zsh", ".zlogin", ".zlogout", ".zprofile", ".zshenv", ".zshrc"]),
        "java" => Some(&["*.java", "*.jsp", "*.jspx", "*.properties"]),
        "kotlin" | "kt" => Some(&["*.kt", "*.kts"]),
        "swift" => Some(&["*.swift"]),
        "ruby" | "rb" => Some(&[
            "*.gemspec",
            "*.rake",
            "*.rb",
            "*.rbw",
            "Gemfile",
            "Rakefile",
            "config.ru",
        ]),
        "html" => Some(&["*.ejs", "*.htm", "*.html"]),
        "css" => Some(&["*.css", "*.scss"]),
        "sql" => Some(&["*.psql", "*.sql"]),
        "xml" => Some(&[
            "*.dtd",
            "*.rng",
            "*.sch",
            "*.xhtml",
            "*.xjb",
            "*.xml",
            "*.xsd",
            "*.xsl",
            "*.xslt",
        ]),
        "txt" => Some(&["*.txt"]),
        "proto" | "protobuf" => Some(&["*.proto"]),
        "make" => Some(&[
            "*.mak",
            "*.mk",
            "Makefile.*",
            "[Gg][Nn][Uu]makefile",
            "[Mm]akefile",
        ]),
        "cmake" => Some(&["*.cmake", "CMakeLists.txt"]),
        "docker" => Some(&["*Dockerfile*"]),
        "nix" => Some(&["*.nix"]),
        "lua" => Some(&["*.lua"]),
        "zig" => Some(&["*.zig"]),
        "cs" | "csharp" => Some(&["*.cs"]),
        "php" => Some(&["*.php", "*.php3", "*.php4", "*.php5", "*.php7", "*.php8", "*.phtml"]),
        "perl" => Some(&["*.PL", "*.perl", "*.pl", "*.pm", "*.t"]),
        "scala" => Some(&["*.sbt", "*.scala"]),
        "haskell" | "hs" => Some(&["*.c2hs", "*.cpphs", "*.hs", "*.hsc", "*.lhs"]),
        "ocaml" => Some(&["*.ml", "*.mli", "*.mll", "*.mly"]),
        "elixir" => Some(&["*.eex", "*.ex", "*.exs", "*.heex", "*.leex", "*.livemd"]),
        "dart" => Some(&["*.dart"]),
        "r" => Some(&["*.R", "*.Rmd", "*.Rnw", "*.r", "*.rmd", "*.rnw"]),
        "asm" => Some(&["*.S", "*.asm", "*.s"]),
        "csv" => Some(&["*.csv"]),
        "diff" => Some(&["*.diff", "*.patch"]),
        "config" => Some(&["*.cfg", "*.conf", "*.config", "*.ini"]),
        "bazel" => Some(&[
            "*.BUILD",
            "*.bazel",
            "*.bazelrc",
            "*.bzl",
            "BUILD",
            "MODULE.bazel",
            "WORKSPACE",
            "WORKSPACE.bazel",
        ]),
        _ => None,
    }
}
