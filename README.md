# Ferret

Concurrent code search in Rust for coding agent swarms working across linked git worktrees.

One content-addressed daemon (`ferretd`) serves every worktree sharing a repository's `.git` common directory. Two thin CLIs sit in front of it: `ferret-rg` acts as a drop-in `rg` shim on `PATH`, and `fsym` returns tree-sitter definition bodies plus ranked call sites in one command.

Writeup: https://yllkryeziu.github.io/#work/ferret

## Quick start

Requires Rust 1.88+, `git`, and `rg` (`ripgrep`) on `PATH`.

```bash
cargo build --release
export PATH="$PWD/target/release:$PATH"

# Put `ferret-rg` ahead of real `rg` on PATH as `rg`
eval "$(ferret shim-dir)"

# Pre-index a repository (or any linked git worktree)
ferret index /path/to/repo
ferret status /path/to/repo

# Run normal ripgrep commands (routed to ferretd or bypassed to real rg)
rg 'plan_query|TrigramIndex' /path/to/repo

# Look up full definition bodies + ranked call sites in one call
fsym plan_query /path/to/repo

# Optional: notify the daemon immediately after an editor or agent writes a file
ferret notify /path/to/repo/src/lib.rs

# Stop the background daemon
ferret stop /path/to/repo
```

If `ferretd` is not running yet when `rg` is called, `ferret-rg` starts background indexing and immediately `exec`s real `rg` so the first query pays no startup wait. Single files, tiny leaf directories (at most 4 files), piped stdin, non-git paths, `--no-ignore`, and unsupported flags (`-P`, `-v`, `-o`, `--files`) also bypass straight to real `rg`.

## Workspace layout

| Crate | Binaries | Role |
| --- | --- | --- |
| `crates/ferret-proto` | lib | Wire protocol (`BlobId`, `WorktreeId`, `SearchRequest`/`SearchEvent`, `SymbolRequest`/`SymbolResponse`), length-prefixed JSON framing, deterministic socket/cache paths |
| `crates/ferret-git` | lib | Binary `.git/index` (DIRC v2/v3/v4) parser, loose and packed `.idx`/`.pack` object reader, worktree resolver, cross-platform dirty-set watcher (`notify`) |
| `crates/ferret-index` | lib | Content-addressed trigram index over newline-aligned ~8 KiB chunks, delta-varint posting lists with ARM64 NEON lower-bound search, `regex-syntax` HIR query planner, streaming `rg`-compatible matcher |
| `crates/ferret-sym` | lib | Content-addressed tree-sitter symbol and call-site extractor for Rust, Python, TypeScript, TSX, JavaScript, Go, C, and C++ |
| `crates/ferret-daemon` | `ferretd` | Per-repository Unix-socket daemon sharing one trigram and symbol store across all linked worktrees, with lock-free clean reads and incremental dirty refreshes |
| `crates/ferret-cli` | `ferret`, `ferret-rg`, `fsym` | Drop-in `rg` shim with smart bypass and `SIGPIPE` cancellation, symbol CLI, and daemon management CLI |
| `crates/ferret-tests` | `ferret-bench` | 115-case differential parity suite against `rg`, multi-worktree/concurrency integration tests, `fsym` tests, and release benchmarks |

## Benchmarks

Measured with `cargo run --release --bin ferret-bench` on an Apple M3 (`arm64`) against `ripgrep 15.2.0` on a generated 10,000-file multi-language git repository (29.6 MiB per worktree, 118.4 MiB across 4 linked worktrees), verifying exact stdout parity and zero fallback bypasses on every query:

| Workload | `rg` median | Ferret median | Speedup |
| --- | ---: | ---: | ---: |
| Rare literal, 5 hits (solo CLI) | 78.60 ms | 2.26 ms | 34.8x |
| Medium literal, 60 hits (solo CLI) | 69.40 ms | 2.30 ms | 30.2x |
| Case-insensitive `-i`, 5 hits (solo CLI) | 68.06 ms | 2.24 ms | 30.4x |
| Regex alternation, 9 hits (solo CLI) | 71.03 ms | 2.15 ms | 33.0x |
| Files only `-l`, 60 hits (solo CLI) | 68.00 ms | 2.11 ms | 32.2x |
| Type filter `-t rust`, 50 hits (solo CLI) | 29.62 ms | 2.16 ms | 13.7x |
| Count `-c`, 60 hits (solo CLI) | 69.86 ms | 2.21 ms | 31.6x |
| 4-concurrent rare literal (4 worktrees) | 754.09 ms | 2.57 ms | 293.2x |
| 4-concurrent medium literal (4 worktrees) | 864.01 ms | 2.76 ms | 312.9x |
| 4-concurrent regex (4 worktrees) | 737.28 ms | 2.94 ms | 251.1x |

- Direct daemon IPC finishes in `35` to `208 us` (about 95% of `ferret-rg`'s 2.2 ms CLI time is process spawn).
- Indexing worktree #1 takes `424 ms` (10,000 new blobs). Adding worktrees #2, #3, and #4 takes `27 ms`, `30 ms`, and `21 ms` by reading `.git/index` directly, reusing all 10,000 blobs with `0` duplicates and `34.72 MiB` total index memory. Warm restarts reload persisted segments in `260 ms`.
- Warm `fsym` lookups on the 10,000-file repository finish in `1.67` to `2.07 ms` CLI (`19` to `37 us` daemon).

## Testing

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run --release --bin ferret-bench
```

## License

Apache-2.0. See [LICENSE](LICENSE).
