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
rg 'tcp_v4_do_rcv|udp_v4_early_demux' /path/to/repo

# Look up full definition bodies + ranked call sites in one call
fsym tcp_v4_do_rcv /path/to/repo

# Optional: notify the daemon immediately after an editor or agent writes a file
ferret notify /path/to/repo/net/ipv4/tcp_ipv4.c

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

## Benchmarks (Linux 6.12)

Measured on an Apple M3 (16 GiB RAM) against `ripgrep 15.2.0` on the Linux 6.12 kernel tree (`85,319` tracked files, 254 MiB packfile, four linked worktrees = `341,276` files on disk). Every daemon query verified exact byte-for-byte stdout parity and ran with a fallback sentinel (`exit 99`) ensuring zero silent bypasses.

### Indexing, memory, and break-even

- Cold index (`wt#1`): `15.6 s` (`84,711` unique blobs, `233,428` chunks; peak build RSS `3.23 GiB`).
- Worktrees `#2`, `#3`, `#4`: `1.30 s`, `2.73 s`, `2.24 s` (`0` new blobs, `84,711` reused via `.git/index`).
- Warm restart: `2.42 s` daemon (`5.28 s` CLI wall), settling to `548 MiB` RSS across all four linked worktrees (~6 GiB of source on disk).
- Break-even including cold build: ~11 solo full-tree searches (`15.6 s / 1.44 s`), or 3 to 4 four-way concurrent rounds (`21.9 s` total 4-worktree setup vs. `6.1–9.1 s` saved per round).
- Live dirty edits + `ferret notify` + immediate query: `25.0 ms` for 1 edited C file, `23.0 ms` for 25 edited C files (with other worktrees isolated).

### Steady-state query latency (7-iter medians)

| Workload | Hits | `rg` | Ferret | Speedup |
| --- | ---: | ---: | ---: | ---: |
| `tcp_v4_do_rcv` (rare literal) | 14 | 1,448 ms | 5.42 ms | 267x |
| `schedule_hrtimeout` (medium literal) | 47 | 1,430 ms | 6.74 ms | 212x |
| `tcp_v4_do_rcv\|udp_v4_early_demux` | 18 | 1,354 ms | 5.96 ms | 227x |
| `-i kmem_cache_create` | 531 | 1,360 ms | 11.09 ms | 123x |
| `-t c bpf_prog_run` | 188 | 973 ms | 7.56 ms | 129x |
| `ext4_.*_inode` (wildcard regex) | 1,019 | 1,344 ms | 8.20 ms | 164x |
| `-l k[0-9]z` (class-expanded regex) | 1 | 1,281 ms | 5.88 ms | 218x |
| `-l mutex_lock\(` (broad files-only) | 5,653 | 1,252 ms | 36.36 ms | 34.4x |
| `-c mutex_lock\(` (broad counts) | 5,653 | 1,338 ms | 83.45 ms | 16.0x |
| `mutex_lock\(` (broad lines) | 24,692 | 1,327 ms | 95.94 ms | 13.8x |
| `return -ENOMEM` (very broad lines) | 34,534 | 1,604 ms | 168.42 ms | 9.5x |
| `-l -- ->` (2-char, 43% of repo) | 36,859 | 1,476 ms | 130.86 ms | 11.3x |
| `folio_lock mm/` (scoped subdir) | 76 | 6.94 ms | 3.33 ms | 2.1x |
| `tcp_rcv net/ipv4/` (scoped subdir) | 45 | 6.95 ms | 3.01 ms | 2.3x |
| `mutex_lock\( \| head -n 20` | 20 | 6.44 ms | 9.68 ms | 0.67x (`rg` wins) |
| 4x distinct realistic queries (4 worktrees) | n/a | 6,114 ms | 9.83 ms | 622x |
| 4x `tcp_v4_do_rcv` (4 worktrees) | 56 | 8,788 ms | 23.01 ms | 382x |
| 4x `-l mutex_lock\(` (4 worktrees) | 22,612 | 8,769 ms | 53.45 ms | 164x |
| 4x `mutex_lock\(` lines (4 worktrees) | 98,768 | 9,257 ms | 115.28 ms | 80.3x |

`fsym` on Linux 6.12: `tcp_v4_do_rcv` `32.4 ms` cold / `2.58 ms` warm (1 def, 12 refs); `schedule_hrtimeout` `56.6 ms` cold / `3.00 ms` warm (1 def, 19 refs); `kmem_cache_create` `462 ms` cold / `5.86 ms` warm (2 defs, 398 refs).

## Testing

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run --release --bin ferret-bench
```

## License

Apache-2.0. See [LICENSE](LICENSE).
