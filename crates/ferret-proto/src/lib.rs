pub mod error;
pub mod frame;
pub mod paths;
pub mod types;

pub use error::ProtoError;
pub use frame::{
    read_frame, read_frame_into, write_frame, write_frame_flush, write_frame_with_buf,
    MAX_FRAME_LEN,
};
pub use paths::{
    cache_root_dir, cache_root_dir_with_env, lock_path_for_repo, pid_path_for_repo,
    repo_cache_dir, repo_hash, socket_dir, socket_dir_with_env, socket_path_for_repo,
    socket_path_for_repo_with_env,
};
pub use types::{
    BlobId, ErrorCode, NotifyRequest, NotifyResponse, RegisterRequest, RegisterResponse, Request,
    Response, SearchEvent, SearchFlags, SearchRequest, ShutdownRequest, ShutdownResponse,
    StatusRequest, StatusResponse, SymbolDef, SymbolKind, SymbolRef, SymbolRequest, SymbolResponse,
    WorktreeId, WorktreeStatus, PROTOCOL_VERSION,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{self, Cursor};
    use std::path::{Path, PathBuf};
    use std::str::FromStr;

    #[test]
    fn blob_id_git_sha1_known_vectors() {
        // Empty blob SHA-1 in git is well-known: e69de29bb2d1d6434b8b29ae775ad8c2e48c5391
        let empty = BlobId::hash_git_blob(b"");
        assert_eq!(empty.to_hex(), "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391");

        // `printf "hello world\n" | git hash-object --stdin`
        let hello = BlobId::hash_git_blob(b"hello world\n");
        assert_eq!(hello.to_hex(), "3b18e512dba79e4c8300dd08aeb37f8e728b8dad");
    }

    #[test]
    fn blob_id_hex_and_serde_roundtrip() {
        let id = BlobId::hash_git_blob(b"fn main() {}\n");
        let hex = id.to_string();
        assert_eq!(hex.len(), 40);
        assert_eq!(BlobId::from_str(&hex).unwrap(), id);
        assert_eq!(BlobId::from_hex(&hex.to_uppercase()).unwrap(), id);

        let json = serde_json::to_string(&id).unwrap();
        assert_eq!(json, format!("\"{hex}\""));
        let decoded: BlobId = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, id);

        assert!(BlobId::from_hex("abc").is_err());
        assert!(BlobId::from_hex(&"z".repeat(40)).is_err());
    }

    #[test]
    fn symbol_kind_parse_aliases() {
        assert_eq!(SymbolKind::from_str("fn").unwrap(), SymbolKind::Function);
        assert_eq!(
            SymbolKind::from_str("FUNCTION").unwrap(),
            SymbolKind::Function
        );
        assert_eq!(SymbolKind::from_str("method").unwrap(), SymbolKind::Method);
        assert_eq!(SymbolKind::from_str("struct").unwrap(), SymbolKind::Struct);
        assert_eq!(SymbolKind::from_str("class").unwrap(), SymbolKind::Class);
        assert_eq!(SymbolKind::from_str("trait").unwrap(), SymbolKind::Trait);
        assert_eq!(SymbolKind::from_str("type").unwrap(), SymbolKind::Type);
        assert_eq!(SymbolKind::from_str("const").unwrap(), SymbolKind::Const);
        assert!(SymbolKind::from_str("not_a_kind").is_err());
    }

    #[test]
    fn frame_roundtrip_requests_and_responses() {
        let requests = vec![
            Request::Ping,
            Request::Register(RegisterRequest {
                worktree_root: "/repo/wt1".into(),
                force_reindex: true,
            }),
            Request::Search(SearchRequest {
                worktree_root: "/repo/wt1".into(),
                pattern: "fn\\s+foo".into(),
                extra_patterns: vec!["bar".into()],
                flags: SearchFlags {
                    case_insensitive: false,
                    smart_case: true,
                    fixed_strings: false,
                    word_regexp: true,
                    files_with_matches: false,
                    count_only: false,
                    line_number: true,
                    include_hidden: true,
                    no_ignore: false,
                    globs: vec!["*.rs".into(), "!target/**".into()],
                    types: vec!["rust".into()],
                    types_not: vec!["md".into()],
                    before_context: 2,
                    after_context: 3,
                    max_count: Some(50),
                    max_files: Some(100),
                    paths: vec!["crates/".into()],
                },
                top_k: Some(25),
            }),
            Request::Symbol(SymbolRequest {
                worktree_root: "/repo/wt1".into(),
                name: "parse_index".into(),
                path_prefix: Some("crates/ferret-git".into()),
                kind_filter: Some(SymbolKind::Function),
                max_defs: 5,
                max_call_sites: 20,
                body_max_lines: 80,
            }),
            Request::Notify(NotifyRequest {
                worktree_root: "/repo/wt1".into(),
                paths: vec!["src/lib.rs".into(), "src/main.rs".into()],
            }),
            Request::Status(StatusRequest {
                worktree_root: Some("/repo/wt1".into()),
            }),
            Request::Shutdown(ShutdownRequest {
                reason: Some("user requested stop".into()),
            }),
        ];

        let mut wire = Vec::new();
        let mut wbuf = Vec::new();
        for req in &requests {
            write_frame_with_buf(&mut wire, req, &mut wbuf).unwrap();
        }

        let mut cursor = Cursor::new(wire);
        let mut rbuf = Vec::new();
        for expected in &requests {
            let got: Request = read_frame_into(&mut cursor, &mut rbuf).unwrap().unwrap();
            assert_eq!(&got, expected);
        }
        assert!(read_frame::<_, Request>(&mut cursor).unwrap().is_none());
    }

    #[test]
    fn frame_roundtrip_search_events_and_responses() {
        let events = vec![
            SearchEvent::MatchFile {
                path: "src/lib.rs".into(),
                match_count: 3,
            },
            SearchEvent::ContextLine {
                path: "src/lib.rs".into(),
                line_number: 9,
                line: "// before".into(),
            },
            SearchEvent::MatchLine {
                path: "src/lib.rs".into(),
                line_number: 10,
                line: "pub fn ferret_search() {}".into(),
                match_ranges: vec![(7, 20)],
            },
            SearchEvent::Summary {
                matched_files: 1,
                matched_lines: 1,
                total_matches: 1,
                candidate_files: 4,
                elapsed_us: 320,
                truncated: false,
            },
            SearchEvent::Done { matched: true },
            SearchEvent::Error {
                code: ErrorCode::InvalidRegex,
                message: "unclosed group".into(),
            },
        ];

        let mut wire = Vec::new();
        for ev in &events {
            write_frame(&mut wire, ev).unwrap();
        }

        let mut cursor = Cursor::new(wire);
        for expected in &events {
            let got: SearchEvent = read_frame(&mut cursor).unwrap().unwrap();
            assert_eq!(&got, expected);
        }
        assert!(read_frame::<_, SearchEvent>(&mut cursor).unwrap().is_none());

        let resp = Response::Status(StatusResponse {
            pid: 4242,
            protocol_version: PROTOCOL_VERSION,
            git_common_dir: "/repo/.git".into(),
            socket_path: "/tmp/ferret/0123456789abcdef.sock".into(),
            uptime_secs: 120,
            unique_blobs: 500,
            total_chunks: 1200,
            index_bytes: 1_048_576,
            cached_symbol_blobs: 250,
            worktrees: vec![WorktreeStatus {
                worktree_id: WorktreeId::new("/repo"),
                file_count: 500,
                dirty_count: 2,
                generation: 7,
            }],
        });
        let mut resp_wire = Vec::new();
        write_frame_flush(&mut resp_wire, &resp).unwrap();
        let decoded: Response = read_frame(&mut Cursor::new(resp_wire)).unwrap().unwrap();
        assert_eq!(decoded, resp);
    }

    #[test]
    fn error_frame_is_wire_compatible_between_response_and_search_event() {
        let mut wire = Vec::new();
        write_frame(
            &mut wire,
            &Response::Error {
                code: ErrorCode::InvalidRegex,
                message: "bad regex".into(),
            },
        )
        .unwrap();

        let as_event: SearchEvent = read_frame(&mut Cursor::new(&wire)).unwrap().unwrap();
        assert_eq!(
            as_event,
            SearchEvent::Error {
                code: ErrorCode::InvalidRegex,
                message: "bad regex".into(),
            }
        );
    }

    #[test]
    fn frame_error_edge_cases() {
        // Truncated 4-byte length header
        let mut partial_hdr = Cursor::new(vec![0u8, 0u8]);
        assert!(matches!(
            read_frame::<_, Request>(&mut partial_hdr),
            Err(ProtoError::UnexpectedEof)
        ));

        // Truncated payload
        let mut partial_body = Cursor::new(vec![0u8, 0u8, 0u8, 10u8, b'{', b'}']);
        assert!(matches!(
            read_frame::<_, Request>(&mut partial_body),
            Err(ProtoError::UnexpectedEof)
        ));

        // Oversized frame header
        let too_big = ((MAX_FRAME_LEN as u32) + 1).to_be_bytes();
        let mut big_cursor = Cursor::new(too_big.to_vec());
        assert!(matches!(
            read_frame::<_, Request>(&mut big_cursor),
            Err(ProtoError::FrameTooLarge { .. })
        ));

        // Broken pipe detection
        let err = ProtoError::Io(io::Error::new(io::ErrorKind::BrokenPipe, "pipe closed"));
        assert!(err.is_disconnect());
        assert!(ProtoError::UnexpectedEof.is_disconnect());
    }

    #[test]
    fn socket_path_determinism_and_env_precedence() {
        let tmp = tempfile::tempdir().unwrap();
        let real_git = tmp.path().join("repo").join(".git");
        std::fs::create_dir_all(&real_git).unwrap();

        // Lexical variants and canonical symlink should all map to the exact same socket path
        let via_dot = tmp.path().join("repo").join(".").join(".git");
        let via_parent = tmp
            .path()
            .join("repo")
            .join("sub")
            .join("..")
            .join(".git");
        let h1 = repo_hash(&real_git);
        let h2 = repo_hash(&via_dot);
        let h3 = repo_hash(&via_parent);
        assert_eq!(h1.len(), 16);
        assert_eq!(h1, h2);
        assert_eq!(h1, h3);

        #[cfg(unix)]
        {
            let link = tmp.path().join("git-symlink");
            std::os::unix::fs::symlink(&real_git, &link).unwrap();
            assert_eq!(repo_hash(&link), h1);
        }

        // Different repos produce different hashes
        let other_git = tmp.path().join("other").join(".git");
        std::fs::create_dir_all(&other_git).unwrap();
        assert_ne!(repo_hash(&other_git), h1);

        // Precedence: FERRET_SOCKET_DIR > XDG_CACHE_HOME > HOME/.cache/ferret
        let p_sock = socket_path_for_repo_with_env(
            &real_git,
            Some("/custom/sock"),
            Some("/xdg/cache"),
            Some("/users/dev"),
        );
        assert_eq!(p_sock, PathBuf::from(format!("/custom/sock/{h1}.sock")));

        let p_xdg = socket_path_for_repo_with_env(
            &real_git,
            Some("   "),
            Some("/xdg/cache"),
            Some("/users/dev"),
        );
        assert_eq!(
            p_xdg,
            PathBuf::from(format!("/xdg/cache/ferret/{h1}.sock"))
        );

        let p_home =
            socket_path_for_repo_with_env(&real_git, None, None, Some("/users/dev"));
        assert_eq!(
            p_home,
            PathBuf::from(format!("/users/dev/.cache/ferret/{h1}.sock"))
        );

        // Non-existent virtual paths normalize deterministically too
        assert_eq!(
            repo_hash(Path::new("/virtual/repo/.git")),
            repo_hash(Path::new("/virtual/repo/./.git/"))
        );
    }
}
