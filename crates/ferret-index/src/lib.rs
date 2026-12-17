//! Content-addressed trigram index, regex-AST query planner, exact top-K early-stop
//! ranker, and streaming `rg`-compatible search engine for Ferret.

pub mod blob_store;
pub mod chunk;
pub mod error;
pub mod filter;
pub mod fold;
pub mod index;
pub mod planner;
pub mod posting;
pub mod rank;
pub mod search;
pub mod segment;
pub mod worktree;

pub use blob_store::{
    BlobStore, BlobStoreSnapshot, BlobView, ChunkId, ChunkLocation, ChunkRecord, DeadChunkSet,
    GcStats,
};
pub use chunk::{count_lines, split_into_line_chunks, ChunkSpan, CHUNK_TARGET_BYTES};
pub use error::IndexError;
pub use filter::{file_type_globs, FileFilter};
pub use fold::{
    extract_unique_trigrams, fold_bytes, fold_bytes_into, fold_literal_safe, Bigram, Trigram,
    KELVIN_UTF8, LONG_S_UTF8,
};
pub use index::{BatchIndexStats, IndexSnapshot, IndexStats, TrigramIndex};
pub use planner::{
    eval_bigram_query_on_set, eval_trigram_query_on_set, plan_query, plan_regex, BigramQuery,
    Prefilter, QueryPlan, TrigramQuery,
};
pub use posting::{
    intersect_posting_lists, intersect_sorted_slices, union_many_slices, union_posting_lists,
    union_sorted_slices, PostingCursor, PostingList, SkipEntry, BLOCK_SIZE,
};
pub use rank::{
    compute_name_bonus, compute_upper_bounds, search_top_k, search_top_k_exhaustive,
    search_top_k_with_plan, TopKFile, TopKLine, TopKResult, TopKStats, UpperBounds,
};
pub use search::{search_streaming, search_streaming_with_plan, CandidateFile, StreamingStats};
pub use segment::{LiveTable, Segment, SegmentEval};
pub use worktree::{
    classify_tier, compute_static_prior, is_code_file, normalize_rel_path, DeltaSummary, FileTier,
    PathDelta, WorktreeFile, WorktreeSnapshot, WorktreeView,
};
