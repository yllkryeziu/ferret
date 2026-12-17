use std::io;

use thiserror::Error;

use crate::lang::Language;

/// Errors produced by `ferret-sym` extraction, caching, or disk persistence.
#[derive(Debug, Error)]
pub enum SymError {
    #[error("unsupported file language for path: {0}")]
    UnsupportedLanguage(String),

    #[error("failed to configure tree-sitter parser for {lang}: {source}")]
    LanguageLoad {
        lang: Language,
        #[source]
        source: tree_sitter::LanguageError,
    },

    #[error("tree-sitter failed to produce a syntax tree for {lang}")]
    ParseFailed { lang: Language },

    #[error("I/O error: {0}")]
    Io(#[from] io::Error),

    #[error("cache serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
}
