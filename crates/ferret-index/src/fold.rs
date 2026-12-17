use std::fmt;

/// A 3-byte folded trigram key.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct Trigram(pub [u8; 3]);

impl Trigram {
    #[inline]
    pub const fn new(b0: u8, b1: u8, b2: u8) -> Self {
        Self([b0, b1, b2])
    }

    #[inline]
    pub const fn from_bytes(bytes: [u8; 3]) -> Self {
        Self(bytes)
    }

    #[inline]
    pub const fn as_bytes(&self) -> &[u8; 3] {
        &self.0
    }

    #[inline]
    pub const fn as_u32(self) -> u32 {
        ((self.0[0] as u32) << 16) | ((self.0[1] as u32) << 8) | (self.0[2] as u32)
    }

    #[inline]
    pub const fn from_u32(v: u32) -> Self {
        Self([
            ((v >> 16) & 0xFF) as u8,
            ((v >> 8) & 0xFF) as u8,
            (v & 0xFF) as u8,
        ])
    }
}

impl fmt::Debug for Trigram {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match std::str::from_utf8(&self.0) {
            Ok(s) if s.bytes().all(|b| b.is_ascii_graphic() || b == b' ') => {
                write!(f, "Trigram({s:?})")
            }
            _ => write!(
                f,
                "Trigram([0x{:02x}, 0x{:02x}, 0x{:02x}])",
                self.0[0], self.0[1], self.0[2]
            ),
        }
    }
}

impl fmt::Display for Trigram {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

/// A 2-byte folded bigram key used for short 2-character queries.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct Bigram(pub [u8; 2]);

impl Bigram {
    #[inline]
    pub const fn new(b0: u8, b1: u8) -> Self {
        Self([b0, b1])
    }

    #[inline]
    pub const fn as_bytes(&self) -> &[u8; 2] {
        &self.0
    }

    #[inline]
    pub const fn as_u16(self) -> u16 {
        ((self.0[0] as u16) << 8) | (self.0[1] as u16)
    }

    #[inline]
    pub const fn from_u16(v: u16) -> Self {
        Self([((v >> 8) & 0xFF) as u8, (v & 0xFF) as u8])
    }
}

impl fmt::Debug for Bigram {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match std::str::from_utf8(&self.0) {
            Ok(s) if s.bytes().all(|b| b.is_ascii_graphic() || b == b' ') => {
                write!(f, "Bigram({s:?})")
            }
            _ => write!(f, "Bigram([0x{:02x}, 0x{:02x}])", self.0[0], self.0[1]),
        }
    }
}

/// UTF-8 encoding of U+212A (Kelvin sign `K`), which Unicode simple case-folds to `'k'`.
pub const KELVIN_UTF8: [u8; 3] = [0xE2, 0x84, 0xAA];

/// UTF-8 encoding of U+017F (Latin small letter long s `ſ`), which Unicode simple case-folds to `'s'`.
pub const LONG_S_UTF8: [u8; 2] = [0xC5, 0xBF];

/// Case-folds `input` into `out` (clearing `out` first):
/// - ASCII `A..=Z` -> `a..=z`
/// - `U+212A` (Kelvin sign `K`, `[0xE2, 0x84, 0xAA]`) -> `b'k'`
/// - `U+017F` (Long s `ſ`, `[0xC5, 0xBF]`) -> `b's'`
///
/// This matches Unicode simple case-folding for all ASCII letters so a single folded
/// trigram lookup covers all Unicode case-insensitive variants of ASCII patterns.
#[inline]
pub fn fold_bytes_into(input: &[u8], out: &mut Vec<u8>) {
    out.clear();
    out.reserve(input.len());

    // Fast path for pure ASCII (overwhelming majority of source code chunks).
    if input.is_ascii() {
        out.extend(input.iter().map(|&b| b.to_ascii_lowercase()));
        return;
    }

    let len = input.len();
    let mut i = 0;
    while i < len {
        let b = input[i];
        if b < 0x80 {
            out.push(b.to_ascii_lowercase());
            i += 1;
        } else if b == 0xE2
            && i + 2 < len
            && input[i + 1] == 0x84
            && input[i + 2] == 0xAA
        {
            out.push(b'k');
            i += 3;
        } else if b == 0xC5 && i + 1 < len && input[i + 1] == 0xBF {
            out.push(b's');
            i += 2;
        } else {
            out.push(b);
            i += 1;
        }
    }
}

/// Allocates and returns the folded byte representation of `input`.
#[inline]
pub fn fold_bytes(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len());
    fold_bytes_into(input, &mut out);
    out
}

/// Returns `true` if `b` is part of the multi-byte UTF-8 sequence of `U+212A` or `U+017F`.
#[inline]
pub const fn is_special_fold_byte(b: u8) -> bool {
    matches!(b, 0xE2 | 0x84 | 0xAA | 0xC5 | 0xBF)
}

/// Safely folds a regex literal slice for trigram extraction while accounting for raw-byte
/// (`(?-u)`) boundary splitting of `U+212A` (`E2 84 AA`) or `U+017F` (`C5 BF`).
///
/// Returns `(folded_bytes, safe_left_boundary, safe_right_boundary)`.
/// For any valid UTF-8 literal, both boundaries are guaranteed safe and `folded_bytes`
/// equals `fold_bytes(input)`.
pub fn fold_literal_safe(input: &[u8]) -> (Vec<u8>, bool, bool) {
    if input.is_ascii() || std::str::from_utf8(input).is_ok() {
        return (fold_bytes(input), true, true);
    }

    // Strip leading bytes that could be the tail of `E2 84 AA` or `C5 BF`.
    let mut start = 0;
    let mut safe_left = true;
    if input.starts_with(&[0x84, 0xAA]) {
        start = 2;
        safe_left = false;
    } else if matches!(input.first(), Some(&0xAA | &0xBF)) {
        start = 1;
        safe_left = false;
    }

    // Strip trailing bytes that could be a prefix of `E2 84 AA` or `C5 BF`.
    let mut end = input.len();
    let mut safe_right = true;
    if end >= start + 2 && input[end - 2..end] == [0xE2, 0x84] {
        end -= 2;
        safe_right = false;
    } else if end > start && matches!(input[end - 1], 0xE2 | 0xC5) {
        end -= 1;
        safe_right = false;
    }

    if start >= end {
        return (Vec::new(), false, false);
    }

    (fold_bytes(&input[start..end]), safe_left, safe_right)
}

/// Extracts sorted, deduplicated 24-bit trigrams from `folded` into `out` (clearing `out` first).
#[inline]
pub fn extract_unique_trigrams(folded: &[u8], out: &mut Vec<u32>) {
    out.clear();
    if folded.len() < 3 {
        return;
    }
    let count = folded.len() - 2;
    out.reserve(count);
    for w in folded.windows(3) {
        let tri = ((w[0] as u32) << 16) | ((w[1] as u32) << 8) | (w[2] as u32);
        out.push(tri);
    }
    out.sort_unstable();
    out.dedup();
}
