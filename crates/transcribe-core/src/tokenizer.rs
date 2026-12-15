//! Tokenizers: GPT-2 byte-level BPE (Whisper/Qwen3), SentencePiece BPE/
//! unigram (Parakeet/Cohere/Canary), charwise (GigaAM), plus the decode
//! conventions (▁ → space, byte-fallback <0xHH>, byte-unicode inversion).
//!
//! Port of transcribe.cpp's `transcribe-tokenizer.cpp`.

use std::collections::{BinaryHeap, HashMap};
use std::sync::OnceLock;

use fancy_regex::Regex;
use crate::gguf::{GgufError, GgufFile, MetaValue};

/// How token strings turn back into text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeMode {
    /// GPT-2 byte-level: invert bytes_to_unicode per codepoint.
    Gpt2ByteUnicode,
    /// SentencePiece: U+2581 → space, <0xHH> byte-fallback reassembly.
    SentencePiece,
    /// Charwise/raw bytes: concatenate pieces verbatim.
    RawBytes,
}

/// Pretokenizer flavor (tokenizer.ggml.pre).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pretokenizer {
    Gpt2,
    Qwen2,
    Granite,
    Tekken,
}

// ---- GPT-2 byte-level tables --------------------------------------------

fn bytes_to_unicode_map() -> &'static HashMap<u8, u16> {
    static MAP: OnceLock<HashMap<u8, u16>> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut bs: Vec<u8> = (33u8..=126).chain(161..=172).chain(174..=255).collect();
        let mut cs: Vec<u16> = bs.iter().map(|b| *b as u16).collect();
        let mut n = 0u16;
        for b in 0u16..256 {
            if !bs.contains(&(b as u8)) {
                bs.push(b as u8);
                cs.push(256 + n);
                n += 1;
            }
        }
        bs.into_iter().zip(cs.into_iter()).collect()
    })
}

fn unicode_to_byte_map() -> &'static HashMap<u16, u8> {
    static MAP: OnceLock<HashMap<u16, u8>> = OnceLock::new();
    MAP.get_or_init(|| bytes_to_unicode_map().iter().map(|(b, c)| (*c, *b)).collect())
}

fn byte_to_unicode(b: u8) -> u16 {
    bytes_to_unicode_map()[&b]
}

fn unicode_to_byte(cpt: u16) -> Option<u8> {
    unicode_to_byte_map().get(&cpt).copied()
}

// ---- UTF-8 helpers ---------------------------------------------------------

/// Length of the UTF-8 sequence starting with byte `b`.
fn len_utf8(b: u8) -> usize {
    if b < 0x80 {
        1
    } else if b & 0xE0 == 0xC0 {
        2
    } else if b & 0xF0 == 0xE0 {
        3
    } else {
        4
    }
}

// ---- pretokenizers ----------------------------------------------------------

fn gpt2_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"(?:'s|'t|'re|'ve|'m|'ll|'d)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"#)
            .unwrap()
    })
}

/// Qwen2 split (HF tokenizer.json, as transcribe.cpp's
/// `pretokenize_qwen2`): a letter run may take one leading non-letter,
/// non-digit, non-newline (`"Hola`, `[S`), digits split one by one, symbol
/// runs swallow trailing newlines.
fn qwen2_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#)
            .unwrap()
    })
}

/// Granite-4 split: as Qwen2 but digits group by up to three and symbol
/// runs do not swallow newlines (HF's engine leaves "?\n" as "?", "\n";
/// see transcribe.cpp `pretokenize_granite`).
fn granite_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+|\s*[\r\n]+|\s+(?!\S)|\s+"#)
            .unwrap()
    })
}

/// Mistral Tekken split (Voxtral) with transcribe.cpp's case rule: only
/// ASCII letters have a case (A-Z upper, a-z lower); every other letter and
/// combining mark counts as both, so case changes split "iPhone" but not
/// non-ASCII words.
fn tekken_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        let upper = r"[\p{L}\p{M}&&[^a-z]]";
        let lower = r"[\p{L}\p{M}&&[^A-Z]]";
        Regex::new(&format!(
            r#"[^\r\n\p{{L}}\p{{N}}]?{upper}*{lower}+|[^\r\n\p{{L}}\p{{N}}]?{upper}+{lower}*|\p{{N}}| ?[^\s\p{{L}}\p{{N}}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
        ))
        .unwrap()
    })
}

/// The pretoken substrings of `text` for `pre`.
fn split_words(text: &str, pre: Pretokenizer) -> Vec<&str> {
    let re = match pre {
        Pretokenizer::Gpt2 => gpt2_re(),
        Pretokenizer::Qwen2 => qwen2_re(),
        Pretokenizer::Granite => granite_re(),
        Pretokenizer::Tekken => tekken_re(),
    };
    re.find_iter(text).filter_map(|m| m.ok().map(|m| m.as_str())).collect()
}

/// Pretokenize into byte-encoded "words" (see [`split_words`]).
fn pretokenize(text: &str, pre: Pretokenizer) -> Vec<String> {
    split_words(text, pre)
        .into_iter()
        .map(|word| {
            let mut encoded = String::with_capacity(word.len() * 2);
            for &b in word.as_bytes() {
                encoded.push(char::from_u32(byte_to_unicode(b) as u32).unwrap_or('?'));
            }
            encoded
        })
        .collect()
}

/// SentencePiece `nmt_nfkc` approximation: NFKC compatibility mappings and
/// whitespace normalization (optionally collapsing runs and trimming).
fn sp_normalize(text: &str, remove_extra_whitespaces: bool) -> String {
    let mut ws = String::new();
    for ch in text.chars() {
        match ch {
            '\t' | '\n' | '\r' => ws.push(' '),
            '…' => ws.push_str("..."),
            '\u{00A0}' | '\u{3000}' => ws.push(' '),
            c if ('\u{FF01}'..='\u{FF5E}').contains(&c) => {
                ws.push(char::from_u32(c as u32 - 0xFF01 + 0x21).unwrap())
            }
            c if ('\u{FB00}'..='\u{FB04}').contains(&c) => {
                let lig = ["ff", "fi", "fl", "ffi", "ffl"];
                ws.push_str(lig[(c as u32 - 0xFB00) as usize]);
            }
            c => ws.push(c),
        }
    }
    if remove_extra_whitespaces {
        let mut collapsed = String::new();
        for c in ws.chars() {
            if c == ' ' && collapsed.ends_with(' ') {
                continue;
            }
            collapsed.push(c);
        }
        ws = collapsed.trim_end().to_string();
    }
    ws
}

// ---- BPE workspace -----------------------------------------------------------

const MERGE_SEP: char = '\u{0}';
const SP_SPACE: &str = "\u{2581}"; // U+2581

#[derive(Debug, Clone)]
struct Bigram {
    left: usize,
    right: usize,
    text: String,
    rank: i32,
    size: usize,
}

impl Ord for Bigram {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Lower rank wins; ties: lower left index wins.
        other.rank.cmp(&self.rank).then_with(|| other.left.cmp(&self.left))
    }
}
impl PartialOrd for Bigram {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Bigram {
    fn eq(&self, other: &Self) -> bool {
        self.rank == other.rank && self.left == other.left
    }
}
impl Eq for Bigram {}

/// Tokenizer loaded from a GGUF file.
pub struct Tokenizer {
    model: String,
    pre: Pretokenizer,
    decode_mode: DecodeMode,
    tokens: Vec<String>,
    piece_to_id: HashMap<String, i32>,
    merge_rank: HashMap<String, i32>,
    token_type: Vec<i32>,
    scores: Vec<f32>,
    special_pieces: HashMap<String, i32>,
    unk_id: i32,
    pub bos_id: i32,
    pub eos_id: i32,
    pub blank_id: i32,
}

impl Tokenizer {
    /// Load tokenizer state from GGUF metadata.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Tokenizer, GgufError> {
        let model = gguf
            .get_str("tokenizer.ggml.model")
            .ok_or_else(|| GgufError::MissingKey("tokenizer.ggml.model".into()))?
            .to_string();
        if model != "unigram" && model != "bpe" && model != "gpt2" && model != "char" {
            return Err(GgufError::MissingKey(format!(
                "tokenizer.ggml.model: unsupported {model:?}"
            )));
        }

        let tokens: Vec<String> = gguf
            .get_string_array("tokenizer.ggml.tokens")
            .map(|a| a.into_iter().map(|s| s.to_string()).collect())
            .unwrap_or_default();
        if tokens.is_empty() {
            return Err(GgufError::MissingKey("tokenizer.ggml.tokens".into()));
        }

        let decode_mode = match model.as_str() {
            "gpt2" => DecodeMode::Gpt2ByteUnicode,
            "char" => DecodeMode::RawBytes,
            _ => DecodeMode::SentencePiece,
        };

        let pre = match gguf.get_str("tokenizer.ggml.pre") {
            Some("gpt2") => Pretokenizer::Gpt2,
            Some("granite") => Pretokenizer::Granite,
            Some("tekken") => Pretokenizer::Tekken,
            _ => Pretokenizer::Qwen2,
        };

        let mut piece_to_id = HashMap::with_capacity(tokens.len() * 2);
        for (i, t) in tokens.iter().enumerate() {
            piece_to_id.entry(t.clone()).or_insert(i as i32);
        }

        let mut merge_rank = HashMap::new();
        if let Some(MetaValue::Array(merges)) = gguf.kv.get("tokenizer.ggml.merges") {
            for (i, m) in merges.iter().enumerate() {
                if let MetaValue::String(line) = m {
                    // Format: "left<space>right"; split from position 1 so
                    // a left side of " " still parses.
                    let start = line.chars().next().map_or(0, |c| c.len_utf8());
                    if let Some(sp) = line[start..].find(' ') {
                        let sp = sp + start;
                        let key = format!("{}{MERGE_SEP}{}", &line[..sp], &line[sp + 1..]);
                        merge_rank.insert(key, i as i32);
                    }
                }
            }
        }

        let token_type = match gguf.kv.get("tokenizer.ggml.token_type") {
            Some(MetaValue::Array(items)) => items
                .iter()
                .map(|v| match v {
                    MetaValue::I32(v) => *v,
                    _ => 1,
                })
                .collect(),
            _ => Vec::new(),
        };

        let scores = match gguf.kv.get("tokenizer.ggml.scores") {
            Some(MetaValue::Array(items)) => items
                .iter()
                .filter_map(|v| match v {
                    MetaValue::F32(v) => Some(*v),
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        };

        let opt_i32 = |key: &str| -> i32 {
            gguf.kv
                .get(key)
                .and_then(|v| match v {
                    MetaValue::I32(v) => Some(*v),
                    MetaValue::U32(v) => Some(*v as i32),
                    MetaValue::U64(v) => Some(*v as i32),
                    _ => None,
                })
                .unwrap_or(-1)
        };

        Ok(Tokenizer {
            model,
            pre,
            decode_mode,
            tokens,
            piece_to_id,
            merge_rank,
            token_type,
            scores,
            special_pieces: HashMap::new(),
            unk_id: opt_i32("tokenizer.ggml.unknown_token_id"),
            bos_id: opt_i32("tokenizer.ggml.bos_token_id"),
            eos_id: opt_i32("tokenizer.ggml.eos_token_id"),
            blank_id: opt_i32("tokenizer.ggml.blank_token_id"),
        })
    }

    /// Register a synthesized special piece (whisper.cpp .bin adapters).
    pub fn add_special_piece(&mut self, literal: &str, id: i32) {
        self.special_pieces.insert(literal.to_string(), id);
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn token(&self, id: i32) -> &str {
        if id >= 0 && (id as usize) < self.tokens.len() {
            &self.tokens[id as usize]
        } else {
            ""
        }
    }

    /// Find a piece by literal (vocab first, then synthesized specials).
    pub fn find(&self, piece: &str) -> Option<i32> {
        self.piece_to_id
            .get(piece)
            .copied()
            .or_else(|| self.special_pieces.get(piece).copied())
    }

    fn token_type_at(&self, id: i32) -> i32 {
        if id >= 0 && (id as usize) < self.token_type.len() {
            self.token_type[id as usize]
        } else {
            1
        }
    }

    pub fn is_control(&self, id: i32) -> bool {
        self.token_type_at(id) == 3
    }

    pub fn is_unknown(&self, id: i32) -> bool {
        self.token_type_at(id) == 2
    }

    /// Specials the decode driver should strip (control/unknown/<unk>).
    pub fn is_strippable_special(&self, id: i32) -> bool {
        self.is_control(id) || self.is_unknown(id) || (id >= 0 && id == self.unk_id) || self.token(id) == "<unk>"
    }

    // ---- decode -----------------------------------------------------------

    /// Decode token ids to text.
    pub fn decode(&self, ids: &[i32]) -> String {
        match self.decode_mode {
            DecodeMode::Gpt2ByteUnicode => self.decode_gpt2_bytes(ids),
            DecodeMode::RawBytes => self.decode_raw_bytes(ids),
            DecodeMode::SentencePiece => self.decode_sentencepiece(ids),
        }
    }

    fn decode_gpt2_bytes(&self, ids: &[i32]) -> String {
        // Byte-level BPE glyphs must be reassembled as UTF-8: pushing each
        // mapped byte as a char yields latin-1 text ("concentr" + C3 B3 as 'Ã³').
        let mut bytes: Vec<u8> = Vec::new();
        let mut out = String::new();
        for id in ids {
            if *id < 0 || (*id as usize) >= self.tokens.len() {
                continue;
            }
            let p = &self.tokens[*id as usize];
            let mut rest = p.as_str();
            while !rest.is_empty() {
                let ch = rest.chars().next().unwrap_or('\0');
                let consumed = ch.len_utf8();
                if let Some(byte) = unicode_to_byte(ch as u32 as u16) {
                    bytes.push(byte);
                } else {
                    // Not a byte-level glyph: flush pending bytes and pass through.
                    out.push_str(&String::from_utf8_lossy(&bytes));
                    bytes.clear();
                    out.push(ch);
                }
                rest = &rest[consumed..];
            }
        }
        out.push_str(&String::from_utf8_lossy(&bytes));
        out
    }

    fn decode_raw_bytes(&self, ids: &[i32]) -> String {
        let mut out = String::new();
        for id in ids {
            if *id >= 0 && (*id as usize) < self.tokens.len() {
                out.push_str(&self.tokens[*id as usize]);
            }
        }
        out
    }

    fn decode_sentencepiece(&self, ids: &[i32]) -> String {
        let mut out = String::new();
        for id in ids {
            if *id < 0 || (*id as usize) >= self.tokens.len() {
                continue;
            }
            let p = &self.tokens[*id as usize];
            // Byte-fallback tokens "<0xHH>".
            if p.len() == 6 && p.starts_with("<0x") && p.ends_with('>') {
                if let Ok(byte) = u8::from_str_radix(&p[3..5], 16) {
                    out.push(byte as char);
                    continue;
                }
            }
            let mut j = 0;
            while j < p.len() {
                if p[j..].starts_with(SP_SPACE) {
                    out.push(' ');
                    j += SP_SPACE.len();
                } else {
                    let rest = &p[j..];
                    let ch = rest.chars().next().unwrap_or('\0');
                    out.push(ch);
                    j += ch.len_utf8();
                }
            }
        }
        out
    }

    // ---- encode -----------------------------------------------------------

    /// GPT-2 byte-level BPE encode (pretokenizer dispatch on `pre`).
    pub fn encode(&self, text: &str) -> Result<Vec<i32>, GgufError> {
        let mut out_ids = Vec::new();
        if text.is_empty() {
            return Ok(out_ids);
        }
        if self.model != "gpt2" {
            // SentencePiece/char families use encode_sentencepiece_bpe.
            return Ok(out_ids);
        }
        if self.merge_rank.is_empty() {
            return Err(GgufError::MissingKey("tokenizer.ggml.merges".into()));
        }

        let words = pretokenize(text, self.pre);

        for word in &words {
            // Seed: one symbol per codepoint of the byte-encoded word.
            let wb = word.as_bytes();
            let mut sym_texts: Vec<String> = Vec::new();
            let mut prev: Vec<isize> = Vec::new();
            let mut next: Vec<isize> = Vec::new();
            let mut offset = 0;
            while offset < wb.len() {
                let clen = (wb.len() - offset).min(len_utf8(wb[offset]));
                sym_texts.push(String::from_utf8_lossy(&wb[offset..offset + clen]).to_string());
                prev.push(-1);
                next.push(-1);
                offset += clen;
            }
            for i in 0..sym_texts.len() {
                prev[i] = i as isize - 1;
                next[i] = if i + 1 < sym_texts.len() { i as isize + 1 } else { -1 };
            }

            let mut queue: BinaryHeap<Bigram> = BinaryHeap::new();
            let push_bigram = |l: isize, r: isize, queue: &mut BinaryHeap<Bigram>, sym_texts: &Vec<String>| {
                if l < 0 || r < 0 {
                    return;
                }
                let left = &sym_texts[l as usize];
                let right = &sym_texts[r as usize];
                let rank = self
                    .merge_rank
                    .get(&format!("{left}{MERGE_SEP}{right}"))
                    .copied()
                    .unwrap_or(-1);
                if rank < 0 {
                    return;
                }
                queue.push(Bigram {
                    left: l as usize,
                    right: r as usize,
                    text: format!("{left}{right}"),
                    rank,
                    size: left.len() + right.len(),
                });
            };

            for i in 1..sym_texts.len() {
                push_bigram(i as isize - 1, i as isize, &mut queue, &sym_texts);
            }

            while let Some(bg) = queue.pop() {
                let left_empty = sym_texts[bg.left].is_empty();
                let right_empty = sym_texts[bg.right].is_empty();
                if left_empty || right_empty {
                    continue;
                }
                // Stale-entry check.
                if sym_texts[bg.left].len() + sym_texts[bg.right].len() != bg.size {
                    continue;
                }
                if !bg.text.starts_with(sym_texts[bg.left].as_str())
                    || !bg.text.ends_with(sym_texts[bg.right].as_str())
                {
                    continue;
                }
                // Merge right into left; unlink right.
                let merged = format!("{}{}", sym_texts[bg.left], sym_texts[bg.right]);
                sym_texts[bg.left] = merged;
                sym_texts[bg.right].clear();
                let right_next = next[bg.right];
                next[bg.left] = right_next;
                if right_next >= 0 {
                    prev[right_next as usize] = bg.left as isize;
                }
                push_bigram(prev[bg.left], bg.left as isize, &mut queue, &sym_texts);
                push_bigram(bg.left as isize, next[bg.left], &mut queue, &sym_texts);
            }

            // Collect: walk the linked list.
            let mut i: isize = 0;
            while i >= 0 {
                let idx = i as usize;
                if !sym_texts[idx].is_empty() {
                    match self.piece_to_id.get(&sym_texts[idx]) {
                        Some(id) => out_ids.push(*id),
                        None => {
                            // Byte-fallback: decompose into single-codepoint
                            // pieces (each is a one-glyph vocab entry).
                            for ch in sym_texts[idx].chars() {
                                match self.piece_to_id.get(&ch.to_string()) {
                                    Some(id) => out_ids.push(*id),
                                    None => {
                                        return Err(GgufError::MissingKey(format!(
                                            "byte-fallback piece {ch:?} not in vocab"
                                        )))
                                    }
                                }
                            }
                        }
                    }
                }
                i = next[idx];
            }
        }
        Ok(out_ids)
    }

    /// SentencePiece BPE/unigram encode (greedy highest-priority merge).
    /// Used by Parakeet, Cohere, Canary. `lo..hi` bounds the mergeable
    /// vocab range; `remove_extra_whitespaces` collapses space runs.
    pub fn encode_sentencepiece_bpe(
        &self,
        text: &str,
        lo: i32,
        hi: i32,
        remove_extra_whitespaces: bool,
    ) -> Vec<i32> {
        let mut out_ids = Vec::new();
        if self.model != "unigram" && self.model != "bpe" {
            return out_ids;
        }
        let n_vocab = self.tokens.len() as i32;
        let lo = lo.max(0);
        let hi = if hi < 0 || hi > n_vocab { n_vocab } else { hi };

        let ws = sp_normalize(text, remove_extra_whitespaces);
        if ws.is_empty() {
            return out_ids;
        }

        // Symbols: dummy ▁ prefix + one per char (space → ▁).
        let mut symbols: Vec<String> = vec![SP_SPACE.to_string()];
        for ch in ws.chars() {
            symbols.push(if ch == ' ' { SP_SPACE.to_string() } else { ch.to_string() });
        }

        // Mergeable pieces in range (lower id = higher priority).
        let mut pieces: HashMap<&str, i32> = HashMap::new();
        let mut unk = self.unk_id;
        for id in lo..hi {
            let piece = &self.tokens[id as usize];
            let ty = self.token_type_at(id);
            if ty == 2 || piece == "<unk>" {
                if unk < 0 {
                    unk = id;
                }
                continue;
            }
            if ty != 3 && !piece.is_empty() {
                pieces.entry(piece.as_str()).or_insert(id);
            }
        }
        if unk < 0 {
            unk = self.unk_id;
        }
        if unk < 0 {
            return out_ids;
        }

        // Greedy merges: highest-priority adjacent pair, leftmost on ties.
        loop {
            let mut best_at = symbols.len();
            let mut best_id = i32::MAX;
            for i in 0..symbols.len().saturating_sub(1) {
                let mut combined = String::with_capacity(symbols[i].len() + symbols[i + 1].len());
                combined.push_str(&symbols[i]);
                combined.push_str(&symbols[i + 1]);
                if let Some(id) = pieces.get(combined.as_str()) {
                    if *id < best_id {
                        best_id = *id;
                        best_at = i;
                    }
                }
            }
            if best_at == symbols.len() {
                break;
            }
            let mut s = std::mem::take(&mut symbols[best_at]);
            s.push_str(&symbols[best_at + 1]);
            symbols[best_at] = s;
            symbols.remove(best_at + 1);
        }

        // Emit; collapse runs of unk.
        for sym in &symbols {
            let id = pieces.get(sym.as_str()).copied().unwrap_or(unk);
            if id == unk && out_ids.last() == Some(&unk) {
                continue;
            }
            out_ids.push(id);
        }
        out_ids
    }

    /// SentencePiece unigram encode: the Viterbi segmentation maximising the
    /// summed piece scores (log-probs) over normal and user-defined pieces;
    /// characters no piece covers become `<unk>` (score `min - 10`, runs
    /// collapsed), as sentencepiece does. Spaces become `▁`; `dummy_prefix`
    /// adds one in front.
    pub fn encode_unigram(&self, text: &str, dummy_prefix: bool) -> Vec<i32> {
        let ws = sp_normalize(text, true);
        if ws.is_empty() {
            return Vec::new();
        }
        let mut chars: Vec<char> = Vec::with_capacity(ws.len() + 1);
        if dummy_prefix {
            chars.push('\u{2581}');
        }
        chars.extend(ws.chars().map(|c| if c == ' ' { '\u{2581}' } else { c }));
        let n = chars.len();
        let usable = |id: i32| matches!(self.token_type_at(id), 1 | 4);
        let score = |id: i32| self.scores.get(id as usize).copied().unwrap_or(0.0);
        let min_score = (0..self.tokens.len() as i32).filter(|&id| usable(id)).map(score).fold(f32::INFINITY, f32::min);
        let unk_score = if min_score.is_finite() { min_score - 10.0 } else { -10.0 };
        let max_len = self.tokens.iter().map(|t| t.chars().count()).max().unwrap_or(1);
        // best[i]: (score, piece id, start) of the best segmentation of chars[..i].
        let mut best: Vec<(f32, i32, usize)> = vec![(f32::NEG_INFINITY, -1, 0); n + 1];
        best[0].0 = 0.0;
        let mut piece = String::new();
        for start in 0..n {
            let base = best[start].0;
            if base == f32::NEG_INFINITY {
                continue;
            }
            piece.clear();
            let mut covered = false;
            for end in start + 1..=(start + max_len).min(n) {
                piece.push(chars[end - 1]);
                if let Some(&id) = self.piece_to_id.get(piece.as_str()) {
                    if usable(id) {
                        covered |= end == start + 1;
                        let sc = base + score(id);
                        if sc > best[end].0 {
                            best[end] = (sc, id, start);
                        }
                    }
                }
            }
            if !covered {
                let sc = base + unk_score;
                if sc > best[start + 1].0 {
                    best[start + 1] = (sc, self.unk_id, start);
                }
            }
        }
        let mut out = Vec::new();
        let mut i = n;
        while i > 0 {
            let (_, id, start) = best[i];
            out.push(id);
            i = start;
        }
        out.reverse();
        out.dedup_by(|a, b| *a == self.unk_id && *b == self.unk_id);
        out
    }

    /// Charwise encode (GigaAM non-e2e): every codepoint is its own token.
    pub fn encode_char(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::new();
        for ch in text.chars() {
            let s = ch.to_string();
            if let Some(id) = self.piece_to_id.get(&s) {
                out.push(*id);
            }
        }
        out
    }

    pub fn has_encoder(&self) -> bool {
        (self.model == "gpt2" && !self.merge_rank.is_empty())
            || (self.decode_mode == DecodeMode::RawBytes && !self.tokens.is_empty())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A unigram tokenizer over `(piece, score)`; ids in order, id 0 `<unk>`.
    fn unigram(pieces: &[(&str, f32)]) -> Tokenizer {
        let mut tokens = vec!["<unk>".to_string()];
        let mut scores = vec![0.0];
        let mut token_type = vec![2];
        for &(p, sc) in pieces {
            tokens.push(p.to_string());
            scores.push(sc);
            token_type.push(1);
        }
        let piece_to_id = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as i32)).collect();
        Tokenizer {
            model: "unigram".into(),
            pre: Pretokenizer::Gpt2,
            decode_mode: DecodeMode::SentencePiece,
            tokens,
            piece_to_id,
            merge_rank: HashMap::new(),
            token_type,
            scores,
            special_pieces: HashMap::new(),
            unk_id: 0,
            bos_id: -1,
            eos_id: -1,
            blank_id: -1,
        }
    }

    /// Viterbi picks the best-scoring segmentation even when greedy pair
    /// merging could not reach it (no intermediate pieces), and unknown
    /// characters collapse into one `<unk>`.
    #[test]
    fn unigram_encode_is_viterbi_over_scores() {
        let t = unigram(&[("\u{2581}so", -3.0), ("\u{2581}", -2.0), ("s", -4.0), ("o", -4.0), ("\u{2581}s", -9.0), ("ab", -5.0), ("a", -3.0), ("b", -3.0)]);
        // "▁so" (-3) beats "▁"+"s"+"o" (-10) and "▁s"+"o" (-13).
        assert_eq!(t.encode_unigram("so", true), vec![1]);
        // No dummy prefix: "s"+"o".
        assert_eq!(t.encode_unigram("so", false), vec![3, 4]);
        // "a"+"b" (-6) loses to "ab" (-5); the space becomes ▁.
        assert_eq!(t.encode_unigram("so ab", true), vec![1, 2, 6]);
        // Unknown run "zz" -> one <unk>.
        assert_eq!(t.encode_unigram("zz so", false), vec![0, 1]);
    }

    /// Splits as HF tokenizers' engine produces them for the tokenizer.json
    /// patterns, with transcribe.cpp's two deliberate
    /// departures: granite symbol runs keep no trailing newline, tekken's
    /// case is ASCII-only.
    #[test]
    fn pretokenizers_match_the_reference_splits() {
        assert_eq!(split_words("[0.28][S01] And so, my fellow Americans,[2.32]", Pretokenizer::Qwen2), vec!["[", "0", ".", "2", "8", "][", "S", "0", "1", "]", " And", " so", ",", " my", " fellow", " Americans", ",[", "2", ".", "3", "2", "]"], "Qwen2: {:?}", "[0.28][S01] And so, my fellow Americans,[2.32]");
        assert_eq!(split_words("\"Hola\", dijo (en voz baja): ¿qué tal?", Pretokenizer::Qwen2), vec!["\"Hola", "\",", " dijo", " (", "en", " voz", " baja", "):", " ¿", "qué", " tal", "?"], "Qwen2: {:?}", "\"Hola\", dijo (en voz baja): ¿qué tal?");
        assert_eq!(split_words("It's 2026 and I'LL pay 12345 USD.\n\nNext?\nline", Pretokenizer::Qwen2), vec!["It", "'s", " ", "2", "0", "2", "6", " and", " I", "'LL", " pay", " ", "1", "2", "3", "4", "5", " USD", ".\n\n", "Next", "?\n", "line"], "Qwen2: {:?}", "It's 2026 and I'LL pay 12345 USD.\n\nNext?\nline");
        assert_eq!(split_words("  leading   spaces \t tabs\r\n", Pretokenizer::Qwen2), vec![" ", " leading", "  ", " spaces", " \t", " tabs", "\r\n"], "Qwen2: {:?}", "  leading   spaces \t tabs\r\n");
        assert_eq!(split_words("iPhone McDonald's HTTPServer x/y\n/z", Pretokenizer::Qwen2), vec!["iPhone", " McDonald", "'s", " HTTPServer", " x", "/y", "\n", "/z"], "Qwen2: {:?}", "iPhone McDonald's HTTPServer x/y\n/z");
        assert_eq!(split_words("Fue tanta la cantidad de gente que se concentró.", Pretokenizer::Qwen2), vec!["Fue", " tanta", " la", " cantidad", " de", " gente", " que", " se", " concentró", "."], "Qwen2: {:?}", "Fue tanta la cantidad de gente que se concentró.");
        assert_eq!(split_words("naïve café Ünïcödé нужноМАНА 東京タワー", Pretokenizer::Qwen2), vec!["naïve", " café", " Ünïcödé", " нужноМАНА", " 東京タワー"], "Qwen2: {:?}", "naïve café Ünïcödé нужноМАНА 東京タワー");
        assert_eq!(split_words("[0.28][S01] And so, my fellow Americans,[2.32]", Pretokenizer::Granite), vec!["[", "0", ".", "28", "][", "S", "01", "]", " And", " so", ",", " my", " fellow", " Americans", ",[", "2", ".", "32", "]"], "Granite: {:?}", "[0.28][S01] And so, my fellow Americans,[2.32]");
        assert_eq!(split_words("\"Hola\", dijo (en voz baja): ¿qué tal?", Pretokenizer::Granite), vec!["\"Hola", "\",", " dijo", " (", "en", " voz", " baja", "):", " ¿", "qué", " tal", "?"], "Granite: {:?}", "\"Hola\", dijo (en voz baja): ¿qué tal?");
        assert_eq!(split_words("It's 2026 and I'LL pay 12345 USD.\n\nNext?\nline", Pretokenizer::Granite), vec!["It", "'s", " ", "202", "6", " and", " I", "'LL", " pay", " ", "123", "45", " USD", ".", "\n\n", "Next", "?", "\n", "line"], "Granite: {:?}", "It's 2026 and I'LL pay 12345 USD.\n\nNext?\nline");
        assert_eq!(split_words("  leading   spaces \t tabs\r\n", Pretokenizer::Granite), vec![" ", " leading", "  ", " spaces", " \t", " tabs", "\r\n"], "Granite: {:?}", "  leading   spaces \t tabs\r\n");
        assert_eq!(split_words("iPhone McDonald's HTTPServer x/y\n/z", Pretokenizer::Granite), vec!["iPhone", " McDonald", "'s", " HTTPServer", " x", "/y", "\n", "/z"], "Granite: {:?}", "iPhone McDonald's HTTPServer x/y\n/z");
        assert_eq!(split_words("Fue tanta la cantidad de gente que se concentró.", Pretokenizer::Granite), vec!["Fue", " tanta", " la", " cantidad", " de", " gente", " que", " se", " concentró", "."], "Granite: {:?}", "Fue tanta la cantidad de gente que se concentró.");
        assert_eq!(split_words("naïve café Ünïcödé нужноМАНА 東京タワー", Pretokenizer::Granite), vec!["naïve", " café", " Ünïcödé", " нужноМАНА", " 東京タワー"], "Granite: {:?}", "naïve café Ünïcödé нужноМАНА 東京タワー");
        assert_eq!(split_words("[0.28][S01] And so, my fellow Americans,[2.32]", Pretokenizer::Tekken), vec!["[", "0", ".", "2", "8", "][", "S", "0", "1", "]", " And", " so", ",", " my", " fellow", " Americans", ",[", "2", ".", "3", "2", "]"], "Tekken: {:?}", "[0.28][S01] And so, my fellow Americans,[2.32]");
        assert_eq!(split_words("\"Hola\", dijo (en voz baja): ¿qué tal?", Pretokenizer::Tekken), vec!["\"Hola", "\",", " dijo", " (", "en", " voz", " baja", "):", " ¿", "qué", " tal", "?"], "Tekken: {:?}", "\"Hola\", dijo (en voz baja): ¿qué tal?");
        assert_eq!(split_words("It's 2026 and I'LL pay 12345 USD.\n\nNext?\nline", Pretokenizer::Tekken), vec!["It", "'s", " ", "2", "0", "2", "6", " and", " I", "'LL", " pay", " ", "1", "2", "3", "4", "5", " USD", ".\n\n", "Next", "?\n", "line"], "Tekken: {:?}", "It's 2026 and I'LL pay 12345 USD.\n\nNext?\nline");
        assert_eq!(split_words("  leading   spaces \t tabs\r\n", Pretokenizer::Tekken), vec![" ", " leading", "  ", " spaces", " \t", " tabs", "\r\n"], "Tekken: {:?}", "  leading   spaces \t tabs\r\n");
        assert_eq!(split_words("iPhone McDonald's HTTPServer x/y\n/z", Pretokenizer::Tekken), vec!["i", "Phone", " Mc", "Donald", "'s", " HTTPServer", " x", "/y", "\n", "/z"], "Tekken: {:?}", "iPhone McDonald's HTTPServer x/y\n/z");
        assert_eq!(split_words("Fue tanta la cantidad de gente que se concentró.", Pretokenizer::Tekken), vec!["Fue", " tanta", " la", " cantidad", " de", " gente", " que", " se", " concentró", "."], "Tekken: {:?}", "Fue tanta la cantidad de gente que se concentró.");
        assert_eq!(split_words("naïve café Ünïcödé нужноМАНА 東京タワー", Pretokenizer::Tekken), vec!["naïve", " café", " Ünïcödé", " нужноМАНА", " 東京タワー"], "Tekken: {:?}", "naïve café Ünïcödé нужноМАНА 東京タワー");
    }

    #[test]
    fn byte_unicode_roundtrip() {
        for b in 0u8..=255 {
            let cpt = byte_to_unicode(b);
            assert_eq!(unicode_to_byte(cpt), Some(b), "byte {b}");
        }
    }

    #[test]
    fn gpt2_pretokenize() {
        let words = pretokenize("don't stop believin'", Pretokenizer::Gpt2);
        assert!(!words.is_empty());
        assert!(words.iter().any(|w| w.contains("don")));
    }
}