//! Shared helpers for the generic prompting fields of [`RunParams`]:
//! vocabulary terms, context prompt, transcript prefix (port of
//! transcribe-prompting.cpp). Families own the rendering and their budgets.
//!
//! [`RunParams`]: crate::session::RunParams

use crate::session::SessionError;
use crate::tokenizer::Tokenizer;

/// Non-empty vocabulary terms, trimmed, in caller order.
pub fn terms(vocabulary: &[String]) -> Vec<String> {
    vocabulary.iter().map(|t| t.trim().to_string()).filter(|t| !t.is_empty()).collect()
}

/// Error when `text` holds a literal of one of the tokenizer's control
/// tokens (`<|im_end|>`, `[INST]`...): upstream tokenizers would encode it as
/// a control id, and a prompt must not be able to do that.
pub fn check_plain_text(tok: &Tokenizer, text: &str, what: &str) -> Result<(), SessionError> {
    const MAX_LITERAL: usize = 48;
    let bytes = text.as_bytes();
    for (i, &open) in bytes.iter().enumerate() {
        let close = match open {
            b'<' => b'>',
            b'[' => b']',
            _ => continue,
        };
        let Some(len) = bytes[i + 1..].iter().position(|&b| b == close) else { continue };
        let end = i + 1 + len;
        if end - i + 1 > MAX_LITERAL {
            continue;
        }
        let piece = &text[i..=end];
        let Some(id) = tok.find(piece) else { continue };
        let pipe_form = piece.len() >= 4 && piece.as_bytes()[1] == b'|' && piece.as_bytes()[piece.len() - 2] == b'|';
        if pipe_form || tok.is_control(id) || id == tok.bos_id || id == tok.eos_id {
            return Err(SessionError::Other(format!(
                "{what} contains the control token \"{piece}\" (id {id}); control tokens are not accepted in prompting text"
            )));
        }
    }
    Ok(())
}

/// [`check_plain_text`], then encode with `encode`.
fn encode_plain(
    tok: &Tokenizer,
    text: &str,
    what: &str,
    encode: &dyn Fn(&str) -> Result<Vec<i32>, SessionError>,
) -> Result<Vec<i32>, SessionError> {
    check_plain_text(tok, text, what)?;
    if text.is_empty() {
        return Ok(Vec::new());
    }
    encode(text)
}

/// How vocabulary terms render: `lead + terms.join(sep) + trail`.
pub struct TermsFormat<'a> {
    pub lead: &'a str,
    pub sep: &'a str,
    pub trail: &'a str,
}

/// Tokenized vocabulary and context fitted to a token budget.
#[derive(Debug, Default)]
pub struct FittedPrompt {
    pub term_ids: Vec<i32>,
    pub ctx_ids: Vec<i32>,
    /// Terms kept.
    pub n_terms: usize,
    /// The kept terms as rendered (empty if none).
    pub terms_text: String,
    /// What had to be dropped to fit, for the caller to report.
    pub warning: Option<String>,
}

impl FittedPrompt {
    pub fn n_tokens(&self) -> usize {
        self.term_ids.len() + self.ctx_ids.len()
    }
}

/// Fit vocabulary terms and a context text into `budget` tokens. Over
/// budget, the context is trimmed first (keeping its most recent tokens),
/// then terms are dropped from the end of the list: the first terms are the
/// caller's highest priority.
pub fn fit_terms_and_context(
    tok: &Tokenizer,
    terms: &[String],
    fmt: &TermsFormat,
    ctx: &str,
    budget: usize,
    encode: &dyn Fn(&str) -> Result<Vec<i32>, SessionError>,
) -> Result<FittedPrompt, SessionError> {
    let render = |k: usize| if k == 0 { String::new() } else { format!("{}{}{}", fmt.lead, terms[..k].join(fmt.sep), fmt.trail) };
    let encode_terms = |k: usize| if k == 0 { Ok(Vec::new()) } else { encode_plain(tok, &render(k), "vocabulary", encode) };
    let mut out = FittedPrompt { term_ids: encode_terms(terms.len())?, ctx_ids: encode_plain(tok, ctx, "prompt", encode)?, ..Default::default() };
    let mut kept = terms.len();
    let ctx_in = out.ctx_ids.len();
    if out.n_tokens() > budget {
        let room = budget.saturating_sub(out.term_ids.len()).min(out.ctx_ids.len());
        out.ctx_ids.drain(..out.ctx_ids.len() - room);
        if out.term_ids.len() > budget {
            // The most terms that fit: no terms always fit, all do not.
            let (mut lo, mut hi) = (0usize, kept);
            while hi - lo > 1 {
                let mid = lo + (hi - lo) / 2;
                if encode_terms(mid)?.len() <= budget {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            kept = lo;
            out.term_ids = encode_terms(kept)?;
        }
        let mut notes = Vec::new();
        if kept < terms.len() {
            notes.push(format!("dropped {} of {} vocabulary terms", terms.len() - kept, terms.len()));
        }
        if out.ctx_ids.len() < ctx_in {
            notes.push(format!("kept the last {} of {ctx_in} context tokens", out.ctx_ids.len()));
        }
        out.warning = Some(format!("{} (prompt budget: {budget} tokens)", notes.join("; ")));
    }
    out.n_terms = kept;
    out.terms_text = render(kept);
    Ok(out)
}
