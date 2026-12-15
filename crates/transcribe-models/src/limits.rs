//! Input and decoder-context bounds per family, read from the GGUF with
//! transcribe.cpp's formulas: `transcribe_capabilities::max_audio_ms` and
//! the per-family `LimitsBasis` behind `transcribe_session_get_limits`.
//!
//! The numbers are advisory, as upstream's: they assume a representative
//! prompt (`prompt_overhead`) and generation reserve (`gen_reserve`); the
//! exact per-call bound shifts slightly with the real prompt.

use transcribe_core::gguf::GgufFile;

/// A family's bounds. The default is "no limits" (chunked / unbounded
/// families without a decoder context cap).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Limits {
    /// Longest audio the model takes in one run, in ms (0: no practical
    /// limit).
    pub max_audio_ms: i64,
    /// The decoder has a context window the session's `n_ctx` caps.
    pub has_context_cap: bool,
    /// The audio bound is the encoder's (`max_audio_ms`), not derived from
    /// the decoder context (canary, cohere: audio sits in cross-attention).
    pub audio_from_caps: bool,
    /// Trained decoder context, in tokens.
    pub model_max_ctx: i32,
    /// Representative non-audio prompt tokens.
    pub prompt_overhead: i32,
    /// Tokens reserved for generation.
    pub gen_reserve: i32,
    /// Audio milliseconds per audio token in the decoder context.
    pub ms_per_audio_token: f64,
    /// KV-cache elements per context token (K and V, every layer).
    pub kv_elems_per_ctx_token: i64,
}

/// What `transcribe_session_get_limits` reports for a session.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EffectiveLimits {
    pub n_ctx: i32,
    pub max_audio_ms: i64,
    pub max_kv_bytes: i64,
}

impl Limits {
    /// The session view: `n_ctx` lowers (never raises) the model context
    /// (0 = model maximum); `kv_f32` is an explicit F32 KV cache (AUTO and
    /// F16 store 2 bytes per element).
    pub fn effective(&self, n_ctx: i32, kv_f32: bool) -> EffectiveLimits {
        if !(self.has_context_cap && self.model_max_ctx > 0) {
            return EffectiveLimits { n_ctx: 0, max_audio_ms: self.max_audio_ms, max_kv_bytes: 0 };
        }
        let eff = if n_ctx > 0 && n_ctx < self.model_max_ctx { n_ctx } else { self.model_max_ctx };
        let max_audio_ms = if self.audio_from_caps {
            self.max_audio_ms
        } else {
            let audio_tokens = eff as i64 - self.prompt_overhead as i64 - self.gen_reserve as i64;
            if audio_tokens > 0 && self.ms_per_audio_token > 0.0 {
                (audio_tokens as f64 * self.ms_per_audio_token) as i64
            } else {
                0
            }
        };
        let elem = if kv_f32 { 4 } else { 2 };
        EffectiveLimits { n_ctx: eff, max_audio_ms, max_kv_bytes: self.kv_elems_per_ctx_token * eff as i64 * elem }
    }
}

/// The bounds of the model in `g` (architecture `arch`).
pub fn model_limits(g: &GgufFile, arch: &str) -> Limits {
    let u = |k: &str| g.get_u32(k).map_or(0, |v| v as i64);
    let hop = u("stt.frontend.hop_length");
    let sr = u("stt.frontend.sample_rate");
    // K and V of every layer, GQA heads.
    let kv_gqa = |p: &str| u(&format!("{p}.n_kv_heads")) * u(&format!("{p}.head_dim")) * u(&format!("{p}.n_layers")) * 2;
    match arch {
        "canary" | "cohere" => {
            let (pos, sub, ctx, width, layers, gen, overhead) = if arch == "canary" {
                let p = "stt.canary";
                (u(&format!("{p}.encoder.pos_emb_max_len")), u(&format!("{p}.encoder.subsampling_factor")), u(&format!("{p}.decoder.max_position")), u(&format!("{p}.decoder.d_model")), u(&format!("{p}.decoder.n_layers")), 512, 0)
            } else {
                let p = "stt.cohere";
                (u(&format!("{p}.encoder.pos_emb_max_len")), u(&format!("{p}.encoder.subsampling_factor")), u(&format!("{p}.decoder.max_seq_len")), u(&format!("{p}.decoder.hidden_size")), u(&format!("{p}.decoder.n_layers")), 512, 10)
            };
            let max_audio_ms = if pos <= 0 || sub <= 0 || hop <= 0 || sr <= 0 { 0 } else { pos * sub * hop * 1000 / sr };
            Limits {
                max_audio_ms,
                has_context_cap: true,
                audio_from_caps: true,
                model_max_ctx: ctx as i32,
                prompt_overhead: overhead,
                gen_reserve: gen,
                ms_per_audio_token: if sub > 0 && hop > 0 && sr > 0 { sub as f64 * hop as f64 * 1000.0 / sr as f64 } else { 0.0 },
                kv_elems_per_ctx_token: width * layers * 2,
            }
        }
        "canary_qwen" => {
            let (ctx, sub) = (u("stt.canary_qwen.decoder.max_position_embeddings"), u("stt.canary_qwen.encoder.subsampling_factor"));
            let (overhead, gen) = (32, 256);
            let max_audio_ms = if ctx <= 0 || sub <= 0 || hop <= 0 || sr <= 0 {
                0
            } else {
                let tokens = ctx - overhead - gen;
                if tokens <= 0 { 0 } else { tokens * sub * hop * 1000 / sr }
            };
            Limits {
                max_audio_ms,
                has_context_cap: true,
                model_max_ctx: ctx as i32,
                prompt_overhead: overhead as i32,
                gen_reserve: gen as i32,
                ms_per_audio_token: sub as f64 * hop as f64 * 1000.0 / sr as f64,
                kv_elems_per_ctx_token: kv_gqa("stt.canary_qwen.decoder"),
                ..Default::default()
            }
        }
        "funasr_nano" => {
            let ctx = u("stt.funasr_nano.decoder.max_position_embeddings");
            let lfr = u("stt.frontend.lfr_n");
            let folds = if g.get_bool("stt.funasr_nano.adaptor.use_low_frame_rate").unwrap_or(false) { 8 } else { 1 };
            let (overhead, gen) = (48, 256);
            let max_audio_ms = if ctx <= 0 || hop <= 0 || sr <= 0 || lfr <= 0 {
                0
            } else {
                let tokens = ctx - overhead - gen;
                if tokens <= 0 { 0 } else { tokens * folds * lfr * hop * 1000 / sr }
            };
            Limits {
                max_audio_ms,
                has_context_cap: true,
                model_max_ctx: ctx as i32,
                prompt_overhead: overhead as i32,
                gen_reserve: gen as i32,
                ms_per_audio_token: folds as f64 * lfr as f64 * hop as f64 * 1000.0 / sr as f64,
                kv_elems_per_ctx_token: kv_gqa("stt.funasr_nano.decoder"),
                ..Default::default()
            }
        }
        "granite" | "granite_nar" => {
            // Audio tokens: num_queries per window of encoder frames, one
            // encoder frame per two mel frames.
            let (window, down, ctx, overhead, gen, kv) = if arch == "granite" {
                (u("stt.granite.window_size"), u("stt.granite.downsample_rate"), u("stt.granite.decoder.max_position_embeddings"), 64, 256, kv_gqa("stt.granite.decoder"))
            } else {
                // The text hypothesis (k_text_budget) is the reserve.
                (u("stt.granite_nar.projector.block_size"), u("stt.granite_nar.projector.downsample_rate"), u("stt.granite_nar.text.max_position_embeddings"), 0, 256, kv_gqa("stt.granite_nar.text"))
            };
            let queries = if down > 0 && window > 0 { window / down } else { 3 };
            let max_audio_ms = if queries <= 0 || window <= 0 || hop <= 0 || sr <= 0 || ctx <= 0 {
                0
            } else {
                let tokens = ctx - overhead - gen;
                if tokens <= 0 { 0 } else { tokens / queries * window * 2 * hop * 1000 / sr }
            };
            Limits {
                max_audio_ms,
                has_context_cap: true,
                model_max_ctx: ctx as i32,
                prompt_overhead: overhead as i32,
                gen_reserve: gen as i32,
                ms_per_audio_token: (window as f64 / queries as f64) * 2.0 * hop as f64 * 1000.0 / sr as f64,
                kv_elems_per_ctx_token: kv,
                ..Default::default()
            }
        }
        "medasr" => {
            // The RoPE-trained window (longer input is accepted with a warning).
            let (stride, n_sub) = (u("stt.medasr.encoder.sub_stride"), u("stt.medasr.encoder.sub_n_layers"));
            let factor = if stride <= 0 || n_sub <= 0 { 4 } else { stride.pow(n_sub as u32) };
            let ms_per_frame = if hop <= 0 || sr <= 0 { 0 } else { hop * factor * 1000 / sr };
            let max_pos = u("stt.medasr.encoder.max_pos_emb");
            Limits { max_audio_ms: if max_pos <= 0 || ms_per_frame <= 0 { 0 } else { max_pos * ms_per_frame }, ..Default::default() }
        }
        "moonshine" => {
            // The output budget at a rough 4 tokens per second of speech.
            let ctx = u("stt.moonshine.decoder.max_position_embeddings");
            Limits { max_audio_ms: if ctx <= 0 { 0 } else { ctx * 1000 / 4 }, ..Default::default() }
        }
        "moonshine_streaming" => {
            // The adapter's position table (two stride-2 convs over frames of
            // frame_len samples) or the output budget, whichever is shorter.
            let (ctx, frame) = (u("stt.moonshine_streaming.decoder.max_position_embeddings"), u("stt.moonshine_streaming.encoder.frame_len"));
            let max_audio_ms = if ctx <= 0 || frame <= 0 { 0 } else { (ctx * 1000 / 4).min(ctx * 4 * frame * 1000 / 16000) };
            Limits { max_audio_ms, ..Default::default() }
        }
        "moss" => moss_limits(g, kv_gqa("stt.moss.decoder")),
        "qwen3_asr" => {
            let ctx = u("stt.qwen3_asr.decoder.max_position_embeddings");
            let (overhead, gen) = (48, 256);
            // Eight mel frames per audio token.
            let max_audio_ms = if ctx <= 0 || hop <= 0 || sr <= 0 {
                0
            } else {
                let tokens = ctx - overhead - gen;
                if tokens <= 0 { 0 } else { tokens * 8 * hop * 1000 / sr }
            };
            Limits {
                max_audio_ms,
                has_context_cap: true,
                model_max_ctx: ctx as i32,
                prompt_overhead: overhead as i32,
                gen_reserve: gen as i32,
                ms_per_audio_token: 8.0 * hop as f64 * 1000.0 / sr as f64,
                kv_elems_per_ctx_token: kv_gqa("stt.qwen3_asr.decoder"),
                ..Default::default()
            }
        }
        "sensevoice" => {
            // The longest utterance it was exercised on (a 30 s VAD segmenter).
            Limits { max_audio_ms: 30_000, ..Default::default() }
        }
        "voxtral" => {
            let (src, down, frames, ctx) = (
                u("stt.voxtral.encoder.max_source_positions"),
                u("stt.voxtral.projector.downsample_factor"),
                u("stt.frontend.nb_max_frames"),
                u("stt.voxtral.decoder.max_position_embeddings"),
            );
            let per_chunk = if src > 0 && down > 0 { src / down } else { 0 };
            let (overhead, gen) = (16, 448);
            let max_audio_ms = if per_chunk <= 0 || frames <= 0 || hop <= 0 || sr <= 0 || ctx <= 0 {
                0
            } else {
                let tokens = ctx - overhead - gen;
                if tokens <= 0 { 0 } else { tokens * (frames * hop * 1000 / sr) / per_chunk }
            };
            let chunk_ms = frames as f64 * hop as f64 * 1000.0 / sr as f64;
            Limits {
                max_audio_ms,
                has_context_cap: true,
                model_max_ctx: ctx as i32,
                prompt_overhead: overhead as i32,
                gen_reserve: gen as i32,
                ms_per_audio_token: chunk_ms / per_chunk as f64,
                kv_elems_per_ctx_token: kv_gqa("stt.voxtral.decoder"),
                ..Default::default()
            }
        }
        _ => Limits::default(),
    }
}

/// MOSS: the most audio tokens whose prompt (time markers included) plus
/// the 256-token generation reserve fits the context, found by bisection as
/// the span grows with the token count.
fn moss_limits(g: &GgufFile, kv: i64) -> Limits {
    const GEN: i64 = 256;
    let Ok(hp) = crate::moss::MossHParams::from_gguf(g) else { return Limits::default() };
    let (ctx, hop, sr) = (hp.dec_max_position_embeddings as i64, hp.fe_hop_length as i64, hp.fe_sample_rate as i64);
    let overhead = (hp.prompt_prefix_tokens.len() + hp.prompt_suffix_tokens.len()) as i64;
    let budget = ctx - overhead - GEN;
    let ms_per_token = hop as f64 * 2.0 * hp.audio_merge_size as f64 * 1000.0 / sr as f64;
    let max_tokens = if ctx <= 0 || hop <= 0 || sr <= 0 || budget <= 0 {
        0
    } else {
        let fits = |n: i64| crate::moss::build_audio_span(&hp, n as usize).0.len() as i64 <= budget;
        let (mut lo, mut hi) = (0i64, budget);
        while lo < hi {
            let mid = lo + (hi - lo + 1) / 2;
            if fits(mid) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        lo
    };
    let max_audio_ms = (max_tokens as f64 * ms_per_token) as i64;
    Limits {
        max_audio_ms,
        has_context_cap: true,
        model_max_ctx: ctx as i32,
        prompt_overhead: overhead as i32,
        gen_reserve: GEN as i32,
        ms_per_audio_token: if max_audio_ms > 0 && budget > 0 { (max_audio_ms as f64 + 0.5) / budget as f64 } else { ms_per_token },
        kv_elems_per_ctx_token: kv,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_limits_follow_transcribe_cpp() {
        // Qwen3-ASR-0.6B's basis: n_ctx 1024 leaves 1024 - 48 - 256 audio tokens.
        let l = Limits {
            max_audio_ms: 5_218_560,
            has_context_cap: true,
            model_max_ctx: 65536,
            prompt_overhead: 48,
            gen_reserve: 256,
            ms_per_audio_token: 80.0,
            kv_elems_per_ctx_token: 8 * 128 * 28 * 2,
            ..Default::default()
        };
        assert_eq!(l.effective(0, false), EffectiveLimits { n_ctx: 65536, max_audio_ms: 5_218_560, max_kv_bytes: 7_516_192_768 });
        assert_eq!(l.effective(1024, true), EffectiveLimits { n_ctx: 1024, max_audio_ms: 57_600, max_kv_bytes: 234_881_024 });
        // n_ctx never raises the model context.
        assert_eq!(l.effective(1 << 20, false).n_ctx, 65536);
        // Encoder-bound audio (canary, cohere) ignores n_ctx.
        let enc = Limits { audio_from_caps: true, max_audio_ms: 400_000, ..l };
        assert_eq!(enc.effective(1024, false).max_audio_ms, 400_000);
        // No context cap: the soft window only.
        let open = Limits { max_audio_ms: 30_000, ..Default::default() };
        assert_eq!(open.effective(1024, true), EffectiveLimits { n_ctx: 0, max_audio_ms: 30_000, max_kv_bytes: 0 });
    }
}
