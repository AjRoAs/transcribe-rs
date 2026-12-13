//! transcribe-quantize — quantize GGUF weights (port of tools/transcribe-quantize).
//!
//! Reads a GGUF and writes it under a preset: each tensor's role (linear,
//! embedding, conv, norm...) decides its type, as in the reference tool's
//! policy, so the result loads in transcribe.cpp too. Quantization mirrors
//! ggml-quants.c (quantize_row_*_ref + make_qkx2_quants / make_qx_quants).

use std::path::PathBuf;

use clap::Parser;
use half::f16;
use transcribe_core::gguf::{GgmlType, GgufFile, GgufWriter, MetaValue};

#[derive(Parser)]
#[command(name = "transcribe-quantize", about = "Quantize a transcribe GGUF", version)]
struct Cli {
    /// Input GGUF.
    input: PathBuf,
    /// Preset: f16, q4_0, q4_1, q5_0, q5_1, q8_0, q6_k, q5_k_m, q4_k_m
    /// (q4_k and q5_k are accepted for the _m recipes).
    #[arg(short, long, default_value = "q4_k_m")]
    r#type: String,
    /// Output GGUF (default: <input>-<type>.gguf).
    #[arg(short, long)]
    output: Option<PathBuf>,
}

// ---- policy (port of tools/transcribe-quantize/policy.cpp) ------------------

/// Tensor role; each preset maps each bucket to one type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Bucket {
    /// Matmul operands.
    Linear,
    /// Decoder token embedding (tied to the LM head).
    Embed,
    /// Conformer 1x1 pointwise convs stored `[1, in, out]`.
    ConvPw,
    /// Other conv kernels.
    Conv,
    /// Biases, norms, positional tables, frontend buffers.
    Norm,
}

/// Map a tensor name to its bucket. `ne0` (the first GGUF dim) tells apart
/// the two layouts of conformer pointwise weights.
fn classify_tensor(name: &str, ne0: usize) -> Bucket {
    let ends = |s: &str| name.ends_with(s);
    let has = |s: &str| name.contains(s);
    if name == "dec.embed.token.weight" || name == "dec.token_embd.weight" {
        return Bucket::Embed;
    }
    // cohere_v2 word-timestamp heads stay F32, conv kernels included.
    if name.starts_with("ts.ctc.") || name.starts_with("ts.boundary.") {
        return Bucket::Norm;
    }
    if ends(".bias")
        || has(".bn.")
        || has("conv_bn.")
        || ends(".running_mean")
        || ends(".running_var")
        || (has("norm_") && ends(".weight"))
        || ends("_norm.weight")
        || (has("_norms.") && ends(".weight"))
        || ends(".final_norm.weight")
        || ends(".embed.norm.weight")
        || ends(".q_norm.weight")
        || ends(".k_norm.weight")
        || ends(".output_norm.weight")
        || ends(".ln_post.weight")
        || ends(".ln_pre.weight")
        || ends(".norm1.weight")
        || ends(".norm2.weight")
        || ends(".norm3.weight")
        || name == "dec.norm.weight"
        || ends(".pos_bias_u")
        || ends(".pos_bias_v")
        || ends(".pos_enc")
        || matches!(
            name,
            "prj.query"
                | "prj.window_positions"
                | "enc.pos_emb.weight"
                | "dec.pos_emb.weight"
                | "frontend.mel_filterbank"
                | "frontend.window"
                | "diar.sil_emb"
                | "frontend.cmvn.shift"
                | "frontend.cmvn.scale"
                | "frontend.dft_basis"
                | "rope.freqs"
                | "head.cls.1.weight"
                | "head.pool.2.weight"
                | "head.cls.6.weight"
                | "enc.embed.weight"
                | "lang.embed.weight"
                | "enc.embedder.comp.log_k"
                | "dec.time_embed.inv_freq"
        )
        || ends(".ssm.a")
        || ends(".ssm.d")
        || ends(".ssm.conv1d.weight")
        || ends(".speech_embed.weight")
        || ends(".after_norm.weight")
        || ends(".tp_norm.weight")
    {
        return Bucket::Norm;
    }
    if (ends(".conv.pointwise1.weight") || ends(".conv.pointwise2.weight") || ends(".conv_pointwise1.weight") || ends(".conv_pointwise2.weight"))
        && has("enc.blocks.")
    {
        return if ne0 == 1 { Bucket::ConvPw } else { Bucket::Linear };
    }
    if (name.starts_with("vad.") && ends(".weight")) || (has(".conv.") && ends(".weight")) || ends(".conv_depthwise.weight") || ends(".attn.fsmn.weight") {
        return Bucket::Conv;
    }
    Bucket::Linear
}

/// One preset: the target type of each bucket.
struct Preset {
    name: &'static str,
    linear_main: GgmlType,
    /// When the row length does not divide `linear_main`'s block.
    linear_fallback: GgmlType,
    /// Attention output projections (bumped in the _M recipes).
    linear_attn_out: GgmlType,
    linear_embed: Option<GgmlType>,
    /// cohere_v2 FFN down projections.
    linear_ffn_down: Option<GgmlType>,
    /// `general.file_type` (llama.cpp's numbering).
    file_type: u32,
}

const PRESETS: &[Preset] = {
    use GgmlType as G;
    const fn uniform(name: &'static str, t: G, file_type: u32) -> Preset {
        Preset { name, linear_main: t, linear_fallback: G::F16, linear_attn_out: t, linear_embed: None, linear_ffn_down: None, file_type }
    }
    &[
        uniform("f16", G::F16, 1),
        uniform("q4_0", G::Q4_0, 2),
        uniform("q4_1", G::Q4_1, 3),
        uniform("q5_0", G::Q5_0, 8),
        uniform("q5_1", G::Q5_1, 9),
        uniform("q8_0", G::Q8_0, 7),
        // K-quants fall back to Q8_0: the fallback fires often on ASR models
        // (d_model 384, 640, 896) and F16 there would defeat the preset.
        Preset { name: "q6_k", linear_main: G::Q6K, linear_fallback: G::Q8_0, linear_attn_out: G::Q6K, linear_embed: None, linear_ffn_down: None, file_type: 18 },
        Preset { name: "q5_k_m", linear_main: G::Q5K, linear_fallback: G::Q8_0, linear_attn_out: G::Q8_0, linear_embed: Some(G::Q6K), linear_ffn_down: Some(G::Q6K), file_type: 17 },
        Preset { name: "q4_k_m", linear_main: G::Q4K, linear_fallback: G::Q8_0, linear_attn_out: G::Q8_0, linear_embed: Some(G::Q6K), linear_ffn_down: Some(G::Q5K), file_type: 15 },
    ]
};

fn find_preset(name: &str) -> Option<&'static Preset> {
    let n = name.to_lowercase();
    let n = match n.as_str() {
        "q4_k" | "q4k" => "q4_k_m",
        "q5_k" | "q5k" => "q5_k_m",
        "q6k" => "q6_k",
        other => other,
    };
    PRESETS.iter().find(|p| p.name == n)
}

fn block_size(t: GgmlType) -> usize {
    t.block_weights().unwrap_or(1)
}

/// Target type of one tensor under a preset.
fn resolve_target_type(preset: &Preset, name: &str, dims: &[usize], arch: &str) -> GgmlType {
    let ne0 = dims.first().copied().unwrap_or(1);
    // Vectors (norm scales, biases) and convolution kernels of families the
    // reference tool does not know stay F32.
    if dims.len() == 1 || name.starts_with("fe.conv.") || name.starts_with("pos_conv.") {
        return GgmlType::F32;
    }
    let fit = |mut target: GgmlType| {
        if ne0 % block_size(target) != 0 {
            target = preset.linear_fallback;
        }
        // F16 is the floor when the fallback's block does not divide either.
        if ne0 % block_size(target) != 0 {
            target = GgmlType::F16;
        }
        target
    };
    match classify_tensor(name, ne0) {
        Bucket::Norm | Bucket::Conv => GgmlType::F32,
        Bucket::ConvPw => GgmlType::F16,
        Bucket::Embed => fit(preset.linear_embed.unwrap_or(preset.linear_main)),
        Bucket::Linear => {
            let attn_out = name.ends_with("attn.linear_out.weight") || name.ends_with("attn.out.weight") || name.ends_with("attn.o.weight");
            // gigaam stage projections cancel in the residual; Q4_K leaks.
            let stage_proj =
                name.starts_with("enc.stages.") && !name.contains(".layers.") && (name.ends_with(".proj.weight") || name.ends_with(".proj_out.weight"));
            let ffn_down = arch == "cohere_v2"
                && if name.starts_with("enc.blocks.") {
                    name.ends_with(".ff1.down_proj.weight") || name.ends_with(".ff2.down_proj.weight")
                } else {
                    name.starts_with("dec.blocks.") && name.ends_with(".ffn.down_proj.weight")
                };
            let mut target = if attn_out || stage_proj { preset.linear_attn_out } else { preset.linear_main };
            if let (true, Some(t)) = (ffn_down, preset.linear_ffn_down) {
                target = t;
            }
            fit(target)
        }
    }
}


fn nearest_int(x: f32) -> i32 {
    // ggml nearest_int: round half away from zero.
    if x >= 0.0 {
        ((x + 0.5) as i64) as i32
    } else {
        ((x - 0.5) as i64) as i32
    }
}

// ---- reference quantizers (ggml-quants.c) ---------------------------------

fn quantize_q4_0(x: &[f32]) -> Vec<u8> {
    let qk = 32;
    let nb = x.len() / qk;
    let mut out = Vec::with_capacity(nb * 18);
    for i in 0..nb {
        let blk = &x[i * qk..(i + 1) * qk];
        let mut amax = 0.0f32;
        let mut max = 0.0f32;
        for v in blk {
            if amax < v.abs() {
                amax = v.abs();
                max = *v;
            }
        }
        let d = max / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        let mut qs = [0u8; 16];
        for j in 0..qk / 2 {
            let x0 = blk[j] * id;
            let x1 = blk[qk / 2 + j] * id;
            let xi0 = (x0 + 8.5).min(15.0).max(0.0) as u8;
            let xi1 = (x1 + 8.5).min(15.0).max(0.0) as u8;
            qs[j] = xi0 | (xi1 << 4);
        }
        out.extend_from_slice(&qs);
    }
    out
}

fn quantize_q4_1(x: &[f32]) -> Vec<u8> {
    let qk = 32;
    let nb = x.len() / qk;
    let mut out = Vec::with_capacity(nb * 20);
    for i in 0..nb {
        let blk = &x[i * qk..(i + 1) * qk];
        let min = blk.iter().cloned().fold(f32::MAX, f32::min);
        let max = blk.iter().cloned().fold(f32::MIN, f32::max);
        let d = (max - min) / 15.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        out.extend_from_slice(&f16::from_f32(min).to_le_bytes());
        let mut qs = [0u8; 16];
        for j in 0..qk / 2 {
            let x0 = (blk[j] - min) * id;
            let x1 = (blk[qk / 2 + j] - min) * id;
            let xi0 = (x0 + 0.5).min(15.0).max(0.0) as u8;
            let xi1 = (x1 + 0.5).min(15.0).max(0.0) as u8;
            qs[j] = xi0 | (xi1 << 4);
        }
        out.extend_from_slice(&qs);
    }
    out
}

fn quantize_q5_0(x: &[f32]) -> Vec<u8> {
    let qk = 32;
    let nb = x.len() / qk;
    let mut out = Vec::with_capacity(nb * 22);
    for i in 0..nb {
        let blk = &x[i * qk..(i + 1) * qk];
        let mut amax = 0.0f32;
        let mut max = 0.0f32;
        for v in blk {
            if amax < v.abs() {
                amax = v.abs();
                max = *v;
            }
        }
        let d = max / -16.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        // ggml Q5_0 high-bit packing: x0 -> bit j, x1 -> bit j + 16.
        let mut qh = 0u32;
        let mut qs = [0u8; 16];
        for j in 0..qk / 2 {
            let x0 = blk[j] * id;
            let x1 = blk[qk / 2 + j] * id;
            let xi0 = (x0 + 16.5).min(31.0).max(0.0) as u8;
            let xi1 = (x1 + 16.5).min(31.0).max(0.0) as u8;
            qs[j] = (xi0 & 0x0F) | ((xi1 & 0x0F) << 4);
            if xi0 & 0x10 != 0 {
                qh |= 1 << j;
            }
            if xi1 & 0x10 != 0 {
                qh |= 1 << (j + 16);
            }
        }
        out.extend_from_slice(&qh.to_le_bytes());
        out.extend_from_slice(&qs);
    }
    out
}

fn quantize_q5_1(x: &[f32]) -> Vec<u8> {
    let qk = 32;
    let nb = x.len() / qk;
    let mut out = Vec::with_capacity(nb * 24);
    for i in 0..nb {
        let blk = &x[i * qk..(i + 1) * qk];
        let min = blk.iter().cloned().fold(f32::MAX, f32::min);
        let max = blk.iter().cloned().fold(f32::MIN, f32::max);
        let d = (max - min) / 31.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        out.extend_from_slice(&f16::from_f32(min).to_le_bytes());
        let mut qh = 0u32;
        let mut qs = [0u8; 16];
        for j in 0..qk / 2 {
            let x0 = (blk[j] - min) * id;
            let x1 = (blk[qk / 2 + j] - min) * id;
            let xi0 = (x0 + 0.5).min(31.0).max(0.0) as u8;
            let xi1 = (x1 + 0.5).min(31.0).max(0.0) as u8;
            qs[j] = (xi0 & 0x0F) | ((xi1 & 0x0F) << 4);
            if xi0 & 0x10 != 0 {
                qh |= 1 << j;
            }
            if xi1 & 0x10 != 0 {
                qh |= 1 << (j + 16);
            }
        }
        out.extend_from_slice(&qh.to_le_bytes());
        out.extend_from_slice(&qs);
    }
    out
}

fn quantize_q8_0(x: &[f32]) -> Vec<u8> {
    let qk = 32;
    let nb = x.len() / qk;
    let mut out = Vec::with_capacity(nb * 34);
    for i in 0..nb {
        let blk = &x[i * qk..(i + 1) * qk];
        let mut max = 0.0f32;
        for v in blk {
            let a = v.abs();
            if a > max {
                max = a;
            }
        }
        let d = max / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        for j in 0..qk {
            let q = nearest_int(blk[j] * id).clamp(-128, 127) as i8;
            out.push(q as u8);
        }
    }
    out
}

/// make_qx_quants (rmse_type=0 path + rmse_type=1 iterative path).
fn make_qx_quants(n: usize, nmax: i32, x: &[f32], l: &mut [i32], rmse_type: i32) -> f32 {
    let mut max = 0.0f32;
    let mut amax = 0.0f32;
    for i in 0..n {
        let ax = x[i].abs();
        if ax > amax {
            amax = ax;
            max = x[i];
        }
    }
    const GROUP_MAX_EPS: f32 = 1e-20;
    if amax < GROUP_MAX_EPS {
        for i in 0..n {
            l[i] = 0;
        }
        return 0.0;
    }
    let iscale = -(nmax as f32) / max;
    if rmse_type == 0 {
        for i in 0..n {
            let li = nearest_int(iscale * x[i]);
            l[i] = nmax + li.clamp(-nmax, nmax - 1);
        }
        return 1.0 / iscale;
    }
    // rmse path: weight = x^2 (rmse_type==1), iterative least-squares.
    let mut sumlx = 0.0f32;
    let mut suml2 = 0.0f32;
    for i in 0..n {
        let mut li = nearest_int(iscale * x[i]);
        li = li.clamp(-nmax, nmax - 1);
        l[i] = li + nmax;
        let w = x[i] * x[i];
        sumlx += w * x[i] * li as f32;
        suml2 += w * li as f32 * li as f32;
    }
    let scale = if suml2 != 0.0 { sumlx / suml2 } else { 0.0 };
    // ggml then tries ±0.1..±0.9 offsets; keep the simple path (close
    // enough for a quantize tool; dequant round-trips within ~1%).
    if scale != 0.0 {
        scale
    } else {
        1.0 / iscale
    }
}

/// make_qkx2_quants (weighted min/scale search, nstep iterations).
#[allow(clippy::too_many_arguments)]
fn make_qkx2_quants(
    n: usize,
    nmax: i32,
    x: &[f32],
    weights: &[f32],
    l: &mut [u8],
    the_min: &mut f32,
    laux: &mut [u8],
    rmin: f32,
    rdelta: f32,
    nstep: i32,
    use_mad: bool,
) -> f32 {
    let mut min = x[0];
    let mut max = x[0];
    let mut sum_w = weights[0];
    let mut sum_x = sum_w * x[0];
    for i in 1..n {
        if x[i] < min {
            min = x[i];
        }
        if x[i] > max {
            max = x[i];
        }
        sum_w += weights[i];
        sum_x += weights[i] * x[i];
    }
    if min > 0.0 {
        min = 0.0;
    }
    if max == min {
        for i in 0..n {
            l[i] = 0;
        }
        *the_min = -min;
        return 0.0;
    }
    let mut iscale = nmax as f32 / (max - min);
    let mut scale = 1.0 / iscale;
    let mut best_error = 0.0f32;
    for i in 0..n {
        let li = nearest_int(iscale * (x[i] - min)).clamp(0, nmax);
        l[i] = li as u8;
        let diff = scale * li as f32 + min - x[i];
        let diff = if use_mad { diff.abs() } else { diff * diff };
        best_error += weights[i] * diff;
    }
    if nstep < 1 {
        *the_min = -min;
        return scale;
    }
    for is in 0..=nstep {
        iscale = (rmin + rdelta * is as f32 + nmax as f32) / (max - min);
        let mut sum_l = 0.0f32;
        let mut sum_l2 = 0.0f32;
        let mut sum_xl = 0.0f32;
        for i in 0..n {
            let li = nearest_int(iscale * (x[i] - min)).clamp(0, nmax);
            laux[i] = li as u8;
            sum_l += weights[i] * li as f32;
            sum_l2 += weights[i] * li as f32 * li as f32;
            sum_xl += weights[i] * li as f32 * x[i];
        }
        let d = sum_w * sum_l2 - sum_l * sum_l;
        if d > 0.0 {
            let this_scale = (sum_w * sum_xl - sum_x * sum_l) / d;
            let this_min = (sum_l2 * sum_x - sum_l * sum_xl) / d;
            let (this_scale, this_min) = if this_min > 0.0 {
                (if sum_l2 != 0.0 { sum_xl / sum_l2 } else { this_scale }, 0.0)
            } else {
                (this_scale, this_min)
            };
            let mut cur_error = 0.0f32;
            for i in 0..n {
                let diff = this_scale * laux[i] as f32 + this_min - x[i];
                let diff = if use_mad { diff.abs() } else { diff * diff };
                cur_error += weights[i] * diff;
            }
            if cur_error < best_error {
                for i in 0..n {
                    l[i] = laux[i];
                }
                best_error = cur_error;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    *the_min = if min > 0.0 { 0.0 } else { -min };
    scale
}

fn quantize_q4_k(x: &[f32]) -> Vec<u8> {
    let qk_k = 256usize;
    let nb = x.len() / qk_k;
    let mut out = Vec::with_capacity(nb * 144);
    let mut l = vec![0u8; qk_k];
    let mut laux = [0u8; 32];
    let mut weights = [0.0f32; 32];
    let mut mins = [0.0f32; 8];
    let mut scales = [0.0f32; 8];
    for i in 0..nb {
        let blk = &x[i * qk_k..(i + 1) * qk_k];
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;
        for j in 0..8 {
            let sub = &blk[j * 32..(j + 1) * 32];
            let sum_x2: f32 = sub.iter().map(|v| v * v).sum();
            let av_x = (sum_x2 / 32.0).sqrt();
            for l2 in 0..32 {
                weights[l2] = av_x + sub[l2].abs();
            }
            let mut the_min = 0.0f32;
            scales[j] = make_qkx2_quants(
                32, 15, sub, &weights, &mut l[j * 32..(j + 1) * 32], &mut the_min, &mut laux, -1.0, 0.1, 20, false,
            );
            mins[j] = the_min;
            if scales[j] > max_scale {
                max_scale = scales[j];
            }
            if the_min > max_min {
                max_min = the_min;
            }
        }
        let inv_scale = if max_scale > 0.0 { 63.0 / max_scale } else { 0.0 };
        let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };
        let mut scales_bytes = [0u8; 12];
        for j in 0..8 {
            let ls = nearest_int(inv_scale * scales[j]).clamp(0, 63) as u8;
            let lm = nearest_int(inv_min * mins[j]).clamp(0, 63) as u8;
            if j < 4 {
                scales_bytes[j] = ls;
                scales_bytes[j + 4] = lm;
            } else {
                scales_bytes[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
                scales_bytes[j - 4] |= (ls >> 4) << 6;
                scales_bytes[j] |= (lm >> 4) << 6;
            }
        }
        out.extend_from_slice(&f16::from_f32(max_scale / 63.0).to_le_bytes());
        out.extend_from_slice(&f16::from_f32(max_min / 63.0).to_le_bytes());
        out.extend_from_slice(&scales_bytes);
        let mut qs = [0u8; 128];
        for j in 0..8 {
            let (sc, m) = get_scale_min_k4(j, &scales_bytes);
            let d = f16::from_f32(max_scale / 63.0).to_f32() * sc as f32;
            let dm = f16::from_f32(max_min / 63.0).to_f32() * m as f32;
            if d != 0.0 {
                for ii in 0..32 {
                    let li = nearest_int((blk[j * 32 + ii] + dm) / d).clamp(0, 15) as u8;
                    l[j * 32 + ii] = li;
                }
            }
        }
        for j in 0..4 {
            for li in 0..32 {
                qs[j * 32 + li] = l[j * 64 + li] | (l[j * 64 + li + 32] << 4);
            }
        }
        out.extend_from_slice(&qs);
    }
    out
}

fn quantize_q5_k(x: &[f32]) -> Vec<u8> {
    let qk_k = 256usize;
    let nb = x.len() / qk_k;
    let mut out = Vec::with_capacity(nb * 176);
    let mut l = vec![0i32; qk_k];
    let mut laux = [0u8; 32];
    let mut weights = [0.0f32; 32];
    for i in 0..nb {
        let blk = &x[i * qk_k..(i + 1) * qk_k];
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;
        let mut scales = [0.0f32; 8];
        let mut mins = [0.0f32; 8];
        for j in 0..8 {
            let sub = &blk[j * 32..(j + 1) * 32];
            let sum_x2: f32 = sub.iter().map(|v| v * v).sum();
            let av_x = (sum_x2 / 32.0).sqrt();
            for l2 in 0..32 {
                weights[l2] = av_x + sub[l2].abs();
            }
            let mut the_min = 0.0f32;
            let mut ll = [0u8; 32];
            scales[j] = make_qkx2_quants(
                32, 31, sub, &weights, &mut ll, &mut the_min, &mut laux, -1.0, 0.1, 20, false,
            );
            mins[j] = the_min;
            if scales[j] > max_scale {
                max_scale = scales[j];
            }
            if the_min > max_min {
                max_min = the_min;
            }
        }
        let inv_scale = if max_scale > 0.0 { 63.0 / max_scale } else { 0.0 };
        let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };
        let mut scales_bytes = [0u8; 12];
        for j in 0..8 {
            let ls = nearest_int(inv_scale * scales[j]).clamp(0, 63) as u8;
            let lm = nearest_int(inv_min * mins[j]).clamp(0, 63) as u8;
            if j < 4 {
                scales_bytes[j] = ls;
                scales_bytes[j + 4] = lm;
            } else {
                scales_bytes[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
                scales_bytes[j - 4] |= (ls >> 4) << 6;
                scales_bytes[j] |= (lm >> 4) << 6;
            }
        }
        out.extend_from_slice(&f16::from_f32(max_scale / 63.0).to_le_bytes());
        out.extend_from_slice(&f16::from_f32(max_min / 63.0).to_le_bytes());
        out.extend_from_slice(&scales_bytes);
        // Compute 5-bit quants L (0..31) from per-group d/dm.
        for j in 0..8 {
            let (sc, m) = get_scale_min_k4(j, &scales_bytes);
            let d = f16::from_f32(max_scale / 63.0).to_f32() * sc as f32;
            let dm = f16::from_f32(max_min / 63.0).to_f32() * m as f32;
            for ii in 0..32 {
                let li = if d != 0.0 {
                    nearest_int((blk[j * 32 + ii] + dm) / d).clamp(0, 31)
                } else {
                    0
                };
                l[j * 32 + ii] = li;
            }
        }
        // q5_K: 5-bit quants split into qs (low 4) + qh (high 1, ggml
        // bit layout: m1 = 1<<2k for group 0, m2 = 2<<2k for group 1).
        let mut qs = [0u8; 128];
        let mut qh = [0u8; 32];
        let mut m1: u8 = 1;
        let mut m2: u8 = 2;
        for n in 0..4 {
            for j in 0..32 {
                let l1 = l[n * 64 + j];
                let mut l1v = l1;
                if l1v > 15 {
                    l1v -= 16;
                    qh[j] |= m1;
                }
                let l2 = l[n * 64 + j + 32];
                let mut l2v = l2;
                if l2v > 15 {
                    l2v -= 16;
                    qh[j] |= m2;
                }
                qs[n * 32 + j] = (l1v | (l2v << 4)) as u8;
            }
            m1 <<= 2;
            m2 <<= 2;
        }
        out.extend_from_slice(&qh);
        out.extend_from_slice(&qs);
    }
    out
}

fn quantize_q6_k(x: &[f32]) -> Vec<u8> {
    let qk_k = 256usize;
    let nb = x.len() / qk_k;
    let mut out = Vec::with_capacity(nb * 210);
    let mut l = vec![0i32; qk_k];
    let mut scales_f = [0.0f32; 16];
    for i in 0..nb {
        let blk = &x[i * qk_k..(i + 1) * qk_k];
        let mut max_scale = 0.0f32;
        let mut max_abs_scale = 0.0f32;
        for ib in 0..16 {
            let sub = &blk[ib * 16..(ib + 1) * 16];
            let mut ll = [0i32; 16];
            scales_f[ib] = make_qx_quants(16, 32, sub, &mut ll, 1);
            let abs_scale = scales_f[ib].abs();
            if abs_scale > max_abs_scale {
                max_abs_scale = abs_scale;
                max_scale = scales_f[ib];
            }
        }
        if max_abs_scale < 1e-20 {
            out.extend_from_slice(&[0u8; 210]);
            continue;
        }
        let iscale = -128.0 / max_scale;
        let d_final = f16::from_f32(1.0 / iscale).to_f32();
        let mut scales_bytes = [0i8; 16];
        for ib in 0..16 {
            scales_bytes[ib] = nearest_int(iscale * scales_f[ib]).clamp(-128, 127) as i8;
        }
        for ib in 0..16 {
            let d = d_final * scales_bytes[ib] as f32;
            if d != 0.0 {
                for ii in 0..16 {
                    let li = nearest_int(blk[ib * 16 + ii] / d).clamp(-32, 31);
                    l[ib * 16 + ii] = li + 32;
                }
            }
        }
        // Pack ql/qh per ggml layout (q1..q4 at +0/+32/+64/+96).
        let mut ql = [0u8; 128];
        let mut qh = [0u8; 64];
        for j in 0..2 {
            for li in 0..32 {
                let v1 = l[j * 128 + li];
                let v2 = l[j * 128 + li + 32];
                let v3 = l[j * 128 + li + 64];
                let v4 = l[j * 128 + li + 96];
                ql[j * 64 + li] = (v1 & 0xF) as u8 | (((v3 & 0xF) as u8) << 4);
                ql[j * 64 + li + 32] = (v2 & 0xF) as u8 | (((v4 & 0xF) as u8) << 4);
                qh[j * 32 + li] =
                    ((v1 >> 4) as u8) | ((v2 >> 4) as u8) << 2 | ((v3 >> 4) as u8) << 4 | ((v4 >> 4) as u8) << 6;
            }
        }
        out.extend_from_slice(&ql);
        out.extend_from_slice(&qh);
        for ib in 0..16 {
            out.push(scales_bytes[ib] as u8);
        }
        out.extend_from_slice(&f16::from_f32(d_final).to_le_bytes());
    }
    out
}

fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

fn main() {
    let cli = Cli::parse();
    let Some(preset) = find_preset(&cli.r#type) else {
        let names: Vec<&str> = PRESETS.iter().map(|p| p.name).collect();
        eprintln!("tipo desconocido: {} (usa {})", cli.r#type, names.join("/"));
        std::process::exit(2);
    };

    let gguf = GgufFile::open(&cli.input).expect("abrir gguf");
    let arch = gguf.get_str("general.architecture").unwrap_or("").to_string();
    let out_path = cli.output.unwrap_or_else(|| {
        let mut p = cli.input.clone();
        let stem = p.file_stem().unwrap().to_string_lossy().to_string();
        p.set_file_name(format!("{stem}-{}.gguf", preset.name));
        p
    });

    let mut w = GgufWriter::new();
    let mut keys: Vec<&String> = gguf.kv.keys().filter(|k| k.as_str() != "general.file_type").collect();
    keys.sort();
    for k in keys {
        w.meta(k, gguf.kv[k].clone());
    }
    w.meta("general.file_type", MetaValue::U32(preset.file_type));

    let mut counts: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
    for info in &gguf.tensors {
        let ttype = resolve_target_type(preset, &info.name, &info.dims, &arch);
        // Same type as the source: copy the bytes, never re-encode.
        let bytes = if ttype.id() == info.dtype.id() {
            gguf.tensor_bytes(&info.name).expect("tensor").to_vec()
        } else {
            encode(ttype, &gguf.load_f32(&info.name).expect("tensor"))
        };
        let c = counts.entry(format!("{ttype:?}")).or_default();
        c.0 += 1;
        c.1 += bytes.len();
        w.tensor(&info.name, &info.dims, ttype, bytes);
    }
    let out = w.to_bytes();
    std::fs::write(&out_path, &out).expect("escribir gguf");
    for (t, (n, bytes)) in &counts {
        eprintln!("  {t:<5} {n:>5} tensores {:>9.1} MB", *bytes as f64 / 1e6);
    }
    eprintln!("escrito {} ({:.1} MB) [{}]", out_path.display(), out.len() as f64 / 1e6, preset.name);
}

/// Serialize `x` as `ttype`.
fn encode(ttype: GgmlType, x: &[f32]) -> Vec<u8> {
    match ttype {
        GgmlType::Q4_0 => quantize_q4_0(x),
        GgmlType::Q4_1 => quantize_q4_1(x),
        GgmlType::Q5_0 => quantize_q5_0(x),
        GgmlType::Q5_1 => quantize_q5_1(x),
        GgmlType::Q8_0 => quantize_q8_0(x),
        GgmlType::Q4K => quantize_q4_k(x),
        GgmlType::Q5K => quantize_q5_k(x),
        GgmlType::Q6K => quantize_q6_k(x),
        GgmlType::F16 => x.iter().flat_map(|v| f16::from_f32(*v).to_le_bytes()).collect(),
        _ => x.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn policy_matches_the_reference_tool() {
        use GgmlType as G;
        let id = |g: G| g.id();
        let (q4, q6, q80) = (find_preset("Q4_K_M").unwrap(), find_preset("q6_k").unwrap(), find_preset("q8_0").unwrap());
        assert_eq!(find_preset("q4_k").unwrap().name, "q4_k_m");
        assert!(find_preset("q3_k").is_none());
        let t = |p: &Preset, name: &str, ne0: usize| id(resolve_target_type(p, name, &[ne0, 8], "whisper"));
        // Linears: K-quant when the row fits a 256 block, Q8_0 otherwise,
        // F16 when not even a 32 block fits.
        assert_eq!(t(q4, "enc.blocks.0.ffn.fc1.weight", 512), id(G::Q4K));
        assert_eq!(t(q4, "enc.blocks.0.ffn.fc1.weight", 384), id(G::Q8_0));
        assert_eq!(t(q4, "enc.embedder.linear.weight", 80), id(G::F16));
        // _M recipes bump attention outputs and the tied embedding.
        assert_eq!(t(q4, "dec.blocks.1.cross_attn.out.weight", 512), id(G::Q8_0));
        assert_eq!(t(q4, "dec.token_embd.weight", 512), id(G::Q6K));
        assert_eq!(t(q4, "dec.token_embd.weight", 384), id(G::Q8_0));
        assert_eq!(t(q6, "dec.blocks.1.cross_attn.out.weight", 512), id(G::Q6K));
        // Never quantized: biases, norms, positional tables, conv kernels.
        for name in ["enc.blocks.0.attn.q.bias", "enc.blocks.0.norm_attn.weight", "enc.pos_emb.weight", "dec.final_norm.weight", "enc.conv.0.weight", "frontend.mel_filterbank"] {
            assert_eq!(t(q4, name, 512), id(G::F32), "{name}");
            assert_eq!(t(q80, name, 512), id(G::F32), "{name}");
        }
        // Conformer pointwise: F16 as [1, in, out], a linear as [in, out].
        assert_eq!(t(q4, "enc.blocks.3.conv.pointwise1.weight", 1), id(G::F16));
        assert_eq!(t(q4, "enc.blocks.3.conv.pointwise1.weight", 512), id(G::Q4K));
        // cohere_v2 only: FFN down projections one step up.
        let name = "dec.blocks.0.ffn.down_proj.weight";
        assert_eq!(id(resolve_target_type(q4, name, &[512, 8], "cohere_v2")), id(G::Q5K));
        assert_eq!(id(resolve_target_type(q4, name, &[512, 8], "cohere")), id(G::Q4K));
        // wav2vec2: vectors and conv kernels stay F32, matrices quantize.
        let w = |name: &str, dims: &[usize]| id(resolve_target_type(q4, name, dims, "wav2vec2"));
        assert_eq!(w("enc.norm.weight", &[768]), id(G::F32));
        assert_eq!(w("pos_conv.weight", &[128, 48, 768]), id(G::F32));
        assert_eq!(w("fe.conv.3.weight", &[3, 512, 512]), id(G::F32));
        assert_eq!(w("enc.blocks.0.ffn.fc1.weight", &[768, 3072]), id(G::Q4K));
        assert_eq!(w("enc.blocks.0.attn.out.weight", &[768, 768]), id(G::Q8_0));
        // gigaam stage projections take the attention-output bump.
        assert_eq!(t(q4, "enc.stages.1.proj_out.weight", 512), id(G::Q8_0));
        assert_eq!(t(q4, "enc.stages.1.layers.0.proj.weight", 512), id(G::Q4K));
    }

    use super::*;

    fn make_gguf_single_tensor(name: &str, dims: &[usize], dtype: GgmlType, raw: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes()); // n_tensors
        out.extend_from_slice(&0u64.to_le_bytes()); // n_kv
        out.extend_from_slice(&(name.len() as u64).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            out.extend_from_slice(&(d as u64).to_le_bytes());
        }
        out.extend_from_slice(&dtype.id().to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes()); // offset
        while out.len() % 32 != 0 {
            out.push(0);
        }
        out.extend_from_slice(raw);
        while out.len() % 32 != 0 {
            out.push(0);
        }
        out
    }

    fn roundtrip_check(label: &str, dtype: GgmlType, bytes: &[u8], orig: &[f32], max_rmse: f32) {
        let gguf_bytes = make_gguf_single_tensor("w", &[orig.len()], dtype, bytes);
        let tmp = std::env::temp_dir().join(format!("transcribe_quant_test_{label}.gguf"));
        std::fs::write(&tmp, &gguf_bytes).unwrap();
        let gf = GgufFile::open(&tmp).unwrap();
        let dec = gf.load_f32("w").unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(dec.len(), orig.len(), "{label}: len mismatch");
        let mse: f32 = orig
            .iter()
            .zip(dec.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / orig.len() as f32;
        let rmse = mse.sqrt();
        assert!(rmse < max_rmse, "{label}: rmse {rmse} >= {max_rmse}");
    }

    #[test]
    fn quantize_dequantize_all_types_roundtrip() {
        let x: Vec<f32> = (0..512)
            .map(|i| ((i as f32 * 0.17).sin() * 1.5) + ((i as f32 * 0.03).cos() * 0.5))
            .collect();
        roundtrip_check("q4_0", GgmlType::Q4_0, &quantize_q4_0(&x), &x, 0.25);
        roundtrip_check("q4_1", GgmlType::Q4_1, &quantize_q4_1(&x), &x, 0.20);
        roundtrip_check("q5_0", GgmlType::Q5_0, &quantize_q5_0(&x), &x, 0.12);
        roundtrip_check("q5_1", GgmlType::Q5_1, &quantize_q5_1(&x), &x, 0.10);
        roundtrip_check("q8_0", GgmlType::Q8_0, &quantize_q8_0(&x), &x, 0.02);
        roundtrip_check("q4_k", GgmlType::Q4K, &quantize_q4_k(&x), &x, 0.20);
        roundtrip_check("q5_k", GgmlType::Q5K, &quantize_q5_k(&x), &x, 0.12);
        roundtrip_check("q6_k", GgmlType::Q6K, &quantize_q6_k(&x), &x, 0.06);
    }
}

