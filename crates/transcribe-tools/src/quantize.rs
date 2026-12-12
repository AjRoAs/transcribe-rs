//! transcribe-quantize — quantize GGUF weights (port of tools/transcribe-quantize).
//!
//! Reads an f32/f16 GGUF, quantizes 2-D weight tensors to the requested
//! ggml type, writes a new GGUF. Reference quantization mirrors
//! ggml-quants.c (quantize_row_*_ref + make_qkx2_quants / make_qx_quants).

use std::path::PathBuf;

use clap::Parser;
use half::f16;
use transcribe_core::gguf::{GgufFile, GgmlType, MetaValue};

#[derive(Parser)]
#[command(name = "transcribe-quantize", about = "Quantize a transcribe GGUF", version)]
struct Cli {
    /// Input GGUF.
    input: PathBuf,
    /// Target quant type.
    #[arg(short, long, default_value = "q4_k")]
    r#type: String,
    /// Output GGUF (default: <input>-<type>.gguf).
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Keep 1-D tensors (norms, biases) as f32 instead of quantizing.
    #[arg(long, default_value_t = true)]
    keep_1d_f32: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Target {
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    F16,
}

impl Target {
    fn parse(s: &str) -> Option<Target> {
        Some(match s.to_lowercase().as_str() {
            "q4_0" => Target::Q4_0,
            "q4_1" => Target::Q4_1,
            "q5_0" => Target::Q5_0,
            "q5_1" => Target::Q5_1,
            "q8_0" => Target::Q8_0,
            "q4_k" | "q4k" => Target::Q4K,
            "q5_k" | "q5k" => Target::Q5K,
            "q6_k" | "q6k" => Target::Q6K,
            "f16" => Target::F16,
            _ => return None,
        })
    }
    fn ggml_type(self) -> GgmlType {
        match self {
            Target::Q4_0 => GgmlType::Q4_0,
            Target::Q4_1 => GgmlType::Q4_1,
            Target::Q5_0 => GgmlType::Q5_0,
            Target::Q5_1 => GgmlType::Q5_1,
            Target::Q8_0 => GgmlType::Q8_0,
            Target::Q4K => GgmlType::Q4K,
            Target::Q5K => GgmlType::Q5K,
            Target::Q6K => GgmlType::Q6K,
            Target::F16 => GgmlType::F16,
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

// ---- GGUF writer ------------------------------------------------------------

fn meta_type_id(v: &MetaValue) -> u32 {
    match v {
        MetaValue::U8(_) => 0,
        MetaValue::I8(_) => 1,
        MetaValue::U16(_) => 2,
        MetaValue::I16(_) => 3,
        MetaValue::U32(_) => 4,
        MetaValue::I32(_) => 5,
        MetaValue::F32(_) => 6,
        MetaValue::Bool(_) => 7,
        MetaValue::String(_) => 8,
        MetaValue::Array(_) => 9,
        MetaValue::U64(_) => 10,
        MetaValue::I64(_) => 11,
        MetaValue::F64(_) => 12,
    }
}

fn write_meta_payload(out: &mut Vec<u8>, v: &MetaValue) {
    match v {
        MetaValue::U8(x) => out.push(*x),
        MetaValue::I8(x) => out.push(*x as u8),
        MetaValue::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::Bool(x) => out.push(*x as u8),
        MetaValue::String(x) => {
            out.extend_from_slice(&(x.len() as u64).to_le_bytes());
            out.extend_from_slice(x.as_bytes());
        }
        MetaValue::Array(items) => {
            let et = items.first().map(meta_type_id).unwrap_or(0);
            out.extend_from_slice(&et.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for it in items {
                write_meta_payload(out, it);
            }
        }
        MetaValue::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
    }
}

fn write_meta_value(out: &mut Vec<u8>, v: &MetaValue) {
    out.extend_from_slice(&meta_type_id(v).to_le_bytes());
    write_meta_payload(out, v);
}

fn main() {
    let cli = Cli::parse();
    let target = match Target::parse(&cli.r#type) {
        Some(t) => t,
        None => {
            eprintln!("tipo desconocido: {} (usa q4_0/q4_1/q5_0/q5_1/q8_0/q4_k/q5_k/q6_k/f16)", cli.r#type);
            std::process::exit(2);
        }
    };

    let gguf = GgufFile::open(&cli.input).expect("abrir gguf");
    let out_path = cli
        .output
        .unwrap_or_else(|| {
            let mut p = cli.input.clone();
            let stem = p.file_stem().unwrap().to_string_lossy().to_string();
            let ext = cli.r#type.to_lowercase();
            p.set_file_name(format!("{stem}-{ext}.gguf"));
            p
        });

    let mut out: Vec<u8> = Vec::new();
    // Header.
    out.extend_from_slice(&0x46554747u32.to_le_bytes()); // "GGUF"
    out.extend_from_slice(&3u32.to_le_bytes()); // version
    out.extend_from_slice(&(gguf.n_tensors() as u64).to_le_bytes());
    out.extend_from_slice(&(gguf.kv.len() as u64).to_le_bytes());
    // KV pairs.
    for (k, v) in &gguf.kv {
        out.extend_from_slice(&(k.len() as u64).to_le_bytes());
        out.extend_from_slice(k.as_bytes());
        write_meta_value(&mut out, v);
    }
    // Tensor info + data.
    let mut data = Vec::new();
    let mut infos: Vec<(String, Vec<usize>, GgmlType, u64)> = Vec::new();
    for name in gguf.tensor_names() {
        let info = gguf.tensor(name).unwrap();
        let f32data = gguf.load_f32(name).unwrap_or_default();
        let ttype = pick_type(target, &info.dims, info.dtype, cli.keep_1d_f32);
        let bytes = encode(ttype, &f32data);
        let offset = (data.len() + 31) & !31;
        infos.push((name.to_string(), info.dims.clone(), ttype, offset as u64));
        // pad to 32
        while data.len() < offset {
            data.push(0);
        }
        data.extend_from_slice(&bytes);
    }
    // Write tensor infos.
    for (name, dims, ttype, offset) in &infos {
        out.extend_from_slice(&(name.len() as u64).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            out.extend_from_slice(&(*d as u64).to_le_bytes());
        }
        out.extend_from_slice(&ttype.id().to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
    }
    // Pad header+infos to 32-byte boundary (GGML_DEFAULT_ALIGNMENT).
    while out.len() % 32 != 0 {
        out.push(0);
    }
    while data.len() % 32 != 0 {
        data.push(0);
    }
    out.extend_from_slice(&data);

    std::fs::write(&out_path, &out).expect("escribir gguf");
    let mb = out.len() as f64 / 1e6;
    eprintln!("escrito {} ({mb:.1} MB) [{}]", out_path.display(), cli.r#type);
}

/// Storage type for one tensor.
///
/// 2-D tensors are quantized to `target`; when the row length does not fit a
/// 256-element K-quant superblock they fall back to the 32-element type of
/// similar size (as llama.cpp does) instead of being inflated to f32.
/// Everything else keeps its source precision: an F16 tensor is written as
/// F16, never widened (`keep_1d_f32` forces 1-D tensors to f32).
fn pick_type(target: Target, dims: &[usize], src: GgmlType, keep_1d_f32: bool) -> GgmlType {
    let keep = if matches!(src, GgmlType::F16) && !(keep_1d_f32 && dims.len() == 1) {
        GgmlType::F16
    } else {
        GgmlType::F32
    };
    if matches!(target, Target::F16) {
        return if keep_1d_f32 && dims.len() == 1 { GgmlType::F32 } else { GgmlType::F16 };
    }
    if dims.len() != 2 {
        return keep;
    }
    let row = dims[0];
    if row % block_for(target) == 0 {
        return target.ggml_type();
    }
    if row % 32 != 0 {
        return keep;
    }
    match target {
        Target::Q4K => GgmlType::Q5_0,
        Target::Q5K => GgmlType::Q5_1,
        Target::Q6K => GgmlType::Q8_0,
        _ => keep,
    }
}

/// Serialize `x` as `ttype` (one of the types [`pick_type`] returns).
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

fn block_for(t: Target) -> usize {
    match t {
        Target::Q4_0 | Target::Q4_1 | Target::Q5_0 | Target::Q5_1 | Target::Q8_0 => 32,
        Target::Q4K | Target::Q5K | Target::Q6K => 256,
        Target::F16 => 1,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn pick_type_falls_back_without_inflating() {
        use GgmlType as G;
        let t = |g: G| g.id();
        // K-quant fits: row length is a multiple of 256.
        assert_eq!(t(pick_type(Target::Q4K, &[512, 8], G::F16, false)), t(G::Q4K));
        // Row of 384: no 256 superblock, but 32-element blocks fit.
        assert_eq!(t(pick_type(Target::Q4K, &[384, 8], G::F16, false)), t(G::Q5_0));
        assert_eq!(t(pick_type(Target::Q5K, &[384, 8], G::F16, false)), t(G::Q5_1));
        assert_eq!(t(pick_type(Target::Q6K, &[384, 8], G::F16, false)), t(G::Q8_0));
        // Nothing fits: keep the source precision, do not widen F16 to F32.
        assert_eq!(t(pick_type(Target::Q4K, &[80, 8], G::F16, false)), t(G::F16));
        assert_eq!(t(pick_type(Target::Q8_0, &[80, 8], G::F32, false)), t(G::F32));
        // Non-2D tensors are never quantized.
        assert_eq!(t(pick_type(Target::Q8_0, &[384], G::F16, false)), t(G::F16));
        assert_eq!(t(pick_type(Target::Q8_0, &[384], G::F16, true)), t(G::F32));
        assert_eq!(t(pick_type(Target::Q8_0, &[3, 80, 384], G::F16, false)), t(G::F16));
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

