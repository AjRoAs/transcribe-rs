//! Integer kernels for Q6_K and Q8_0 host weights (see `HostW` in
//! `fast_linear`), plus the band driver the VNNI kernels share with Q4_K/Q5_K.
//!
//! Activations are quantized to int8 per group, as ggml does: per 256
//! elements for Q6_K (its `q8_K`), per 32 for Q8_0 (`q8_0`). Every block
//! product is integer; the code zero point (32 for Q6_K's 6-bit codes, 128
//! for Q8_0 bytes made unsigned for `vpdpbusd`) is subtracted exactly using
//! the integer sums of the quantized activations, so the result equals a
//! signed-code dot product.

use rayon::prelude::*;
use transcribe_core::gguf::{Q6KBlocks, Q8Blocks};

#[cfg(target_arch = "x86_64")]
use crate::fast_linear::{bits_to_bytes, has_avx512_vnni, quantize_rows, step_pool, AlignedI8, QuantRows, SERIAL_MAX_WORK};
use crate::fast_linear::{dot, has_avx2_fma, SendPtr};

// ---------------------------------------------------------------------------
// AVX2 row kernels (decoder steps, and encoders without VNNI)
// ---------------------------------------------------------------------------

/// One Q6_K weight row against `R` activation rows quantized per 256:
/// `sum_sb d[sb] * dx_row[sb] * sum_s sc[s] * <u_s - 32, q_s>` over
/// 16-element sub-blocks `s`, integer up to the superblock.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q6k_avx2<const R: usize>(
    codes: *const u8,
    hi: *const u32,
    sc: *const i8,
    d: *const f32,
    n_sb: usize,
    q: [*const i8; R],
    dx: [*const f32; R],
) -> [f32; R] {
    use std::arch::x86_64::*;
    let mask = _mm256_set1_epi8(0x0F);
    let m32 = _mm256_set1_epi8(32);
    let mut acc = [_mm256_setzero_ps(); R];
    for sb in 0..n_sb {
        let mut sums = [_mm256_setzero_si256(); R];
        for p in 0..4 {
            let blk = sb * 8 + p * 2;
            let v = _mm256_loadu_si256(codes.add(blk * 16) as *const __m256i);
            let lo = _mm256_and_si256(v, mask);
            let hn = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask);
            let planes = |b: usize| _mm256_or_si256(bits_to_bytes(*hi.add(2 * b), 0x10), bits_to_bytes(*hi.add(2 * b + 1), 0x20));
            let ca = _mm256_or_si256(_mm256_permute2x128_si256(lo, hn, 0x20), planes(blk));
            let cb = _mm256_or_si256(_mm256_permute2x128_si256(lo, hn, 0x31), planes(blk + 1));
            // i16 lanes 0..7 hold elements 0..15 (sub-block 2b), 8..15 the next.
            let scales = |b: usize| _mm256_set_m128i(_mm_set1_epi16(*sc.add(2 * b + 1) as i16), _mm_set1_epi16(*sc.add(2 * b) as i16));
            let (sa, sbv) = (scales(blk), scales(blk + 1));
            for r in 0..R {
                let xa = _mm256_loadu_si256(q[r].add(sb * 256 + p * 64) as *const __m256i);
                let xb = _mm256_loadu_si256(q[r].add(sb * 256 + p * 64 + 32) as *const __m256i);
                // u.x - 32.x per pair: |(u - 32) x| <= 2*32*127 (i16); times
                // an 8-bit scale, eight per superblock and lane (i32).
                let pa = _mm256_sub_epi16(_mm256_maddubs_epi16(ca, xa), _mm256_maddubs_epi16(m32, xa));
                let pb = _mm256_sub_epi16(_mm256_maddubs_epi16(cb, xb), _mm256_maddubs_epi16(m32, xb));
                let s = _mm256_add_epi32(_mm256_madd_epi16(pa, sa), _mm256_madd_epi16(pb, sbv));
                sums[r] = _mm256_add_epi32(sums[r], s);
            }
        }
        let dw = *d.add(sb);
        for r in 0..R {
            let f = _mm256_set1_ps(dw * *dx[r].add(sb));
            acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums[r]), f, acc[r]);
        }
    }
    hsum8(acc)
}

/// One Q8_0 weight row against `R` activation rows quantized per 32:
/// `sum_b scale[b] * dx_row[b] * <qs_b, q_b>`, signed bytes on both sides
/// (`maddubs(|w|, sign(x, w))`, ggml's trick: pairs <= 2*128*127).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_avx2<const R: usize>(qs: *const i8, scale: *const f32, nb: usize, q: [*const i8; R], dx: [*const f32; R]) -> [f32; R] {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_ps(); R];
    for b in 0..nb {
        let c = _mm256_loadu_si256(qs.add(b * 32) as *const __m256i);
        let ac = _mm256_sign_epi8(c, c);
        let s = *scale.add(b);
        for r in 0..R {
            let x = _mm256_loadu_si256(q[r].add(b * 32) as *const __m256i);
            let p = _mm256_madd_epi16(_mm256_maddubs_epi16(ac, _mm256_sign_epi8(x, c)), ones);
            acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(s * *dx[r].add(b)), acc[r]);
        }
    }
    hsum8(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum8<const R: usize>(acc: [std::arch::x86_64::__m256; R]) -> [f32; R] {
    use std::arch::x86_64::*;
    let mut out = [0.0f32; R];
    for r in 0..R {
        let s = _mm_add_ps(_mm256_castps256_ps128(acc[r]), _mm256_extractf128_ps(acc[r], 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        out[r] = _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
    }
    out
}

/// `y = x @ W^T + bias` from a row kernel: eight activation rows per weight
/// row where there are that many (`dot8`), then four, two and one, so a few
/// rows (speculative verification, short prefills) still load each weight
/// once per group. Each task owns a run of weight rows (output columns).
#[cfg(target_arch = "x86_64")]
fn rows_matmul_avx2(
    m: usize,
    k: usize,
    n: usize,
    bias: Option<&[f32]>,
    xq: &QuantRows,
    group: usize,
    dot8: impl Fn(usize, [*const i8; 8], [*const f32; 8]) -> [f32; 8] + Sync,
    dot4: impl Fn(usize, [*const i8; 4], [*const f32; 4]) -> [f32; 4] + Sync,
    dot2: impl Fn(usize, [*const i8; 2], [*const f32; 2]) -> [f32; 2] + Sync,
    dot1: impl Fn(usize, *const i8, *const f32) -> f32 + Sync,
) -> Vec<f32> {
    // Weight rows per task: ~2^17 multiply-adds, at least 16 rows.
    let w_rows = ((1usize << 17) / (k * m)).clamp(16, 256);
    // Activation rows per tile (re-read for every weight row): about L1.
    let x_rows = ((32usize << 10) / k).clamp(8, 32).next_multiple_of(8);
    let ng = k / group;
    let mut out = vec![0.0f32; m * n];
    let optr = SendPtr(out.as_mut_ptr());
    let task = |ci: usize| {
        let (r0, r1) = (ci * w_rows, ((ci + 1) * w_rows).min(n));
        let qp = |i: usize| xq.q[i * k..].as_ptr();
        let dp = |i: usize| xq.dx[i * ng..].as_ptr();
        for m0 in (0..m).step_by(x_rows) {
            let m1 = (m0 + x_rows).min(m);
            for r in r0..r1 {
                let b = bias.map_or(0.0, |b| b[r]);
                let mut mi = m0;
                while mi + 8 <= m1 {
                    let dots = dot8(r, std::array::from_fn(|j| qp(mi + j)), std::array::from_fn(|j| dp(mi + j)));
                    for (j, &v) in dots.iter().enumerate() {
                        // SAFETY: this task alone writes columns `r0..r1`.
                        unsafe { *optr.get().add((mi + j) * n + r) = b + v };
                    }
                    mi += 8;
                }
                if mi + 4 <= m1 {
                    let dots = dot4(r, std::array::from_fn(|j| qp(mi + j)), std::array::from_fn(|j| dp(mi + j)));
                    for (j, &v) in dots.iter().enumerate() {
                        // SAFETY: as above.
                        unsafe { *optr.get().add((mi + j) * n + r) = b + v };
                    }
                    mi += 4;
                }
                if mi + 2 <= m1 {
                    let dots = dot2(r, std::array::from_fn(|j| qp(mi + j)), std::array::from_fn(|j| dp(mi + j)));
                    for (j, &v) in dots.iter().enumerate() {
                        // SAFETY: as above.
                        unsafe { *optr.get().add((mi + j) * n + r) = b + v };
                    }
                    mi += 2;
                }
                for mi in mi..m1 {
                    // SAFETY: as above.
                    unsafe { *optr.get().add(mi * n + r) = b + dot1(r, qp(mi), dp(mi)) };
                }
            }
        }
    };
    let tasks = n.div_ceil(w_rows);
    if m * n * k < SERIAL_MAX_WORK {
        (0..tasks).for_each(task);
    } else if m < 8 {
        step_pool().install(|| (0..tasks).into_par_iter().for_each(task));
    } else {
        (0..tasks).into_par_iter().for_each(task);
    }
    out
}

// ---------------------------------------------------------------------------
// AVX-512 VNNI band kernels (encoders, LLM prefill)
// ---------------------------------------------------------------------------

/// Eight weight rows given as one unsigned byte per element (row stride `k`)
/// against a band of 16 transposed activation rows (`xt`: per group of four
/// `k`, the four bytes of each row; `dxt`: the 16 activation scales of each
/// group of `G` elements), as an outer product: one `vpdpbusd` with a
/// broadcast weight word does 64 multiply-adds.
///
/// Weights are `d[g] * isc[s] * (u - z)` per activation group `g` and
/// `S`-element sub-block `s` (`isc` null: no integer scale). `z * sum(q)` is
/// subtracted per sub-block from the activation code sums (one more
/// `vpdpbusd` against a ones word), so `u - z` acts as a signed code.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn bytes_band_vnni<const S: usize, const G: usize>(
    wu: *const u8,
    k: usize,
    isc: *const i8,
    d: *const f32,
    z: i32,
    xt: *const i8,
    dxt: *const f32,
    out: &mut [[f32; 16]; 8],
) {
    use std::arch::x86_64::*;
    let (ns, ng) = (k / S, k / G);
    let zero = _mm512_setzero_si512();
    let ones = _mm512_set1_epi8(1);
    let zv = _mm512_set1_epi32(z);
    let mut facc = [_mm512_setzero_ps(); 8];
    for g in 0..ng {
        let mut s1 = [zero; 8];
        for s in 0..G / S {
            let sub = g * (G / S) + s;
            let mut a = [zero; 8];
            let mut xs = zero;
            for j in 0..S / 4 {
                let kg = sub * (S / 4) + j;
                let x = _mm512_load_si512(xt.add(kg * 64) as *const __m512i);
                xs = _mm512_dpbusd_epi32(xs, ones, x);
                for t in 0..8 {
                    let w4 = (wu.add(t * k + kg * 4) as *const i32).read_unaligned();
                    a[t] = _mm512_dpbusd_epi32(a[t], _mm512_set1_epi32(w4), x);
                }
            }
            // Q6_K: |sum (u - 32) q| <= 16*32*127 per sub-block, times an
            // 8-bit scale, 16 per group. Q8_0: <= 32*128*127. Both fit i32.
            let zx = _mm512_mullo_epi32(xs, zv);
            for t in 0..8 {
                let v = _mm512_sub_epi32(a[t], zx);
                let v = if isc.is_null() { v } else { _mm512_mullo_epi32(v, _mm512_set1_epi32(*isc.add(t * ns + sub) as i32)) };
                s1[t] = _mm512_add_epi32(s1[t], v);
            }
        }
        let dxv = _mm512_loadu_ps(dxt.add(g * 16));
        for t in 0..8 {
            let f = _mm512_mul_ps(_mm512_set1_ps(*d.add(t * ng + g)), dxv);
            facc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s1[t]), f, facc[t]);
        }
    }
    for t in 0..8 {
        _mm512_storeu_ps(out[t].as_mut_ptr(), facc[t]);
    }
}

/// Band driver for the VNNI outer-product kernels (needs `n >= 8`).
///
/// Quantizes `x` per `group` elements, transposes it into bands of 16 rows,
/// starts from `init(&quantized)` (an offset term, or zeros), then runs one
/// task per 32 weight rows: `unpack(r0, rows, dst)` writes those rows as one
/// byte per element (row stride `k`) and `band(rows_at_g, r, xt, dxt, out)`
/// computes 8 of them against one band. `out[t][j]` is weight row `r + t`
/// against activation row `j` of the band.
#[cfg(target_arch = "x86_64")]
pub(crate) fn band_matmul_vnni(
    x: &[f32],
    m: usize,
    k: usize,
    n: usize,
    bias: Option<&[f32]>,
    group: usize,
    init: impl FnOnce(&QuantRows) -> Vec<f32>,
    unpack: impl Fn(usize, usize, &mut [u8]) + Sync,
    band: impl Fn(&[u8], usize, *const i8, *const f32, &mut [[f32; 16]; 8]) + Sync,
) -> Vec<f32> {
    /// Weight rows per task (a multiple of 8): unpacked, they stay in L2.
    const W_ROWS: usize = 32;
    debug_assert!(n >= 8 && k % group == 0 && group % 32 == 0);
    let ng = k / group;
    let xq = quantize_rows(&x[..m * k], group);
    // Transposed activations, per band of 16 rows (zero rows pad the last).
    let bands = m.div_ceil(16);
    let mut xt = AlignedI8::zeroed(bands * k * 16);
    let mut dxt = vec![0.0f32; bands * ng * 16];
    xt.par_chunks_mut(k * 16).zip(dxt.par_chunks_mut(ng * 16)).enumerate().for_each(|(bi, (xb, db))| {
        for j in 0..16.min(m - bi * 16) {
            let row = bi * 16 + j;
            for (kg, src) in xq.q[row * k..(row + 1) * k].chunks_exact(4).enumerate() {
                xb[kg * 64 + j * 4..kg * 64 + j * 4 + 4].copy_from_slice(src);
            }
            for (g, &dx) in xq.dx[row * ng..(row + 1) * ng].iter().enumerate() {
                db[g * 16 + j] = dx;
            }
        }
    });
    let mut out = init(&xq);
    let optr = SendPtr(out.as_mut_ptr());
    (0..n.div_ceil(W_ROWS)).into_par_iter().for_each_init(
        || vec![0u8; W_ROWS * k],
        |wu, ci| {
            // The last task is shifted back to a full multiple of 8 rows and
            // skips the rows the previous task already wrote.
            let end = ((ci + 1) * W_ROWS).min(n);
            let first = ci * W_ROWS;
            let r0 = end - (end - first).next_multiple_of(8);
            unpack(r0, end - r0, wu);
            let mut res = [[0.0f32; 16]; 8];
            for bi in 0..bands {
                let cols = 16.min(m - bi * 16);
                for g in (0..end - r0).step_by(8) {
                    let r = r0 + g;
                    band(&wu[g * k..], r, xt[bi * k * 16..].as_ptr(), dxt[bi * ng * 16..].as_ptr(), &mut res);
                    for (t, row) in res.iter().enumerate() {
                        if r + t < first {
                            continue;
                        }
                        let b = bias.map_or(0.0, |b| b[r + t]);
                        for (j, &v) in row[..cols].iter().enumerate() {
                            // SAFETY: this task alone writes columns `first..end`.
                            unsafe { *optr.get().add((bi * 16 + j) * n + r + t) += b + v };
                        }
                    }
                }
            }
        },
    );
    out
}

/// Q6_K rows `r0..r0 + rows` as one unsigned 6-bit code per byte.
fn unpack_q6k_rows(w: &Q6KBlocks, r0: usize, rows: usize, k: usize, dst: &mut [u8]) {
    let nb = k / 32;
    for (bi, out) in dst[..rows * k].chunks_exact_mut(32).enumerate() {
        let b = r0 * nb + bi;
        let (c, h4, h5) = (&w.codes[b * 16..b * 16 + 16], w.hi[2 * b], w.hi[2 * b + 1]);
        for (i, o) in out.iter_mut().enumerate() {
            let lo = if i < 16 { c[i] & 0x0F } else { c[i - 16] >> 4 };
            *o = lo | (((h4 >> i) & 1) << 4) as u8 | (((h5 >> i) & 1) << 5) as u8;
        }
    }
}

/// Q8_0 rows `r0..r0 + rows` as unsigned bytes `q + 128`.
fn unpack_q8_rows(w: &Q8Blocks, r0: usize, rows: usize, k: usize, dst: &mut [u8]) {
    for (o, &v) in dst[..rows * k].iter_mut().zip(&w.qs[r0 * k..(r0 + rows) * k]) {
        *o = (v as u8) ^ 0x80;
    }
}

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------

/// `y = x @ W^T + bias` with `W: [n, k]` kept as Q6_K (`k % 256 == 0`).
pub(crate) fn matmul_f32_q6k_cpu(x: &[f32], m: usize, k: usize, w: &Q6KBlocks, n: usize, bias: Option<&[f32]>) -> Vec<f32> {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        return q6k_x86(x, m, k, w, n, bias, m >= 8 && n >= 8 && has_avx512_vnni());
    }
    dequant_matmul(x, m, k, n, bias, |r, row| w.dequantize_into(r * k, row))
}

/// `y = x @ W^T + bias` with `W: [n, k]` kept as Q8_0 (`k % 32 == 0`).
pub(crate) fn matmul_f32_q8_cpu(x: &[f32], m: usize, k: usize, w: &Q8Blocks, n: usize, bias: Option<&[f32]>) -> Vec<f32> {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        return q8_x86(x, m, k, w, n, bias, m >= 8 && n >= 8 && has_avx512_vnni());
    }
    dequant_matmul(x, m, k, n, bias, |r, row| w.dequantize_into(r * k, row))
}

#[cfg(target_arch = "x86_64")]
fn q6k_x86(x: &[f32], m: usize, k: usize, w: &Q6KBlocks, n: usize, bias: Option<&[f32]>, vnni: bool) -> Vec<f32> {
    let (nb, ns, n_sb) = (k / 32, k / 16, k / 256);
    if vnni {
        return band_matmul_vnni(
            x,
            m,
            k,
            n,
            bias,
            256,
            |_| vec![0.0f32; m * n],
            |r0, rows, dst| unpack_q6k_rows(w, r0, rows, k, dst),
            // SAFETY: VNNI was detected by the caller; the band holds rows
            // `r..r + 8` and `sc`/`d` are consecutive rows of `w`.
            |wu, r, xt, dxt, res| unsafe {
                bytes_band_vnni::<16, 256>(wu.as_ptr(), k, w.sc[r * ns..].as_ptr(), w.d[r * n_sb..].as_ptr(), 32, xt, dxt, res)
            },
        );
    }
    let xq = quantize_rows(&x[..m * k], 256);
    let row = |r: usize| (w.codes[r * nb * 16..].as_ptr(), w.hi[r * nb * 2..].as_ptr(), w.sc[r * ns..].as_ptr(), w.d[r * n_sb..].as_ptr());
    rows_matmul_avx2(
        m,
        k,
        n,
        bias,
        &xq,
        256,
        // SAFETY (both): AVX2/FMA detected by the caller; every pointer
        // addresses a full row of `k` elements.
        |r, q, dx| {
            let (c, h, s, d) = row(r);
            unsafe { dot_q6k_avx2::<8>(c, h, s, d, n_sb, q, dx) }
        },
        |r, q, dx| {
            let (c, h, s, d) = row(r);
            unsafe { dot_q6k_avx2::<4>(c, h, s, d, n_sb, q, dx) }
        },
        |r, q, dx| {
            let (c, h, s, d) = row(r);
            unsafe { dot_q6k_avx2::<2>(c, h, s, d, n_sb, q, dx) }
        },
        |r, q, dx| {
            let (c, h, s, d) = row(r);
            unsafe { dot_q6k_avx2::<1>(c, h, s, d, n_sb, [q], [dx])[0] }
        },
    )
}

#[cfg(target_arch = "x86_64")]
fn q8_x86(x: &[f32], m: usize, k: usize, w: &Q8Blocks, n: usize, bias: Option<&[f32]>, vnni: bool) -> Vec<f32> {
    let nb = k / 32;
    if vnni {
        return band_matmul_vnni(
            x,
            m,
            k,
            n,
            bias,
            32,
            |_| vec![0.0f32; m * n],
            |r0, rows, dst| unpack_q8_rows(w, r0, rows, k, dst),
            // SAFETY: as in `q6k_x86`.
            |wu, r, xt, dxt, res| unsafe {
                bytes_band_vnni::<32, 32>(wu.as_ptr(), k, std::ptr::null(), w.scale[r * nb..].as_ptr(), 128, xt, dxt, res)
            },
        );
    }
    let xq = quantize_rows(&x[..m * k], 32);
    let row = |r: usize| (w.qs[r * k..].as_ptr(), w.scale[r * nb..].as_ptr());
    rows_matmul_avx2(
        m,
        k,
        n,
        bias,
        &xq,
        32,
        // SAFETY (both): as in `q6k_x86`.
        |r, q, dx| {
            let (c, s) = row(r);
            unsafe { dot_q8_avx2::<8>(c, s, nb, q, dx) }
        },
        |r, q, dx| {
            let (c, s) = row(r);
            unsafe { dot_q8_avx2::<4>(c, s, nb, q, dx) }
        },
        |r, q, dx| {
            let (c, s) = row(r);
            unsafe { dot_q8_avx2::<2>(c, s, nb, q, dx) }
        },
        |r, q, dx| {
            let (c, s) = row(r);
            unsafe { dot_q8_avx2::<1>(c, s, nb, [q], [dx])[0] }
        },
    )
}

/// Portable fallback: each weight row dequantized once into a scratch row,
/// then f32 dots (no activation quantization).
fn dequant_matmul(x: &[f32], m: usize, k: usize, n: usize, bias: Option<&[f32]>, deq: impl Fn(usize, &mut [f32]) + Sync) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    let optr = SendPtr(out.as_mut_ptr());
    (0..n).into_par_iter().for_each_init(
        || vec![0.0f32; k],
        |row, r| {
            deq(r, row);
            let b = bias.map_or(0.0, |b| b[r]);
            for i in 0..m {
                // SAFETY: column `r` belongs to this iteration alone.
                unsafe { *optr.get().add(i * n + r) = b + dot(&x[i * k..(i + 1) * k], row) };
            }
        },
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fast_linear::matmul_f32_f32_cpu;

    fn lcg(n: usize, seed: u32) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 24) as u8
            })
            .collect()
    }

    /// `got(x, m)` against an f32 product over the dequantized weights:
    /// 8-bit activations cost ~0.4% of each term, averaged over `k`.
    fn check(name: &str, k: usize, n: usize, deq: impl Fn(&mut [f32]), got: impl Fn(&[f32], usize, &[f32]) -> Vec<f32>) {
        let mut w = vec![0.0f32; n * k];
        deq(&mut w);
        let b: Vec<f32> = (0..n).map(|i| i as f32 * 0.01 - 0.1).collect();
        for m in [1usize, 2, 3, 6, 7, 8, 13, 40, 49] {
            let x: Vec<f32> = (0..m * k).map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.05).collect();
            let want = matmul_f32_f32_cpu(&x, m, k, &w, n, Some(&b));
            let got = got(&x, m, &b);
            let d = got.iter().zip(&want).map(|(p, q)| (p - q).abs()).fold(0.0, f32::max);
            let peak = want.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            assert!(d < 0.01 * peak, "{name} m={m}: max diff {d} (peak {peak})");
        }
    }

    fn q6k(k: usize, n: usize) -> Q6KBlocks {
        let nb = n * k / 32;
        let bits = lcg(nb * 8, 3);
        Q6KBlocks {
            codes: lcg(nb * 16, 5),
            hi: bits.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            // Signed scales over the full range, including -128.
            sc: lcg(nb * 2, 7).into_iter().map(|v| v as i8).collect(),
            d: (0..nb / 8).map(|i| 0.0004 + (i % 5) as f32 * 0.0001).collect(),
        }
    }

    fn q8(k: usize, n: usize) -> Q8Blocks {
        let nb = n * k / 32;
        let mut qs: Vec<i8> = lcg(nb * 32, 9).into_iter().map(|v| v as i8).collect();
        qs[0] = -128; // the extreme the sign trick has to survive
        Q8Blocks { qs, scale: (0..nb).map(|i| 0.002 + (i % 7) as f32 * 0.0005).collect() }
    }

    #[test]
    fn q6k_matches_dequantized_weights() {
        let (k, n) = (512usize, 37usize);
        let w = q6k(k, n);
        check("q6k", k, n, |o| w.dequantize_into(0, o), |x, m, b| matmul_f32_q6k_cpu(x, m, k, &w, n, Some(b)));
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            check("q6k avx2", k, n, |o| w.dequantize_into(0, o), |x, m, b| q6k_x86(x, m, k, &w, n, Some(b), false));
            if has_avx512_vnni() {
                check("q6k vnni", k, n, |o| w.dequantize_into(0, o), |x, m, b| q6k_x86(x, m, k, &w, n, Some(b), m >= 8));
            }
        }
        check("q6k portable", k, n, |o| w.dequantize_into(0, o), |x, m, b| dequant_matmul(x, m, k, n, Some(b), |r, row| w.dequantize_into(r * k, row)));
    }

    #[test]
    fn q8_matches_dequantized_weights() {
        let (k, n) = (96usize, 70usize);
        let w = q8(k, n);
        check("q8", k, n, |o| w.dequantize_into(0, o), |x, m, b| matmul_f32_q8_cpu(x, m, k, &w, n, Some(b)));
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            check("q8 avx2", k, n, |o| w.dequantize_into(0, o), |x, m, b| q8_x86(x, m, k, &w, n, Some(b), false));
            if has_avx512_vnni() {
                check("q8 vnni", k, n, |o| w.dequantize_into(0, o), |x, m, b| q8_x86(x, m, k, &w, n, Some(b), m >= 8));
            }
        }
    }

    /// The zero-point correction is exact: with activations that quantize
    /// without error, the integer kernels reproduce the f32 product to
    /// rounding (any slip in the `- z * sum(q)` term would show up here).
    #[test]
    fn zero_points_are_exact() {
        let (k, n, m) = (256usize, 16usize, 16usize);
        // Every 32-element block holds a 1.0 and multiples of 1/127: the
        // activations quantize without error for both group sizes.
        let x: Vec<f32> = (0..m * k).map(|i| if i % 32 == 0 { 1.0 } else { ((i * 7 % 255) as f32 - 127.0) / 127.0 }).collect();
        let w6 = q6k(k, n);
        let w8 = q8(k, n);
        for (name, w, got) in [
            ("q6k", { let mut w = vec![0.0; n * k]; w6.dequantize_into(0, &mut w); w }, matmul_f32_q6k_cpu(&x, m, k, &w6, n, None)),
            ("q8", { let mut w = vec![0.0; n * k]; w8.dequantize_into(0, &mut w); w }, matmul_f32_q8_cpu(&x, m, k, &w8, n, None)),
        ] {
            let want = matmul_f32_f32_cpu(&x, m, k, &w, n, None);
            let peak = want.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            let d = got.iter().zip(&want).map(|(p, q)| (p - q).abs()).fold(0.0, f32::max);
            // f32 rounding of the reference only; a zero-point slip would be
            // `z * scale * sum(q)`, orders of magnitude above this.
            assert!(d < 1e-4 * peak.max(1.0), "{name}: max diff {d} (peak {peak})");
        }
    }
}
