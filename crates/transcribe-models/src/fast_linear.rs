//! Fast backend-aware linear layer.
//!
//! On GPU, runs the products of [`crate::gpu`] on contiguous transposed weights.
//! On CPU, stores weights as row-major `[out_dim, in_dim]` `f16`
//! (half the RAM bandwidth, bit-exact for F16 GGUF models) and executes a
//! Rayon-parallelized GEMV/GEMM using hardware F16C + AVX2 + FMA intrinsics
//! (`_mm256_cvtph_ps` + `_mm256_fmadd_ps`) on x86_64 with a portable fallback.

use std::sync::Arc;
use std::any::{Any, TypeId};

use transcribe_core::backend::Backend;
use transcribe_core::tensor::{Int, Tensor, TensorData};
use forja::backend::Backend as _;
use half::f16;
use rayon::prelude::*;
use transcribe_core::backend::{Cpu, Gpu};
use transcribe_core::gguf::{F16Data, GgmlType, GgufFile, Q4Blocks, Q6KBlocks, Q8Blocks, QuantBlocks};
use transcribe_core::session::SessionError;

#[inline]
pub(crate) fn is_cpu_backend<B: Backend>() -> bool {
    TypeId::of::<B>() == TypeId::of::<Cpu>()
}

/// The CPU autodiff backend (LoRA training): linears keep the host
/// storage and run as [`crate::qlora::frozen_linear`].
#[inline]
pub(crate) fn is_ad_cpu_backend<B: Backend>() -> bool {
    TypeId::of::<B>() == TypeId::of::<crate::qlora::Ad>()
}

/// Backends whose linears live in host memory ([`FastLinear::Cpu`]).
#[inline]
pub(crate) fn is_host_backend<B: Backend>() -> bool {
    is_cpu_backend::<B>() || is_ad_cpu_backend::<B>()
}

#[inline]
pub(crate) fn is_gpu_backend<B: Backend>() -> bool {
    TypeId::of::<B>() == TypeId::of::<Gpu>()
}

/// Run `f` over the row-major `f32` contents of a tensor in host memory.
/// Zero-copy unless it is a strided view, which is compacted once.
///
/// Panics if `B` is not a host backend: guard with [`is_cpu_backend`].
pub(crate) fn with_host_slice<const D: usize, B: Backend, R>(
    x: &Tensor<B, D>,
    f: impl FnOnce(&[f32]) -> R,
) -> R {
    let t = x.clone().contiguous();
    let v = t.host().expect("with_host_slice: CPU backend tensor");
    f(&v.data[..v.shape.iter().product()])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f32_f16_avx2(x: &[f32], w: &[f16]) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    let xp = x.as_ptr();
    let wp = w.as_ptr() as *const u16;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        let w0 = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(i) as *const __m128i));
        let w1 = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(i + 8) as *const __m128i));
        let w2 = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(i + 16) as *const __m128i));
        let w3 = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(i + 24) as *const __m128i));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(i)), w0, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(i + 8)), w1, acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(i + 16)), w2, acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(i + 24)), w3, acc3);
        i += 32;
    }
    while i + 8 <= n {
        let w0 = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(i) as *const __m128i));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(i)), w0, acc0);
        i += 8;
    }
    let s01 = _mm256_add_ps(acc0, acc1);
    let s23 = _mm256_add_ps(acc2, acc3);
    let s = _mm256_add_ps(s01, s23);
    let hi = _mm256_extractf128_ps(s, 1);
    let lo = _mm256_castps256_ps128(s);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    let mut total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
    while i < n {
        total += *xp.add(i) * w[i].to_f32();
        i += 1;
    }
    total
}

/// 4-row dot product against one shared `f16` weight row: converts `w` once
/// and reuses it across 4 input rows (4x less weight bandwidth during prefill).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot4_f32_f16_avx2(
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
    w: &[f16],
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n = w.len();
    let wp = w.as_ptr() as *const u16;
    let p0 = x0.as_ptr();
    let p1 = x1.as_ptr();
    let p2 = x2.as_ptr();
    let p3 = x3.as_ptr();
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut b0 = _mm256_setzero_ps();
    let mut b1 = _mm256_setzero_ps();
    let mut b2 = _mm256_setzero_ps();
    let mut b3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let w0 = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(i) as *const __m128i));
        let w1 = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(i + 8) as *const __m128i));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(i)), w0, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add(i)), w0, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2.add(i)), w0, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3.add(i)), w0, a3);
        b0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(i + 8)), w1, b0);
        b1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add(i + 8)), w1, b1);
        b2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2.add(i + 8)), w1, b2);
        b3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3.add(i + 8)), w1, b3);
        i += 16;
    }
    while i + 8 <= n {
        let w0 = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(i) as *const __m128i));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(i)), w0, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add(i)), w0, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2.add(i)), w0, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3.add(i)), w0, a3);
        i += 8;
    }
    let hsum = |v: __m256| -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let sh = _mm_movehdup_ps(s);
        let s2 = _mm_add_ps(s, sh);
        let sh2 = _mm_movehl_ps(sh, s2);
        _mm_cvtss_f32(_mm_add_ss(s2, sh2))
    };
    let mut out = [
        hsum(_mm256_add_ps(a0, b0)),
        hsum(_mm256_add_ps(a1, b1)),
        hsum(_mm256_add_ps(a2, b2)),
        hsum(_mm256_add_ps(a3, b3)),
    ];
    while i < n {
        let wv = w[i].to_f32();
        out[0] += *p0.add(i) * wv;
        out[1] += *p1.add(i) * wv;
        out[2] += *p2.add(i) * wv;
        out[3] += *p3.add(i) * wv;
        i += 1;
    }
    out
}

#[inline(always)]
fn dot_f32_f16_scalar(x: &[f32], w: &[f16]) -> f32 {
    let n = x.len();
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0;
    while i + 4 <= n {
        s0 += x[i] * w[i].to_f32();
        s1 += x[i + 1] * w[i + 1].to_f32();
        s2 += x[i + 2] * w[i + 2].to_f32();
        s3 += x[i + 3] * w[i + 3].to_f32();
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        sum += x[i] * w[i].to_f32();
        i += 1;
    }
    sum
}

#[inline]
fn has_avx2_f16c() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline(always)]
fn dot_f32_f16(x: &[f32], w: &[f16], use_avx2: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        return unsafe { dot_f32_f16_avx2(x, w) };
    }
    let _ = use_avx2;
    dot_f32_f16_scalar(x, w)
}

/// Multi-threaded `y = x @ W^T + bias` where `x` is `[m, k]` row-major
/// and `w_f16` is `[n, k]` row-major.
pub(crate) fn matmul_f32_f16_cpu(
    x: &[f32],
    m: usize,
    k: usize,
    w_f16: &[f16],
    n: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    if m > 16 {
        return gemm_cpu(x, m, k, WRef::F16(w_f16), n, bias);
    }
    let use_avx2 = has_avx2_f16c();
    let mut out = vec![0.0f32; m * n];
    if m <= 16 && m * n * k < SERIAL_MAX_WORK {
        // Small decoder layers: forking costs more than the product itself.
        for (xr, yr) in x.chunks(k).zip(out.chunks_mut(n)) {
            for (r, dst) in yr.iter_mut().enumerate() {
                *dst = bias.map_or(0.0, |bv| bv[r]) + dot_f32_f16(xr, &w_f16[r * k..(r + 1) * k], use_avx2);
            }
        }
    } else if m == 1 {
        let x_row = &x[..k];
        let chunk_rows = if n >= 4096 { 64 } else { 32 };
        let rows = |(ci, out_chunk): (usize, &mut [f32])| {
            let r0 = ci * chunk_rows;
            for (dr, dst) in out_chunk.iter_mut().enumerate() {
                let r = r0 + dr;
                let w_row = &w_f16[r * k..(r + 1) * k];
                let b = bias.map_or(0.0, |bv| bv[r]);
                *dst = b + dot_f32_f16(x_row, w_row, use_avx2);
            }
        };
        if n * k >= STEP_POOL_MIN_WEIGHTS {
            step_pool().install(|| out.par_chunks_mut(chunk_rows).enumerate().for_each(rows));
        } else {
            out.par_chunks_mut(chunk_rows).enumerate().for_each(rows);
        }
    } else {
        let chunk_rows = 32;
        let n_chunks = n.div_ceil(chunk_rows);
        let partials: Vec<(usize, Vec<f32>)> = (0..n_chunks)
            .into_par_iter()
            .map(|ci| {
                let r0 = ci * chunk_rows;
                let r1 = (r0 + chunk_rows).min(n);
                let len = r1 - r0;
                let mut buf = vec![0.0f32; m * len];
                for dr in 0..len {
                    let r = r0 + dr;
                    let w_row = &w_f16[r * k..(r + 1) * k];
                    let b = bias.map_or(0.0, |bv| bv[r]);
                    let mut mi = 0;
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        while mi + 4 <= m {
                            let x0 = &x[mi * k..(mi + 1) * k];
                            let x1 = &x[(mi + 1) * k..(mi + 2) * k];
                            let x2 = &x[(mi + 2) * k..(mi + 3) * k];
                            let x3 = &x[(mi + 3) * k..(mi + 4) * k];
                            let s = unsafe { dot4_f32_f16_avx2(x0, x1, x2, x3, w_row) };
                            buf[mi * len + dr] = b + s[0];
                            buf[(mi + 1) * len + dr] = b + s[1];
                            buf[(mi + 2) * len + dr] = b + s[2];
                            buf[(mi + 3) * len + dr] = b + s[3];
                            mi += 4;
                        }
                    }
                    while mi < m {
                        let x_row = &x[mi * k..(mi + 1) * k];
                        buf[mi * len + dr] = b + dot_f32_f16(x_row, w_row, use_avx2);
                        mi += 1;
                    }
                }
                (r0, buf)
            })
            .collect();
        for (r0, buf) in partials {
            let r1 = (r0 + chunk_rows).min(n);
            let len = r1 - r0;
            for mi in 0..m {
                out[mi * n + r0..mi * n + r1].copy_from_slice(&buf[mi * len..(mi + 1) * len]);
            }
        }
    }
    out
}

/// Activations quantized for the 4-bit kernels: per 32-element block,
/// `x[i] ~= dx[b] * q[i]` with `q` in `-127..=127`, plus the exact block sums.
/// `i8` buffer aligned to a cache line (the VNNI kernel loads it 64 bytes at
/// a time).
pub(crate) struct AlignedI8 {
    blocks: Vec<Line>,
    len: usize,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Line([i8; 64]);

impl AlignedI8 {
    pub(crate) fn zeroed(len: usize) -> Self {
        Self { blocks: vec![Line([0; 64]); len.div_ceil(64)], len }
    }
}

impl std::ops::Deref for AlignedI8 {
    type Target = [i8];
    fn deref(&self) -> &[i8] {
        // SAFETY: `blocks` owns `blocks.len() * 64 >= len` initialized bytes.
        unsafe { std::slice::from_raw_parts(self.blocks.as_ptr() as *const i8, self.len) }
    }
}

impl std::ops::DerefMut for AlignedI8 {
    fn deref_mut(&mut self) -> &mut [i8] {
        // SAFETY: as in `deref`, with exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.blocks.as_mut_ptr() as *mut i8, self.len) }
    }
}

pub(crate) struct QuantRows {
    pub(crate) q: AlignedI8,
    pub(crate) dx: Vec<f32>,
    /// Sum of each 32-element block of the quantized activations
    /// (`dx * sum(q)`). Block offsets must multiply the same activations as
    /// the codes, or the quantization error stops cancelling: with exact sums
    /// a Q4_K product's error grew with `scale * code` instead of with the
    /// weight (1.5x larger, measured on real tensors). ggml's `bsums`.
    pub(crate) sum: Vec<f32>,
    /// Sum of the quantized codes of each 32-element block.
    pub(crate) bsum: Vec<i32>,
}

/// Quantize activations in groups of `per` elements (a multiple of 32) that
/// share one scale; `sum` and `bsum` are always per 32-element block.
pub(crate) fn quantize_rows(x: &[f32], per: usize) -> QuantRows {
    let groups = x.len() / per;
    let mut q = AlignedI8::zeroed(groups * per);
    let mut dx = vec![0.0f32; groups];
    let mut sum = vec![0.0f32; groups * (per / 32)];
    let mut bsum = vec![0i32; groups * (per / 32)];
    let group = |((xg, qg), (d, (sg, bg))): ((&[f32], &mut [i8]), (&mut f32, (&mut [f32], &mut [i32])))| {
        let amax = xg.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        if amax > 0.0 && amax.is_finite() {
            let inv = 127.0 / amax;
            *d = amax / 127.0;
            for (o, &v) in qg.iter_mut().zip(xg) {
                *o = (v * inv).round() as i8;
            }
            for ((b, s), qb) in bg.iter_mut().zip(sg.iter_mut()).zip(qg.chunks_exact(32)) {
                *b = qb.iter().map(|&v| v as i32).sum();
                *s = *b as f32 * *d;
            }
        }
    };
    if x.len() >= (1 << 17) {
        x.par_chunks_exact(per)
            .zip(q.par_chunks_exact_mut(per))
            .zip(dx.par_iter_mut().zip(sum.par_chunks_exact_mut(per / 32).zip(bsum.par_chunks_exact_mut(per / 32))))
            .for_each(group);
    } else {
        x.chunks_exact(per)
            .zip(q.chunks_exact_mut(per))
            .zip(dx.iter_mut().zip(sum.chunks_exact_mut(per / 32).zip(bsum.chunks_exact_mut(per / 32))))
            .for_each(group);
    }
    QuantRows { q, dx, sum, bsum }
}

/// Byte `i` of the result is `val` where bit `i` of `bits` is set, else 0:
/// one bit plane of a 32-element block expanded to element order.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn bits_to_bytes(bits: u32, val: i8) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    // Byte i takes source byte i / 8 of the word, then tests its bit i % 8.
    let spread = _mm256_shuffle_epi8(
        _mm256_set1_epi32(bits as i32),
        _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0),
    );
    let bit = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
    let set = _mm256_cmpeq_epi8(_mm256_and_si256(spread, bit), bit);
    _mm256_and_si256(set, _mm256_set1_epi8(val))
}

/// `sum_b scale[b] * dx[b] * <codes_b, q_b>` with integer block products
/// (`maddubs`: 32 multiply-adds per instruction). `hi`: fifth-bit planes of
/// 5-bit codes, or empty.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_i8_avx2(codes: &[u8], hi: &[u32], scale: &[f32], q: &[i8], dx: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let nb = scale.len();
    let mask = _mm_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let (cp, qp) = (codes.as_ptr(), q.as_ptr());
    let mut acc = _mm256_setzero_ps();
    for b in 0..nb {
        let v = _mm_loadu_si128(cp.add(b * 16) as *const __m128i);
        let lo = _mm_and_si128(v, mask);
        let hi_n = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
        let mut c = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi_n, 1);
        if !hi.is_empty() {
            // Codes <= 31: pairs <= 2*31*127, still inside i16.
            c = _mm256_or_si256(c, bits_to_bytes(*hi.get_unchecked(b), 0x10));
        }
        let xq = _mm256_loadu_si256(qp.add(b * 32) as *const __m256i);
        let p = _mm256_madd_epi16(_mm256_maddubs_epi16(c, xq), ones);
        let f = _mm256_set1_ps(*scale.get_unchecked(b) * *dx.get_unchecked(b));
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), f, acc);
    }
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let s = _mm_add_ps(lo, hi);
    let sh = _mm_movehdup_ps(s);
    let s2 = _mm_add_ps(s, sh);
    let sh2 = _mm_movehl_ps(sh, s2);
    _mm_cvtss_f32(_mm_add_ss(s2, sh2))
}

/// Integer dot of one 32-element block of 4/5-bit codes (`h`: fifth bits)
/// with 32 quantized activations.
#[inline]
fn block_dot_q4_scalar(c: &[u8], h: u32, qb: &[i8]) -> i32 {
    let mut t = 0i32;
    for j in 0..16 {
        let lo = (c[j] & 0x0F) as i32 | (((h >> j) & 1) << 4) as i32;
        let hi = (c[j] >> 4) as i32 | (((h >> (j + 16)) & 1) << 4) as i32;
        t += lo * qb[j] as i32 + hi * qb[j + 16] as i32;
    }
    t
}

#[inline]
fn dot_q4_i8(codes: &[u8], hi: &[u32], scale: &[f32], q: &[i8], dx: &[f32], use_avx2: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        return unsafe { dot_q4_i8_avx2(codes, hi, scale, q, dx) };
    }
    let _ = use_avx2;
    let mut acc = 0.0f32;
    for (b, (&sc, &d)) in scale.iter().zip(dx).enumerate() {
        let t = block_dot_q4_scalar(&codes[b * 16..b * 16 + 16], hi.get(b).copied().unwrap_or(0), &q[b * 32..b * 32 + 32]);
        acc += sc * d * t as f32;
    }
    acc
}

pub(crate) fn has_avx512_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *OK.get_or_init(|| {
            std::env::var_os("TRANSCRIBE_NO_AVX512").is_none()
                && is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vnni")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// [`dot_q4_i8`] of one weight row against four activation rows at once
/// (the nibble unpacking is shared), two 32-element blocks per `vpdpbusd`.
/// `fac` holds `scale[b] * dx_row[b]` per row, each padded to `nb + 2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn dot4_q4_i8_avx512(codes: &[u8], hi: &[u32], nb: usize, q: [*const i8; 4], fac: [*const f32; 4]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let mask = _mm256_set1_epi8(0x0F);
    let idx = _mm512_set_epi32(1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    let zero = _mm512_setzero_si512();
    let five = _mm512_set1_epi8(0x10);
    let cp = codes.as_ptr();
    let mut acc = [_mm512_setzero_ps(); 4];
    for p in 0..nb / 2 {
        let v = _mm256_loadu_si256(cp.add(p * 32) as *const __m256i);
        let lo = _mm256_and_si256(v, mask);
        let hi_n = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask);
        // [lo_a, lo_b, hi_a, hi_b] -> [lo_a, hi_a, lo_b, hi_b]: block a, block b.
        let z = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi_n, 1);
        let mut c = _mm512_shuffle_i64x2(z, z, 0xD8);
        if !hi.is_empty() {
            // Byte i of `c` is element i of the two blocks: one 64-bit mask.
            let bits = *hi.get_unchecked(2 * p) as u64 | (*hi.get_unchecked(2 * p + 1) as u64) << 32;
            c = _mm512_or_si512(c, _mm512_maskz_mov_epi8(bits, five));
        }
        for r in 0..4 {
            let xq = _mm512_loadu_si512(q[r].add(p * 64) as *const __m512i);
            let prod = _mm512_dpbusd_epi32(zero, c, xq);
            let f = _mm512_permutexvar_ps(idx, _mm512_castps128_ps512(_mm_loadu_ps(fac[r].add(p * 2))));
            acc[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(prod), f, acc[r]);
        }
    }
    let mut out = [0.0f32; 4];
    for r in 0..4 {
        out[r] = _mm512_reduce_add_ps(acc[r]);
    }
    if nb % 2 == 1 {
        let b = nb - 1;
        let c = std::slice::from_raw_parts(cp.add(b * 16), 16);
        let h = hi.get(b).copied().unwrap_or(0);
        for r in 0..4 {
            let qb = std::slice::from_raw_parts(q[r].add(b * 32), 32);
            out[r] += *fac[r].add(b) * block_dot_q4_scalar(c, h, qb) as f32;
        }
    }
    out
}

/// One Q4_K weight row against `R` activation rows quantized per
/// 256-element superblock: `sum_sb d[sb] * dx_row[sb] * sum_b sc[b] * <codes_b, q_b>`.
///
/// The 6-bit block scales multiply in integers (`maddubs` + `madd`) and the
/// sum stays integer for a whole superblock, so the floating-point work is
/// two operations per 256 elements: the scheme of ggml's
/// `vec_dot_q4_K_q8_K`, with the nibble unpacking shared by the `R` rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4k_avx2<const R: usize>(
    codes: *const u8,
    hi: *const u32,
    sc: *const u8,
    d: *const f32,
    n_sb: usize,
    q: [*const i8; R],
    dx: [*const f32; R],
) -> [f32; R] {
    use std::arch::x86_64::*;
    let mask = _mm256_set1_epi8(0x0F);
    let mut acc = [_mm256_setzero_ps(); R];
    for sb in 0..n_sb {
        let mut sums = [_mm256_setzero_si256(); R];
        for p in 0..4 {
            let v = _mm256_loadu_si256(codes.add(sb * 128 + p * 32) as *const __m256i);
            let lo = _mm256_and_si256(v, mask);
            let hi_n = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask);
            // [lo_a | lo_b], [hi_a | hi_b] -> block a, block b.
            let mut ca = _mm256_permute2x128_si256(lo, hi_n, 0x20);
            let mut cb = _mm256_permute2x128_si256(lo, hi_n, 0x31);
            if !hi.is_null() {
                // Q5_K: codes <= 31, pairs <= 2*31*127 (i16); scaled pairs
                // <= 2*7874*63 per lane, eight times per superblock (i32).
                ca = _mm256_or_si256(ca, bits_to_bytes(*hi.add(sb * 8 + p * 2), 0x10));
                cb = _mm256_or_si256(cb, bits_to_bytes(*hi.add(sb * 8 + p * 2 + 1), 0x10));
            }
            let sa = _mm256_set1_epi16(*sc.add(sb * 8 + p * 2) as i16);
            let sb_ = _mm256_set1_epi16(*sc.add(sb * 8 + p * 2 + 1) as i16);
            for r in 0..R {
                let xa = _mm256_loadu_si256(q[r].add(sb * 256 + p * 64) as *const __m256i);
                let xb = _mm256_loadu_si256(q[r].add(sb * 256 + p * 64 + 32) as *const __m256i);
                // Pairs: <= 2*15*127 (fits i16); scaled pairs: <= 2*3810*63 per
                // lane, eight times per superblock (fits i32).
                let pa = _mm256_madd_epi16(_mm256_maddubs_epi16(ca, xa), sa);
                let pb = _mm256_madd_epi16(_mm256_maddubs_epi16(cb, xb), sb_);
                sums[r] = _mm256_add_epi32(sums[r], _mm256_add_epi32(pa, pb));
            }
        }
        let dw = *d.add(sb);
        for r in 0..R {
            let f = _mm256_set1_ps(dw * *dx[r].add(sb));
            acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums[r]), f, acc[r]);
        }
    }
    let mut out = [0.0f32; R];
    for r in 0..R {
        let s = _mm_add_ps(_mm256_castps256_ps128(acc[r]), _mm256_extractf128_ps(acc[r], 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        out[r] = _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
    }
    out
}

/// Eight Q4_K weight rows (unpacked to one byte per code, row stride `k`)
/// against a band of sixteen activation rows, as an outer product: the
/// activations are stored transposed (`xt`: per group of four `k`, the four
/// bytes of each of the 16 rows), so one `vpdpbusd` with a broadcast weight
/// word does 64 multiply-adds. The microkernel of transcribe.cpp's tiled
/// quantized matmul.
///
/// `dxt` holds the 16 activation scales of each superblock; the result is
/// `out[t][j]` for weight row `t` and activation row `j`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn q4k_band_vnni(
    wu: *const u8,
    k: usize,
    sc: *const u8,
    d: *const f32,
    xt: *const i8,
    dxt: *const f32,
    out: &mut [[f32; 16]; 8],
) {
    use std::arch::x86_64::*;
    let (nb, n_sb) = (k / 32, k / 256);
    let zero = _mm512_setzero_si512();
    let mut facc = [_mm512_setzero_ps(); 8];
    for sb in 0..n_sb {
        let mut s1 = [zero; 8];
        for blk in 0..8 {
            let b = sb * 8 + blk;
            let mut a16 = [zero; 8];
            for g in 0..8 {
                let kg = b * 8 + g;
                let codes = _mm512_load_si512(xt.add(kg * 64) as *const __m512i);
                for t in 0..8 {
                    let w4 = (wu.add(t * k + kg * 4) as *const i32).read_unaligned();
                    a16[t] = _mm512_dpbusd_epi32(a16[t], _mm512_set1_epi32(w4), codes);
                }
            }
            // Block sums: <= 32*15*127 per lane; times a 6-bit scale, eight
            // blocks per superblock: fits i32.
            for t in 0..8 {
                let s = _mm512_set1_epi32(*sc.add(t * nb + b) as i32);
                s1[t] = _mm512_add_epi32(s1[t], _mm512_mullo_epi32(a16[t], s));
            }
        }
        let dxv = _mm512_loadu_ps(dxt.add(sb * 16));
        for t in 0..8 {
            let f = _mm512_mul_ps(_mm512_set1_ps(*d.add(t * n_sb + sb)), dxv);
            facc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s1[t]), f, facc[t]);
        }
    }
    for t in 0..8 {
        _mm512_storeu_ps(out[t].as_mut_ptr(), facc[t]);
    }
}

/// Unpack `rows` Q4_K weight rows starting at `r0` to one byte per code in
/// element order (`dst`: row stride `k`).
fn unpack_q4_rows(w: &Q4Blocks, r0: usize, rows: usize, k: usize, dst: &mut [u8]) {
    let nb = k / 32;
    for (b, (src, out)) in w.codes[r0 * nb * 16..(r0 + rows) * nb * 16].chunks_exact(16).zip(dst.chunks_exact_mut(32)).enumerate() {
        for j in 0..16 {
            out[j] = src[j] & 0x0F;
            out[j + 16] = src[j] >> 4;
        }
        if let Some(&h) = w.hi.get(r0 * nb + b) {
            for (i, o) in out.iter_mut().enumerate() {
                *o |= (((h >> i) & 1) << 4) as u8;
            }
        }
    }
}

/// [`matmul_f32_q4_cpu`] for Q4_K/Q5_K weights with AVX-512 VNNI and at
/// least eight activation and weight rows (encoders, LLM prefill). `unpack(r0, rows, dst)` writes
/// the codes of those weight rows, one per byte.
#[cfg(target_arch = "x86_64")]
fn matmul_f32_q4k_vnni(
    x: &[f32],
    m: usize,
    k: usize,
    w: &Q4Blocks,
    unpack: impl Fn(usize, usize, &mut [u8]) + Sync,
    n: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let (nb, n_sb) = (k / 32, k / 256);
    crate::quant_cpu::band_matmul_vnni(
        x,
        m,
        k,
        n,
        bias,
        256,
        |xq| q4_offset_term(&xq.sum, &w.offsets(0, n * nb), m, n, nb),
        unpack,
        // SAFETY: VNNI was detected by the caller; the band holds rows
        // `r..r + 8` and `sc`/`d` are consecutive rows of `w`.
        |wu, r, xt, dxt, res| unsafe { q4k_band_vnni(wu.as_ptr(), k, w.k_sc[r * nb..].as_ptr(), w.k_d[r * n_sb..].as_ptr(), xt, dxt, res) },
    )
}

/// Q4_K weights as the GGUF stores them, for CPUs with AVX-512 VNNI: forja multiplies a few rows by
/// them (decoder steps), [`matmul_f32_q4k_vnni`] many. Qwen3-ASR-0.6B takes 23 % less
/// time so on 4 threads, about half of it because forja uses all of them and [`step_pool`] two.
pub(crate) struct Q4KStored {
    /// Superblocks of 36 words; the last 32 hold the codes.
    words: forja::backend::Buf,
    /// Scales and offsets, without the codes.
    head: Q4Blocks,
}

impl Q4KStored {
    /// Words of a superblock of 256 weights.
    const SUPER: usize = 36;

    fn new(bytes: &[u8], mut head: Q4Blocks) -> Self {
        let words = bytes.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        head.codes = Vec::new();
        Self { words: forja::backend::cpu::Cpu.upload(words), head }
    }

    /// Rows `r0..r0 + rows` of `k` weights, one byte per code in element order.
    fn unpack(&self, r0: usize, rows: usize, k: usize, dst: &mut [u8]) {
        let row = k / 256 * Self::SUPER;
        let words = forja::backend::cpu::Cpu.host(&self.words).expect("host memory");
        for (sb, out) in words[r0 * row..(r0 + rows) * row].chunks_exact(Self::SUPER).zip(dst.chunks_exact_mut(256)) {
            // Eight words hold two blocks of 32: one in the low nibbles, the next in the high ones.
            for (pair, out) in sb[4..].chunks_exact(8).zip(out.chunks_exact_mut(64)) {
                let (lo, hi) = out.split_at_mut(32);
                let mut bytes = [0u8; 32];
                bytes.chunks_exact_mut(4).zip(pair).for_each(|(b, w)| b.copy_from_slice(&w.to_le_bytes()));
                for j in 0..32 {
                    lo[j] = bytes[j] & 0x0F;
                    hi[j] = bytes[j] >> 4;
                }
            }
        }
    }

    fn row_into(&self, r: usize, k: usize, out: &mut Vec<f32>) {
        let mut codes = vec![0u8; k];
        self.unpack(r, 1, k, &mut codes);
        for (i, codes) in codes.chunks_exact(32).enumerate() {
            let b = r * (k / 32) + i;
            let (scale, offset) = (self.head.block_scale(b), self.head.block_offset(b));
            out.extend(codes.iter().map(|&c| scale * c as f32 - offset));
        }
    }

    fn matmul(&self, x: &[f32], m: usize, k: usize, n: usize, bias: Option<&[f32]>) -> Vec<f32> {
        #[cfg(target_arch = "x86_64")]
        if m >= 8 && n >= 8 {
            return matmul_f32_q4k_vnni(x, m, k, &self.head, |r0, rows, dst| self.unpack(r0, rows, k, dst), n, bias);
        }
        let cpu = forja::backend::cpu::Cpu;
        let product = || {
            let x = cpu.upload(x[..m * k].iter().map(|v| v.to_bits()).collect());
            let y = cpu.matmul_packed(&x, &self.words, forja::DType::Q4K, [m, k, n]).expect("forja's CPU multiplies Q4_K");
            cpu.host(&y).expect("host memory")[..m * n].iter().map(|&b| f32::from_bits(b)).collect::<Vec<_>>()
        };
        // forja has its own threads, one per core, unless the caller is in a pool.
        static LIMITED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let limited = *LIMITED.get_or_init(|| std::env::var_os("TRANSCRIBE_STEP_THREADS").is_some());
        let mut y = if limited { step_pool().install(product) } else { product() };
        if let Some(b) = bias {
            y.chunks_mut(n).for_each(|row| row.iter_mut().zip(b).for_each(|(o, b)| *o += b));
        }
        y
    }
}

/// `-sum_b offset[r][b] * xsum[i][b]` for every output, as `[m, n]`: a small
/// dense product (`k / 32` terms per output), so one GEMM.
fn q4_offset_term(xsum: &[f32], offset: &[f32], m: usize, n: usize, nb: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    // SAFETY: `out` is `[m, n]`, `xsum` is `[m, nb]` and `offset` holds
    // `[n, nb]`, read here as its transpose.
    unsafe {
        gemm::gemm(
            m, n, nb,
            out.as_mut_ptr(), 1, n as isize, false,
            xsum.as_ptr(), 1, nb as isize,
            offset.as_ptr(), nb as isize, 1,
            0.0f32, -1.0f32,
            false, false, false,
            gemm::Parallelism::Rayon(0),
        );
    }
    out
}

/// [`matmul_f32_q4_cpu`] for Q4_K weights on AVX2: eight activation rows
/// per weight row where there are that many, one otherwise (decoder steps).
#[cfg(target_arch = "x86_64")]
fn matmul_f32_q4k_avx2(x: &[f32], m: usize, k: usize, w: &Q4Blocks, n: usize, bias: Option<&[f32]>) -> Vec<f32> {
    // Weight rows per task: ~2^17 multiply-adds, at least 16 rows.
    let w_rows = ((1usize << 17) / (k * m)).clamp(16, 256);
    let serial = m * n * k < SERIAL_MAX_WORK;
    let (nb, n_sb) = (k / 32, k / 256);
    let xq = quantize_rows(&x[..m * k], 256);
    // Activation rows per tile (1 byte per element, re-read for every weight
    // row): keep it around L1 size.
    let x_rows = ((32usize << 10) / k).clamp(8, 32).next_multiple_of(8);
    // With few rows the offset dots run inside the tasks instead.
    let offsets_by_gemm = m >= 8;
    let mut out = if offsets_by_gemm { q4_offset_term(&xq.sum, &w.offsets(0, n * nb), m, n, nb) } else { vec![0.0f32; m * n] };
    let optr = SendPtr(out.as_mut_ptr());
    let task = |ci: usize| {
        let (r0, r1) = (ci * w_rows, ((ci + 1) * w_rows).min(n));
        for m0 in (0..m).step_by(x_rows) {
            let m1 = (m0 + x_rows).min(m);
            for r in r0..r1 {
                let b = bias.map_or(0.0, |b| b[r]);
                let (codes, sc, d) = (w.codes[r * nb * 16..].as_ptr(), w.k_sc[r * nb..].as_ptr(), w.k_d[r * n_sb..].as_ptr());
                let hi = if w.hi.is_empty() { std::ptr::null() } else { w.hi[r * nb..].as_ptr() };
                let qp = |i: usize| xq.q[i * k..].as_ptr();
                let dp = |i: usize| xq.dx[i * n_sb..].as_ptr();
                let mut mi = m0;
                // SAFETY (all three blocks): AVX2 and FMA were detected by the
                // caller, every pointer addresses a full row of `k` elements,
                // and this task alone writes columns `r0..r1` of `out`.
                while mi + 8 <= m1 {
                    let dots = unsafe {
                        dot_q4k_avx2::<8>(codes, hi, sc, d, n_sb, std::array::from_fn(|j| qp(mi + j)), std::array::from_fn(|j| dp(mi + j)))
                    };
                    for (j, &dj) in dots.iter().enumerate() {
                        unsafe { *optr.get().add((mi + j) * n + r) += b + dj };
                    }
                    mi += 8;
                }
                // Few rows (decoder steps, speculative verification) are bound
                // by how many bytes of weights they read: groups of four and
                // two share each weight load; the offsets come from the 6-bit
                // minimums (1 byte per block) and the code sums.
                let off = |mi: usize| -> f32 {
                    if offsets_by_gemm {
                        return 0.0;
                    }
                    let (mins, bs) = (&w.k_m[r * nb..(r + 1) * nb], &xq.bsum[mi * nb..(mi + 1) * nb]);
                    let mut acc = 0.0f32;
                    for sb in 0..n_sb {
                        let t: i32 = mins[sb * 8..sb * 8 + 8].iter().zip(&bs[sb * 8..sb * 8 + 8]).map(|(&m, &b)| m as i32 * b).sum();
                        acc += w.k_dmin[r * n_sb + sb] * xq.dx[mi * n_sb + sb] * t as f32;
                    }
                    acc
                };
                while mi < m1 {
                    let g = if mi + 4 <= m1 { 4 } else if mi + 2 <= m1 { 2 } else { 1 };
                    let mut dots = [0.0f32; 4];
                    match g {
                        4 => dots = unsafe { dot_q4k_avx2::<4>(codes, hi, sc, d, n_sb, std::array::from_fn(|j| qp(mi + j)), std::array::from_fn(|j| dp(mi + j))) },
                        2 => dots[..2].copy_from_slice(&unsafe { dot_q4k_avx2::<2>(codes, hi, sc, d, n_sb, [qp(mi), qp(mi + 1)], [dp(mi), dp(mi + 1)]) }),
                        _ => dots[0] = unsafe { dot_q4k_avx2::<1>(codes, hi, sc, d, n_sb, [qp(mi)], [dp(mi)]) }[0],
                    }
                    for (j, &dj) in dots[..g].iter().enumerate() {
                        unsafe { *optr.get().add((mi + j) * n + r) += b + dj - off(mi + j) };
                    }
                    mi += g;
                }
            }
        }
    };
    let tasks = n.div_ceil(w_rows);
    if serial {
        (0..tasks).for_each(task);
    } else if m < 8 {
        step_pool().install(|| (0..tasks).into_par_iter().for_each(task));
    } else {
        (0..tasks).into_par_iter().for_each(task);
    }
    out
}

/// `y = x @ W^T + bias` with `W: [n, k]` kept as 4-bit blocks (`k % 32 == 0`).
///
/// Activations are quantized to 8 bits per 32-element block (the scheme ggml
/// uses for its K-quant dot products, at a finer granularity), so the inner
/// product is integer; the per-block offsets use the exact activation sums.
pub(crate) fn matmul_f32_q4_cpu(
    x: &[f32],
    m: usize,
    k: usize,
    w: &Q4Blocks,
    n: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let use_avx2 = has_avx2_fma();
    #[cfg(target_arch = "x86_64")]
    if k % 256 == 0 && w.k_sc.len() * 32 == n * k && w.k_m.len() == w.k_sc.len() && use_avx2 {
        if m >= 8 && n >= 8 && has_avx512_vnni() {
            return matmul_f32_q4k_vnni(x, m, k, w, |r0, rows, dst| unpack_q4_rows(w, r0, rows, k, dst), n, bias);
        }
        return matmul_f32_q4k_avx2(x, m, k, w, n, bias);
    }
    // Weight rows per task: ~2^17 multiply-adds.
    let w_rows = ((1usize << 17) / (k * m)).clamp(8, 256);
    // Activation rows per tile: the tile (1 byte per element) is re-read for
    // every weight row, so it has to stay in L1.
    let x_rows = ((24usize << 10) / k).clamp(1, 16).next_multiple_of(4);
    let nb = k / 32;
    let xq = quantize_rows(&x[..m * k], 32);
    // [n, m]: each task owns the outputs of its weight rows.
    let mut cols = vec![0.0f32; n * m];
    let wide = m >= 4 && has_avx512_vnni();
    let task = |ci: usize, chunk: &mut [f32]| {
        let r0 = ci * w_rows;
        let rows = chunk.len() / m;
        // scale[b] * dx[b] of the current weight row against four activation rows.
        let mut fac = if wide { vec![0.0f32; 4 * (nb + 2)] } else { Vec::new() };
        for m0 in (0..m).step_by(x_rows) {
            let m1 = (m0 + x_rows).min(m);
            for dr in 0..rows {
                let r = r0 + dr;
                let codes = &w.codes[r * nb * 16..(r + 1) * nb * 16];
                let hi: &[u32] = if w.hi.is_empty() { &[] } else { &w.hi[r * nb..(r + 1) * nb] };
                let (scale, offset) = (w.scales(r * nb, nb), w.offsets(r * nb, nb));
                let (scale, offset) = (&scale[..], &offset[..]);
                let b = bias.map_or(0.0, |b| b[r]);
                let mut mi = m0;
                #[cfg(target_arch = "x86_64")]
                while wide && mi < m1 {
                    // A short last group re-reads its final row.
                    let row = |j: usize| (mi + j).min(m1 - 1);
                    for j in 0..4 {
                        let dx = &xq.dx[row(j) * nb..(row(j) + 1) * nb];
                        for ((f, &sc), &d) in fac[j * (nb + 2)..j * (nb + 2) + nb].iter_mut().zip(scale).zip(dx) {
                            *f = sc * d;
                        }
                    }
                    let qp = |j: usize| xq.q[row(j) * k..].as_ptr();
                    let fp = |j: usize| fac[j * (nb + 2)..].as_ptr();
                    let d = unsafe {
                        dot4_q4_i8_avx512(codes, hi, nb, [qp(0), qp(1), qp(2), qp(3)], [fp(0), fp(1), fp(2), fp(3)])
                    };
                    for (j, &dj) in d.iter().enumerate().take(m1 - mi) {
                        let x = mi + j;
                        chunk[dr * m + x] = b + dj - dot(offset, &xq.sum[x * nb..(x + 1) * nb]);
                    }
                    mi += 4;
                }
                for mi in mi..m1 {
                    let d = dot_q4_i8(codes, hi, scale, &xq.q[mi * k..(mi + 1) * k], &xq.dx[mi * nb..(mi + 1) * nb], use_avx2);
                    chunk[dr * m + mi] = b + d - dot(offset, &xq.sum[mi * nb..(mi + 1) * nb]);
                }
            }
        }
    };
    if m * n * k < SERIAL_MAX_WORK {
        cols.chunks_mut(m * w_rows).enumerate().for_each(|(ci, c)| task(ci, c));
    } else {
        cols.par_chunks_mut(m * w_rows).enumerate().for_each(|(ci, c)| task(ci, c));
    }
    if m == 1 {
        return cols;
    }
    let mut out = vec![0.0f32; m * n];
    let rows = |(mi, orow): (usize, &mut [f32])| {
        for (r, o) in orow.iter_mut().enumerate() {
            *o = cols[r * m + mi];
        }
    };
    if m * n >= (1 << 18) {
        out.par_chunks_mut(n).enumerate().for_each(rows);
    } else {
        out.chunks_mut(n).enumerate().for_each(rows);
    }
    out
}

/// Pool for single-row products over LLM-sized weights (decoder steps).
///
/// Those stream the whole matrix once and are bound by memory bandwidth,
/// which three cores already saturate; on the full pool the extra workers
/// only slowed the step down (measured on a 3B decoder: 29 ms of FFN
/// products per step with 3-10 threads, 40-45 ms with 20).
pub(crate) fn step_pool() -> &'static rayon::ThreadPool {
    static POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::env::var("TRANSCRIBE_STEP_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(|| (rayon::current_num_threads() / 4).clamp(2, 6));
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("transcribe-step-{i}"))
            .build()
            .expect("step thread pool")
    })
}

/// Weights above which a single-row product goes to [`step_pool`].
const STEP_POOL_MIN_WEIGHTS: usize = 1 << 22;

/// Multiply-adds below which a product runs on the calling thread: a Rayon
/// fork/join (tens of microseconds with wake-ups) outweighs it.
pub(crate) const SERIAL_MAX_WORK: usize = 1 << 19;

/// `y = x @ W^T + bias` with full-precision weights `w: [n, k]` (row-major).
pub(crate) fn matmul_f32_f32_cpu(
    x: &[f32],
    m: usize,
    k: usize,
    w: &[f32],
    n: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    if m > 16 {
        return gemm_cpu(x, m, k, WRef::F32(w), n, bias);
    }
    let mut out = vec![0.0f32; m * n];
    for (xr, yr) in x.chunks(k).zip(out.chunks_mut(n)) {
        matvec_add(w, bias, xr, n, k, yr);
    }
    out
}

// ---------------------------------------------------------------------------
// Cache-blocked multi-row GEMM (encoders, prefill, im2col convolutions)
// ---------------------------------------------------------------------------

/// Row-major `[n, k]` weight matrix in either storage precision.
pub(crate) enum WRef<'a> {
    F32(&'a [f32]),
    F16(&'a [f16]),
}

impl<'a> WRef<'a> {
    /// Weight row `r` as `f32`; `F16` rows are widened into `scratch`.
    #[inline]
    fn row<'b>(&self, r: usize, k: usize, scratch: &'b mut [f32]) -> &'b [f32]
    where
        'a: 'b,
    {
        match self {
            WRef::F32(w) => &w[r * k..(r + 1) * k],
            WRef::F16(w) => {
                use half::slice::HalfFloatSliceExt;
                w[r * k..(r + 1) * k].convert_to_f32_slice(&mut scratch[..k]);
                &scratch[..k]
            }
        }
    }
}

#[inline]
pub(crate) fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Eight dot products sharing one weight row: `x` holds 8 rows of length
/// `w.len()` spaced `stride` apart. One weight load feeds 8 independent FMA chains.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot8_f32_avx2(x: *const f32, stride: usize, w: &[f32]) -> [f32; 8] {
    use std::arch::x86_64::*;
    let n = w.len();
    let wp = w.as_ptr();
    let mut acc = [_mm256_setzero_ps(); 8];
    let mut i = 0usize;
    while i + 8 <= n {
        let wv = _mm256_loadu_ps(wp.add(i));
        for (j, a) in acc.iter_mut().enumerate() {
            *a = _mm256_fmadd_ps(_mm256_loadu_ps(x.add(j * stride + i)), wv, *a);
        }
        i += 8;
    }
    let mut out = [0.0f32; 8];
    for (j, a) in acc.iter().enumerate() {
        let hi = _mm256_extractf128_ps(*a, 1);
        let lo = _mm256_castps256_ps128(*a);
        let s = _mm_add_ps(lo, hi);
        let sh = _mm_movehdup_ps(s);
        let s2 = _mm_add_ps(s, sh);
        let sh2 = _mm_movehl_ps(sh, s2);
        out[j] = _mm_cvtss_f32(_mm_add_ss(s2, sh2));
    }
    while i < n {
        let wv = *wp.add(i);
        for (j, o) in out.iter_mut().enumerate() {
            *o += *x.add(j * stride + i) * wv;
        }
        i += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_f32_avx2(x: &[f32], w: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = w.len();
    let (xp, wp) = (x.as_ptr(), w.as_ptr());
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(i)), _mm256_loadu_ps(wp.add(i)), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(i + 8)), _mm256_loadu_ps(wp.add(i + 8)), a1);
        i += 16;
    }
    let a = _mm256_add_ps(a0, a1);
    let hi = _mm256_extractf128_ps(a, 1);
    let lo = _mm256_castps256_ps128(a);
    let s = _mm_add_ps(lo, hi);
    let sh = _mm_movehdup_ps(s);
    let s2 = _mm_add_ps(s, sh);
    let sh2 = _mm_movehl_ps(sh, s2);
    let mut total = _mm_cvtss_f32(_mm_add_ss(s2, sh2));
    while i < n {
        total += *xp.add(i) * *wp.add(i);
        i += 1;
    }
    total
}

#[inline]
fn dot_f32_f32(x: &[f32], w: &[f32], use_avx2: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        return unsafe { dot_f32_f32_avx2(x, w) };
    }
    let _ = use_avx2;
    x.iter().zip(w.iter()).map(|(a, b)| a * b).sum()
}

/// Dot product with runtime AVX2/FMA dispatch (scalar `sum()` cannot be
/// vectorized by the compiler: float addition is not associative).
#[inline]
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    dot_f32_f32(a, b, has_avx2_fma())
}

/// `y = W x + bias` for a host-side row-major `w: [rows, cols]`.
/// Rows are spread over the Rayon pool once the product is large enough to
/// pay for the fork.
pub(crate) fn matvec_add(w: &[f32], bias: Option<&[f32]>, x: &[f32], rows: usize, cols: usize, y: &mut [f32]) {
    let use_avx2 = has_avx2_fma();
    let row = |r: usize| bias.map_or(0.0, |b| b[r]) + dot_f32_f32(&w[r * cols..(r + 1) * cols], &x[..cols], use_avx2);
    if rows * cols >= (1 << 19) {
        y[..rows].par_chunks_mut(64).enumerate().for_each(|(ci, ys)| {
            for (j, o) in ys.iter_mut().enumerate() {
                *o = row(ci * 64 + j);
            }
        });
    } else {
        for (r, o) in y[..rows].iter_mut().enumerate() {
            *o = row(r);
        }
    }
}

/// Serial `out_blk[rows, n] = x_blk[rows, k] @ W^T + bias` for one row block
/// small enough to stay in cache while every weight row streams past once.
pub(crate) fn gemm_block_serial(
    x_blk: &[f32],
    rows: usize,
    k: usize,
    w: &WRef<'_>,
    n: usize,
    bias: Option<&[f32]>,
    out_blk: &mut [f32],
    scratch: &mut [f32],
    use_avx2: bool,
) {
    for r in 0..n {
        let w_row = w.row(r, k, scratch);
        let b = bias.map_or(0.0, |bv| bv[r]);
        let mut mi = 0usize;
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            while mi + 8 <= rows {
                let s = unsafe { dot8_f32_avx2(x_blk.as_ptr().add(mi * k), k, w_row) };
                for (j, v) in s.iter().enumerate() {
                    out_blk[(mi + j) * n + r] = b + v;
                }
                mi += 8;
            }
        }
        while mi < rows {
            out_blk[mi * n + r] = b + dot_f32_f32(&x_blk[mi * k..(mi + 1) * k], w_row, use_avx2);
            mi += 1;
        }
    }
}

/// Row-block size: a multiple of 8 giving every thread several blocks.
pub(crate) fn gemm_block_rows(m: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    ((m / (threads * 4)).clamp(8, 48) + 7) & !7
}

/// Multi-threaded `y = x @ W^T + bias` for `x: [m, k]`, `w: [n, k]` (row-major).
///
/// The weight rows are split into chunks, one Rayon task each: a task widens
/// its chunk to `f32` if needed (a few hundred KB, stays in cache) and runs
/// the `gemm` crate's packed kernel on it, writing its own block of output
/// columns, without ever holding an `f32` copy of an `f16` matrix. Measured
/// against the previous row-dot kernel: Qwen3-ASR 2.15 -> 1.83 s, whisper-tiny
/// 0.27 -> 0.24 s (CPU, end to end).
pub(crate) fn gemm_cpu(
    x: &[f32],
    m: usize,
    k: usize,
    w: WRef<'_>,
    n: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    if m == 0 || n == 0 || k == 0 {
        return vec![0.0f32; m * n];
    }
    // Every element is written by exactly one task below (read_dst = false:
    // gemm stores the product without reading dst), so the buffer is not
    // zeroed first: at encoder sizes that memset was a serial pass of
    // several MB per layer.
    let mut out: Vec<f32> = Vec::with_capacity(m * n);
    let threads = rayon::current_num_threads().max(1);
    let chunk = n.div_ceil(threads * 2).clamp(16, 256);
    let out_ptr = SendPtr(out.spare_capacity_mut().as_mut_ptr().cast::<f32>());
    (0..n.div_ceil(chunk)).into_par_iter().for_each_init(
        || Vec::<f32>::new(),
        |scratch, ci| {
            let r0 = ci * chunk;
            let rows = chunk.min(n - r0);
            let wp: *const f32 = match &w {
                WRef::F32(w) => w[r0 * k..(r0 + rows) * k].as_ptr(),
                WRef::F16(w) => {
                    use half::slice::HalfFloatSliceExt;
                    scratch.resize(rows * k, 0.0);
                    w[r0 * k..(r0 + rows) * k].convert_to_f32_slice(scratch);
                    scratch.as_ptr()
                }
            };
            let out_ptr = out_ptr;
            // SAFETY: this task writes only columns r0..r0+rows of `out`
            // (row stride n), disjoint from every other task; `x` is m*k and
            // the weight chunk rows*k, read as its transpose via strides.
            unsafe {
                gemm::gemm(
                    m, rows, k,
                    out_ptr.0.add(r0), 1, n as isize, false,
                    x.as_ptr(), 1, k as isize,
                    wp, k as isize, 1,
                    0.0f32, 1.0f32,
                    false, false, false,
                    gemm::Parallelism::None,
                );
            }
        },
    );
    // SAFETY: the tasks above wrote all m * n elements.
    unsafe { out.set_len(m * n) };
    if let Some(b) = bias {
        out.par_chunks_mut(n).for_each(|row| row.iter_mut().zip(b).for_each(|(o, &bv)| *o += bv));
    }
    out
}

#[derive(Clone, Copy)]
pub(crate) struct SendPtr(pub(crate) *mut f32);
// SAFETY: tasks write disjoint elements through this pointer (see `gemm_cpu`).
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}
impl SendPtr {
    pub(crate) fn get(self) -> *mut f32 {
        self.0
    }
}

/// Host weight storage for [`FastLinear`], row-major `[out_dim, in_dim]`.
pub(crate) enum HostW {
    /// Half precision: half the memory and memory traffic. Used when every
    /// weight is exactly representable (F16 GGUFs: identical results) and for
    /// tensors stored quantized in the GGUF, whose 4-8 bit quantization error
    /// is orders of magnitude above f16 rounding (a 3B-parameter decoder
    /// dequantized to f32 would not fit in RAM otherwise). F16 GGUF tensors
    /// are read in place from the file mapping.
    F16(F16Data),
    /// Full precision, for F32 sources that f16 cannot represent exactly.
    F32(Vec<f32>),
    /// 4/5-bit block codes as stored in a Q4_0/Q4_1/Q4_K/Q5_0/Q5_1/Q5_K
    /// GGUF (~0.6-0.9 byte per weight). An LLM decoder step is bound by how
    /// fast the weights stream through memory, so this is 2-3x less traffic
    /// than f16.
    Q4(Q4Blocks),
    /// Q4_K on CPUs with AVX-512 VNNI.
    Q4K(Q4KStored),
    /// Q6_K codes (~0.82 byte per weight), see [`crate::quant_cpu`].
    Q6K(Q6KBlocks),
    /// Q8_0 bytes (~1.06 byte per weight), see [`crate::quant_cpu`].
    Q8(Q8Blocks),
    /// `host` for the CPU, and its bf16 copy for the products that [`crate::npu`] takes.
    Npu { host: Box<HostW>, half: std::sync::OnceLock<Vec<half::bf16>> },
}

impl HostW {
    /// This weight, ready for the NPU if there is one in use.
    fn offloaded(self) -> Self {
        match crate::npu::engine() {
            Some(_) => HostW::Npu { host: Box::new(self), half: Default::default() },
            None => self,
        }
    }

    /// Row `r` of this `[_, k]` weight, dequantized, appended to `out`.
    pub(crate) fn row_into(&self, r: usize, k: usize, out: &mut Vec<f32>) {
        let start = out.len();
        match self {
            HostW::Npu { host, .. } => host.row_into(r, k, out),
            HostW::F16(w) => out.extend(w[r * k..(r + 1) * k].iter().map(|v| v.to_f32())),
            HostW::F32(w) => out.extend_from_slice(&w[r * k..(r + 1) * k]),
            HostW::Q4(q) => {
                out.resize(start + k, 0.0);
                q.dequantize_into(r * k, &mut out[start..]);
            }
            HostW::Q4K(q) => q.row_into(r, k, out),
            HostW::Q6K(q) => {
                out.resize(start + k, 0.0);
                q.dequantize_into(r * k, &mut out[start..]);
            }
            HostW::Q8(q) => {
                out.resize(start + k, 0.0);
                q.dequantize_into(r * k, &mut out[start..]);
            }
        }
    }

    /// `x @ W^T + bias` for `x: [m, k]` and this `[n, k]` weight.
    pub(crate) fn matmul(&self, x: &[f32], m: usize, k: usize, n: usize, bias: Option<&[f32]>) -> Vec<f32> {
        match self {
            HostW::Npu { host, half } => crate::npu::engine()
                .and_then(|e| crate::npu::matmul(e, x, [m, k, n], host, half, bias))
                .unwrap_or_else(|| host.matmul(x, m, k, n, bias)),
            HostW::F16(w) => matmul_f32_f16_cpu(x, m, k, w, n, bias),
            HostW::F32(w) => matmul_f32_f32_cpu(x, m, k, w, n, bias),
            HostW::Q4(q) => matmul_f32_q4_cpu(x, m, k, q, n, bias),
            HostW::Q4K(q) => q.matmul(x, m, k, n, bias),
            HostW::Q6K(q) => crate::quant_cpu::matmul_f32_q6k_cpu(x, m, k, q, n, bias),
            HostW::Q8(q) => crate::quant_cpu::matmul_f32_q8_cpu(x, m, k, q, n, bias),
        }
    }

    /// Storage that skips the f32 round trip, or `None` to widen as usual:
    /// quantized tensors in the integer kernels' layout, F16 tensors as they
    /// are. A/B switches: `TRANSCRIBE_QUANT_EXACT` (alias
    /// `TRANSCRIBE_Q4_EXACT`) widens every quantized type (exact f32 path),
    /// `TRANSCRIBE_QUANT_WIDEN=q6_k,q8_0,attn.o.,...` only the listed types
    /// or tensors (name fragments containing a '.') to f16.
    /// `unmerged`: ignore LoRA pairs waiting on the tensor (the caller runs
    /// them as a [`HostLora`] side branch); otherwise such tensors return
    /// `None` and are read merged through `load_f32`.
    fn load_native(gguf: &GgufFile, name: &str, in_dim: usize, out_dim: usize, unmerged: bool) -> Result<Option<Self>, SessionError> {
        let t = gguf.tensor(name).ok_or_else(|| SessionError::Other(format!("missing tensor {name}")))?;
        if t.n_elements() != in_dim * out_dim {
            return Err(SessionError::Other(format!("{name}: len {} expected {out_dim}*{in_dim}", t.n_elements())));
        }
        if t.dtype == GgmlType::F16 {
            let h = if unmerged { gguf.load_f16_unmerged(name)? } else { gguf.load_f16(name)? };
            return Ok(h.map(HostW::F16));
        }
        static WIDEN: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        let widen = WIDEN.get_or_init(|| {
            if std::env::var_os("TRANSCRIBE_QUANT_EXACT").is_some() || std::env::var_os("TRANSCRIBE_Q4_EXACT").is_some() {
                return Some("all".into());
            }
            std::env::var("TRANSCRIBE_QUANT_WIDEN").ok().map(|s| s.to_ascii_lowercase())
        });
        // Entries are type names, or tensor-name fragments (any entry with a
        // '.'), to bisect which weights an integer kernel perturbs.
        let listed = |w: &str| {
            w == "all"
                || w.split(',').map(str::trim).any(|x| x == t.dtype.name() || (x.contains('.') && name.contains(x)))
        };
        if widen.as_deref().is_some_and(listed) || in_dim % 32 != 0 || matches!(t.dtype, GgmlType::F32 | GgmlType::Bf16) {
            return Ok(None);
        }
        // Q6_K/Q8_0 have no scalar kernels: without AVX2 they widen to f16.
        let avx2 = has_avx2_fma();
        let q = if unmerged { gguf.load_quant_unmerged(name)? } else { gguf.load_quant(name)? };
        Ok(match q {
            Some(QuantBlocks::Q4(q)) if t.dtype == GgmlType::Q4K && in_dim % 256 == 0 && has_avx512_vnni() => {
                let stored = Q4KStored::new(gguf.tensor_bytes(name)?, q);
                gguf.release(name);
                Some(HostW::Q4K(stored))
            }
            Some(QuantBlocks::Q4(q)) => Some(HostW::Q4(q)),
            Some(QuantBlocks::Q6K(q)) if avx2 && in_dim % 256 == 0 => Some(HostW::Q6K(q)),
            Some(QuantBlocks::Q8(q)) if avx2 => Some(HostW::Q8(q)),
            _ => None,
        })
    }
}

/// Host `[rows, dim]` lookup table (token embeddings) kept in the GGUF's own
/// precision: quantized tables stay in their block layout (~0.8 byte per
/// value for Q6_K instead of 2), the rest is stored as f16.
pub(crate) struct EmbeddingTable {
    w: HostW,
    dim: usize,
}

impl EmbeddingTable {
    pub(crate) fn load(gguf: &GgufFile, name: &str, dim: usize, rows: usize) -> Result<Self, SessionError> {
        let w = match HostW::load_native(gguf, name, dim, rows, false)? {
            Some(w) => w,
            None => HostW::F16(gguf.load_f32(name)?.iter().map(|&v| f16::from_f32(v)).collect::<Vec<_>>().into()),
        };
        Ok(Self { w, dim })
    }

    /// Row `r`, appended to `out`.
    pub(crate) fn row_into(&self, r: usize, out: &mut Vec<f32>) {
        self.w.row_into(r, self.dim, out);
    }
}

/// Cloning is O(1) on every variant (shared weights), like a tensor handle.
#[derive(Clone)]
pub(crate) enum FastLinear<B: Backend> {
    Cpu {
        w: Arc<HostW>,
        bias: Option<Arc<[f32]>>,
        in_dim: usize,
        out_dim: usize,
        /// LoRA adapters kept beside a quantized/half weight instead of
        /// merged into it (the integer kernels keep running on `w`).
        lora: Option<Arc<HostLora>>,
        /// Trainable branch (CPU autodiff backend, QLoRA): the weight stays
        /// frozen in its host storage.
        train: Option<LoraBranch<B>>,
    },
    Device {
        w_t: Tensor<B, 2>,
        bias: Option<Tensor<B, 1>>,
        /// Low-rank branch added to the output (LoRA training only; adapters
        /// used for inference are merged into the weights at load).
        lora: Option<LoraBranch<B>>,
    },
    /// Packed-F16 weights on GPU (`[in_dim, out_dim.div_ceil(2)]` pairs of f16
    /// in `i32` words), unpacked on the fly via standard WGSL `unpack2x16float`.
    /// Halves VRAM/GTT footprint and weight bandwidth vs `Device` F32.
    DeviceF16 {
        w_t_f16: forja::Tensor,
        device: B::Device,
        in_dim: usize,
        out_dim: usize,
        bias: Option<Tensor<B, 1>>,
        lora: Option<LoraBranch<B>>,
    },
}

/// LM head plus token embedding without a second widened copy of the vocab
/// table: the head is a [`FastLinear`] (integer kernels on the host); the
/// embedding reads the head's rows when they are tied, an [`EmbeddingTable`]
/// in the GGUF's precision when not, and an f32 table only for device heads.
pub(crate) struct LmEmbed<B: Backend> {
    pub(crate) head: FastLinear<B>,
    table: Option<Arc<EmbeddingTable>>,
    dev_table: Option<Tensor<B, 2>>,
    dim: usize,
    vocab: usize,
}

impl<B: Backend> LmEmbed<B> {
    /// `embd` is the `[vocab, dim]` embedding; `head` the untied output
    /// weight, if any.
    pub(crate) fn load(gguf: &GgufFile, embd: &str, head: Option<&str>, dim: usize, vocab: usize, device: &B::Device) -> Result<Self, SessionError> {
        let lm = FastLinear::load(gguf, head.unwrap_or(embd), None, dim, vocab, device)?;
        let (table, dev_table) = match (lm.is_host(), head.is_some()) {
            (true, false) => (None, None),
            (true, true) => (Some(Arc::new(EmbeddingTable::load(gguf, embd, dim, vocab)?)), None),
            (false, _) => (None, Some(Tensor::from_data(TensorData::new(gguf.load_f32(embd)?, [vocab, dim]), device))),
        };
        Ok(Self { head: lm, table, dev_table, dim, vocab })
    }

    /// Embeddings of `ids` (clamped to the vocabulary), `[ids.len(), dim]`.
    pub(crate) fn embed(&self, ids: &[i32], device: &B::Device) -> Tensor<B, 2> {
        let clamp = |id: i32| (id.max(0) as usize).min(self.vocab - 1);
        if let Some(t) = &self.dev_table {
            let idx: Vec<i64> = ids.iter().map(|&id| clamp(id) as i64).collect();
            return t.clone().select(0, Tensor::<B, 1, Int>::from_data(TensorData::new(idx, [ids.len()]), device));
        }
        let mut rows = Vec::with_capacity(ids.len() * self.dim);
        for &id in ids {
            match &self.table {
                Some(t) => t.row_into(clamp(id), &mut rows),
                None => {
                    self.head.host_row(clamp(id), &mut rows);
                }
            }
        }
        Tensor::from_data(TensorData::new(rows, [ids.len(), self.dim]), device)
    }

    /// Logits `[m, vocab]` of hidden states `h: [m, dim]`.
    pub(crate) fn logits(&self, h: Tensor<B, 2>) -> Tensor<B, 2> {
        self.head.forward(h)
    }
}

impl FastLinear<Cpu> {
    /// The same weight (shared, not copied) as a frozen linear of the CPU
    /// autodiff backend, for LoRA training on a loaded model.
    pub(crate) fn to_autodiff(&self) -> FastLinear<crate::qlora::Ad> {
        match self {
            Self::Cpu { w, bias, in_dim, out_dim, lora, .. } => FastLinear::Cpu {
                w: w.clone(),
                bias: bias.clone(),
                in_dim: *in_dim,
                out_dim: *out_dim,
                lora: lora.clone(),
                train: None,
            },
            _ => unreachable!("CPU-backend linears are host linears"),
        }
    }
}

impl LmEmbed<Cpu> {
    /// See [`FastLinear::to_autodiff`].
    pub(crate) fn to_autodiff(&self) -> LmEmbed<crate::qlora::Ad> {
        LmEmbed { head: self.head.to_autodiff(), table: self.table.clone(), dev_table: None, dim: self.dim, vocab: self.vocab }
    }
}

/// `x.lin(&w)`: [`FastLinear::forward_nd`] in method-chain position, the
/// drop-in for `x.mm(w_t.clone())` over a pre-transposed weight.
pub(crate) trait LinExt<B: Backend> {
    fn lin(self, w: &FastLinear<B>) -> Self;
}

impl<B: Backend, const D: usize> LinExt<B> for Tensor<B, D> {
    #[inline]
    fn lin(self, w: &FastLinear<B>) -> Self {
        w.forward_nd(self)
    }
}

/// `x.lin_bias(&w, &b)`: [`FastLinear::forward_bias`] in method-chain position.
pub(crate) trait LinBiasExt<B: Backend> {
    fn lin_bias(self, w: &FastLinear<B>, b: &Tensor<B, 1>) -> Self;
}

impl<B: Backend> LinBiasExt<B> for Tensor<B, 2> {
    #[inline]
    fn lin_bias(self, w: &FastLinear<B>, b: &Tensor<B, 1>) -> Self {
        w.forward_bias(self, Some(b))
    }
}

/// Inference-time LoRA beside a host weight: `y += (x @ a^T) @ b^T` with
/// `a: [rank, in]` and `b: [out, rank]` (scale and strength folded into `b`).
/// Several adapters on one weight stack into one pair of summed rank.
pub(crate) struct HostLora {
    a: Vec<f32>,
    b: Vec<f32>,
    rank: usize,
}

impl HostLora {
    /// The pairs waiting on `name` (see `GgufFile::apply_lora_unmerged`).
    fn from_pending(gguf: &GgufFile, name: &str, in_dim: usize, out_dim: usize) -> Result<Option<Self>, SessionError> {
        let pending = gguf.lora_pending(name);
        if pending.is_empty() {
            return Ok(None);
        }
        let rank: usize = pending.iter().map(|(p, _)| p.rank).sum();
        let (mut a, mut b) = (Vec::with_capacity(rank * in_dim), vec![0.0f32; out_dim * rank]);
        let mut r0 = 0;
        for (p, strength) in pending {
            if (p.in_dim, p.out_dim) != (in_dim, out_dim) {
                return Err(SessionError::Other(format!("{name}: adapter is [{} x {}], the weight [{out_dim} x {in_dim}]", p.out_dim, p.in_dim)));
            }
            a.extend_from_slice(&p.a);
            let s = p.scale() * strength;
            for o in 0..out_dim {
                for j in 0..p.rank {
                    b[o * rank + r0 + j] = p.b[o * p.rank + j] * s;
                }
            }
            r0 += p.rank;
        }
        Ok(Some(HostLora { a, b, rank }))
    }

    /// `y[m, out] += (x[m, in] @ a^T) @ b^T`.
    fn add_into(&self, x: &[f32], m: usize, in_dim: usize, out_dim: usize, y: &mut [f32]) {
        let low = matmul_f32_f32_cpu(x, m, in_dim, &self.a, self.rank, None);
        let d = matmul_f32_f32_cpu(&low, m, self.rank, &self.b, out_dim, None);
        y.iter_mut().zip(&d).for_each(|(y, d)| *y += d);
    }

    /// Row `r` of `b @ a` added to `row` (a tied embedding lookup).
    fn add_row(&self, r: usize, row: &mut [f32]) {
        let in_dim = row.len();
        for j in 0..self.rank {
            let c = self.b[r * self.rank + j];
            if c != 0.0 {
                row.iter_mut().zip(&self.a[j * in_dim..(j + 1) * in_dim]).for_each(|(o, a)| *o += c * a);
            }
        }
    }
}

/// `y += scale * (x @ a_t) @ b_t` with `a_t: [in, rank]`, `b_t: [rank, out]`.
#[derive(Clone)]
pub(crate) struct LoraBranch<B: Backend> {
    pub(crate) a_t: Tensor<B, 2>,
    pub(crate) b_t: Tensor<B, 2>,
    pub(crate) scale: f32,
}

impl<B: Backend> FastLinear<B> {
    /// Build from row-major `[out_dim, in_dim]` weight slice and optional bias.
    pub(crate) fn from_row_major(
        w: &[f32],
        bias: Option<Vec<f32>>,
        in_dim: usize,
        out_dim: usize,
        device: &B::Device,
    ) -> Self {
        Self::from_row_major_with(w, bias, in_dim, out_dim, device, false)
    }

    /// As [`Self::from_row_major`]; `quantized_source` allows half-precision
    /// host storage even when it is not exact (see [`HostW::F16`]).
    pub(crate) fn from_row_major_with(
        w: &[f32],
        bias: Option<Vec<f32>>,
        in_dim: usize,
        out_dim: usize,
        device: &B::Device,
        quantized_source: bool,
    ) -> Self {
        if is_host_backend::<B>() {
            let half = quantized_source || w.par_iter().all(|&v| f16::from_f32(v).to_f32() == v);
            let w = if half {
                HostW::F16(w.par_iter().map(|&v| f16::from_f32(v)).collect::<Vec<_>>().into())
            } else {
                HostW::F32(w.to_vec())
            };
            Self::Cpu {
                w: Arc::new(w.offloaded()),
                bias: bias.map(Arc::from),
                in_dim,
                out_dim,
                lora: None,
                train: None,
            }
        } else if is_gpu_backend::<B>()
            && crate::gpu::use_f16_weights()
            && (quantized_source || w.par_iter().all(|&v| f16::from_f32(v).to_f32() == v))
        {
            let packed = crate::gpu::pack_f16_rhs(w, out_dim, in_dim);
            let w_t_f16 = forja::Tensor::from_i32(packed, &[in_dim, out_dim.div_ceil(2)], &B::open(device));
            let bias = bias.map(|b| Tensor::from_data(TensorData::new(b, [out_dim]), device));
            Self::DeviceF16 { w_t_f16, device: device.clone(), in_dim, out_dim, bias, lora: None }
        } else {
            let w_t = crate::tensor_from_row_major_t(w, out_dim, in_dim, device);
            let bias = bias.map(|b| Tensor::from_data(TensorData::new(b, [out_dim]), device));
            Self::Device { w_t, bias, lora: None }
        }
    }

    /// `(in_dim, out_dim)`.
    pub(crate) fn dims(&self) -> (usize, usize) {
        match self {
            Self::Cpu { in_dim, out_dim, .. } | Self::DeviceF16 { in_dim, out_dim, .. } => (*in_dim, *out_dim),
            Self::Device { w_t, .. } => {
                let [i, o] = w_t.dims();
                (i, o)
            }
        }
    }

    /// Whether the weight lives in host memory (see [`Self::host_row`]).
    pub(crate) fn is_host(&self) -> bool {
        matches!(self, Self::Cpu { .. })
    }

    /// Weight row `r` (`in_dim` values) appended to `out`, for an embedding
    /// lookup tied to this linear: no table of its own. Returns `false`
    /// (nothing appended) for device storage.
    pub(crate) fn host_row(&self, r: usize, out: &mut Vec<f32>) -> bool {
        match self {
            Self::Cpu { w, in_dim, lora, .. } => {
                let start = out.len();
                w.row_into(r, *in_dim, out);
                if let Some(l) = lora {
                    l.add_row(r, &mut out[start..]);
                }
                true
            }
            _ => false,
        }
    }

    /// Attach (or replace) the low-rank branch. Device storage only: the
    /// host kernels have no such branch.
    pub(crate) fn set_lora(&mut self, branch: LoraBranch<B>) {
        match self {
            Self::Device { lora, .. } | Self::DeviceF16 { lora, .. } => *lora = Some(branch),
            Self::Cpu { train, .. } => *train = Some(branch),
        }
    }

    /// Load a linear weight (and optional bias) directly from a GGUF file.
    pub(crate) fn load(
        gguf: &GgufFile,
        w_name: &str,
        b_name: Option<&str>,
        in_dim: usize,
        out_dim: usize,
        device: &B::Device,
    ) -> Result<Self, SessionError> {
        // ggml order: a linear weight is [in_dim, out_dim]; same element
        // count with the axes swapped would load silently transposed.
        if let Some(t) = gguf.tensor(w_name) {
            if t.dims.len() == 2 && t.dims[..] != [in_dim, out_dim] {
                return Err(SessionError::Other(format!("{w_name}: dims {:?} expected [{in_dim}, {out_dim}]", t.dims)));
            }
        }
        let bias = match b_name {
            Some(bn) => {
                let b = gguf.load_f32(bn)?;
                if b.len() != out_dim {
                    return Err(SessionError::Other(format!(
                        "{bn}: len {} expected {out_dim}",
                        b.len()
                    )));
                }
                Some(b)
            }
            None => None,
        };
        // CPU: quantized weights stay in their integer-kernel layout (the
        // exact toggle aside: the integer kernels perturb embeddings by a few
        // percent, which only matters on degenerate input such as digital
        // silence), F16 weights load without an f32 detour.
        if is_host_backend::<B>() {
            if let Some(w) = HostW::load_native(gguf, w_name, in_dim, out_dim, true)? {
                let lora = HostLora::from_pending(gguf, w_name, in_dim, out_dim)?.map(Arc::new);
                return Ok(Self::Cpu { w: Arc::new(w.offloaded()), bias: bias.map(Arc::from), in_dim, out_dim, lora, train: None });
            }
        }
        let w = gguf.load_f32(w_name)?;
        if w.len() != out_dim * in_dim {
            return Err(SessionError::Other(format!(
                "{w_name}: len {} expected {out_dim}*{in_dim}",
                w.len()
            )));
        }
        let quantized = gguf.tensor(w_name).is_some_and(|t| {
            !matches!(t.dtype, GgmlType::F32 | GgmlType::F16)
        }) && w.par_iter().all(|&v| v.abs() <= 65504.0);
        Ok(Self::from_row_major_with(&w, bias, in_dim, out_dim, device, quantized))
    }

    /// [`Self::forward`] over the last axis of any rank: `[.., in_dim]` ->
    /// `[.., out_dim]`.
    pub(crate) fn forward_nd<const D: usize>(&self, x: Tensor<B, D>) -> Tensor<B, D> {
        let mut dims = x.dims();
        let k = dims[D - 1];
        let m = dims.iter().product::<usize>() / k.max(1);
        let y = self.forward(x.reshape([m, k]));
        dims[D - 1] = self.dims().1;
        y.reshape(dims)
    }

    /// [`Self::forward`] on host rows: `x` is `[m, in_dim]` row-major, the
    /// result `[m, out_dim]`. Skips the tensor round trip of a decoder step.
    pub(crate) fn forward_host(&self, x: &[f32], m: usize) -> Vec<f32> {
        match self {
            Self::Cpu { w, bias, in_dim, out_dim, lora, .. } => {
                debug_assert_eq!(x.len(), m * in_dim);
                let mut y = w.matmul(x, m, *in_dim, *out_dim, bias.as_deref());
                if let Some(l) = lora {
                    l.add_into(x, m, *in_dim, *out_dim, &mut y);
                }
                y
            }
            Self::Device { w_t, .. } => {
                let k = x.len() / m;
                let xt = Tensor::from_data(TensorData::new(x.to_vec(), [m, k]), &w_t.device());
                crate::host_vec(&self.forward(xt))
            }
            Self::DeviceF16 { device, .. } => {
                let k = x.len() / m;
                let xt = Tensor::from_data(TensorData::new(x.to_vec(), [m, k]), device);
                crate::host_vec(&self.forward(xt))
            }
        }
    }

    /// `forward(x) + bias` with a bias held outside the linear. On the CPU
    /// with f16/f32 weights the kernels add it as they store each output
    /// (`b + dot`, the same sum), saving a serial pass over the result.
    pub(crate) fn forward_bias(&self, x: Tensor<B, 2>, bias: Option<&Tensor<B, 1>>) -> Tensor<B, 2> {
        let Some(extra) = bias else { return self.forward(x) };
        if let Self::Cpu { w, bias: None, out_dim, lora: None, .. } = self {
            if is_cpu_backend::<B>() && matches!(**w, HostW::F16(_) | HostW::F32(_)) {
                let [m, k] = x.dims();
                let device = x.device();
                let b = crate::host_vec(extra);
                let y = with_host_slice(&x, |xs| w.matmul(xs, m, k, *out_dim, Some(&b)));
                return Tensor::from_data(TensorData::new(y, [m, *out_dim]), &device);
            }
        }
        match self {
            Self::Device { w_t, bias: None, lora: None } if is_gpu_backend::<B>() => crate::gpu::matmul_bias(x, w_t, extra),
            Self::DeviceF16 { w_t_f16, out_dim, bias: None, lora: None, .. } => crate::gpu::matmul_f16(x, w_t_f16, *out_dim, Some(extra)),
            _ => self.forward(x) + extra.clone().unsqueeze::<2>(),
        }
    }

    /// Forward `x: [m, in_dim]` -> `[m, out_dim]`.
    pub(crate) fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        match self {
            Self::Cpu { w, bias, in_dim, out_dim, lora, train } if is_ad_cpu_backend::<B>() => {
                debug_assert!(lora.is_none(), "unmerged inference adapters are not part of a training graph");
                let any: Box<dyn Any> = Box::new(x);
                let x = *any.downcast::<Tensor<crate::qlora::Ad, 2>>().expect("autodiff CPU tensor");
                let y = crate::qlora::frozen_linear(x.clone(), w, bias.as_deref(), *in_dim, *out_dim);
                let y: Box<dyn Any> = Box::new(y);
                let y = *y.downcast::<Tensor<B, 2>>().expect("same backend");
                match train {
                    Some(l) => {
                        let x: Box<dyn Any> = Box::new(x);
                        let x = *x.downcast::<Tensor<B, 2>>().expect("same backend");
                        y + x.matmul(l.a_t.clone()).matmul(l.b_t.clone()) * l.scale
                    }
                    None => y,
                }
            }
            Self::Cpu { w, bias, in_dim, out_dim, lora, .. } => {
                let [m, k] = x.dims();
                debug_assert_eq!(k, *in_dim);
                let device = x.device();
                let y = with_host_slice(&x, |xs| {
                    let mut y = w.matmul(xs, m, k, *out_dim, bias.as_deref());
                    if let Some(l) = lora {
                        l.add_into(xs, m, k, *out_dim, &mut y);
                    }
                    y
                });
                Tensor::from_data(TensorData::new(y, [m, *out_dim]), &device)
            }
            Self::Device { w_t, bias: Some(b), lora: None } if is_gpu_backend::<B>() => crate::gpu::matmul_bias(x, w_t, b),
            Self::DeviceF16 { w_t_f16, out_dim, bias, lora: None, .. } => crate::gpu::matmul_f16(x, w_t_f16, *out_dim, bias.as_ref()),
            Self::Device { w_t, bias, lora } => {
                let y = match lora {
                    Some(l) => {
                        let low = crate::fast_ops::matmul(crate::fast_ops::matmul(x.clone(), l.a_t.clone()), l.b_t.clone());
                        crate::fast_ops::matmul(x, w_t.clone()) + low * l.scale
                    }
                    None => crate::fast_ops::matmul(x, w_t.clone()),
                };
                match bias {
                    Some(b) => y + b.clone().unsqueeze_dim::<2>(0),
                    None => y,
                }
            }
            Self::DeviceF16 { w_t_f16, out_dim, bias, lora, .. } => {
                let y = match lora {
                    Some(l) => {
                        let low = crate::fast_ops::matmul(crate::fast_ops::matmul(x.clone(), l.a_t.clone()), l.b_t.clone());
                        crate::gpu::matmul_f16(x, w_t_f16, *out_dim, None) + low * l.scale
                    }
                    None => unreachable!("handled above"),
                };
                match bias {
                    Some(b) => y + b.clone().unsqueeze_dim::<2>(0),
                    None => y,
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An adapter on a half-precision weight runs as a side branch beside
    /// the native storage and matches the merged weight (`load_f32`).
    #[test]
    fn unmerged_lora_matches_merged_weight() {
        use transcribe_core::backend::Cpu;
        use transcribe_core::gguf::{GgufWriter, MetaValue};
        use transcribe_core::lora::{LoraAdapter, LoraPair};
        let (out_dim, in_dim, m) = (48usize, 64usize, 5usize);
        let mut seed = 7u32;
        let mut rnd = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
                })
                .collect()
        };
        let w: Vec<f32> = rnd(out_dim * in_dim);
        let bytes: Vec<u8> = w.iter().flat_map(|&v| f16::from_f32(v).to_le_bytes()).collect();
        let dir = std::env::temp_dir().join(format!("lora-unmerged-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut g = GgufWriter::new();
        g.meta("general.architecture", MetaValue::String("test".into()));
        g.tensor("lin.weight", &[in_dim, out_dim], GgmlType::F16, bytes);
        g.write(&dir.join("m.gguf")).unwrap();
        let mut ad = LoraAdapter::default();
        for (name, rank) in [("lin.weight", 4usize)] {
            ad.pairs.insert(name.into(), LoraPair { rank, in_dim, out_dim, a: rnd(rank * in_dim), b: rnd(out_dim * rank), alpha: 8.0 });
        }
        let mut gf = GgufFile::open(&dir.join("m.gguf")).unwrap();
        // Two adapters on one weight stack into one branch.
        gf.apply_lora_unmerged(&ad, 1.0).unwrap();
        gf.apply_lora_unmerged(&ad, -0.5).unwrap();
        let merged = gf.load_f32("lin.weight").unwrap();
        let dev = Default::default();
        let lin = FastLinear::<Cpu>::load(&gf, "lin.weight", None, in_dim, out_dim, &dev).unwrap();
        assert!(matches!(&lin, FastLinear::Cpu { w, lora: Some(_), .. } if matches!(**w, HostW::F16(_))), "native storage + branch");
        let x = rnd(m * in_dim);
        let want = matmul_f32_f32_cpu(&x, m, in_dim, &merged, out_dim, None);
        let got = lin.forward_host(&x, m);
        let t = crate::host_vec(&lin.forward(Tensor::from_data(TensorData::new(x.clone(), [m, in_dim]), &dev)));
        for (a, b) in want.iter().zip(got.iter().chain(&t).cycle()) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
        assert_eq!(got, t);
        let mut row = Vec::new();
        assert!(lin.host_row(3, &mut row));
        for (a, b) in row.iter().zip(&merged[3 * in_dim..4 * in_dim]) {
            assert!((a - b).abs() < 1e-5);
        }
        // Without the unmerged path the same file reads merged everywhere.
        assert!(gf.load_f16("lin.weight").unwrap().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn storage_is_f16_only_when_exact() {
        let dev = Default::default();
        let exact = [0.5f32, -1.25, 3.0, 0.0, 2.0, -0.75];
        let inexact = [0.1f32, -1.25, 3.0, 0.0, 2.0, -0.75];
        let a = FastLinear::<Cpu>::from_row_major(&exact, None, 3, 2, &dev);
        let b = FastLinear::<Cpu>::from_row_major(&inexact, None, 3, 2, &dev);
        assert!(matches!(&a, FastLinear::Cpu { w, .. } if matches!(**w, HostW::F16(_))));
        assert!(matches!(&b, FastLinear::Cpu { w, .. } if matches!(**w, HostW::F32(_))));
        // Full-precision path: y = x @ W^T as computed in f32.
        let x = Tensor::<Cpu, 2>::from_data(TensorData::new(vec![1.0f32, 2.0, 3.0], [1, 3]), &dev);
        let y: Vec<f32> = b.forward(x).into_data().into_vec().unwrap();
        let want = [0.1f32 - 2.5 + 9.0, 4.0 - 2.25];
        assert!((y[0] - want[0]).abs() < 1e-6 && (y[1] - want[1]).abs() < 1e-6, "{y:?}");
    }

    #[test]
    fn packed_gemm_matches_naive() {
        let (m, k, n) = (37usize, 96usize, 700usize);
        let w: Vec<f32> = (0..n * k).map(|i| ((i * 37 % 64) as f32 - 32.0) / 64.0).collect();
        let w16: Vec<f16> = w.iter().map(|&v| f16::from_f32(v)).collect();
        let b: Vec<f32> = (0..n).map(|i| i as f32 * 0.01).collect();
        let x: Vec<f32> = (0..m * k).map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.01).collect();
        let mut want = vec![0.0f32; m * n];
        for i in 0..m {
            for r in 0..n {
                want[i * n + r] = b[r] + (0..k).map(|c| x[i * k + c] * w[r * k + c]).sum::<f32>();
            }
        }
        for got in [
            gemm_cpu(&x, m, k, WRef::F32(&w), n, Some(&b)),
            gemm_cpu(&x, m, k, WRef::F16(&w16), n, Some(&b)),
        ] {
            let d = got.iter().zip(&want).map(|(p, q)| (p - q).abs()).fold(0.0, f32::max);
            assert!(d < 1e-3, "max diff {d}");
        }
    }

    /// Q4_K layout (integer block scales): the superblock kernel, where the
    /// CPU has it, and the per-block kernel otherwise.
    #[test]
    fn q4k_path_matches_dequantized_weights() {
        let (k, n) = (512usize, 37usize);
        let nb = n * k / 32;
        let k_d: Vec<f32> = (0..nb / 8).map(|i| 0.002 + (i % 5) as f32 * 0.0007).collect();
        let k_sc: Vec<u8> = (0..nb).map(|i| (i * 11 % 64) as u8).collect();
        let k_dmin: Vec<f32> = (0..nb / 8).map(|i| 0.001 + (i % 3) as f32 * 0.0004).collect();
        let k_m: Vec<u8> = (0..nb).map(|i| (i * 7 % 64) as u8).collect();
        let q = Q4Blocks {
            codes: (0..nb * 16).map(|i| (i * 37 % 251) as u8).collect(),
            scale: (0..nb).map(|b| k_d[b / 8] * k_sc[b] as f32).collect(),
            offset: (0..nb).map(|b| k_dmin[b / 8] * k_m[b] as f32).collect(),
            k_d,
            k_sc,
            k_dmin,
            k_m,
            hi: Vec::new(),
        };
        let mut w = vec![0.0f32; n * k];
        q.dequantize_into(0, &mut w);
        let b: Vec<f32> = (0..n).map(|i| i as f32 * 0.01).collect();
        for m in [1usize, 2, 6, 7, 8, 13, 40, 49] {
            let x: Vec<f32> = (0..m * k).map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.05).collect();
            let want = matmul_f32_f32_cpu(&x, m, k, &w, n, Some(&b));
            let got = matmul_f32_q4_cpu(&x, m, k, &q, n, Some(&b));
            let d = got.iter().zip(&want).map(|(p, q)| (p - q).abs()).fold(0.0, f32::max);
            let peak = want.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            assert!(d < 0.01 * peak, "m={m} max diff {d} (peak {peak})");
        }
    }

    /// Q4_K read as the GGUF stores it, on both sides of the row counts where the kernel changes.
    #[test]
    fn stored_q4k_matches_dequantized_weights() {
        if !has_avx512_vnni() {
            return;
        }
        for (k, n) in [(512usize, 37usize), (256, 5)] {
            let mut bytes: Vec<u8> = (0..n * k / 256 * 144).map(|i| (i * 37 % 251) as u8).collect();
            for (i, b) in bytes.chunks_exact_mut(144).enumerate() {
                b[..2].copy_from_slice(&f16::from_f32(0.002 + (i % 5) as f32 * 0.0007).to_le_bytes());
                b[2..4].copy_from_slice(&f16::from_f32(0.001 + (i % 3) as f32 * 0.0004).to_le_bytes());
            }
            let blocks = transcribe_core::gguf::q4_blocks_from_bytes(GgmlType::Q4K, &bytes).unwrap();
            let mut w = vec![0.0f32; n * k];
            blocks.dequantize_into(0, &mut w);
            let q = Q4KStored::new(&bytes, blocks.clone());
            let mut rows = Vec::new();
            (0..n).for_each(|r| q.row_into(r, k, &mut rows));
            assert_eq!(rows, w);
            let b: Vec<f32> = (0..n).map(|i| i as f32 * 0.01).collect();
            for m in [1usize, 2, 7, 8, 13, 49] {
                let x: Vec<f32> = (0..m * k).map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.05).collect();
                let want = matmul_f32_f32_cpu(&x, m, k, &w, n, Some(&b));
                let got = q.matmul(&x, m, k, n, Some(&b));
                let other = matmul_f32_q4_cpu(&x, m, k, &blocks, n, Some(&b));
                assert_eq!(got.len(), m * n);
                for (i, ((got, want), other)) in got.iter().zip(&want).zip(&other).enumerate() {
                    // Activations up to 0.7 rounded to 1/127 of that: half a step per weight at most.
                    let most = w[i % n * k..][..k].iter().map(|w| w.abs()).sum::<f32>() * 0.7 / 254.0;
                    assert!((got - want).abs() <= most * 1.01, "{k}x{n} m={m} at {i}: {got} against {want}");
                    // Both kernels round alike: the rest is f32 noise.
                    assert!((got - other).abs() <= most * 1e-3, "{k}x{n} m={m} at {i}: {got} against {other}");
                }
            }
        }
    }

    #[test]
    fn q4_path_matches_dequantized_weights() {
        let (k, n) = (96usize, 70usize); // 3 blocks per row: exercises the odd-block tail
        let nb = n * k / 32;
        let q = Q4Blocks {
            codes: (0..nb * 16).map(|i| (i * 37 % 251) as u8).collect(),
            scale: (0..nb).map(|i| 0.01 + (i % 7) as f32 * 0.003).collect(),
            offset: (0..nb).map(|i| (i % 5) as f32 * 0.02 - 0.03).collect(),
            ..Default::default()
        };
        let mut w = vec![0.0f32; n * k];
        q.dequantize_into(0, &mut w);
        let b: Vec<f32> = (0..n).map(|i| i as f32 * 0.01).collect();
        for m in [1usize, 3, 5, 40, 51] {
            let x: Vec<f32> = (0..m * k).map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.05).collect();
            let want = matmul_f32_f32_cpu(&x, m, k, &w, n, Some(&b));
            let got = matmul_f32_q4_cpu(&x, m, k, &q, n, Some(&b));
            let d = got.iter().zip(&want).map(|(p, q)| (p - q).abs()).fold(0.0, f32::max);
            // 8-bit activations: ~0.4% of each term, averaged over k.
            let peak = want.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            assert!(d < 0.01 * peak, "m={m} max diff {d} (peak {peak})");
        }
    }

    /// `matmul_f32_q4_cpu` against an f32 product over the dequantized
    /// weights, for every row count in `ms` (8-bit activations: ~0.4% of
    /// each term, averaged over k).
    fn check_q4(q: &Q4Blocks, k: usize, n: usize, ms: &[usize]) {
        let mut w = vec![0.0f32; n * k];
        q.dequantize_into(0, &mut w);
        let b: Vec<f32> = (0..n).map(|i| i as f32 * 0.01).collect();
        for &m in ms {
            let x: Vec<f32> = (0..m * k).map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.05).collect();
            let want = matmul_f32_f32_cpu(&x, m, k, &w, n, Some(&b));
            let got = matmul_f32_q4_cpu(&x, m, k, q, n, Some(&b));
            let d = got.iter().zip(&want).map(|(p, q)| (p - q).abs()).fold(0.0, f32::max);
            let peak = want.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            assert!(d < 0.01 * peak, "m={m} max diff {d} (peak {peak})");
        }
    }

    /// 5-bit codes: the fifth-bit planes reach every kernel (Q5_K: AVX2
    /// superblock and VNNI band; Q5_0/Q5_1: per-block AVX2 and AVX-512 with an
    /// odd block count).
    #[test]
    fn q5_paths_match_dequantized_weights() {
        let planes = |nb: usize| -> Vec<u32> { (0..nb as u32).map(|i| i.wrapping_mul(2654435761) ^ 0x5A5A_0F0F).collect() };
        let (k, n) = (512usize, 37usize);
        let nb = n * k / 32;
        let k_d: Vec<f32> = (0..nb / 8).map(|i| 0.002 + (i % 5) as f32 * 0.0007).collect();
        let k_sc: Vec<u8> = (0..nb).map(|i| (i * 11 % 64) as u8).collect();
        let k_dmin: Vec<f32> = (0..nb / 8).map(|i| 0.001 + (i % 3) as f32 * 0.0004).collect();
        let k_m: Vec<u8> = (0..nb).map(|i| (i * 7 % 64) as u8).collect();
        let q5k = Q4Blocks {
            codes: (0..nb * 16).map(|i| (i * 37 % 251) as u8).collect(),
            scale: (0..nb).map(|b| k_d[b / 8] * k_sc[b] as f32).collect(),
            offset: (0..nb).map(|b| k_dmin[b / 8] * k_m[b] as f32).collect(),
            k_d,
            k_sc,
            k_dmin,
            k_m,
            hi: planes(nb),
        };
        check_q4(&q5k, k, n, &[1, 2, 3, 6, 7, 8, 13, 40, 49]);
        let (k, n) = (96usize, 70usize);
        let nb = n * k / 32;
        let q5 = Q4Blocks {
            codes: (0..nb * 16).map(|i| (i * 37 % 251) as u8).collect(),
            scale: (0..nb).map(|i| 0.01 + (i % 7) as f32 * 0.003).collect(),
            offset: (0..nb).map(|i| (i % 5) as f32 * 0.02 - 0.03).collect(),
            hi: planes(nb),
            ..Default::default()
        };
        check_q4(&q5, k, n, &[1, 3, 5, 40, 51]);
    }

    #[test]
    fn f32_and_f16_paths_agree_on_exact_weights() {
        let (k, n) = (40usize, 70usize);
        let w: Vec<f32> = (0..n * k).map(|i| ((i * 37 % 64) as f32 - 32.0) / 16.0).collect();
        let w16: Vec<f16> = w.iter().map(|&v| f16::from_f32(v)).collect();
        for m in [1usize, 5, 40] {
            let x: Vec<f32> = (0..m * k).map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.05).collect();
            let a = matmul_f32_f16_cpu(&x, m, k, &w16, n, None);
            let b = matmul_f32_f32_cpu(&x, m, k, &w, n, None);
            let d = a.iter().zip(&b).map(|(p, q)| (p - q).abs()).fold(0.0, f32::max);
            assert!(d < 1e-3, "m={m} max diff {d}");
        }
    }
}
