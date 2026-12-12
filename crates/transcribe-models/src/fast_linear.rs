//! Fast backend-aware linear layer.
//!
//! On GPU (`Wgpu`), delegates directly to contiguous `x.matmul(w_t)` (+ bias).
//! On CPU (`NdArray`), stores weights as row-major `[out_dim, in_dim]` `f16`
//! (half the RAM bandwidth, bit-exact for F16 GGUF models) and executes a
//! Rayon-parallelized GEMV/GEMM using hardware F16C + AVX2 + FMA intrinsics
//! (`_mm256_cvtph_ps` + `_mm256_fmadd_ps`) on x86_64 with a portable fallback.

use std::any::{Any, TypeId};

use burn::tensor::backend::Backend;
use burn::backend::ndarray::NdArrayTensorFloat;
use burn::tensor::{Tensor, TensorData, TensorPrimitive};
use half::f16;
use rayon::prelude::*;
use transcribe_core::backend::Cpu;
use transcribe_core::gguf::{GgmlType, GgufFile};
use transcribe_core::session::SessionError;

#[inline]
pub(crate) fn is_cpu_backend<B: Backend>() -> bool {
    TypeId::of::<B>() == TypeId::of::<Cpu>()
}

/// Run `f` over the row-major `f32` contents of a CPU-backend tensor without
/// going through `TensorData` (whose shared-array path iterates element by
/// element). Zero-copy for standard-layout arrays; strided views are compacted
/// once by ndarray.
///
/// Panics if `B` is not the CPU backend: guard with [`is_cpu_backend`].
pub(crate) fn with_host_slice<const D: usize, B: Backend, R>(
    x: &Tensor<B, D>,
    f: impl FnOnce(&[f32]) -> R,
) -> R {
    let any: &dyn Any = x;
    let t = any
        .downcast_ref::<Tensor<Cpu, D>>()
        .expect("with_host_slice: CPU backend tensor");
    match t.clone().into_primitive() {
        TensorPrimitive::Float(NdArrayTensorFloat::F32(nd)) => {
            let arr = nd.array.as_standard_layout();
            f(arr.as_slice().expect("standard layout is contiguous"))
        }
        _ => panic!("with_host_slice: expected an f32 tensor"),
    }
}

/// Borrow the ndarray storage of a CPU-backend tensor as-is (any strides).
///
/// Panics if `B` is not the CPU backend: guard with [`is_cpu_backend`].
pub(crate) fn with_host_array<const D: usize, B: Backend, R>(
    x: &Tensor<B, D>,
    f: impl FnOnce(ndarray::ArrayViewD<'_, f32>) -> R,
) -> R {
    let any: &dyn Any = x;
    let t = any
        .downcast_ref::<Tensor<Cpu, D>>()
        .expect("with_host_array: CPU backend tensor");
    match t.clone().into_primitive() {
        TensorPrimitive::Float(NdArrayTensorFloat::F32(nd)) => f(nd.array.view()),
        _ => panic!("with_host_array: expected an f32 tensor"),
    }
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
        out.par_chunks_mut(chunk_rows)
            .enumerate()
            .for_each(|(ci, out_chunk)| {
                let r0 = ci * chunk_rows;
                for (dr, dst) in out_chunk.iter_mut().enumerate() {
                    let r = r0 + dr;
                    let w_row = &w_f16[r * k..(r + 1) * k];
                    let b = bias.map_or(0.0, |bv| bv[r]);
                    *dst = b + dot_f32_f16(x_row, w_row, use_avx2);
                }
            });
    } else if m <= 16 {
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
    } else {
        return gemm_cpu(x, m, k, WRef::F16(w_f16), n, bias);
    }
    out
}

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
    let mut out = vec![0.0f32; m * n];
    if m == 0 || n == 0 || k == 0 {
        return out;
    }
    let threads = rayon::current_num_threads().max(1);
    let chunk = n.div_ceil(threads * 2).clamp(16, 256);
    let out_ptr = SendPtr(out.as_mut_ptr());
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
    if let Some(b) = bias {
        out.par_chunks_mut(n).for_each(|row| row.iter_mut().zip(b).for_each(|(o, &bv)| *o += bv));
    }
    out
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
// SAFETY: tasks write disjoint elements through this pointer (see `gemm_cpu`).
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

/// Host weight storage for [`FastLinear`], row-major `[out_dim, in_dim]`.
pub(crate) enum HostW {
    /// Half precision: half the memory and memory traffic. Used when every
    /// weight is exactly representable (F16 GGUFs: identical results) and for
    /// tensors stored quantized in the GGUF, whose 4-8 bit quantization error
    /// is orders of magnitude above f16 rounding (a 3B-parameter decoder
    /// dequantized to f32 would not fit in RAM otherwise).
    F16(Vec<f16>),
    /// Full precision, for F32 sources that f16 cannot represent exactly.
    F32(Vec<f32>),
}

pub(crate) enum FastLinear<B: Backend> {
    Cpu {
        w: HostW,
        bias: Option<Vec<f32>>,
        in_dim: usize,
        out_dim: usize,
    },
    Device {
        w_t: Tensor<B, 2>,
        bias: Option<Tensor<B, 1>>,
    },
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
        if is_cpu_backend::<B>() {
            let half = quantized_source || w.par_iter().all(|&v| f16::from_f32(v).to_f32() == v);
            let w = if half {
                HostW::F16(w.par_iter().map(|&v| f16::from_f32(v)).collect())
            } else {
                HostW::F32(w.to_vec())
            };
            Self::Cpu {
                w,
                bias,
                in_dim,
                out_dim,
            }
        } else {
            let w_t = crate::tensor_from_row_major_t(w, out_dim, in_dim, device);
            let bias = bias.map(|b| Tensor::from_data(TensorData::new(b, [out_dim]), device));
            Self::Device { w_t, bias }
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
        let w = gguf.load_f32(w_name)?;
        if w.len() != out_dim * in_dim {
            return Err(SessionError::Other(format!(
                "{w_name}: len {} expected {out_dim}*{in_dim}",
                w.len()
            )));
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
        let quantized = gguf.tensor(w_name).is_some_and(|t| {
            !matches!(t.dtype, GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16)
        });
        Ok(Self::from_row_major_with(&w, bias, in_dim, out_dim, device, quantized))
    }

    /// Forward `x: [m, in_dim]` -> `[m, out_dim]`.
    #[inline]
    pub(crate) fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        match self {
            Self::Cpu {
                w,
                bias,
                in_dim,
                out_dim,
            } => {
                let [m, k] = x.dims();
                debug_assert_eq!(k, *in_dim);
                let device = x.device();
                let y = with_host_slice(&x, |xs| match w {
                    HostW::F16(w) => matmul_f32_f16_cpu(xs, m, k, w, *out_dim, bias.as_deref()),
                    HostW::F32(w) => matmul_f32_f32_cpu(xs, m, k, w, *out_dim, bias.as_deref()),
                });
                Tensor::from_data(TensorData::new(y, [m, *out_dim]), &device)
            }
            Self::Device { w_t, bias } => {
                let y = crate::fast_ops::matmul(x, w_t.clone());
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

    #[test]
    fn storage_is_f16_only_when_exact() {
        let dev = Default::default();
        let exact = [0.5f32, -1.25, 3.0, 0.0, 2.0, -0.75];
        let inexact = [0.1f32, -1.25, 3.0, 0.0, 2.0, -0.75];
        let a = FastLinear::<Cpu>::from_row_major(&exact, None, 3, 2, &dev);
        let b = FastLinear::<Cpu>::from_row_major(&inexact, None, 3, 2, &dev);
        assert!(matches!(a, FastLinear::Cpu { w: HostW::F16(_), .. }));
        assert!(matches!(b, FastLinear::Cpu { w: HostW::F32(_), .. }));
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
