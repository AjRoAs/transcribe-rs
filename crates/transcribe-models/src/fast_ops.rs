//! Multi-threaded CPU kernels for the hot spots of the encoders.
//!
//! On the CPU backend the functions here run Rayon-parallel kernels on the
//! host buffer; on every other backend (and for small tensors) they delegate
//! to [`transcribe_core::tensor`] or [`crate::gpu`].

use transcribe_core::backend::Backend;
use transcribe_core::tensor::{ConvOptions, HostView, Tensor, TensorData};
use rayon::prelude::*;

use crate::fast_linear::{
    gemm_block_rows, gemm_block_serial, has_avx2_fma, is_cpu_backend, is_gpu_backend,
    with_host_slice, WRef, SERIAL_MAX_WORK,
};
use transcribe_core::tensor::wgsl::{self, norm_rows, Norm};

/// Below this many elements the host round-trip costs more than it saves.
const MIN_PAR_ELEMS: usize = 1 << 15;
/// Elements handed to one Rayon task.
const PAR_GRAIN: usize = 1 << 13;

/// `out[i] = f(src[i])` in parallel, written into a fresh buffer.
pub(crate) fn map_par<const D: usize, B: Backend>(
    x: Tensor<B, D>,
    f: impl Fn(f32) -> f32 + Sync,
) -> Tensor<B, D> {
    let dims = x.dims();
    let device = x.device();
    let out = with_host_slice(&x, |src| {
        let mut out = vec![0.0f32; src.len()];
        out.par_chunks_mut(PAR_GRAIN)
            .zip(src.par_chunks(PAR_GRAIN))
            .for_each(|(o, s)| o.iter_mut().zip(s).for_each(|(o, &a)| *o = f(a)));
        out
    });
    Tensor::from_data(TensorData::new(out, dims), &device)
}

#[inline]
pub(crate) fn use_fast<const D: usize, B: Backend>(x: &Tensor<B, D>) -> bool {
    is_cpu_backend::<B>() && x.dims().iter().product::<usize>() >= MIN_PAR_ELEMS
}

/// `x + y * s` (`s = 1`: plain `x + y`) as one parallel pass on large CPU
/// tensors of equal shape: the same multiply and add per element as the
/// two ops (residual connections).
pub(crate) fn add_scaled<const D: usize, B: Backend>(x: Tensor<B, D>, y: Tensor<B, D>, s: f32) -> Tensor<B, D> {
    if is_gpu_backend::<B>() && s != 1.0 && x.dims() == y.dims() {
        let z = wgsl::elementwise(
            "add_scaled",
            &[&x.forja(), &y.forja()],
            &[s.to_bits()],
            "",
            "o[i] = a[i] + b[i] * bitcast<f32>(param(0u));",
            &x.dims(),
        );
        return Tensor::from_forja(z, &x.device());
    }
    if !use_fast(&x) || x.dims() != y.dims() {
        return if s == 1.0 { x + y } else { x + y * s };
    }
    let dims = x.dims();
    let device = x.device();
    let out = with_host_slice(&x, |a| {
        with_host_slice(&y, |b| {
            let mut out = vec![0.0f32; a.len()];
            out.par_chunks_mut(PAR_GRAIN).zip(a.par_chunks(PAR_GRAIN).zip(b.par_chunks(PAR_GRAIN))).for_each(|(o, (a, b))| {
                if s == 1.0 {
                    o.iter_mut().zip(a.iter().zip(b)).for_each(|(o, (&a, &b))| *o = a + b);
                } else {
                    o.iter_mut().zip(a.iter().zip(b)).for_each(|(o, (&a, &b))| *o = a + b * s);
                }
            });
            out
        })
    });
    Tensor::from_data(TensorData::new(out, dims), &device)
}

/// Depthwise convolution over time of a row-major `[T, C]` sequence:
/// weight `[C, 1, K]`, zero padding `pad_l`/`pad_r`, `stride`, dilation 1,
/// result row-major `[(T + pad_l + pad_r - K) / stride + 1, C]`, then optionally
/// `y * a + b` per channel (an inference BatchNorm).
///
/// Per output it accumulates exactly as the direct `conv1d` does: from 0,
/// `+= x * w` over the taps in order, then `+= bias`. Taps on the padding are
/// skipped. Saves the channel-major transposes around `conv1d`.
///
/// `None` off the CPU backend or on shape mismatch (the caller runs the
/// tensor ops).
pub(crate) fn depthwise_conv_rows<B: Backend>(
    x: &Tensor<B, 2>,
    w: &Tensor<B, 3>,
    bias: Option<&Tensor<B, 1>>,
    pad_l: usize,
    pad_r: usize,
    stride: usize,
    affine: Option<(&Tensor<B, 1>, &Tensor<B, 1>)>,
) -> Option<Tensor<B, 2>> {
    if !is_cpu_backend::<B>() {
        return None;
    }
    let [t, c] = x.dims();
    let [wc, one, k] = w.dims();
    if wc != c || one != 1 || k == 0 || stride == 0 || t + pad_l + pad_r < k {
        return None;
    }
    let t_out = (t + pad_l + pad_r - k) / stride + 1;
    let wv = crate::host_vec(w);
    let mut wt = vec![0.0f32; k * c]; // [K, C]: one tap's weights contiguous
    for ci in 0..c {
        for j in 0..k {
            wt[j * c + ci] = wv[ci * k + j];
        }
    }
    let bias = bias.map(crate::host_vec);
    let affine = affine.map(|(a, b)| (crate::host_vec(a), crate::host_vec(b)));
    let device = x.device();
    let out = with_host_slice(x, |src| {
        let mut out = vec![0.0f32; t_out * c];
        out.par_chunks_mut(c).with_min_len(4).enumerate().for_each(|(to, o)| {
            for j in 0..k {
                // Input row of this tap, in padded coordinates to * stride + j.
                let Some(ti) = (to * stride + j).checked_sub(pad_l).filter(|&ti| ti < t) else { continue };
                let xr = &src[ti * c..(ti + 1) * c];
                for ((o, &xv), &wv) in o.iter_mut().zip(xr).zip(&wt[j * c..(j + 1) * c]) {
                    *o += xv * wv;
                }
            }
            if let Some(b) = &bias {
                o.iter_mut().zip(b).for_each(|(o, &bv)| *o += bv);
            }
            if let Some((a, b)) = &affine {
                o.iter_mut().zip(a.iter().zip(b)).for_each(|(o, (&av, &bv))| *o = *o * av + bv);
            }
        });
        out
    });
    Some(Tensor::from_data(TensorData::new(out, [t_out, c]), &device))
}

/// How a LayerNorm applies `sqrt(var + eps)`: `centered / s` or
/// `centered * s.recip()` (both forms occur across the families, and they
/// round differently).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum LnScale {
    Div,
    MulRecip,
}

/// Sum of a row with a fixed order of additions, so results do not depend on the CPU:
/// eight partial sums combined as `(p0 + p4), (p1 + p5), ...`, then the tail.
#[inline]
fn row_sum(mut xs: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    let mut p = [0.0f32; 8];
    while xs.len() >= 8 {
        for (pi, &x) in p.iter_mut().zip(&xs[..8]) {
            *pi += x;
        }
        xs = &xs[8..];
    }
    acc += p[0] + p[4];
    acc += p[1] + p[5];
    acc += p[2] + p[6];
    acc += p[3] + p[7];
    for &x in xs {
        acc += x;
    }
    acc
}

/// LayerNorm over the rows of a row-major CPU tensor, computed in one pass
/// per row with the operations of the tensor form the families use:
/// `mean_dim(1)`, `x - mean`,
/// `powf_scalar(2)` (`a * a`), `mean_dim(1)`, `+ eps`, `sqrt`, `/ s` or
/// `* s.recip()`, `* w`, `+ b`, instead of six to eight passes over the
/// tensor. On the GPU it is one dispatch.
///
/// `None` (the caller runs its tensor form) under autodiff.
pub(crate) fn layer_norm_rows<B: Backend>(
    x: &Tensor<B, 2>,
    w: Option<&Tensor<B, 1>>,
    b: Option<&Tensor<B, 1>>,
    eps: f32,
    scale: LnScale,
) -> Option<Tensor<B, 2>> {
    let [rows, d] = x.dims();
    if rows == 0 || d == 0 {
        return None;
    }
    if is_gpu_backend::<B>() {
        return Some(norm_gpu(x, w, b, eps, Norm::Layer));
    }
    if !is_cpu_backend::<B>() {
        return None;
    }
    let device = x.device();
    let w = w.map(crate::host_vec);
    let b = b.map(crate::host_vec);
    let n = d as f32;
    // Per row: centered values into `out`, the scale factor returned.
    let center = |src: &[f32], o: &mut [f32]| -> f32 {
        let mean = row_sum(src) / n;
        for (o, &a) in o.iter_mut().zip(src) {
            *o = a - mean;
        }
        let mut sq = [0.0f32; 8];
        let mut acc = 0.0f32;
        let mut chunks = o.chunks_exact(8);
        for c in &mut chunks {
            for (s, &a) in sq.iter_mut().zip(c) {
                *s += a * a;
            }
        }
        acc += sq[0] + sq[4];
        acc += sq[1] + sq[5];
        acc += sq[2] + sq[6];
        acc += sq[3] + sq[7];
        for &a in chunks.remainder() {
            acc += a * a;
        }
        (acc / n + eps).sqrt()
    };
    let finish = |o: &mut [f32], f: f32| {
        for (i, v) in o.iter_mut().enumerate() {
            let mut y = if scale == LnScale::Div { *v / f } else { *v * f };
            if let Some(w) = &w {
                y *= w[i];
            }
            if let Some(b) = &b {
                y += b[i];
            }
            *v = y;
        }
    };
    let par = rows * d >= MIN_PAR_ELEMS;
    let out = with_host_slice(x, |src| {
        let mut out = vec![0.0f32; src.len()];
        let mut s = vec![0.0f32; rows];
        if par {
            out.par_chunks_mut(d).zip(src.par_chunks(d)).zip(s.par_iter_mut()).for_each(|((o, x), s)| *s = center(x, o));
        } else {
            out.chunks_mut(d).zip(src.chunks(d)).zip(s.iter_mut()).for_each(|((o, x), s)| *s = center(x, o));
        }
        if scale == LnScale::MulRecip {
            s = crate::host_vec(&Tensor::<B, 1>::from_data(TensorData::new(s, [rows]), &device).recip());
        }
        if par {
            out.par_chunks_mut(d).zip(s.par_iter()).for_each(|(o, &f)| finish(o, f));
        } else {
            out.chunks_mut(d).zip(&s).for_each(|(o, &f)| finish(o, f));
        }
        out
    });
    Some(Tensor::from_data(TensorData::new(out, [rows, d]), &device))
}

fn norm_gpu<B: Backend>(x: &Tensor<B, 2>, w: Option<&Tensor<B, 1>>, b: Option<&Tensor<B, 1>>, eps: f32, norm: Norm) -> Tensor<B, 2> {
    let (w, b) = (w.map(Tensor::forja), b.map(Tensor::forja));
    Tensor::from_forja(norm_rows(&x.forja(), w.as_ref(), b.as_ref(), eps, norm), &x.device())
}

/// `x / sqrt(mean(x^2) + eps) * w` over the rows as one GPU dispatch; `None`
/// (the caller runs its tensor form) on other backends.
pub(crate) fn rms_norm_gpu<B: Backend>(x: &Tensor<B, 2>, w: &Tensor<B, 1>, eps: f32) -> Option<Tensor<B, 2>> {
    let [rows, d] = x.dims();
    (is_gpu_backend::<B>() && rows * d > 0).then(|| norm_gpu(x, Some(w), None, eps, Norm::Rms))
}

/// LayerNorm over the rows of `x` on any backend.
pub(crate) fn layer_norm<B: Backend>(x: Tensor<B, 2>, w: &Tensor<B, 1>, b: &Tensor<B, 1>, eps: f32) -> Tensor<B, 2> {
    if let Some(y) = layer_norm_rows(&x, Some(w), Some(b), eps, LnScale::Div) {
        return y;
    }
    let centered = x.clone() - x.mean_dim(1);
    let var = centered.clone().powf_scalar(2.0).mean_dim(1);
    centered / (var + eps).sqrt() * w.clone().unsqueeze::<2>() + b.clone().unsqueeze::<2>()
}

/// Logistic sigmoid as `exp(-log(1 + exp(-x)))`, as one parallel map on large
/// CPU tensors.
pub(crate) fn sigmoid<const D: usize, B: Backend>(x: Tensor<B, D>) -> Tensor<B, D> {
    if !use_fast(&x) {
        return transcribe_core::tensor::activation::sigmoid(x);
    }
    map_par(x, |a| (-((-a).exp() + 1.0).ln()).exp())
}

/// `x * s` as a new tensor, in parallel on large CPU tensors.
///
pub(crate) fn mul_scalar_fresh<const D: usize, B: Backend>(x: &Tensor<B, D>, s: f32) -> Tensor<B, D> {
    if use_fast(x) {
        map_par(x.clone(), move |a| a * s)
    } else {
        x.clone() * s
    }
}

/// `dst[i] = exp(src[i] - max)`; returns the sum of `dst`.
///
/// Attention softmax over `[heads, T, T]` is tens of millions of `exp` per
/// layer; the AVX2 path evaluates eight at a time (Cephes `expf` polynomial,
/// relative error ~1e-7) instead of calling libm per element.
pub(crate) fn exp_shifted(dst: &mut [f32], src: &[f32], max: f32) -> f32 {
    let mut done = 0;
    let mut sum = 0.0f32;
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: AVX2 and FMA were detected at run time.
        (done, sum) = unsafe { exp_shifted_avx2(dst, src, max) };
    }
    for (o, &a) in dst[done..].iter_mut().zip(&src[done..]) {
        *o = (a - max).exp();
        sum += *o;
    }
    sum
}

/// Vector body of [`exp_shifted`]; returns how many elements it wrote and
/// their sum. Arguments `<= -87.3` (masked scores) give exactly 0.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_shifted_avx2(dst: &mut [f32], src: &[f32], max: f32) -> (usize, f32) {
    use std::arch::x86_64::*;
    let n = dst.len().min(src.len()) / 8 * 8;
    let vmax = _mm256_set1_ps(max);
    let lo = _mm256_set1_ps(-87.3);
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let ln2_hi = _mm256_set1_ps(0.693_359_4);
    let ln2_lo = _mm256_set1_ps(-2.121_944_4e-4);
    let one = _mm256_set1_ps(1.0);
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i < n {
        let x = _mm256_sub_ps(_mm256_loadu_ps(src.as_ptr().add(i)), vmax);
        let keep = _mm256_cmp_ps(x, lo, _CMP_GT_OQ);
        let x = _mm256_max_ps(x, lo);
        let k = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        let r = _mm256_fnmadd_ps(k, ln2_lo, _mm256_fnmadd_ps(k, ln2_hi, x));
        let mut p = _mm256_set1_ps(1.987_569_1e-4);
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.398_199_9e-3));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.333_452e-3));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.166_579_6e-2));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.666_666_5e-1));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
        let y = _mm256_add_ps(_mm256_fmadd_ps(p, _mm256_mul_ps(r, r), r), one);
        let pow2 = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23);
        let e = _mm256_and_ps(_mm256_mul_ps(y, _mm256_castsi256_ps(pow2)), keep);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), e);
        acc = _mm256_add_ps(acc, e);
        i += 8;
    }
    let s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    (n, _mm_cvtss_f32(s))
}

/// Softmax along `dim` (fast path when `dim` is the last axis).
pub(crate) fn softmax<const D: usize, B: Backend>(x: Tensor<B, D>, dim: usize) -> Tensor<B, D> {
    if dim != D - 1 || !use_fast(&x) {
        return transcribe_core::tensor::activation::softmax(x, dim);
    }
    let dims = x.dims();
    let device = x.device();
    let len = dims[D - 1];
    let blk = len * (PAR_GRAIN / len.max(1)).max(1);
    let out = with_host_slice(&x, |src| {
        let mut out = vec![0.0f32; src.len()];
        out.par_chunks_mut(blk).zip(src.par_chunks(blk)).for_each(|(ob, sb)| {
            for (o, s) in ob.chunks_mut(len).zip(sb.chunks(len)) {
                let max = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sum = exp_shifted(o, s, max);
                let inv = 1.0 / sum;
                o.iter_mut().for_each(|o| *o *= inv);
            }
        });
        out
    });
    Tensor::from_data(TensorData::new(out, dims), &device)
}

/// Exact (erf-based) GELU, matching `transcribe_core::tensor::activation::gelu`.
pub(crate) fn gelu<const D: usize, B: Backend>(x: Tensor<B, D>) -> Tensor<B, D> {
    if !use_fast(&x) {
        return transcribe_core::tensor::activation::gelu(x);
    }
    map_par(x, |a| {
        (a as f64 * 0.5 * (1.0 + libm::erf(a as f64 * std::f64::consts::FRAC_1_SQRT_2))) as f32
    })
}

/// SiLU / swish: `x * sigmoid(x)`.
pub(crate) fn silu<const D: usize, B: Backend>(x: Tensor<B, D>) -> Tensor<B, D> {
    if !use_fast(&x) {
        return transcribe_core::tensor::activation::silu(x);
    }
    map_par(x, |a| a / (1.0 + (-a).exp()))
}

/// One matrix of a batched operand: base pointer plus row/column strides
/// (in elements).
#[derive(Clone, Copy)]
struct MatRef {
    ptr: *const f32,
    rs: isize,
    cs: isize,
}
// SAFETY: read-only views into arrays that outlive the parallel section.
unsafe impl Send for MatRef {}
unsafe impl Sync for MatRef {}

/// The matrices of `v`, over its last two axes, in row-major order of the
/// others. None of the axes is empty.
fn collect_mats(v: &HostView, out: &mut Vec<MatRef>) {
    fn walk(data: &[f32], shape: &[usize], strides: &[usize], out: &mut Vec<MatRef>) {
        if let ([m, n], [rs, cs]) = (shape, strides) {
            assert!((m - 1) * rs + (n - 1) * cs < data.len(), "matrix leaves its storage");
            out.push(MatRef { ptr: data.as_ptr(), rs: *rs as isize, cs: *cs as isize });
        } else {
            for i in 0..shape[0] {
                walk(&data[i * strides[0]..], &shape[1..], &strides[1..], out);
            }
        }
    }
    walk(v.data, v.shape, v.strides, out);
}

/// Batched matrix product, `[.., m, k] x [.., k, n] -> [.., m, n]`.
///
/// On the CPU backend this runs the `gemm` crate's packed, multi-threaded
/// kernels straight on the tensor storage (the GPU backend goes to
/// [`crate::gpu`]): lazily permuted operands are consumed through their
/// strides instead of being re-packed. Other backends, and broadcast batch
/// dims, go to forja.
pub(crate) fn matmul<const D: usize, B: Backend>(a: Tensor<B, D>, b: Tensor<B, D>) -> Tensor<B, D> {
    matmul_scaled(a, b, 1.0)
}

/// `(a @ b) * scale`. On the host the factor rides along in the GEMM, which
/// is free; as a separate pass over `[heads, T, T]` attention scores it was
/// a single-threaded sweep of tens of millions of elements per layer.
pub(crate) fn matmul_scaled<const D: usize, B: Backend>(a: Tensor<B, D>, b: Tensor<B, D>, scale: f32) -> Tensor<B, D> {
    let post = |t: Tensor<B, D>| if scale == 1.0 { t } else { t * scale };
    let (ad, bd) = (a.dims(), b.dims());
    if std::any::TypeId::of::<B>() == std::any::TypeId::of::<transcribe_core::backend::Gpu>() {
        return post(crate::gpu::matmul(a, b));
    }
    if D < 2 || !is_cpu_backend::<B>() || ad[D - 1] != bd[D - 2] {
        return post(a.matmul(b));
    }
    // Batch dims must match, or one side must be a single matrix shared by all.
    let (na, nb): (usize, usize) = (ad[..D - 2].iter().product(), bd[..D - 2].iter().product());
    let lead = if ad[..D - 2] == bd[..D - 2] || nb == 1 {
        ad
    } else if na == 1 {
        bd
    } else {
        return post(a.matmul(b));
    };
    let (m, k, n) = (ad[D - 2], ad[D - 1], bd[D - 1]);
    let batches = na.max(nb);
    if batches * m * k * n == 0 {
        return post(a.matmul(b));
    }
    let device = a.device();
    let mut out = vec![0.0f32; batches * m * n];
    let (av, bv) = (a.host().expect("a host tensor"), b.host().expect("a host tensor"));
    let (mut am, mut bm) = (Vec::with_capacity(na), Vec::with_capacity(nb));
    collect_mats(&av, &mut am);
    collect_mats(&bv, &mut bm);
    let am = |i: usize| am[if na == 1 { 0 } else { i }];
    let bm = |i: usize| bm[if nb == 1 { 0 } else { i }];
    let one = |dst: &mut [f32], x: MatRef, y: MatRef, par: gemm::Parallelism| {
        // SAFETY: `dst` holds m*n elements; `x`/`y` describe live m*k and
        // k*n matrices, checked against their storage by `collect_mats`.
        unsafe {
            gemm::gemm(
                m, n, k,
                dst.as_mut_ptr(), 1, n as isize, false,
                x.ptr, x.cs, x.rs,
                y.ptr, y.cs, y.rs,
                0.0f32, scale,
                false, false, false,
                par,
            );
        }
    };
    let work = m * k * n;
    if batches >= 4 && batches * work >= SERIAL_MAX_WORK {
        out.par_chunks_mut(m * n)
            .enumerate()
            .for_each(|(i, dst)| one(dst, am(i), bm(i), gemm::Parallelism::None));
    } else {
        let par = if work >= SERIAL_MAX_WORK {
            gemm::Parallelism::Rayon(0)
        } else {
            gemm::Parallelism::None
        };
        for (i, dst) in out.chunks_mut(m * n).enumerate() {
            one(dst, am(i), bm(i), par);
        }
    }
    let mut dims = lead;
    dims[D - 2] = m;
    dims[D - 1] = n;
    Tensor::from_data(TensorData::new(out, dims), &device)
}

/// `x @ w + b` with `b: [1, n]`; on the GPU a single pass.
pub(crate) fn matmul_add<B: Backend>(x: Tensor<B, 2>, w: &Tensor<B, 2>, b: &Tensor<B, 2>) -> Tensor<B, 2> {
    if is_gpu_backend::<B>() {
        return crate::gpu::matmul_bias(x, w, &b.clone().squeeze::<1>(0));
    }
    matmul(x, w.clone()) + b.clone()
}

/// `relu(x @ w + b)` with `b: [1, n]`; on the GPU a single pass.
pub(crate) fn matmul_add_relu<B: Backend>(x: Tensor<B, 2>, w: &Tensor<B, 2>, b: &Tensor<B, 2>) -> Tensor<B, 2> {
    if is_gpu_backend::<B>() {
        return crate::gpu::matmul_bias_relu(x, w, &b.clone().squeeze::<1>(0));
    }
    transcribe_core::tensor::activation::relu(matmul_add(x, w, b))
}

/// Gated linear unit over the columns: `[T, 2d]` to `left * sigmoid(right)`.
pub(crate) fn glu<B: Backend>(x: Tensor<B, 2>) -> Tensor<B, 2> {
    let [t, cols] = x.dims();
    let d = cols / 2;
    if is_gpu_backend::<B>() {
        let body = "let at = i + i / param(0u) * param(0u);\no[i] = a[at] / (1.0 + exp(-a[at + param(0u)]));";
        let y = wgsl::elementwise("glu", &[&x.forja()], &[d as u32], "", body, &[t, d]);
        return Tensor::from_forja(y, &x.device());
    }
    x.clone().slice([0..t, 0..d]) * sigmoid(x.slice([0..t, d..2 * d]))
}

/// `silu(x * scale + shift)` with `scale`, `shift: [n]` (a BatchNorm and the
/// activation after it); on the GPU a single pass.
pub(crate) fn affine_silu<B: Backend>(x: Tensor<B, 2>, scale: &Tensor<B, 1>, shift: &Tensor<B, 1>) -> Tensor<B, 2> {
    if is_gpu_backend::<B>() {
        let [m, n] = x.dims();
        let body = "let j = i % param(0u);\nlet v = a[i] * b[j] + c[j];\no[i] = v / (1.0 + exp(-v));";
        let y = wgsl::elementwise("affine_silu", &[&x.forja(), &scale.forja(), &shift.forja()], &[n as u32], "", body, &[m, n]);
        return Tensor::from_forja(y, &x.device());
    }
    silu(x * scale.clone().unsqueeze::<2>() + shift.clone().unsqueeze::<2>())
}

/// Scores of relative-position attention on the GPU, in a single pass:
/// `(content[h, q, k] + position[h, q, zero + k - q]) * scale`, where offsets
/// outside `position: [H, Tq, P]` add nothing.
pub(crate) fn rel_scores_gpu<B: Backend>(content: &Tensor<B, 3>, position: &Tensor<B, 3>, zero: i32, scale: f32) -> Tensor<B, 3> {
    let ([h, tq, tk], [_, _, p]) = (content.dims(), position.dims());
    let body = "let tq = param(0u); let tk = param(1u); let len = param(2u);\n\
                let row = i / tk;\nlet at = bitcast<i32>(param(3u)) + i32(i % tk) - i32(row % tq);\n\
                var v = a[i];\n\
                if (at >= 0 && at < i32(len)) { v += b[row * len + u32(at)]; }\n\
                o[i] = v * bitcast<f32>(param(4u));";
    let params = [tq as u32, tk as u32, p as u32, zero as u32, scale.to_bits()];
    let y = wgsl::elementwise("rel_scores", &[&content.forja(), &position.forja()], &params, "", body, &[h, tq, tk]);
    Tensor::from_forja(y, &content.device())
}

/// `relu(x) * scale + shift` with `scale`, `shift: [1, n]` (an inference
/// BatchNorm after its activation); on the GPU a single pass.
pub(crate) fn relu_affine<B: Backend>(x: Tensor<B, 2>, scale: &Tensor<B, 2>, shift: &Tensor<B, 2>) -> Tensor<B, 2> {
    if is_gpu_backend::<B>() {
        let [m, n] = x.dims();
        let y = wgsl::elementwise(
            "relu_affine",
            &[&x.forja(), &scale.forja(), &shift.forja()],
            &[n as u32],
            "",
            "let j = i % param(0u);\no[i] = max(a[i], 0.0) * b[j] + c[j];",
            &[m, n],
        );
        return Tensor::from_forja(y, &x.device());
    }
    transcribe_core::tensor::activation::relu(x) * scale.clone() + shift.clone()
}

/// Shaw relative-position shift for block attention: from
/// `bd: [n_blocks, n_heads, ctx, 2*ctx - 1]` (query x relative embeddings)
/// to `[n_blocks, n_heads, ctx, ctx]` with `out[i][j] = bd[i][ctx - 1 - i + j]`.
///
/// The CPU backend gathers directly; elsewhere the classic
/// pad / reshape / slice sequence computes the same thing in tensor ops.
pub(crate) fn shaw_rel_shift<B: Backend>(bd: Tensor<B, 4>, ctx: usize) -> Tensor<B, 4> {
    let [n_blocks, n_heads, _, pos_len] = bd.dims();
    debug_assert_eq!(pos_len, 2 * ctx - 1);
    let device = bd.device();
    if !is_cpu_backend::<B>() {
        let zeros = Tensor::<B, 4>::zeros([n_blocks, n_heads, ctx, 1], &device);
        return Tensor::cat(vec![zeros, bd], 3)
            .reshape([n_blocks, n_heads, pos_len + 1, ctx])
            .slice([0..n_blocks, 0..n_heads, 1..(pos_len + 1), 0..ctx])
            .reshape([n_blocks, n_heads, ctx, pos_len])
            .slice([0..n_blocks, 0..n_heads, 0..ctx, 0..ctx]);
    }
    let out = with_host_slice(&bd, |src| {
        let mut out = vec![0.0f32; n_blocks * n_heads * ctx * ctx];
        out.par_chunks_mut(ctx * ctx)
            .zip(src.par_chunks(ctx * pos_len))
            .for_each(|(o, s)| {
                for i in 0..ctx {
                    let off = i * pos_len + ctx - 1 - i;
                    o[i * ctx..(i + 1) * ctx].copy_from_slice(&s[off..off + ctx]);
                }
            });
        out
    });
    Tensor::from_data(TensorData::new(out, [n_blocks, n_heads, ctx, ctx]), &device)
}

/// One decoder step of grouped-query attention for the query heads that
/// share a KV head: `out[r] = softmax(scale * K q_r) V` with `q`, `out`:
/// `[n_rep, hd]` and the cached `k`, `v`: `[seq, hd]`. `scratch` needs
/// `2 * n_rep * seq` elements.
///
/// The keys are walked once with all `n_rep` dot products advancing
/// together: a dot per (head, key) is latency-bound (one or two FMA chains
/// over `hd`), which made this the slowest serial part of a step.
pub(crate) fn attend_shared_kv(q: &[f32], k: &[f32], v: &[f32], hd: usize, scale: f32, scratch: &mut [f32], out: &mut [f32]) {
    let (n_rep, seq) = (q.len() / hd, k.len() / hd);
    let (scores, probs) = scratch[..2 * n_rep * seq].split_at_mut(n_rep * seq);
    let mut vectorized = false;
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && n_rep <= 8 && hd % 8 == 0 {
        // SAFETY: AVX2 and FMA were detected; the slices have the shapes above.
        unsafe { shared_kv_scores_avx2(q, k, hd, scale, scores) };
        vectorized = true;
    }
    if !vectorized {
        for (r, qr) in q.chunks_exact(hd).enumerate() {
            for (j, kr) in k.chunks_exact(hd).enumerate() {
                scores[r * seq + j] = crate::fast_linear::dot(qr, kr) * scale;
            }
        }
    }
    for (s, p) in scores.chunks_exact(seq).zip(probs.chunks_exact_mut(seq)) {
        let max = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let inv = 1.0 / exp_shifted(p, s, max);
        p.iter_mut().for_each(|x| *x *= inv);
    }
    out.fill(0.0);
    for (j, vr) in v.chunks_exact(hd).enumerate() {
        for (r, o) in out.chunks_exact_mut(hd).enumerate() {
            let pj = probs[r * seq + j];
            for (o, &vv) in o.iter_mut().zip(vr) {
                *o += pj * vv;
            }
        }
    }
}

/// Scores kernel for f32 (`load_ps`) and f16 (`cvtph_ps`) caches.
macro_rules! shared_kv_scores {
    ($name:ident, $elem:ty, $feat:literal, $load:expr) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = $feat)]
        unsafe fn $name(q: &[f32], k: &[$elem], hd: usize, scale: f32, scores: &mut [f32]) {
            use std::arch::x86_64::*;
            let (n_rep, seq) = (q.len() / hd, k.len() / hd);
            for j in 0..seq {
                let kr = k.as_ptr().add(j * hd);
                let mut acc = [_mm256_setzero_ps(); 8];
                for d in (0..hd).step_by(8) {
                    let kv = $load(kr.add(d));
                    for (r, a) in acc[..n_rep].iter_mut().enumerate() {
                        *a = _mm256_fmadd_ps(_mm256_loadu_ps(q.as_ptr().add(r * hd + d)), kv, *a);
                    }
                }
                for (r, a) in acc[..n_rep].iter().enumerate() {
                    let s = _mm_add_ps(_mm256_castps256_ps128(*a), _mm256_extractf128_ps(*a, 1));
                    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
                    let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
                    *scores.get_unchecked_mut(r * seq + j) = _mm_cvtss_f32(s) * scale;
                }
            }
        }
    };
}
shared_kv_scores!(shared_kv_scores_avx2, f32, "avx2,fma", |p: *const f32| std::arch::x86_64::_mm256_loadu_ps(p));
shared_kv_scores!(shared_kv_scores_f16_avx2, half::f16, "avx2,fma,f16c", |p: *const half::f16| std::arch::x86_64::_mm256_cvtph_ps(
    std::arch::x86_64::_mm_loadu_si128(p as *const std::arch::x86_64::__m128i)
));

/// Widen an f16 row into `dst` (F16C when available).
pub(crate) fn f16_to_f32_into(src: &[half::f16], dst: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_f16c_fma() && src.len() % 8 == 0 {
        #[target_feature(enable = "avx2,f16c")]
        unsafe fn widen(src: &[half::f16], dst: &mut [f32]) {
            use std::arch::x86_64::*;
            for i in (0..src.len()).step_by(8) {
                let v = _mm256_cvtph_ps(_mm_loadu_si128(src.as_ptr().add(i) as *const __m128i));
                _mm256_storeu_ps(dst.as_mut_ptr().add(i), v);
            }
        }
        // SAFETY: F16C/AVX2 detected; lengths checked by the caller's slices.
        unsafe { widen(src, &mut dst[..src.len()]) };
        return;
    }
    for (d, s) in dst.iter_mut().zip(src) {
        *d = s.to_f32();
    }
}

#[cfg(target_arch = "x86_64")]
fn has_avx2_f16c_fma() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c"))
}

/// [`attend_shared_kv`] over an f16 cache (half the bytes per step).
pub(crate) fn attend_shared_kv_f16(q: &[f32], k: &[half::f16], v: &[half::f16], hd: usize, scale: f32, scratch: &mut [f32], out: &mut [f32]) {
    let (n_rep, seq) = (q.len() / hd, k.len() / hd);
    let (scores, rest) = scratch[..2 * n_rep * seq + hd].split_at_mut(n_rep * seq);
    let (probs, vrow) = rest.split_at_mut(n_rep * seq);
    let mut vectorized = false;
    #[cfg(target_arch = "x86_64")]
    if has_avx2_f16c_fma() && n_rep <= 8 && hd % 8 == 0 {
        // SAFETY: AVX2, FMA and F16C were detected; the slices have the shapes above.
        unsafe { shared_kv_scores_f16_avx2(q, k, hd, scale, scores) };
        vectorized = true;
    }
    if !vectorized {
        for (r, qr) in q.chunks_exact(hd).enumerate() {
            for (j, kr) in k.chunks_exact(hd).enumerate() {
                scores[r * seq + j] = qr.iter().zip(kr).map(|(a, b)| a * b.to_f32()).sum::<f32>() * scale;
            }
        }
    }
    for (s, p) in scores.chunks_exact(seq).zip(probs.chunks_exact_mut(seq)) {
        let max = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let inv = 1.0 / exp_shifted(p, s, max);
        p.iter_mut().for_each(|x| *x *= inv);
    }
    out.fill(0.0);
    for (j, vr) in v.chunks_exact(hd).enumerate() {
        f16_to_f32_into(vr, vrow);
        for (r, o) in out.chunks_exact_mut(hd).enumerate() {
            let pj = probs[r * seq + j];
            for (o, &vv) in o.iter_mut().zip(vrow.iter()) {
                *o += pj * vv;
            }
        }
    }
}

struct OutPtr(*mut f32);
// SAFETY: tasks write disjoint regions of the buffer behind the pointer.
unsafe impl Send for OutPtr {}
unsafe impl Sync for OutPtr {}
impl OutPtr {
    fn get(&self) -> *mut f32 {
        self.0
    }
}

/// Scores per head from which forja's CPU attention beats [`attention_host`]: 1.1x at 300 frames,
/// 1.5-2x at 500-1500 (4 AVX-512 threads); at 138 it is slower.
const FORJA_ATTENTION: usize = 1 << 16;

/// Unmasked multi-head attention: `softmax(Q_h K_h^T * scale) V_h` per head,
/// with `q: [Tq, d]` and `k`, `v: [Tk, d]` holding the heads side by side
/// (the layout linear layers produce); returns `[Tq, d]`.
///
/// Both fast paths avoid materializing the `[heads, Tq, Tk]` scores and
/// probabilities, which for a 1500-frame encoder is 2 x 180 MB per layer and
/// made attention memory-bound: the host works in tiles of queries that stay
/// in L2, the GPU kernel uses an online softmax.
pub(crate) fn attention<B: Backend>(
    q: Tensor<B, 2>,
    k: Tensor<B, 2>,
    v: Tensor<B, 2>,
    n_heads: usize,
    scale: f32,
) -> Tensor<B, 2> {
    let [tq, d] = q.dims();
    let [tk, _] = k.dims();
    let hd = d / n_heads;
    // `TRANSCRIBE_ATTENTION=split` keeps the three separate ops for A/B runs.
    static FUSED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let fused = *FUSED.get_or_init(|| std::env::var("TRANSCRIBE_ATTENTION").as_deref() != Ok("split"));
    if fused
        && std::any::TypeId::of::<B>() == std::any::TypeId::of::<transcribe_core::backend::Gpu>()
        && crate::gpu::attention_supported(hd)
    {
        return crate::gpu::attention(q, k, v, n_heads, scale);
    }
    if fused && is_cpu_backend::<B>() && tq * tk >= FORJA_ATTENTION {
        let heads = |t: Tensor<B, 2>, len: usize| t.forja().reshape(&[1, len, n_heads, hd]).permute(&[0, 2, 1, 3]);
        let o = forja::nn::AttentionOptions { scale: Some(scale), ..Default::default() };
        let device = q.device();
        let y = forja::nn::attention_with(&heads(q, tq), &heads(k, tk), &heads(v, tk), None, &o);
        return Tensor::from_forja(y.permute(&[0, 2, 1, 3]).reshape(&[tq, d]), &device);
    }
    if fused && is_cpu_backend::<B>() && tq * tk * d >= SERIAL_MAX_WORK {
        let device = q.device();
        let out = with_host_slice(&q, |qs| {
            with_host_slice(&k, |ks| with_host_slice(&v, |vs| attention_host(qs, ks, vs, tq, tk, d, n_heads, scale)))
        });
        return Tensor::from_data(TensorData::new(out, [tq, d]), &device);
    }
    let heads = |t: Tensor<B, 2>, len: usize| t.reshape([len, n_heads, hd]).swap_dims(0, 1);
    let probs = softmax(heads(q, tq).mm_scaled(heads(k, tk).swap_dims(1, 2), scale), 2);
    crate::contiguous(probs.mm(heads(v, tk)).swap_dims(0, 1)).reshape([tq, d])
}

/// [`attention`] for operands already split as `[heads, T, head_dim]`
/// (typically lazy permutes of `[T, heads, head_dim]`, which fold back for free).
pub(crate) fn attention_heads<B: Backend>(q: Tensor<B, 3>, k: Tensor<B, 3>, v: Tensor<B, 3>, scale: f32) -> Tensor<B, 2> {
    let [h, tq, hd] = q.dims();
    let [_, tk, _] = k.dims();
    let flat = |t: Tensor<B, 3>, len: usize| crate::contiguous(t.swap_dims(0, 1)).reshape([len, h * hd]);
    attention(flat(q, tq), flat(k, tk), flat(v, tk), h, scale)
}

fn attention_host(q: &[f32], k: &[f32], v: &[f32], tq: usize, tk: usize, d: usize, n_heads: usize, scale: f32) -> Vec<f32> {
    attention_host_masked(q, k, v, tq, tk, d, n_heads, scale, None)
}

/// Causal sliding-window mask in absolute positions: query `q0 + i` sees key
/// `k0 + j` iff `0 <= (q0 + i) - (k0 + j) < window`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CausalWindow {
    pub q0: usize,
    pub k0: usize,
    pub window: usize,
}

impl CausalWindow {
    /// Visible key indices `lo..hi` of query row `i` (empty when none).
    fn range(&self, i: usize, tk: usize) -> (usize, usize) {
        let a = self.q0 + i + 1; // keys at absolute < a
        let hi = a.saturating_sub(self.k0).min(tk);
        let lo = a.saturating_sub(self.window).saturating_sub(self.k0).min(hi);
        (lo, hi)
    }
}

/// [`attention_host`] with an optional [`CausalWindow`]: each tile of queries
/// only multiplies the keys its rows can see (a causal encoder does about
/// half the work), rows outside their own range get zero probability.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_host_masked(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    tq: usize,
    tk: usize,
    d: usize,
    n_heads: usize,
    scale: f32,
    mask: Option<CausalWindow>,
) -> Vec<f32> {
    /// Queries per task: scores and probabilities of a tile fit in L2.
    const TILE: usize = 32;
    let hd = d / n_heads;
    let tiles = tq.div_ceil(TILE);
    let mut out = vec![0.0f32; tq * d];
    let optr = OutPtr(out.as_mut_ptr());
    let range = |i: usize| mask.map_or((0, tk), |m| m.range(i, tk));
    (0..n_heads * tiles).into_par_iter().for_each_init(
        || (vec![0.0f32; TILE * tk], vec![0.0f32; TILE * tk]),
        |(scores, probs), task| {
            let (h, r0) = (task / tiles, (task % tiles) * TILE);
            let rows = TILE.min(tq - r0);
            // Keys any row of the tile sees (both ends grow with the row).
            let (klo, khi) = (range(r0).0, range(r0 + rows - 1).1);
            let span = khi.saturating_sub(klo);
            if span == 0 {
                return; // no visible keys: the rows stay zero
            }
            // SAFETY: the operands are `[T, d]` slices; head `h` of row `r`
            // starts at `r * d + h * hd`, which the strides below describe.
            unsafe {
                gemm::gemm(
                    rows, span, hd,
                    scores.as_mut_ptr(), 1, span as isize, false,
                    q.as_ptr().add(r0 * d + h * hd), 1, d as isize,
                    k.as_ptr().add(klo * d + h * hd), d as isize, 1,
                    0.0f32, scale,
                    false, false, false,
                    gemm::Parallelism::None,
                );
            }
            for (i, (s, p)) in scores[..rows * span].chunks(span).zip(probs.chunks_mut(span)).enumerate() {
                let (lo, hi) = range(r0 + i);
                let (lo, hi) = (lo.max(klo) - klo, hi.max(klo) - klo);
                p[..lo].fill(0.0);
                p[hi..].fill(0.0);
                if lo < hi {
                    let max = s[lo..hi].iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let inv = 1.0 / exp_shifted(&mut p[lo..hi], &s[lo..hi], max);
                    p[lo..hi].iter_mut().for_each(|x| *x *= inv);
                }
            }
            // SAFETY: as above; this task alone writes rows `r0..r0 + rows`
            // of head `h` in `out`.
            unsafe {
                gemm::gemm(
                    rows, hd, span,
                    optr.get().add(r0 * d + h * hd), 1, d as isize, false,
                    probs.as_ptr(), 1, span as isize,
                    v.as_ptr().add(klo * d + h * hd), 1, d as isize,
                    0.0f32, 1.0f32,
                    false, false, false,
                    gemm::Parallelism::None,
                );
            }
        },
    );
    out
}

/// `a.mm(b)`: [`matmul`] as a method, so model code keeps its chaining style.
pub(crate) trait Mm {
    fn mm(self, rhs: Self) -> Self;
    /// `self.mm(rhs) * scale`, see [`matmul_scaled`].
    fn mm_scaled(self, rhs: Self, scale: f32) -> Self;
}

impl<const D: usize, B: Backend> Mm for Tensor<B, D> {
    #[inline]
    fn mm(self, rhs: Self) -> Self {
        matmul(self, rhs)
    }
    #[inline]
    fn mm_scaled(self, rhs: Self, scale: f32) -> Self {
        matmul_scaled(self, rhs, scale)
    }
}

/// Multiply-adds above which a dense convolution leaves the GPU. As
/// one dispatch, a convolution of this size
/// ran long enough on RADV for the driver to reset the device (Qwen3-ASR's
/// 480->480 3x3 stem is ~18e9). The host GEMM path has no such limit.
const GPU_HOST_CONV_MADS: usize = 1 << 31;

/// Whether [`conv2d_host`] should handle this convolution: dense
/// (`groups == 1`, unit dilation) and either on the CPU backend with enough
/// work to amortize the im2col tiles, or on a GPU backend with too much work
/// for one dispatch.
pub(crate) fn conv_fast_path<B: Backend>(
    out_positions: usize,
    weight_dims: [usize; 4],
    dilation: [usize; 2],
    groups: usize,
) -> bool {
    let [o, c, kh, kw] = weight_dims;
    if groups != 1 || dilation != [1, 1] {
        return false;
    }
    let work = out_positions * o * c * kh * kw;
    if is_cpu_backend::<B>() {
        // Narrow patches (e.g. a 3x3 stem over one channel) stay faster in the direct loop.
        c * kh * kw >= 32 && work >= (1 << 20)
    } else {
        // Narrow-patch stems (one input channel) crawl in a direct GPU
        // kernel: 48 ms for a 1->256 3x3 stride-2 stem over 1056x80, against
        // a few ms on the host including the upload of the result.
        work >= GPU_HOST_CONV_MADS
            || (gpu_conv_rewrites() && c * kh * kw < 32 && out_positions * o >= (1 << 20))
    }
}

/// Whether GPU convolutions may be rewritten (narrow stems on the host,
/// pointwise convs as matmul). `TRANSCRIBE_GPU_CONV=direct` keeps the
/// direct kernel for A/B runs.
pub(crate) fn gpu_conv_rewrites() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TRANSCRIBE_GPU_CONV").as_deref() != Ok("direct"))
}

/// Whether a dense pointwise (1x1, stride 1, no padding) convolution should
/// run as a matmul: on device backends the matmul kernel is several times
/// faster than the direct convolution for the same arithmetic.
pub(crate) fn pointwise_as_matmul<B: Backend>(
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    groups: usize,
) -> bool {
    !is_cpu_backend::<B>()
        && gpu_conv_rewrites()
        && groups == 1
        && kernel == [1, 1]
        && stride == [1, 1]
        && padding == [0, 0]
}

/// Pointwise convolution as `[N*H*W, C] @ W^T`.
/// `x: [N, C, H, W]`, `weight: [O, C, 1, 1]` -> `[N, O, H, W]`.
pub(crate) fn pointwise_conv2d<B: Backend>(
    x: Tensor<B, 4>,
    weight: Tensor<B, 4>,
    bias: Option<Tensor<B, 1>>,
) -> Tensor<B, 4> {
    let [n, c, h, w] = x.dims();
    let o = weight.dims()[0];
    let rows = x.permute([0, 2, 3, 1]).reshape([n * h * w, c]);
    let w_t = weight.reshape([o, c]).transpose().reshape([c, o]);
    let mut y = matmul(rows, w_t);
    if let Some(b) = bias {
        y = y + b.unsqueeze_dim::<2>(0);
    }
    y.reshape([n, h, w, o]).permute([0, 3, 1, 2]).reshape([n, o, h, w])
}

/// Dense 2-D convolution on the host: tiled im2col + cache-blocked GEMM.
/// `x: [N, C, H, W]`, `weight: [O, C, KH, KW]` -> `[N, O, OH, OW]`.
/// On a GPU backend the operands are read back and the result uploaded.
pub(crate) fn conv2d_host<B: Backend>(
    x: Tensor<B, 4>,
    weight: Tensor<B, 4>,
    bias: Option<Tensor<B, 1>>,
    options: &ConvOptions<2>,
) -> Tensor<B, 4> {
    let xd = x.dims();
    let wd = weight.dims();
    let [n, _, h, w] = xd;
    let [o, _, kh, kw] = wd;
    let oh = (h + 2 * options.padding[0] - kh) / options.stride[0] + 1;
    let ow = (w + 2 * options.padding[1] - kw) / options.stride[1] + 1;
    let device = x.device();
    let core = |xv: &[f32], wv: &[f32], bv: Option<&[f32]>| {
        conv2d_core(xv, xd, wv, wd, bv, options.stride, options.padding, [oh, ow])
    };
    let out = if is_cpu_backend::<B>() {
        with_host_slice(&x, |xv| {
            with_host_slice(&weight, |wv| match &bias {
                Some(b) => with_host_slice(b, |bv| core(xv, wv, Some(bv))),
                None => core(xv, wv, None),
            })
        })
    } else {
        let read = |d: TensorData| d.into_vec::<f32>().expect("conv2d_host: f32 tensor data");
        let xv = read(x.into_data());
        let wv = read(weight.into_data());
        let bv = bias.map(|b| read(b.into_data()));
        core(&xv, &wv, bv.as_deref())
    };
    Tensor::from_data(TensorData::new(out, [n, o, oh, ow]), &device)
}

#[allow(clippy::too_many_arguments)]
fn conv2d_core(
    xv: &[f32],
    [n, c, h, w]: [usize; 4],
    wv: &[f32],
    [o, _, kh, kw]: [usize; 4],
    bv: Option<&[f32]>,
    [sh, sw]: [usize; 2],
    [ph, pw]: [usize; 2],
    [oh, ow]: [usize; 2],
) -> Vec<f32> {
    let k = c * kh * kw;
    let m = n * oh * ow;
    let use_avx2 = has_avx2_fma();
    let wref = WRef::F32(wv);

    // rows[m, o]: one im2col tile per task, built and consumed in cache.
    let mb = gemm_block_rows(m);
    let mut rows = vec![0.0f32; m * o];
    rows.par_chunks_mut(mb * o).enumerate().for_each_init(
        || (vec![0.0f32; mb * k], vec![0.0f32; k]),
        |(cols, scratch), (bi, out_blk)| {
            let m0 = bi * mb;
            let nrows = out_blk.len() / o;
            for dr in 0..nrows {
                let r = m0 + dr;
                let b = r / (oh * ow);
                let y = (r / ow) % oh;
                let xo = r % ow;
                let col = &mut cols[dr * k..(dr + 1) * k];
                let mut ci = 0usize;
                for ch in 0..c {
                    let plane = &xv[(b * c + ch) * h * w..(b * c + ch + 1) * h * w];
                    for ky in 0..kh {
                        let iy = (y * sh + ky) as isize - ph as isize;
                        if iy < 0 || iy >= h as isize {
                            col[ci..ci + kw].fill(0.0);
                            ci += kw;
                            continue;
                        }
                        let line = &plane[iy as usize * w..(iy as usize + 1) * w];
                        for kx in 0..kw {
                            let ix = (xo * sw + kx) as isize - pw as isize;
                            col[ci] = if ix < 0 || ix >= w as isize { 0.0 } else { line[ix as usize] };
                            ci += 1;
                        }
                    }
                }
            }
            gemm_block_serial(
                &cols[..nrows * k],
                nrows,
                k,
                &wref,
                o,
                bv,
                out_blk,
                scratch,
                use_avx2,
            );
        },
    );

    // [N, OH*OW, O] -> [N, O, OH*OW]
    let plane = oh * ow;
    let mut out = vec![0.0f32; m * o];
    out.par_chunks_mut(plane).enumerate().for_each(|(idx, dst)| {
        let (b, oc) = (idx / o, idx % o);
        let src = &rows[b * plane * o..(b + 1) * plane * o];
        for (p, d) in dst.iter_mut().enumerate() {
            *d = src[p * o + oc];
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use transcribe_core::backend::Cpu;

    /// The f16-cache attention equals the f32 one on the same (f16-rounded) keys and values.
    #[test]
    fn shared_kv_f16_matches_f32() {
        for &(n_rep, hd, seq) in &[(4usize, 64usize, 37usize), (2, 128, 5), (1, 16, 1), (8, 64, 200)] {
            let q = rnd(n_rep * hd, 11);
            let round = |v: Vec<f32>| v.into_iter().map(|x| half::f16::from_f32(x)).collect::<Vec<_>>();
            let (k16, v16) = (round(rnd(seq * hd, 12)), round(rnd(seq * hd, 13)));
            let widen = |v: &[half::f16]| v.iter().map(|x| x.to_f32()).collect::<Vec<f32>>();
            let (k32, v32) = (widen(&k16), widen(&v16));
            let mut scratch = vec![0.0f32; 2 * n_rep * seq + hd];
            let (mut a, mut b) = (vec![0.0f32; n_rep * hd], vec![0.0f32; n_rep * hd]);
            attend_shared_kv(&q, &k32, &v32, hd, 0.125, &mut scratch, &mut a);
            attend_shared_kv_f16(&q, &k16, &v16, hd, 0.125, &mut scratch, &mut b);
            for (x, y) in a.iter().zip(&b) {
                assert!((x - y).abs() < 1e-5, "n_rep={n_rep} hd={hd} seq={seq}: {x} vs {y}");
            }
        }
    }

    /// Masked host attention against a direct softmax over each row's
    /// visible keys (empty rows give zeros).
    #[test]
    fn causal_window_attention_matches_reference() {
        let (n_heads, hd) = (3usize, 8usize);
        let d = n_heads * hd;
        for &(tq, tk, q0, k0, window) in &[(70usize, 70usize, 0usize, 0usize, usize::MAX), (70, 70, 0, 0, 20), (33, 90, 57, 0, 40), (40, 50, 100, 80, 25), (5, 12, 3, 0, 4)] {
            let (q, k, v) = (rnd(tq * d, 1), rnd(tk * d, 2), rnd(tk * d, 3));
            let mask = CausalWindow { q0, k0, window };
            let got = attention_host_masked(&q, &k, &v, tq, tk, d, n_heads, 0.3, Some(mask));
            for i in 0..tq {
                let (lo, hi) = mask.range(i, tk);
                for h in 0..n_heads {
                    let s: Vec<f64> = (lo..hi)
                        .map(|j| (0..hd).map(|e| (q[i * d + h * hd + e] * k[j * d + h * hd + e]) as f64).sum::<f64>() * 0.3)
                        .collect();
                    let mx = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let z: f64 = s.iter().map(|x| (x - mx).exp()).sum();
                    for e in 0..hd {
                        let want: f64 = (lo..hi).map(|j| (s[j - lo] - mx).exp() / z * v[j * d + h * hd + e] as f64).sum();
                        let g = got[i * d + h * hd + e] as f64;
                        assert!((g - want).abs() < 1e-4, "tq={tq} q0={q0} w={window} row {i} head {h}: {g} vs {want}");
                    }
                }
            }
        }
    }

    fn rnd(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((((i + seed) * 2654435761usize) % 2001) as f32 - 1000.0) * 0.003)
            .collect()
    }

    fn t<const D: usize>(shape: [usize; D], seed: usize) -> Tensor<Cpu, D> {
        let n: usize = shape.iter().product();
        Tensor::from_data(TensorData::new(rnd(n, seed), shape), &Default::default())
    }

    fn max_diff<const D: usize>(a: Tensor<Cpu, D>, b: Tensor<Cpu, D>) -> f32 {
        assert_eq!(a.dims(), b.dims());
        let av: Vec<f32> = a.into_data().into_vec().unwrap();
        let bv: Vec<f32> = b.into_data().into_vec().unwrap();
        av.iter().zip(&bv).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
    }

    #[test]
    fn activations_match_tensor_ops() {
        let x = t([4, 96, 128], 1);
        assert!(use_fast(&x));
        assert!(max_diff(softmax(x.clone(), 2), transcribe_core::tensor::activation::softmax(x.clone(), 2)) < 1e-6);
        assert!(max_diff(gelu(x.clone()), transcribe_core::tensor::activation::gelu(x.clone())) < 1e-6);
        assert!(max_diff(silu(x.clone()), transcribe_core::tensor::activation::silu(x)) < 1e-6);
    }

    #[test]
    fn matmul_matches_tensor_ops() {
        // 2-D, with a lazily transposed right operand.
        let a = t([37, 64], 11);
        let b = t([50, 64], 12);
        let want = a.clone().matmul(b.clone().transpose());
        let d = max_diff(matmul(a, b.transpose()), want);
        assert!(d < 1e-3, "2d max diff {d}");
        // Batched (parallel-over-batch path), permuted left and right operands.
        let q = t([40, 6, 16], 13).swap_dims(0, 1);
        let k = t([6, 33, 16], 14);
        let want = q.clone().matmul(k.clone().swap_dims(1, 2));
        let d = max_diff(matmul(q, k.swap_dims(1, 2)), want);
        assert!(d < 1e-3, "3d max diff {d}");
        // 4-D, sequential-over-batch path.
        let x = t([1, 2, 70, 48], 15);
        let y = t([1, 2, 48, 90], 16);
        let want = x.clone().matmul(y.clone());
        let d = max_diff(matmul(x, y), want);
        assert!(d < 1e-3, "4d max diff {d}");
    }

    #[test]
    fn matmul_broadcasts_single_matrix() {
        let q = t([3, 4, 20, 16], 21);
        let e = t([1, 1, 16, 39], 22);
        let want = q.clone().matmul(e.clone());
        let got = matmul(q, e);
        assert_eq!(got.dims(), [3, 4, 20, 39]);
        assert!(max_diff(got, want) < 1e-3);
    }

    #[test]
    fn contiguous_matches_permuted_view() {
        let x = t([5, 7, 9, 11], 31).permute([2, 0, 3, 1]);
        let want: Vec<f32> = x.clone().into_data().into_vec().unwrap();
        let got = crate::contiguous(x);
        assert_eq!(got.dims(), [9, 5, 11, 7]);
        assert_eq!(got.into_data().into_vec::<f32>().unwrap(), want);
        // Large enough for the parallel path.
        let y = t([64, 700], 32).transpose();
        let want: Vec<f32> = y.clone().into_data().into_vec().unwrap();
        assert_eq!(crate::contiguous(y).into_data().into_vec::<f32>().unwrap(), want);
    }

    #[test]
    fn shaw_rel_shift_matches_reshape_trick() {
        let (nb, nh, ctx) = (3, 2, 7);
        let pos_len = 2 * ctx - 1;
        let bd = t([nb, nh, ctx, pos_len], 41);
        let zeros = Tensor::<Cpu, 4>::zeros([nb, nh, ctx, 1], &Default::default());
        let want = Tensor::cat(vec![zeros, bd.clone()], 3)
            .reshape([nb, nh, pos_len + 1, ctx])
            .slice([0..nb, 0..nh, 1..(pos_len + 1), 0..ctx])
            .reshape([nb, nh, ctx, pos_len])
            .slice([0..nb, 0..nh, 0..ctx, 0..ctx]);
        assert_eq!(max_diff(shaw_rel_shift(bd, ctx), want), 0.0);
    }

    /// Needs a GPU adapter: `cargo test -- --ignored gpu_conv_rewrites_match_direct`.
    #[test]
    #[ignore]
    fn gpu_conv_rewrites_match_direct() {
        use transcribe_core::backend::Gpu;
        transcribe_core::backend::init_gpu(None).unwrap();
        let dev = Default::default();
        let g = |v: Tensor<Cpu, 4>| Tensor::<Gpu, 4>::from_data(v.into_data(), &dev);
        let diff = |a: Tensor<Gpu, 4>, b: Tensor<Gpu, 4>| {
            let av: Vec<f32> = a.into_data().into_vec().unwrap();
            let bv: Vec<f32> = b.into_data().into_vec().unwrap();
            av.iter().zip(&bv).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
        };
        // Pointwise conv as matmul.
        let (x, w) = (g(t([1, 24, 30, 11], 51)), g(t([40, 24, 1, 1], 52)));
        let b = Tensor::<Gpu, 1>::from_data(t([40], 53).into_data(), &dev);
        let want = transcribe_core::tensor::module::conv2d(x.clone(), w.clone(), Some(b.clone()), ConvOptions::new([1, 1], [0, 0], [1, 1], 1));
        let d = diff(pointwise_conv2d(x, w, Some(b)), want);
        assert!(d < 1e-3, "pointwise max diff {d}");
        // Narrow stem on the host.
        let (x, w) = (g(t([1, 1, 300, 80], 54)), g(t([64, 1, 3, 3], 55)));
        let opt = ConvOptions::new([2, 2], [1, 1], [1, 1], 1);
        assert!(conv_fast_path::<Gpu>(150 * 40, [64, 1, 3, 3], [1, 1], 1) == false);
        let want = transcribe_core::tensor::module::conv2d(x.clone(), w.clone(), None, opt.clone());
        let d = diff(conv2d_host(x, w, None, &opt), want);
        assert!(d < 1e-3, "stem max diff {d}");
    }

    /// Needs a GPU adapter: `cargo test -- --ignored gpu_matmul_matches_tensor_ops`.
    #[test]
    #[ignore]
    fn gpu_matmul_matches_tensor_ops() {
        use transcribe_core::backend::Gpu;
        transcribe_core::backend::init_gpu(None).unwrap();
        let dev = Default::default();
        fn g<const D: usize>(v: Tensor<Cpu, D>, dev: &<Gpu as Backend>::Device) -> Tensor<Gpu, D> {
            Tensor::from_data(v.into_data(), dev)
        }
        fn diff<const D: usize>(a: Tensor<Gpu, D>, b: Tensor<Gpu, D>) -> f32 {
            assert_eq!(a.dims(), b.dims());
            let av: Vec<f32> = a.into_data().into_vec().unwrap();
            let bv: Vec<f32> = b.into_data().into_vec().unwrap();
            av.iter().zip(&bv).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
        }
        // 2-D with ragged edges in both block dimensions.
        let (a, b) = (g(t([37, 99], 61), &dev), g(t([99, 101], 62), &dev));
        assert!(diff(matmul(a.clone(), b.clone()), a.matmul(b)) < 1e-3);
        // Batched, permuted right operand.
        let (q, k) = (g(t([6, 40, 16], 63), &dev), g(t([6, 33, 16], 64), &dev));
        let want = q.clone().matmul(k.clone().swap_dims(1, 2));
        assert!(diff(matmul(q, k.swap_dims(1, 2)), want) < 1e-3);
        // One matrix shared by every batch, on either side.
        let (q, e) = (g(t([3, 4, 35, 16], 65), &dev), g(t([1, 1, 16, 39], 66), &dev));
        assert!(diff(matmul(q.clone(), e.clone()), q.matmul(e)) < 1e-3);
        let (e, q) = (g(t([1, 1, 39, 16], 67), &dev), g(t([3, 4, 16, 35], 68), &dev));
        assert!(diff(matmul(e.clone(), q.clone()), e.matmul(q)) < 1e-3);
        // Few rows.
        let (a, b) = (g(t([3, 20], 69), &dev), g(t([20, 50], 70), &dev));
        assert!(diff(matmul(a.clone(), b.clone()), a.matmul(b)) < 1e-3);
    }

    #[test]
    fn exp_shifted_matches_libm() {
        let src: Vec<f32> = (0..1003).map(|i| -(i as f32) * 0.09 + ((i * 7 % 13) as f32) * 0.01).collect();
        let max = src.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut got = vec![0.0f32; src.len()];
        let sum = exp_shifted(&mut got, &src, max);
        let mut want_sum = 0.0f32;
        for (g, &a) in got.iter().zip(&src) {
            let w = (a - max).exp();
            want_sum += w;
            assert!((g - w).abs() <= 4e-7 * w + 1e-37, "exp({}) = {g}, want {w}", a - max);
        }
        assert!((sum - want_sum).abs() <= 1e-5 * want_sum);
        // Masked scores vanish exactly.
        let mut m = [1.0f32; 8];
        exp_shifted(&mut m, &[0.0, -1.0e9, f32::NEG_INFINITY, -100.0, 0.0, 0.0, 0.0, 0.0], 0.0);
        assert_eq!(&m[..5], &[1.0, 0.0, 0.0, 0.0, 1.0]);
    }

    fn attention_reference<B: Backend>(q: Tensor<B, 2>, k: Tensor<B, 2>, v: Tensor<B, 2>, h: usize, scale: f32) -> Vec<f32> {
        let ([tq, d], [tk, _]) = (q.dims(), k.dims());
        let heads = |t: Tensor<B, 2>, len: usize| t.reshape([len, h, d / h]).swap_dims(0, 1);
        let scores = heads(q, tq).matmul(heads(k, tk).swap_dims(1, 2)) * scale;
        let probs = transcribe_core::tensor::activation::softmax(scores, 2);
        let o = probs.matmul(heads(v, tk)).swap_dims(0, 1).reshape([tq, d]);
        o.into_data().into_vec().unwrap()
    }

    #[test]
    fn attention_matches_reference() {
        // 70 queries: two full tiles and a ragged one; 3 heads of 8. The second goes to forja.
        for (tq, tk) in [(70, 53), (300, 260)] {
            let (q, k, v) = (t([tq, 24], 91), t([tk, 24], 92), t([tk, 24], 93));
            let want = attention_reference(q.clone(), k.clone(), v.clone(), 3, 0.35);
            let got: Vec<f32> = attention(q, k, v, 3, 0.35).into_data().into_vec().unwrap();
            let d = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(d < 1e-5, "{tq}x{tk}: max diff {d}");
        }
    }

    #[test]
    fn attend_shared_kv_matches_reference() {
        // 4 query heads of 16 dims over 37 cached positions.
        let (q, k, v) = (t([1, 64], 97), t([37, 16], 98), t([37, 16], 99));
        let host = |x: Tensor<Cpu, 2>| -> Vec<f32> { x.into_data().into_vec().unwrap() };
        let (qv, kv, vv) = (host(q), host(k), host(v));
        let mut want = vec![0.0f32; 64];
        for r in 0..4 {
            let s: Vec<f32> = kv.chunks(16).map(|kr| 0.3 * kr.iter().zip(&qv[r * 16..]).map(|(a, b)| a * b).sum::<f32>()).collect();
            let m = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = s.iter().map(|x| (x - m).exp()).collect();
            let z: f32 = e.iter().sum();
            for (p, vr) in e.iter().zip(vv.chunks(16)) {
                for d in 0..16 {
                    want[r * 16 + d] += p / z * vr[d];
                }
            }
        }
        let mut got = vec![9.0f32; 64];
        attend_shared_kv(&qv, &kv, &vv, 16, 0.3, &mut vec![0.0; 2 * 4 * 37], &mut got);
        let d = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(d < 1e-5, "max diff {d}");
    }

    #[test]
    fn attention_host_matches_reference() {
        let (q, k, v) = (t([70, 24], 94), t([53, 24], 95), t([53, 24], 96));
        let want = attention_reference(q.clone(), k.clone(), v.clone(), 3, 0.35);
        let host = |x: Tensor<Cpu, 2>| -> Vec<f32> { x.into_data().into_vec().unwrap() };
        let got = attention_host(&host(q), &host(k), &host(v), 70, 53, 24, 3, 0.35);
        let d = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(d < 1e-5, "max diff {d}");
    }

    /// Needs a GPU adapter: `cargo test -- --ignored gpu_attention_matches_reference`.
    #[test]
    #[ignore]
    fn gpu_fused_passes_match_tensor_ops() {
        use transcribe_core::backend::Gpu;
        let (dev, _) = transcribe_core::backend::init_gpu(None).unwrap();
        let to2 = |v: &Tensor<Cpu, 2>| Tensor::<Gpu, 2>::from_data(v.clone().into_data(), &dev);
        let to1 = |v: &Tensor<Cpu, 1>| Tensor::<Gpu, 1>::from_data(v.clone().into_data(), &dev);
        let near = |a: Vec<f32>, b: Vec<f32>| {
            assert_eq!(a.len(), b.len());
            let d = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
            assert!(d < 1e-5, "off by {d}");
        };
        let (x, y, one) = (t([37, 24], 5), t([37, 24], 6), t([2, 24], 7));
        let s = one.clone().slice([0..1, 0..24]).squeeze::<1>(0);
        let b = one.slice([1..2, 0..24]).squeeze::<1>(0);
        near(crate::host_vec(&affine_silu(to2(&x), &to1(&s), &to1(&b))), crate::host_vec(&affine_silu(x.clone(), &s, &b)));
        let w = t([24, 19], 10);
        let c = t([1, 19], 11);
        near(crate::host_vec(&matmul_add(to2(&x), &to2(&w), &to2(&c))), crate::host_vec(&matmul_add(x.clone(), &w, &c)));
        near(crate::host_vec(&matmul_add_relu(to2(&x), &to2(&w), &to2(&c))), crate::host_vec(&matmul_add_relu(x.clone(), &w, &c)));
        near(crate::host_vec(&glu(to2(&x))), crate::host_vec(&glu(x.clone())));
        near(crate::host_vec(&add_scaled(to2(&x), to2(&y), 0.5)), crate::host_vec(&add_scaled(x.clone(), y, 0.5)));
        let (s2, b2) = (s.unsqueeze::<2>(), b.unsqueeze::<2>());
        near(crate::host_vec(&relu_affine(to2(&x), &to2(&s2), &to2(&b2))), crate::host_vec(&relu_affine(x, &s2, &b2)));
        // Full context, a cache before the queries, and offsets that leave the table on both sides.
        for (tq, tk, p, zero) in [(5, 5, 9, 4), (3, 8, 15, 2), (6, 6, 5, 2)] {
            let (c, r) = (t([2 * tq, tk], 8), t([2 * tq, p], 9));
            let got = rel_scores_gpu(&to2(&c).reshape([2, tq, tk]), &to2(&r).reshape([2, tq, p]), zero, 0.3);
            let (c, r) = (crate::host_vec(&c), crate::host_vec(&r));
            let want = (0..2 * tq * tk).map(|i| {
                let (row, k) = (i / tk, (i % tk) as i32);
                let at = zero + k - (row % tq) as i32;
                let pos = if (0..p as i32).contains(&at) { r[row * p + at as usize] } else { 0.0 };
                (c[i] + pos) * 0.3
            });
            near(crate::host_vec(&got), want.collect());
        }
    }

    #[test]
    #[ignore]
    fn gpu_attention_matches_reference() {
        use transcribe_core::backend::Gpu;
        transcribe_core::backend::init_gpu(None).unwrap();
        let dev = Default::default();
        let g = |v: Tensor<Cpu, 2>| Tensor::<Gpu, 2>::from_data(v.into_data(), &dev);
        let (q, k, v) = (g(t([70, 24], 91)), g(t([53, 24], 92)), g(t([53, 24], 93)));
        let want = attention_reference(q.clone(), k.clone(), v.clone(), 3, 0.35);
        let got: Vec<f32> = attention(q, k, v, 3, 0.35).into_data().into_vec().unwrap();
        let d = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(d < 1e-5, "max diff {d}");
    }

    #[test]
    fn matmul_scaled_matches_separate_scale() {
        let (q, k) = (t([3, 5, 8], 81), t([3, 8, 6], 82));
        let want: Vec<f32> = (q.clone().matmul(k.clone()) * 0.25).into_data().into_vec().unwrap();
        let got: Vec<f32> = matmul_scaled(q, k, 0.25).into_data().into_vec().unwrap();
        assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-5));
    }

    #[test]
    fn conv_matches_tensor_ops() {
        // conv2d: batch 2, stride 2, asymmetric kernel/padding.
        let x = t([2, 5, 19, 23], 2);
        let w = t([7, 5, 3, 2], 3);
        let b = t([7], 4);
        let opt = ConvOptions::new([2, 1], [1, 2], [1, 1], 1);
        let want = transcribe_core::tensor::module::conv2d(x.clone(), w.clone(), Some(b.clone()), opt.clone());
        let d = max_diff(conv2d_host(x, w, Some(b), &opt), want);
        assert!(d < 1e-3, "conv2d max diff {d}");

        // conv1d through the public wrapper, large enough to take the fast path.
        let x = t([1, 24, 900], 5);
        let w = t([40, 24, 3], 6);
        let opt = ConvOptions::new([2], [1], [1], 1);
        assert!(conv_fast_path::<Cpu>(450, [40, 24, 1, 3], [1, 1], 1));
        let want = transcribe_core::tensor::module::conv1d(x.clone(), w.clone(), None, opt.clone());
        let d = max_diff(crate::conv1d(x, w, None, opt), want);
        assert!(d < 1e-3, "conv1d max diff {d}");
    }

    #[test]
    fn blocked_gemm_matches_naive() {
        use crate::fast_linear::gemm_cpu;
        let (m, k, n) = (37, 53, 29);
        let (x, w, b) = (rnd(m * k, 7), rnd(n * k, 8), rnd(n, 9));
        let got = gemm_cpu(&x, m, k, WRef::F32(&w), n, Some(&b));
        for i in 0..m {
            for j in 0..n {
                let want: f32 = b[j] + (0..k).map(|l| x[i * k + l] * w[j * k + l]).sum::<f32>();
                assert!((got[i * n + j] - want).abs() < 1e-3, "({i},{j})");
            }
        }
    }
}
