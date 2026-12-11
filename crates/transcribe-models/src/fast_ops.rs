//! Multi-threaded CPU replacements for `burn-ndarray` hot spots.
//!
//! `burn-ndarray 0.18` runs elementwise ops (`exp`, `erf`, ...) as scalar
//! single-threaded `mapv` and convolutions as direct loops, which dominate
//! encoder time on CPU. The functions here are drop-in replacements with the
//! same signatures as `burn::tensor::activation::*`: on the CPU backend they
//! run Rayon-parallel kernels on the host buffer, on every other backend (and
//! for small tensors) they delegate to burn unchanged.

use burn::tensor::backend::Backend;
use burn::tensor::ops::ConvOptions;
use burn::tensor::{Tensor, TensorData};
use rayon::prelude::*;

use crate::fast_linear::{
    gemm_block_rows, gemm_block_serial, has_avx2_fma, is_cpu_backend, with_host_slice, WRef,
};

/// Below this many elements the host round-trip costs more than it saves.
const MIN_PAR_ELEMS: usize = 1 << 15;
/// Elements handed to one Rayon task.
const PAR_GRAIN: usize = 1 << 13;

/// `out[i] = f(src[i])` in parallel, written into a fresh buffer.
fn map_par<const D: usize, B: Backend>(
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
fn use_fast<const D: usize, B: Backend>(x: &Tensor<B, D>) -> bool {
    is_cpu_backend::<B>() && x.dims().iter().product::<usize>() >= MIN_PAR_ELEMS
}

/// Softmax along `dim` (fast path when `dim` is the last axis).
pub(crate) fn softmax<const D: usize, B: Backend>(x: Tensor<B, D>, dim: usize) -> Tensor<B, D> {
    if dim != D - 1 || !use_fast(&x) {
        return burn::tensor::activation::softmax(x, dim);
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
                let mut sum = 0.0f32;
                for (o, &a) in o.iter_mut().zip(s) {
                    *o = (a - max).exp();
                    sum += *o;
                }
                let inv = 1.0 / sum;
                o.iter_mut().for_each(|o| *o *= inv);
            }
        });
        out
    });
    Tensor::from_data(TensorData::new(out, dims), &device)
}

/// Exact (erf-based) GELU, matching `burn::tensor::activation::gelu`.
pub(crate) fn gelu<const D: usize, B: Backend>(x: Tensor<B, D>) -> Tensor<B, D> {
    if !use_fast(&x) {
        return burn::tensor::activation::gelu(x);
    }
    map_par(x, |a| {
        (a as f64 * 0.5 * (1.0 + libm::erf(a as f64 * std::f64::consts::FRAC_1_SQRT_2))) as f32
    })
}

/// SiLU / swish: `x * sigmoid(x)`.
pub(crate) fn silu<const D: usize, B: Backend>(x: Tensor<B, D>) -> Tensor<B, D> {
    if !use_fast(&x) {
        return burn::tensor::activation::silu(x);
    }
    map_par(x, |a| a / (1.0 + (-a).exp()))
}

/// Multiply-adds above which a dense convolution leaves the GPU. cubecl runs
/// a convolution as one direct-loop dispatch; at this size a single dispatch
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
        // Narrow patches (e.g. a 3x3 stem over one channel) stay faster in burn's direct loop.
        c * kh * kw >= 32 && work >= (1 << 20)
    } else {
        work >= GPU_HOST_CONV_MADS
    }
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
    fn activations_match_burn() {
        let x = t([4, 96, 128], 1);
        assert!(use_fast(&x));
        assert!(max_diff(softmax(x.clone(), 2), burn::tensor::activation::softmax(x.clone(), 2)) < 1e-6);
        assert!(max_diff(gelu(x.clone()), burn::tensor::activation::gelu(x.clone())) < 1e-6);
        assert!(max_diff(silu(x.clone()), burn::tensor::activation::silu(x)) < 1e-6);
    }

    #[test]
    fn conv_matches_burn() {
        // conv2d: batch 2, stride 2, asymmetric kernel/padding.
        let x = t([2, 5, 19, 23], 2);
        let w = t([7, 5, 3, 2], 3);
        let b = t([7], 4);
        let opt = ConvOptions::new([2, 1], [1, 2], [1, 1], 1);
        let want = burn::tensor::module::conv2d(x.clone(), w.clone(), Some(b.clone()), opt.clone());
        let d = max_diff(conv2d_host(x, w, Some(b), &opt), want);
        assert!(d < 1e-3, "conv2d max diff {d}");

        // conv1d through the public wrapper, large enough to take the fast path.
        let x = t([1, 24, 900], 5);
        let w = t([40, 24, 3], 6);
        let opt = ConvOptions::new([2], [1], [1], 1);
        assert!(conv_fast_path::<Cpu>(450, [40, 24, 1, 3], [1, 1], 1));
        let want = burn::tensor::module::conv1d(x.clone(), w.clone(), None, opt.clone());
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
