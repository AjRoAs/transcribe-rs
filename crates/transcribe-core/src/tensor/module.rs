//! Convolutions by the definition: a loop over the kernel. That is the fast way for depthwise
//! and other narrow ones; the callers send wide ones to matrix products.

use super::{wgsl, Backend, Gpu, Tensor, TensorData};
use rayon::prelude::*;
use std::any::TypeId;

/// Options of a convolution over `N` axes.
#[derive(Clone, Debug)]
pub struct ConvOptions<const N: usize> {
    pub stride: [usize; N],
    /// Zeros on both sides of each axis.
    pub padding: [usize; N],
    pub dilation: [usize; N],
    pub groups: usize,
}

impl<const N: usize> ConvOptions<N> {
    pub fn new(stride: [usize; N], padding: [usize; N], dilation: [usize; N], groups: usize) -> Self {
        ConvOptions { stride, padding, dilation, groups }
    }
}

/// Cross-correlation of `[n, c, t]` with `[out, c / groups, k]`.
pub fn conv1d<B: Backend>(x: Tensor<B, 3>, weight: Tensor<B, 3>, bias: Option<Tensor<B, 1>>, o: ConvOptions<1>) -> Tensor<B, 3> {
    let rows = ConvOptions::new([1, o.stride[0]], [0, o.padding[0]], [1, o.dilation[0]], o.groups);
    let y = conv2d(x.unsqueeze_dim::<4>(2), weight.unsqueeze_dim::<4>(2), bias, rows);
    y.squeeze::<3>(2)
}

/// Cross-correlation of `[n, c, h, w]` with `[out, c / groups, kh, kw]`.
pub fn conv2d<B: Backend>(x: Tensor<B, 4>, weight: Tensor<B, 4>, bias: Option<Tensor<B, 1>>, o: ConvOptions<2>) -> Tensor<B, 4> {
    let device = x.device();
    let [n, c, h, w] = x.dims();
    let [out, cg, kh, kw] = weight.dims();
    assert!(cg * o.groups == c && out % o.groups == 0, "conv of {:?} with {:?} in {} groups", x.dims(), weight.dims(), o.groups);
    let size = |x: usize, k: usize, d: usize| {
        let span = o.dilation[d] * (k - 1) + 1;
        assert!(x + 2 * o.padding[d] >= span, "kernel {:?} on {:?}", weight.dims(), x);
        (x + 2 * o.padding[d] - span) / o.stride[d] + 1
    };
    let (oh, ow) = (size(h, kh, 0), size(w, kw, 1));
    let shape = [n, out, oh, ow];
    if !B::AUTODIFF {
        let (x, weight, bias) = (x.clone().contiguous(), weight.clone().contiguous(), bias.clone().map(Tensor::contiguous));
        if let (Some(xv), Some(wv)) = (x.host(), weight.host()) {
            let bias = bias.as_ref().map(|b| b.host().expect("a host tensor").data);
            let y = direct(xv.data, [n, c, h, w], wv.data, [out, cg, kh, kw], bias, &o, [oh, ow]);
            return Tensor::from_data(TensorData::new(y, shape), &device);
        }
    }
    if TypeId::of::<B>() == TypeId::of::<Gpu>() && o.groups > 1 {
        let (xr, wr) = (x.forja(), weight.forja());
        let params: Vec<u32> = [c, h, w, out, cg, kh, kw, oh, ow, o.stride[0], o.stride[1], o.padding[0], o.padding[1], o.dilation[0], o.dilation[1], out / o.groups]
            .map(|v| v as u32)
            .to_vec();
        let br = bias.map(|b| b.forja());
        let (name, add) = if br.is_some() { ("conv_direct_bias", " + c[oc]") } else { ("conv_direct", "") };
        let mut inputs = vec![&xr, &wr];
        inputs.extend(&br);
        let body = format!(
            "let x = i % param(8u); let y = i / param(8u) % param(7u);\n\
             let rest = i / param(8u) / param(7u); let oc = rest % param(3u); let img = rest / param(3u);\n\
             let first = oc / param(15u) * param(4u);\nvar acc = 0.0;\n\
             for (var ic = 0u; ic < param(4u); ic++) {{\n\
             let plane = (img * param(0u) + first + ic) * param(1u) * param(2u);\n\
             for (var u = 0u; u < param(5u); u++) {{\n\
             let iy = y * param(9u) + u * param(13u);\n\
             if (iy < param(11u) || iy >= param(1u) + param(11u)) {{ continue; }}\n\
             let line = plane + (iy - param(11u)) * param(2u);\n\
             let k = ((oc * param(4u) + ic) * param(5u) + u) * param(6u);\n\
             for (var v = 0u; v < param(6u); v++) {{\n\
             let ix = x * param(10u) + v * param(14u);\n\
             if (ix >= param(12u) && ix < param(2u) + param(12u)) {{ acc += a[line + ix - param(12u)] * b[k + v]; }}\n\
             }}\n}}\n}}\no[i] = acc{add};"
        );
        return Tensor::from_forja(wgsl::elementwise(name, &inputs, &params, "", &body, &shape), &device);
    }
    let options = forja::ConvOptions::default().stride(&o.stride).padding(&o.padding).dilation(&o.dilation).groups(o.groups);
    let y = Tensor::from_forja(x.forja().conv(&weight.forja(), &options), &device);
    match bias {
        Some(b) => y + b.reshape([1, out, 1, 1]),
        None => y,
    }
}

fn direct(
    x: &[f32],
    [_, c, h, w]: [usize; 4],
    weight: &[f32],
    [out, cg, kh, kw]: [usize; 4],
    bias: Option<&[f32]>,
    o: &ConvOptions<2>,
    [oh, ow]: [usize; 2],
) -> Vec<f32> {
    let n = x.len() / (c * h * w).max(1);
    let mut y = vec![0.0f32; n * out * oh * ow];
    let ([sh, sw], [ph, pw], [dh, dw]) = (o.stride, o.padding, o.dilation);
    let one = |(k, plane): (usize, &mut [f32])| {
        let (img, oc) = (k / out, k % out);
        let first = oc / (out / o.groups) * cg;
        for ic in 0..cg {
            let input = &x[(img * c + first + ic) * h * w..][..h * w];
            let kernel = &weight[(oc * cg + ic) * kh * kw..][..kh * kw];
            for (e, &kv) in kernel.iter().enumerate() {
                let (u, v) = (e / kw * dh, e % kw * dw);
                // Columns whose tap falls on the input: the padding would add zeros.
                let lo = pw.saturating_sub(v).div_ceil(sw).min(ow);
                let hi = (w + pw).checked_sub(v + 1).map_or(0, |last| last / sw + 1).clamp(lo, ow);
                if lo == hi {
                    continue;
                }
                for (r, line) in plane.chunks_exact_mut(ow).enumerate() {
                    let Some(iy) = (r * sh + u).checked_sub(ph).filter(|&iy| iy < h) else { continue };
                    let src = &input[iy * w + lo * sw + v - pw..(iy + 1) * w];
                    if sw == 1 {
                        line[lo..hi].iter_mut().zip(src).for_each(|(y, &x)| *y += x * kv);
                    } else {
                        line[lo..hi].iter_mut().zip(src.iter().step_by(sw)).for_each(|(y, &x)| *y += x * kv);
                    }
                }
            }
        }
        if let Some(b) = bias {
            plane.iter_mut().for_each(|y| *y += b[oc]);
        }
    };
    if !y.is_empty() {
        y.par_chunks_exact_mut(oh * ow).enumerate().for_each(one);
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{Autodiff, Cpu};

    /// The direct loops against forja's convolution, which the autodiff backend runs.
    #[test]
    fn direct_convolution_matches_forja() {
        fn run<B: Backend>(groups: usize, stride: [usize; 2], padding: [usize; 2], dilation: [usize; 2]) -> Vec<f32> {
            let make = |shape: [usize; 4], seed: usize| {
                let n = shape.iter().product::<usize>();
                let v = (0..n).map(|i| ((i * 7919 + seed) % 23) as f32 - 11.0).collect::<Vec<f32>>();
                Tensor::<B, 4>::from_data(TensorData::new(v, shape), &Default::default())
            };
            let (x, w) = (make([2, 6, 9, 11], 1), make([12, 6 / groups, 3, 4], 5));
            let b = Tensor::from_data(TensorData::new((0..12).map(|i| i as f32).collect(), [12]), &Default::default());
            conv2d(x, w, Some(b), ConvOptions::new(stride, padding, dilation, groups)).into_data().into_vec().unwrap()
        }
        for groups in [1, 2, 6] {
            for (s, p, d) in [([1, 1], [0, 0], [1, 1]), ([2, 2], [1, 1], [1, 1]), ([1, 3], [2, 5], [2, 1]), ([3, 1], [0, 1], [1, 3])] {
                assert_eq!(run::<Cpu>(groups, s, p, d), run::<Autodiff<Cpu>>(groups, s, p, d), "groups {groups} {s:?} {p:?} {d:?}");
            }
        }
    }
}
