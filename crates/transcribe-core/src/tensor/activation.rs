//! Activation functions. In host memory they are one parallel pass, on the GPU one dispatch.

use super::{wgsl, Backend, Gpu, Tensor, TensorData};
use rayon::prelude::*;
use std::any::TypeId;

/// Elements handed to one Rayon task.
const GRAIN: usize = 1 << 13;

/// `f` of every element, in parallel. `None` off the host.
pub fn map_host<const D: usize, B: Backend>(x: &Tensor<B, D>, f: impl Fn(f32) -> f32 + Sync) -> Option<Tensor<B, D>> {
    if B::AUTODIFF {
        return None;
    }
    let dense = x.clone().contiguous();
    let src = dense.host()?;
    let len: usize = src.shape.iter().product();
    let mut out = vec![0.0f32; len];
    let one = |(o, s): (&mut [f32], &[f32])| o.iter_mut().zip(s).for_each(|(o, &a)| *o = f(a));
    if len <= GRAIN {
        one((&mut out, &src.data[..len]));
    } else {
        out.par_chunks_mut(GRAIN).zip(src.data[..len].par_chunks(GRAIN)).for_each(one);
    }
    Some(Tensor::from_data(TensorData::new(out, x.dims()), &x.device()))
}

fn apply<const D: usize, B: Backend>(
    x: Tensor<B, D>,
    host: impl Fn(f32) -> f32 + Sync,
    (name, functions, expr): (&str, &str, &str),
    composed: impl FnOnce(&forja::Tensor) -> forja::Tensor,
) -> Tensor<B, D> {
    if let Some(y) = map_host(&x, host) {
        return y;
    }
    let raw = x.forja();
    let y = if TypeId::of::<B>() == TypeId::of::<Gpu>() { wgsl::map(name, &raw, functions, expr) } else { composed(&raw) };
    Tensor::from_forja(y, &x.device())
}

pub fn relu<const D: usize, B: Backend>(x: Tensor<B, D>) -> Tensor<B, D> {
    let y = x.forja().relu();
    Tensor::from_forja(y, &x.device())
}

pub fn leaky_relu<const D: usize, B: Backend>(x: Tensor<B, D>, slope: f32) -> Tensor<B, D> {
    let y = x.forja().leaky_relu(slope);
    Tensor::from_forja(y, &x.device())
}

/// GELU with the error function.
pub fn gelu<const D: usize, B: Backend>(x: Tensor<B, D>) -> Tensor<B, D> {
    apply(
        x,
        |a| (a as f64 * 0.5 * (1.0 + libm::erf(a as f64 * std::f64::consts::FRAC_1_SQRT_2))) as f32,
        ("gelu_erf", wgsl::ERFC, "0.5 * x * erfc(-0.70710678 * x)"),
        |x| x.gelu_erf(),
    )
}

/// `x * sigmoid(x)`.
pub fn silu<const D: usize, B: Backend>(x: Tensor<B, D>) -> Tensor<B, D> {
    apply(x, |a| a / (1.0 + (-a).exp()), ("silu", "", "x / (1.0 + exp(-x))"), |x| x.silu())
}

/// `exp(-ln(1 + exp(-x)))` on the host, whose rounding the reference outputs were taken with.
pub fn sigmoid<const D: usize, B: Backend>(x: Tensor<B, D>) -> Tensor<B, D> {
    apply(
        x,
        |a| (-((-a).exp() + 1.0).ln()).exp(),
        ("sigmoid_x", "", "1.0 / (1.0 + exp(-x))"),
        |x| x.sigmoid(),
    )
}

pub fn softmax<const D: usize, B: Backend>(x: Tensor<B, D>, dim: usize) -> Tensor<B, D> {
    let y = x.forja().softmax(dim as isize);
    Tensor::from_forja(y, &x.device())
}

pub fn log_softmax<const D: usize, B: Backend>(x: Tensor<B, D>, dim: usize) -> Tensor<B, D> {
    let y = x.forja().log_softmax(dim as isize);
    Tensor::from_forja(y, &x.device())
}
