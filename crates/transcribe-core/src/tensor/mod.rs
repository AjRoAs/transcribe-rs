//! Tensors whose rank and backend are part of the type, over [`forja`].
//!
//! forja computes; this module adds what the model families want on top of it:
//!
//! - the rank in the type, so `let [t, d] = x.dims()` is checked by the compiler;
//! - the backend in the type ([`Cpu`], [`Gpu`], [`Autodiff`]), so a family can keep its encoder on
//!   the GPU and its decoder on the host, and pick host kernels at compile time;
//! - lazy views: `permute`, `slice`, `transpose` and friends only change strides. Host kernels
//!   read through them, and a chain of them costs one copy at most.
//!
//! [`Autodiff`] tensors have no lazy views: every operation goes through forja's own, which
//! record the graph.

pub mod activation;
pub mod module;
pub mod wgsl;

use std::fmt;
use std::marker::PhantomData;
use std::ops::Range;

pub use crate::backend::{Autodiff, Backend, Cpu, Gpu};
pub use module::ConvOptions;

/// Kind of a tensor of `f32`.
#[derive(Clone, Copy, Debug)]
pub struct Float;
/// Kind of a tensor of indices. They stay in host memory, where selections read them.
#[derive(Clone, Copy, Debug)]
pub struct Int;

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::Float {}
    impl Sealed for super::Int {}
    impl Sealed for f32 {}
    impl Sealed for i32 {}
    impl Sealed for i64 {}
}

/// [`Float`] or [`Int`].
pub trait Kind: sealed::Sealed + 'static {
    #[doc(hidden)]
    fn store(values: Values, shape: &[usize], device: &forja::Device) -> forja::Tensor;
}

impl Kind for Float {
    fn store(values: Values, shape: &[usize], device: &forja::Device) -> forja::Tensor {
        let Values::F32(v) = values else { panic!("a float tensor needs f32 values") };
        forja::Tensor::from_vec(v, shape, device)
    }
}

impl Kind for Int {
    fn store(values: Values, shape: &[usize], _: &forja::Device) -> forja::Tensor {
        let Values::I32(v) = values else { panic!("an index tensor needs integer values") };
        forja::Tensor::from_i32(v, shape, &forja::Device::cpu())
    }
}

/// Values on the host.
#[derive(Clone, Debug, PartialEq)]
pub enum Values {
    F32(Vec<f32>),
    I32(Vec<i32>),
}

/// Element types of [`TensorData`].
pub trait Element: sealed::Sealed + Copy {
    #[doc(hidden)]
    fn wrap(v: Vec<Self>) -> Values;
    #[doc(hidden)]
    fn peek(v: &Values) -> Option<&[Self]>;
    #[doc(hidden)]
    fn take(v: Values) -> Option<Vec<Self>>;
}

impl Element for f32 {
    fn wrap(v: Vec<f32>) -> Values {
        Values::F32(v)
    }
    fn peek(v: &Values) -> Option<&[f32]> {
        if let Values::F32(v) = v { Some(v) } else { None }
    }
    fn take(v: Values) -> Option<Vec<f32>> {
        if let Values::F32(v) = v { Some(v) } else { None }
    }
}

impl Element for i32 {
    fn wrap(v: Vec<i32>) -> Values {
        Values::I32(v)
    }
    fn peek(v: &Values) -> Option<&[i32]> {
        if let Values::I32(v) = v { Some(v) } else { None }
    }
    fn take(v: Values) -> Option<Vec<i32>> {
        if let Values::I32(v) = v { Some(v) } else { None }
    }
}

/// Indices are stored as `i32`, so they can only be written as `i64`.
impl Element for i64 {
    fn wrap(v: Vec<i64>) -> Values {
        Values::I32(v.into_iter().map(|x| i32::try_from(x).expect("index fits i32")).collect())
    }
    fn peek(_: &Values) -> Option<&[i64]> {
        None
    }
    fn take(_: Values) -> Option<Vec<i64>> {
        None
    }
}

/// Values in host memory with their shape: what tensors are made from and read back as.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorData {
    values: Values,
    shape: Vec<usize>,
}

/// The values of a [`TensorData`] have another type than the one asked for.
#[derive(Debug)]
pub struct WrongType;

impl TensorData {
    pub fn new<E: Element>(values: Vec<E>, shape: impl Into<Vec<usize>>) -> Self {
        let shape = shape.into();
        assert_eq!(values.len(), shape.iter().product::<usize>(), "values do not fill shape {shape:?}");
        TensorData { values: E::wrap(values), shape }
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn as_slice<E: Element>(&self) -> Result<&[E], WrongType> {
        E::peek(&self.values).ok_or(WrongType)
    }
    pub fn to_vec<E: Element>(&self) -> Result<Vec<E>, WrongType> {
        self.as_slice().map(<[E]>::to_vec)
    }
    pub fn into_vec<E: Element>(self) -> Result<Vec<E>, WrongType> {
        E::take(self.values).ok_or(WrongType)
    }
}

/// A tensor of rank `D` on backend `B`. Cloning shares the data.
pub struct Tensor<B: Backend, const D: usize, K: Kind = Float> {
    /// The storage; its own shape is not used.
    data: forja::Tensor,
    offset: usize,
    shape: [usize; D],
    strides: [usize; D],
    device: B::Device,
    kind: PhantomData<fn() -> K>,
}

impl<B: Backend, const D: usize, K: Kind> Clone for Tensor<B, D, K> {
    fn clone(&self) -> Self {
        Tensor { data: self.data.clone(), offset: self.offset, shape: self.shape, strides: self.strides, device: self.device.clone(), kind: PhantomData }
    }
}

impl<B: Backend, const D: usize, K: Kind> fmt::Debug for Tensor<B, D, K> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Tensor{:?} on {:?}", self.shape, self.device)
    }
}

fn row_major<const D: usize>(shape: &[usize; D]) -> [usize; D] {
    let mut s = [1; D];
    for d in (0..D.saturating_sub(1)).rev() {
        s[d] = s[d + 1] * shape[d + 1];
    }
    s
}

/// A tensor in host memory as it is stored: element `i` is at `sum(i[d] * strides[d])` of `data`.
pub struct HostView<'a> {
    /// From the first element of the view to the end of the storage.
    pub data: &'a [f32],
    pub shape: &'a [usize],
    pub strides: &'a [usize],
    /// Whether the elements lie one after another in row-major order.
    pub contiguous: bool,
}

impl<B: Backend, const D: usize, K: Kind> Tensor<B, D, K> {
    pub fn from_data(data: TensorData, device: &B::Device) -> Self {
        let shape: [usize; D] = data.shape.as_slice().try_into().unwrap_or_else(|_| panic!("shape {:?} is not of rank {D}", data.shape));
        let data = K::store(data.values, &shape, &B::open(device));
        Self::from_raw(data, device)
    }

    /// A dense forja tensor of rank `D` as it is.
    fn from_raw(data: forja::Tensor, device: &B::Device) -> Self {
        let shape: [usize; D] = data.shape().try_into().unwrap_or_else(|_| panic!("shape {:?} is not of rank {D}", data.shape()));
        Tensor { data, offset: 0, shape, strides: row_major(&shape), device: device.clone(), kind: PhantomData }
    }

    pub fn dims(&self) -> [usize; D] {
        self.shape
    }
    pub fn device(&self) -> B::Device {
        self.device.clone()
    }
    fn len(&self) -> usize {
        self.shape.iter().product()
    }

    /// Whether the elements lie one after another in row-major order.
    fn is_contiguous(&self) -> bool {
        let want = row_major(&self.shape);
        self.len() == 0 || (0..D).all(|d| self.shape[d] == 1 || self.strides[d] == want[d])
    }
}

impl<B: Backend, const D: usize> Tensor<B, D> {
    /// A forja tensor of the device of `B` as a typed one.
    pub fn from_forja(data: forja::Tensor, device: &B::Device) -> Self {
        Self::from_raw(data, device)
    }

    /// This tensor as a dense forja one, for its operations and kernels.
    pub fn forja(&self) -> forja::Tensor {
        self.dense_as(&self.shape)
    }

    /// The same, with axes repeated by a zero stride left at size 1: enough for an operation that
    /// broadcasts.
    fn operand(&self) -> forja::Tensor {
        let mut shape = self.shape;
        for d in 0..D {
            if self.strides[d] == 0 {
                shape[d] = shape[d].min(1);
            }
        }
        self.dense_as(&shape)
    }

    fn dense_as(&self, shape: &[usize; D]) -> forja::Tensor {
        let len: usize = shape.iter().product();
        let want = row_major(shape);
        let ordered = len == 0 || (0..D).all(|d| shape[d] == 1 || self.strides[d] == want[d]);
        if ordered && self.offset == 0 && self.data.len() == len {
            if self.data.shape() == shape { self.data.clone() } else { self.data.reshape(shape) }
        } else {
            self.data.as_strided(shape, &self.strides, self.offset)
        }
    }

    /// This tensor on the host backend of `B`. When it is there already nothing is copied, and
    /// the graph goes on through it.
    pub fn to_host(self) -> Tensor<B::Host, D> {
        let device = <B::Host as Backend>::Device::default();
        let host = B::Host::open(&device);
        let x = self.forja();
        // `to_device` would detach it.
        let y = if *x.device() == host { x } else { x.to_device(&host) };
        Tensor::from_raw(y, &device)
    }

    /// The elements as they are stored, for a backend in host memory.
    pub fn host(&self) -> Option<HostView<'_>> {
        let all = self.data.as_slice()?;
        let data = if self.len() == 0 { &[] } else { &all[self.offset..] };
        Some(HostView { data, shape: &self.shape, strides: &self.strides, contiguous: self.is_contiguous() })
    }

    /// The same elements in row-major order in memory; no copy when they already are.
    pub fn contiguous(self) -> Self {
        if self.is_contiguous() {
            return self;
        }
        Self::from_raw(self.forja(), &self.device)
    }

    pub fn to_data(&self) -> TensorData {
        let values = match self.host() {
            Some(v) if v.contiguous => v.data[..self.len()].to_vec(),
            _ => self.forja().to_vec(),
        };
        TensorData { values: Values::F32(values), shape: self.shape.to_vec() }
    }
    pub fn into_data(self) -> TensorData {
        self.to_data()
    }

    // ---- creation ----

    pub fn full(shape: [usize; D], value: f32, device: &B::Device) -> Self {
        Self::from_raw(forja::Tensor::full(value, &shape, &B::open(device)), device)
    }
    pub fn zeros(shape: [usize; D], device: &B::Device) -> Self {
        Self::full(shape, 0.0, device)
    }
    pub fn ones(shape: [usize; D], device: &B::Device) -> Self {
        Self::full(shape, 1.0, device)
    }

    // ---- views ----

    fn view<const D2: usize>(self, shape: [usize; D2], strides: [usize; D2], offset: usize) -> Tensor<B, D2> {
        Tensor { data: self.data, offset, shape, strides, device: self.device, kind: PhantomData }
    }

    pub fn reshape<const D2: usize>(self, shape: [usize; D2]) -> Tensor<B, D2> {
        assert_eq!(self.len(), shape.iter().product::<usize>(), "cannot reshape {:?} to {shape:?}", self.shape);
        if B::AUTODIFF {
            return Tensor::from_raw(self.data.reshape(&shape), &self.device);
        }
        let t = self.contiguous();
        let offset = t.offset;
        t.view(shape, row_major(&shape), offset)
    }

    pub fn permute(self, axes: [usize; D]) -> Self {
        if B::AUTODIFF {
            return Self::from_raw(self.data.permute(&axes), &self.device);
        }
        let mut seen = [false; D];
        axes.iter().for_each(|&a| seen[a] = true);
        assert!(seen.iter().all(|&s| s), "{axes:?} is not a permutation");
        let (shape, strides, offset) = (axes.map(|a| self.shape[a]), axes.map(|a| self.strides[a]), self.offset);
        self.view(shape, strides, offset)
    }
    pub fn swap_dims(self, a: usize, b: usize) -> Self {
        let mut axes: [usize; D] = std::array::from_fn(|d| d);
        axes.swap(a, b);
        self.permute(axes)
    }
    /// Swaps the last two axes.
    pub fn transpose(self) -> Self {
        self.swap_dims(D - 2, D - 1)
    }

    /// The given range of each of the leading axes, all of the others.
    pub fn slice<const D2: usize>(self, ranges: [Range<usize>; D2]) -> Self {
        let (mut shape, mut offset) = (self.shape, self.offset);
        for (d, r) in ranges.iter().enumerate() {
            assert!(r.start <= r.end && r.end <= shape[d], "slice {ranges:?} of {:?}", self.shape);
            shape[d] = r.end - r.start;
            offset += r.start * self.strides[d];
        }
        if B::AUTODIFF {
            let mut t = self.data;
            for (d, r) in ranges.iter().enumerate() {
                if r.len() != t.shape()[d] {
                    t = t.narrow(d as isize, r.start, r.len());
                }
            }
            return Self::from_raw(t, &self.device);
        }
        let strides = self.strides;
        self.view(shape, strides, offset)
    }

    /// Drops axis `dim`, which has size 1.
    pub fn squeeze<const D2: usize>(self, dim: usize) -> Tensor<B, D2> {
        assert!(D2 + 1 == D && self.shape[dim] == 1, "cannot squeeze axis {dim} of {:?}", self.shape);
        let from = |d: usize| d + (d >= dim) as usize;
        let shape = std::array::from_fn(|d| self.shape[from(d)]);
        if B::AUTODIFF {
            return self.reshape(shape);
        }
        let (strides, offset) = (std::array::from_fn(|d| self.strides[from(d)]), self.offset);
        self.view(shape, strides, offset)
    }
    /// Adds an axis of size 1 at `dim`.
    pub fn unsqueeze_dim<const D2: usize>(self, dim: usize) -> Tensor<B, D2> {
        assert!(D2 == D + 1 && dim <= D, "cannot add axis {dim} to {:?}", self.shape);
        let pick = |v: &[usize; D], one: usize| std::array::from_fn(|d| if d == dim { one } else { v[d - (d > dim) as usize] });
        let shape = pick(&self.shape, 1);
        if B::AUTODIFF {
            return self.reshape(shape);
        }
        let (strides, offset) = (pick(&self.strides, 1), self.offset);
        self.view(shape, strides, offset)
    }
    /// Adds leading axes of size 1 up to rank `D2`.
    pub fn unsqueeze<const D2: usize>(self) -> Tensor<B, D2> {
        assert!(D2 >= D, "cannot unsqueeze rank {D} to {D2}");
        let lead = D2 - D;
        let pick = |v: &[usize; D]| std::array::from_fn(|d| if d < lead { 1 } else { v[d - lead] });
        let shape = pick(&self.shape);
        if B::AUTODIFF {
            return self.reshape(shape);
        }
        let (strides, offset) = (pick(&self.strides), self.offset);
        self.view(shape, strides, offset)
    }

    /// Repeats axis `dim` `times` times.
    pub fn repeat_dim(self, dim: usize, times: usize) -> Self {
        let mut shape = self.shape;
        shape[dim] *= times;
        if self.shape[dim] == 1 && !B::AUTODIFF {
            let (mut strides, offset) = (self.strides, self.offset);
            strides[dim] = 0;
            return self.view(shape, strides, offset);
        }
        if self.shape[dim] == 1 {
            return Self::from_raw(self.data.expand(&shape), &self.device);
        }
        let mut each = [1; D];
        each[dim] = times;
        Self::from_raw(self.forja().repeat(&each), &self.device)
    }

    pub fn cat(parts: Vec<Self>, dim: usize) -> Self {
        assert!(!parts.is_empty(), "cat of no tensors");
        if parts.len() == 1 {
            return parts.into_iter().next().unwrap();
        }
        let mut shape = parts[0].shape;
        for p in &parts[1..] {
            assert!((0..D).all(|d| d == dim || p.shape[d] == shape[d]), "cat of {:?} and {:?} along axis {dim}", shape, p.shape);
            shape[dim] += p.shape[dim];
        }
        let device = parts[0].device();
        if !B::AUTODIFF {
            if let Some(views) = parts.iter().map(Self::host).collect::<Option<Vec<_>>>() {
                let out = host::cat(&views, dim, &shape);
                return Self::from_data(TensorData { values: Values::F32(out), shape: shape.to_vec() }, &device);
            }
        }
        let raw: Vec<forja::Tensor> = parts.iter().filter(|p| p.shape[dim] > 0).map(Self::forja).collect();
        match raw.len() {
            0 => parts.into_iter().next().unwrap(),
            _ => Self::from_raw(forja::Tensor::cat(&raw.iter().collect::<Vec<_>>(), dim as isize), &device),
        }
    }

    // ---- selection ----

    /// Entries `idx` of axis `dim`.
    pub fn select(self, dim: usize, idx: Tensor<B, 1, Int>) -> Self {
        let idx: Vec<u32> = idx.data.to_vec_i32().into_iter().map(|i| u32::try_from(i).expect("index is not negative")).collect();
        if dim == 0 && !B::AUTODIFF {
            // Whole rows: read through the view instead of copying the table first.
            if let Some(v) = self.host() {
                let out = host::select_rows(&v, &idx);
                let mut shape = self.shape;
                shape[0] = idx.len();
                return Self::from_data(TensorData { values: Values::F32(out), shape: shape.to_vec() }, &self.device);
            }
        }
        Self::from_raw(self.forja().index_select(dim as isize, &idx), &self.device)
    }
    /// Element `idx[i]` along `dim` at every position `i` of `idx`.
    pub fn gather(self, dim: usize, idx: Tensor<B, D, Int>) -> Self {
        let i = idx.data.to_device(&forja::Device::cpu());
        Self::from_raw(self.forja().take_along_axis(dim as isize, &i), &self.device)
    }

    // ---- elementwise ----

    fn map(self, f: impl FnOnce(&forja::Tensor) -> forja::Tensor) -> Self {
        // Repeated axes stay repeated: one element is computed once.
        if !B::AUTODIFF && (0..D).any(|d| self.strides[d] == 0 && self.shape[d] > 1) {
            let y = Self::from_raw(f(&self.operand()), &self.device);
            let strides = std::array::from_fn(|d| if self.strides[d] == 0 { 0 } else { y.strides[d] });
            return y.view(self.shape, strides, 0);
        }
        Self::from_raw(f(&self.forja()), &self.device)
    }
    fn zip(self, rhs: Self, f: impl FnOnce(&forja::Tensor, &forja::Tensor) -> forja::Tensor) -> Self {
        let shape: [usize; D] = std::array::from_fn(|d| match (self.shape[d], rhs.shape[d]) {
            (a, b) if a == b => a,
            (1, b) => b,
            (a, 1) => a,
            _ => panic!("shapes {:?} and {:?} do not broadcast", self.shape, rhs.shape),
        });
        let y = Self::from_raw(f(&self.operand(), &rhs.operand()), &self.device);
        if y.shape == shape {
            return y;
        }
        // Both sides repeat an axis.
        let strides = std::array::from_fn(|d| if y.shape[d] == shape[d] { y.strides[d] } else { 0 });
        if B::AUTODIFF {
            return Self::from_raw(y.data.expand(&shape), &y.device);
        }
        y.view(shape, strides, 0)
    }

    pub fn exp(self) -> Self {
        self.map(|x| x.exp())
    }
    pub fn log(self) -> Self {
        self.map(|x| x.ln())
    }
    pub fn sqrt(self) -> Self {
        self.map(|x| x.sqrt())
    }
    pub fn abs(self) -> Self {
        self.map(|x| x.abs())
    }
    pub fn sin(self) -> Self {
        self.map(|x| x.sin())
    }
    pub fn cos(self) -> Self {
        self.map(|x| x.cos())
    }
    pub fn tanh(self) -> Self {
        self.map(|x| x.tanh())
    }
    pub fn neg(self) -> Self {
        self.map(|x| x.neg())
    }
    pub fn recip(self) -> Self {
        let one = scalar(1.0, self.data.device());
        self.map(|x| &one.reshape(&vec![1; x.rank()]) / x)
    }
    pub fn powf_scalar(self, c: f32) -> Self {
        self.map(|x| if c == 2.0 { x.square() } else { x.powf(c) })
    }
    pub fn mul_scalar(self, c: f32) -> Self {
        self * c
    }
    pub fn clamp_min(self, lo: f32) -> Self {
        let lo = scalar(lo, self.data.device());
        self.map(|x| x.maximum(&lo.reshape(&vec![1; x.rank()])))
    }

    // ---- reductions ----

    /// Sum over `dim`, kept with size 1.
    pub fn sum_dim(self, dim: usize) -> Self {
        Self::from_raw(self.forja().sum_axis(dim as isize), &self.device)
    }
    pub fn mean_dim(self, dim: usize) -> Self {
        let n = self.shape[dim] as f32;
        self.sum_dim(dim) / n
    }
    pub fn sum(self) -> Tensor<B, 1> {
        Tensor::from_raw(self.forja().sum().reshape(&[1]), &self.device)
    }
    pub fn mean(self) -> Tensor<B, 1> {
        let n = self.len() as f32;
        self.sum() / n
    }

    /// Position of the largest element of each row of the last axis; the first one on ties.
    pub fn argmax_rows(self) -> Vec<i32> {
        self.forja().argmax().into_iter().map(|i| i as i32).collect()
    }

    // ---- products ----

    /// Matrix product over the last two axes; the others match or are 1 on one side.
    pub fn matmul(self, rhs: Self) -> Self {
        Self::from_raw(self.operand_mat().matmul(&rhs.operand_mat()), &self.device)
    }
    /// Dense, for a product: only batch axes may stay broadcast.
    fn operand_mat(&self) -> forja::Tensor {
        let mut shape = self.shape;
        for d in 0..D.saturating_sub(2) {
            if self.strides[d] == 0 {
                shape[d] = shape[d].min(1);
            }
        }
        self.dense_as(&shape)
    }
}

/// `c` with shape `[]` on `device`. Kept, because creating a GPU buffer costs more than most
/// operations that read it.
fn scalar(c: f32, device: &forja::Device) -> forja::Tensor {
    use std::sync::Mutex;
    static KEPT: Mutex<Vec<(u32, forja::Tensor)>> = Mutex::new(Vec::new());
    let mut kept = KEPT.lock().unwrap();
    if let Some((_, t)) = kept.iter().find(|(bits, t)| *bits == c.to_bits() && t.device() == device) {
        return t.clone();
    }
    let t = forja::Tensor::full(c, &[], device);
    if kept.len() == 64 {
        kept.clear();
    }
    kept.push((c.to_bits(), t.clone()));
    t
}

macro_rules! operator {
    ($trait:ident, $method:ident, $op:tt, $scalar:expr) => {
        impl<B: Backend, const D: usize> std::ops::$trait for Tensor<B, D> {
            type Output = Self;
            fn $method(self, rhs: Self) -> Self {
                self.zip(rhs, |a, b| a $op b)
            }
        }
        impl<B: Backend, const D: usize> std::ops::$trait<f32> for Tensor<B, D> {
            type Output = Self;
            fn $method(self, c: f32) -> Self {
                let f: fn(&forja::Tensor, f32) -> forja::Tensor = $scalar;
                self.map(|x| f(x, c))
            }
        }
    };
}
operator!(Add, add, +, |x, c| x + c);
operator!(Sub, sub, -, |x, c| x - c);
operator!(Mul, mul, *, |x, c| x * c);
// Not `x * (1 / c)`, which rounds twice.
operator!(Div, div, /, |x, c| x / &scalar(c, x.device()).reshape(&vec![1; x.rank()]));

impl<B: Backend, const D: usize> std::ops::Neg for Tensor<B, D> {
    type Output = Self;
    fn neg(self) -> Self {
        Tensor::neg(self)
    }
}

// ---- autodiff ----

/// Gradients of the leaves of a graph, from [`Tensor::backward`].
pub struct Gradients(forja::Grads);

impl<B: Backend, const D: usize> Tensor<Autodiff<B>, D> {
    /// This tensor as a leaf that gets a gradient.
    pub fn require_grad(self) -> Self {
        Self::from_raw(self.forja().requires_grad(), &self.device)
    }
    /// Without the graph.
    pub fn inner(self) -> Tensor<B, D> {
        Tensor::from_raw(self.forja().detach(), &self.device)
    }
    pub fn from_inner(t: Tensor<B, D>) -> Self {
        Self::from_raw(t.forja(), &t.device)
    }
    pub fn backward(self) -> Gradients {
        Gradients(self.data.backward())
    }
    pub fn grad(&self, g: &Gradients) -> Option<Tensor<B, D>> {
        g.0.get(&self.data).map(|t| Tensor::from_raw(t.clone(), &self.device))
    }
}

/// Copies through strided views.
pub mod host {
    use super::HostView;
    use rayon::prelude::*;

    /// Below this many elements threads cost more than they save.
    const PAR: usize = 1 << 15;

    /// Row-major copy of the block at `at` into `dst`.
    fn copy(data: &[f32], at: usize, shape: &[usize], strides: &[usize], dst: &mut [f32]) {
        match (shape, strides) {
            ([], _) => dst[0] = data[at],
            ([n], [1]) => dst.copy_from_slice(&data[at..at + n]),
            ([_], [0]) => dst.fill(data[at]),
            ([_], [s]) => dst.iter_mut().zip(data[at..].iter().step_by(*s)).for_each(|(d, &x)| *d = x),
            ([_, shape @ ..], [s, strides @ ..]) => {
                let inner: usize = shape.iter().product();
                for (i, d) in dst.chunks_exact_mut(inner).enumerate() {
                    copy(data, at + i * s, shape, strides, d);
                }
            }
            _ => unreachable!("one stride per axis"),
        }
    }

    impl HostView<'_> {
        /// The elements in row-major order.
        pub fn to_vec(&self) -> Vec<f32> {
            let len: usize = self.shape.iter().product();
            if self.contiguous {
                return self.data[..len].to_vec();
            }
            let mut out = vec![0.0f32; len];
            if self.shape.len() < 2 || len < PAR {
                copy(self.data, 0, self.shape, self.strides, &mut out);
            } else {
                // Leading axes of size 1 would leave a single task.
                let d = self.shape.iter().position(|&n| n > 1).unwrap_or(0).min(self.shape.len() - 2);
                let inner: usize = self.shape[d + 1..].iter().product();
                out.par_chunks_exact_mut(inner).enumerate().for_each(|(i, o)| {
                    copy(self.data, i * self.strides[d], &self.shape[d + 1..], &self.strides[d + 1..], o);
                });
            }
            out
        }
    }

    pub(super) fn cat(parts: &[HostView], dim: usize, shape: &[usize]) -> Vec<f32> {
        let len: usize = shape.iter().product();
        let outer: usize = shape[..dim].iter().product();
        let row = len / outer.max(1);
        if outer == 1 && parts.iter().all(|p| p.contiguous) {
            let mut out = Vec::with_capacity(len);
            for p in parts {
                out.extend_from_slice(&p.data[..p.shape.iter().product()]);
            }
            return out;
        }
        let mut out = vec![0.0f32; len];
        if len == 0 {
            return out;
        }
        let one = |(o, dst): (usize, &mut [f32])| {
            let mut start = 0;
            for p in parts {
                let n: usize = p.shape[dim..].iter().product();
                if n == 0 {
                    continue;
                }
                let (mut rest, mut at) = (o, 0);
                for d in (0..dim).rev() {
                    at += rest % p.shape[d] * p.strides[d];
                    rest /= p.shape[d];
                }
                copy(p.data, at, &p.shape[dim..], &p.strides[dim..], &mut dst[start..start + n]);
                start += n;
            }
        };
        if len < PAR {
            out.chunks_exact_mut(row).enumerate().for_each(one);
        } else {
            out.par_chunks_exact_mut(row).enumerate().for_each(one);
        }
        out
    }

    pub(super) fn select_rows(v: &HostView, idx: &[u32]) -> Vec<f32> {
        let row: usize = v.shape[1..].iter().product();
        let mut out = vec![0.0f32; row * idx.len()];
        if row == 0 {
            return out;
        }
        for (&i, o) in idx.iter().zip(out.chunks_exact_mut(row)) {
            assert!((i as usize) < v.shape[0], "index {i} out of range for {:?}", v.shape);
            copy(v.data, i as usize * v.strides[0], &v.shape[1..], &v.strides[1..], o);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn iota<B: Backend, const D: usize>(shape: [usize; D]) -> Tensor<B, D> {
        let n = shape.iter().product::<usize>();
        Tensor::from_data(TensorData::new((0..n).map(|i| i as f32).collect(), shape), &Default::default())
    }
    fn values<B: Backend, const D: usize>(t: Tensor<B, D>) -> Vec<f32> {
        t.into_data().into_vec().unwrap()
    }

    /// Lazy views against the eager operations of the autodiff backend, which are forja's.
    #[test]
    fn views_match_eager_operations() {
        fn run<B: Backend>() -> Vec<Vec<f32>> {
            let x = iota::<B, 3>([4, 5, 6]);
            let p = x.clone().permute([2, 0, 1]).slice([1..5, 1..4]);
            let q = p.clone().swap_dims(0, 2).slice([1..4]);
            let r = q.clone().reshape([9, 4]).transpose();
            let one = x.clone().slice([2..3]);
            vec![
                values(p.clone()),
                values(q.clone()),
                values(r.clone()),
                values(r.clone() + r.clone().slice([1..2]) * 2.0),
                values(one.clone().squeeze::<2>(0).unsqueeze_dim::<3>(1)),
                values(one.clone().repeat_dim(0, 3) * x.clone().slice([0..3])),
                values(one.clone().repeat_dim(0, 3) + 1.0),
                values(one.clone().repeat_dim(0, 3) + one.clone().repeat_dim(0, 3)),
                values(q.clone().repeat_dim(1, 2)),
                values(Tensor::cat(vec![q.clone(), q.clone().slice([0..3, 0..1]), q.clone()], 1)),
                values(Tensor::cat(vec![p.clone(), p.clone().slice([0..0]), p.clone()], 0)),
                values(q.clone().mean_dim(1)),
                values(q.clone().matmul(q.clone().transpose())),
                values(x.clone().sum().unsqueeze::<3>() / 7.0),
                values(x.swap_dims(0, 1).select(0, Tensor::from_data(TensorData::new(vec![3i32, 0, 3], [3]), &Default::default()))),
            ]
        }
        assert_eq!(run::<Cpu>(), run::<Autodiff<Cpu>>());
    }

    #[test]
    fn large_strided_copies_match_small_ones() {
        let x = iota::<Cpu, 3>([1, 300, 200]);
        let y = values(x.transpose());
        for (i, &v) in y.iter().enumerate() {
            assert_eq!(v as usize, (i % 300) * 200 + i / 300);
        }
    }

    #[test]
    fn gradients_reach_the_leaves() {
        let x = iota::<Autodiff<Cpu>, 2>([2, 3]).require_grad();
        let y = x.clone().transpose().slice([1..3, 0..2]);
        let g = (y.clone() * y).sum().backward();
        assert_eq!(values(x.grad(&g).unwrap()), [0.0, 2.0, 4.0, 0.0, 8.0, 10.0]);
    }
}
