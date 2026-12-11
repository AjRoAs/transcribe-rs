//! Backend selection: CPU (ndarray, threaded per batch) and GPU (wgpu →
//! Vulkan/Metal/DX12 via cubecl). Mirrors transcribe.cpp's backend
//! registry (Metal / Vulkan / CUDA / CPU) with the two families this
//! machine can use: CPU and Vulkan.

use burn::backend::{NdArray, Wgpu};
use wgpu::{Backends, Instance, InstanceDescriptor};

/// CPU backend type (f32).
pub type Cpu = NdArray<f32>;
/// GPU backend type (f32 compute, i32 indices) — wgpu, i.e. Vulkan on
/// Linux/AMD, Metal on macOS, DX12 on Windows.
pub type Gpu = Wgpu<f32, i32>;

/// Which backend a session runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BackendKind {
    #[default]
    Cpu,
    Gpu,
}

/// One enumerable compute device.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub kind: BackendKind,
    pub name: String,
}

/// Enumerate available devices: always the CPU, plus every wgpu adapter.
pub fn list_devices() -> Vec<DeviceInfo> {
    let mut out = Vec::new();
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    out.push(DeviceInfo {
        kind: BackendKind::Cpu,
        name: format!("cpu ({threads} threads)"),
    });
    let instance = Instance::new(&InstanceDescriptor::default());
    for adapter in instance.enumerate_adapters(Backends::all()) {
        let info = adapter.get_info();
        out.push(DeviceInfo {
            kind: BackendKind::Gpu,
            name: format!("{} ({:?})", info.name, info.backend),
        });
    }
    out
}

/// Pick a backend: `Gpu` if a wgpu adapter exists, else `Cpu`.
pub fn pick_backend(prefer_gpu: bool) -> BackendKind {
    if prefer_gpu {
        let instance = Instance::new(&InstanceDescriptor::default());
        if !instance.enumerate_adapters(Backends::all()).is_empty() {
            return BackendKind::Gpu;
        }
    }
    BackendKind::Cpu
}