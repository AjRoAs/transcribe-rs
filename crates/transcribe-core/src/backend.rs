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
/// Initialize the default wgpu device once, before any tensor touches it.
///
/// cubecl's default `SubSlices` allocator carves tensors out of pages sized
/// from `max_storage_buffer_binding_size` (GiB-scale on desktop Vulkan): one
/// large weight pins a whole page, so a 3 GiB model reserved ~16 GiB of GPU
/// memory (shared with system RAM on integrated GPUs). `ExclusivePages` gives
/// each tensor a buffer of its own size instead (~3.6 GiB for that model).
///
/// `TRANSCRIBE_GPU_MEMORY=subslices` restores the cubecl default for A/B runs.
pub fn init_gpu() {
    use burn::backend::wgpu::graphics::AutoGraphicsApi;
    use burn::backend::wgpu::{init_setup, MemoryConfiguration, RuntimeOptions, WgpuDevice};
    use std::sync::Once;

    static INIT: Once = Once::new();
    INIT.call_once(|| {
        let memory_config = match std::env::var("TRANSCRIBE_GPU_MEMORY").as_deref() {
            Ok("subslices") => MemoryConfiguration::SubSlices,
            _ => MemoryConfiguration::ExclusivePages,
        };
        let options = RuntimeOptions {
            memory_config,
            ..RuntimeOptions::default()
        };
        init_setup::<AutoGraphicsApi>(&WgpuDevice::default(), options);
    });
}

/// Keep glibc from handing freed heap back to the kernel between ops.
///
/// Inference allocates and frees multi-megabyte temporaries on every tensor
/// op; with glibc's defaults each one is trimmed back to the OS and faulted in
/// again (munmap/brk showed up as ~10% of main-thread samples). Raising the
/// trim threshold and top padding measured ~20% faster on whisper-tiny and
/// ~10% on moonshine-tiny (CPU), neutral on the other models.
///
/// Called once from model loading. `TRANSCRIBE_MALLOC=default` leaves the
/// allocator untouched; no-op on non-glibc targets.
pub fn tune_allocator() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        use std::sync::Once;
        static INIT: Once = Once::new();
        INIT.call_once(|| {
            if std::env::var("TRANSCRIBE_MALLOC").as_deref() == Ok("default") {
                return;
            }
            // SAFETY: mallopt only adjusts allocator tunables.
            unsafe {
                libc::mallopt(libc::M_MMAP_THRESHOLD, 32 << 20);
                libc::mallopt(libc::M_TRIM_THRESHOLD, i32::MAX);
                libc::mallopt(libc::M_TOP_PAD, 256 << 20);
            }
        });
    }
}
