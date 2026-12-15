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
/// It also turns transparent huge pages off for the process when the
/// kernel's THP defrag mode is `always` (see [`thp_defrag_always`]).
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
            if thp_defrag_always() && std::env::var("TRANSCRIBE_THP").as_deref() != Ok("on") {
                // SAFETY: PR_SET_THP_DISABLE only sets a per-process flag.
                unsafe { libc::prctl(libc::PR_SET_THP_DISABLE, 1, 0, 0, 0) };
            }
        });
    }
}

/// Whether `/sys/kernel/mm/transparent_hugepage/defrag` is `always`.
///
/// In that mode every huge-page fault that finds no free 2 MiB block runs
/// direct compaction synchronously. On a machine with fragmented memory
/// (long uptime, large page cache) copying ~1 GB of weights out of the GGUF
/// stalled in the kernel for 2.8 s (`compact_stall` +478 for one load; user
/// time 0.3 s), and the activation temporaries of every run paid the same:
/// 8 clips through granite5_ctc took 6.8 s with THP and 3.9 s without, a
/// 110M parakeet 2.4 vs 1.4 s, whisper-tiny 3.0 vs 1.85 s. 4 KiB pages
/// cost the kernels nothing measurable. Under the usual `madvise` defrag
/// mode no fault compacts, so THP is left alone there.
/// `TRANSCRIBE_THP=on` keeps it in any mode (A/B).
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn thp_defrag_always() -> bool {
    std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/defrag").is_ok_and(|s| s.contains("[always]"))
}
