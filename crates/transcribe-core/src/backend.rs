//! Backend selection: CPU (ndarray, threaded per batch) and GPU (wgpu →
//! Vulkan/Metal/DX12 via cubecl). Mirrors transcribe.cpp's backend
//! registry (Metal / Vulkan / CUDA / CPU) with two families: CPU and wgpu
//! (Vulkan; Metal on macOS — burn's `AutoGraphicsApi`, never DX12 or GL).

use burn::backend::{NdArray, Wgpu};
use wgpu::{AdapterInfo, Backends, DeviceType, Instance, InstanceDescriptor};

/// CPU backend type (f32).
pub type Cpu = NdArray<f32>;
/// GPU backend type (f32 compute, i32 indices) — wgpu on Vulkan (Linux,
/// Windows) or Metal (macOS).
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

/// The wgpu backends burn's `Gpu` actually runs on: cubecl's
/// `AutoGraphicsApi` (Vulkan; Metal on macOS). Enumerating only these keeps
/// the GL backend from loading: on Windows, AMD's OpenGL driver
/// (atio6axx.dll) crashed adapter enumeration with 0xc0000005.
fn gpu_backends() -> Backends {
    use burn::backend::wgpu::graphics::{AutoGraphicsApi, GraphicsApi};
    AutoGraphicsApi::backend().into()
}

/// wgpu's `request_adapter(HighPerformance)` ranking (wgpu-core 25), which
/// cubecl uses for `WgpuDevice::DefaultDevice`.
fn adapter_rank(device_type: DeviceType) -> u8 {
    match device_type {
        DeviceType::DiscreteGpu => 1,
        DeviceType::IntegratedGpu => 2,
        DeviceType::Other => 3,
        DeviceType::VirtualGpu => 4,
        DeviceType::Cpu => 5,
    }
}

/// Adapters on burn's backend, best first: element 0 is the one burn binds.
fn gpu_adapters() -> Vec<AdapterInfo> {
    let backends = gpu_backends();
    let instance = Instance::new(&InstanceDescriptor {
        backends,
        ..Default::default()
    });
    let mut infos: Vec<AdapterInfo> = instance
        .enumerate_adapters(backends)
        .iter()
        .map(|a| a.get_info())
        .collect();
    infos.sort_by_key(|i| adapter_rank(i.device_type)); // stable, like wgpu
    infos
}

/// Enumerate available devices: always the CPU, then the hardware adapters
/// burn can run on, the one it binds by default first. Software rasterizers
/// (llvmpipe, SwiftShader) are left out: slower than the CPU backend.
pub fn list_devices() -> Vec<DeviceInfo> {
    let mut out = Vec::new();
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    out.push(DeviceInfo {
        kind: BackendKind::Cpu,
        name: format!("cpu ({threads} threads)"),
    });
    for info in gpu_adapters() {
        if info.device_type == DeviceType::Cpu {
            continue;
        }
        out.push(DeviceInfo {
            kind: BackendKind::Gpu,
            name: format!("{} ({:?})", info.name, info.backend),
        });
    }
    out
}

/// Pick a backend: `Gpu` if the adapter burn would bind is hardware, else `Cpu`.
pub fn pick_backend(prefer_gpu: bool) -> BackendKind {
    if prefer_gpu
        && gpu_adapters()
            .first()
            .is_some_and(|i| i.device_type != DeviceType::Cpu)
    {
        return BackendKind::Gpu;
    }
    BackendKind::Cpu
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_enumeration_never_loads_gl() {
        assert!(!gpu_backends().contains(Backends::GL));
        assert!(!gpu_backends().is_empty());
    }

    #[test]
    fn adapters_rank_like_wgpu_high_performance() {
        let mut t = [
            DeviceType::Cpu,
            DeviceType::IntegratedGpu,
            DeviceType::VirtualGpu,
            DeviceType::Other,
            DeviceType::DiscreteGpu,
        ];
        t.sort_by_key(|d| adapter_rank(*d));
        assert_eq!(
            t,
            [
                DeviceType::DiscreteGpu,
                DeviceType::IntegratedGpu,
                DeviceType::Other,
                DeviceType::VirtualGpu,
                DeviceType::Cpu,
            ]
        );
    }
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
