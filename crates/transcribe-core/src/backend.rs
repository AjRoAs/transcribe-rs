//! Backend selection: CPU (ndarray, threaded per batch) and GPU (wgpu →
//! Vulkan/Metal/DX12 via cubecl). Mirrors transcribe.cpp's backend
//! registry (Metal / Vulkan / CUDA / CPU) with two families: CPU and wgpu
//! (Vulkan; Metal on macOS — burn's `AutoGraphicsApi`, never DX12 or GL).

use burn::backend::wgpu::WgpuDevice;
use burn::backend::{NdArray, Wgpu};
use wgpu::{Adapter, AdapterInfo, Backends, DeviceType, Instance, InstanceDescriptor};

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

/// One enumerable compute device. Its position in [`list_devices`] is the
/// index `--device` and `TRANSCRIBE_GPU_DEVICE` take.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub kind: BackendKind,
    pub name: String,
    /// Device-local memory, when the driver reports it.
    pub memory: Option<GpuMemory>,
}

/// A GPU's device-local memory, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuMemory {
    pub total: u64,
    /// What this process can still allocate, other processes' use discounted.
    pub free: u64,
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

struct GpuAdapter {
    adapter: Adapter,
    info: AdapterInfo,
    /// How cubecl names this adapter; `None` for `DeviceType::Other`, which it
    /// can only bind as the default device.
    device: Option<WgpuDevice>,
}

/// cubecl's name for each adapter: its position among those of the same type,
/// in enumeration order.
fn cubecl_devices(types: &[DeviceType]) -> Vec<Option<WgpuDevice>> {
    types
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let n = types[..i].iter().filter(|p| *p == t).count();
            match t {
                DeviceType::DiscreteGpu => Some(WgpuDevice::DiscreteGpu(n)),
                DeviceType::IntegratedGpu => Some(WgpuDevice::IntegratedGpu(n)),
                DeviceType::VirtualGpu => Some(WgpuDevice::VirtualGpu(n)),
                DeviceType::Cpu | DeviceType::Other => None,
            }
        })
        .collect()
}

/// Adapters on burn's backend, best first: element 0 is the one burn binds.
fn gpu_adapters() -> Vec<GpuAdapter> {
    let backends = gpu_backends();
    let instance = Instance::new(&InstanceDescriptor {
        backends,
        ..Default::default()
    });
    let found = instance.enumerate_adapters(backends);
    let infos: Vec<AdapterInfo> = found.iter().map(|a| a.get_info()).collect();
    let types: Vec<DeviceType> = infos.iter().map(|i| i.device_type).collect();
    let mut out: Vec<GpuAdapter> = found
        .into_iter()
        .zip(infos)
        .zip(cubecl_devices(&types))
        .map(|((adapter, info), device)| GpuAdapter { adapter, info, device })
        .collect();
    out.sort_by_key(|a| adapter_rank(a.info.device_type)); // stable, like wgpu
    out
}

/// Largest device-local Vulkan heap and what `VK_EXT_memory_budget` says this
/// process can still take from it.
#[cfg(any(target_os = "linux", target_os = "windows"))]
fn gpu_memory(adapter: &Adapter) -> Option<GpuMemory> {
    use ash::{ext, vk};
    // SAFETY: the raw handles are only used for property queries inside the
    // callback, while wgpu keeps the adapter and its instance alive.
    unsafe {
        adapter.as_hal::<wgpu::hal::api::Vulkan, _, _>(|hal| {
            let hal = hal?;
            let instance = hal.shared_instance().raw_instance();
            let physical = hal.raw_physical_device();
            let extensions = instance.enumerate_device_extension_properties(physical).ok()?;
            if !extensions.iter().any(|e| e.extension_name_as_c_str() == Ok(ext::memory_budget::NAME)) {
                return None;
            }
            let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
            instance.get_physical_device_memory_properties2(physical, &mut props);
            let heaps = props.memory_properties;
            (0..heaps.memory_heap_count as usize)
                .filter(|&i| heaps.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
                .max_by_key(|&i| heaps.memory_heaps[i].size)
                .map(|i| GpuMemory {
                    total: heaps.memory_heaps[i].size,
                    free: budget.heap_budget[i].saturating_sub(budget.heap_usage[i]),
                })
        })
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn gpu_memory(_: &Adapter) -> Option<GpuMemory> {
    None
}

/// Enumerate available devices: always the CPU, then the hardware adapters
/// burn can run on, the one it binds by default first. Software rasterizers
/// (llvmpipe, SwiftShader) are left out: slower than the CPU backend.
pub fn list_devices() -> Vec<DeviceInfo> {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let cpu = DeviceInfo {
        kind: BackendKind::Cpu,
        name: format!("cpu ({threads} threads)"),
        memory: None,
    };
    let gpus = gpu_adapters().into_iter().filter(|a| a.info.device_type != DeviceType::Cpu).map(|a| DeviceInfo {
        kind: BackendKind::Gpu,
        name: format!("{} ({:?})", a.info.name, a.info.backend),
        memory: gpu_memory(&a.adapter),
    });
    std::iter::once(cpu).chain(gpus).collect()
}

/// The GPU `TRANSCRIBE_GPU_DEVICE` asks for, as a [`list_devices`] index.
pub fn gpu_device_from_env() -> Result<Option<usize>, String> {
    match std::env::var("TRANSCRIBE_GPU_DEVICE") {
        Ok(v) if !v.trim().is_empty() => {
            v.trim().parse().map(Some).map_err(|_| format!("TRANSCRIBE_GPU_DEVICE={v}: not a device index"))
        }
        _ => Ok(None),
    }
}

/// Pick a backend: `Gpu` if the adapter burn would bind is hardware, else `Cpu`.
pub fn pick_backend(prefer_gpu: bool) -> BackendKind {
    if prefer_gpu
        && gpu_adapters()
            .first()
            .is_some_and(|a| a.info.device_type != DeviceType::Cpu)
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
    fn cubecl_indices_count_per_type() {
        use DeviceType::*;
        assert_eq!(
            cubecl_devices(&[IntegratedGpu, DiscreteGpu, Cpu, DiscreteGpu, Other, VirtualGpu]),
            [
                Some(WgpuDevice::IntegratedGpu(0)),
                Some(WgpuDevice::DiscreteGpu(0)),
                None,
                Some(WgpuDevice::DiscreteGpu(1)),
                None,
                Some(WgpuDevice::VirtualGpu(0)),
            ]
        );
    }

    #[test]
    fn gpu_index_must_name_a_gpu() {
        assert!(init_gpu(Some(0)).is_err(), "0 is the CPU");
        assert!(init_gpu(Some(list_devices().len())).is_err());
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

/// Initialize a GPU before any tensor touches it (once per device) and return
/// it with its memory as it was before this load. `index` is a
/// [`list_devices`] position; `None` binds wgpu's high-performance default.
///
/// cubecl's default `SubSlices` allocator carves tensors out of pages sized
/// from `max_storage_buffer_binding_size` (GiB-scale on desktop Vulkan): one
/// large weight pins a whole page, so a 3 GiB model reserved ~16 GiB of GPU
/// memory (shared with system RAM on integrated GPUs). `ExclusivePages` gives
/// each tensor a buffer of its own size instead (~3.6 GiB for that model).
///
/// `TRANSCRIBE_GPU_MEMORY=subslices` restores the cubecl default for A/B runs.
pub fn init_gpu(index: Option<usize>) -> Result<(WgpuDevice, Option<GpuMemory>), String> {
    use burn::backend::wgpu::graphics::AutoGraphicsApi;
    use burn::backend::wgpu::{init_setup, MemoryConfiguration, RuntimeOptions};
    use std::sync::Mutex;

    let adapters = gpu_adapters();
    let (device, adapter) = match index {
        None => (WgpuDevice::default(), adapters.first().ok_or("no GPU found")?),
        Some(i) => {
            let a = i
                .checked_sub(1) // 0 is the CPU
                .and_then(|i| adapters.iter().filter(|a| a.info.device_type != DeviceType::Cpu).nth(i))
                .ok_or_else(|| format!("device {i} is not a GPU (see `transcribe devices`)"))?;
            let device = a.device.clone().ok_or_else(|| format!("{} can only be used as the default GPU", a.info.name))?;
            (device, a)
        }
    };
    let memory = gpu_memory(&adapter.adapter);

    static READY: Mutex<Vec<WgpuDevice>> = Mutex::new(Vec::new());
    let mut ready = READY.lock().unwrap_or_else(|e| e.into_inner());
    if !ready.contains(&device) {
        let memory_config = match std::env::var("TRANSCRIBE_GPU_MEMORY").as_deref() {
            Ok("subslices") => MemoryConfiguration::SubSlices,
            _ => MemoryConfiguration::ExclusivePages,
        };
        let options = RuntimeOptions {
            memory_config,
            ..RuntimeOptions::default()
        };
        init_setup::<AutoGraphicsApi>(&device, options);
        ready.push(device.clone());
    }
    Ok((device, memory))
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
