//! Backend selection: CPU and GPU (Vulkan; Metal on macOS), both through forja.
//! Mirrors transcribe.cpp's backend registry (Metal / Vulkan / CUDA / CPU)
//! with two families.

use forja::DeviceKind;
use std::fmt::Debug;
use std::marker::PhantomData;
use std::sync::OnceLock;

/// Where the tensors of a model live, as a type: families are generic over it
/// and pick host kernels at compile time.
pub trait Backend: Clone + Copy + Default + Debug + Send + Sync + 'static {
    /// Which device of this kind; the default is the one to use when nobody chose.
    type Device: Clone + Default + Debug + PartialEq + Send + Sync + 'static;
    /// The backend for autoregressive decoders of a model on this one: host
    /// memory. A decoder step is a few small products, which the CPU finishes
    /// before a GPU has been told about them.
    type Host: Backend<Host = Self::Host>;
    /// Whether operations record a graph, see [`Autodiff`].
    const AUTODIFF: bool = false;
    /// The forja device behind it. Panics when it cannot be opened: check with [`init_gpu`].
    fn open(device: &Self::Device) -> forja::Device;
}

/// The CPU, in f32.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cpu;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuDevice;

impl Backend for Cpu {
    type Device = CpuDevice;
    type Host = Cpu;
    fn open(_: &CpuDevice) -> forja::Device {
        forja::Device::cpu()
    }
}

/// A GPU through Vulkan (Linux, Windows) or Metal (macOS), in f32.
#[derive(Clone, Copy, Debug, Default)]
pub struct Gpu;

/// Position among the hardware GPUs, best first (see [`list_devices`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuDevice(pub usize);

impl Backend for Gpu {
    type Device = GpuDevice;
    type Host = Cpu;
    fn open(device: &GpuDevice) -> forja::Device {
        open_gpu(*device).unwrap_or_else(|e| panic!("{e}"))
    }
}

/// Backend `B` recording a graph, for training.
#[derive(Clone, Copy, Debug, Default)]
pub struct Autodiff<B>(PhantomData<B>);

impl<B: Backend> Backend for Autodiff<B> {
    type Device = B::Device;
    type Host = Autodiff<B::Host>;
    const AUTODIFF: bool = true;
    fn open(device: &B::Device) -> forja::Device {
        B::open(device)
    }
}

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
    /// As forja names it: `cpu`, `gpu:0`...
    pub id: String,
    pub name: String,
    /// Device-local memory, when the driver reports it.
    pub memory: Option<GpuMemory>,
}

pub use forja::DeviceMemory as GpuMemory;

struct GpuEntry {
    info: forja::DeviceInfo,
    open: OnceLock<Result<forja::Device, String>>,
}

/// Discrete GPUs first, as wgpu's `HighPerformance` preference does.
fn rank(kind: DeviceKind) -> Option<u8> {
    match kind {
        DeviceKind::DiscreteGpu => Some(0),
        DeviceKind::IntegratedGpu => Some(1),
        DeviceKind::Gpu => Some(2),
        // Rasterizers (llvmpipe, SwiftShader) are slower than the CPU backend.
        DeviceKind::Cpu | DeviceKind::SoftwareGpu | DeviceKind::Npu => None,
    }
}

/// The GPUs our kernels run on, best first. Windows offers each one twice,
/// through Vulkan and DX12: only the first counts.
fn usable(all: Vec<forja::DeviceInfo>) -> Vec<forja::DeviceInfo> {
    let native = |d: &forja::DeviceInfo| d.name.ends_with("(Vulkan)") || d.name.ends_with("(Metal)");
    let mut gpus: Vec<_> = all.into_iter().filter(|d| d.id.starts_with("gpu:") && native(d) && rank(d.kind).is_some()).collect();
    gpus.sort_by_key(|d| rank(d.kind)); // stable: enumeration order within a kind
    gpus
}

fn gpus() -> &'static [GpuEntry] {
    static GPUS: OnceLock<Vec<GpuEntry>> = OnceLock::new();
    GPUS.get_or_init(|| usable(forja::Device::list()).into_iter().map(|info| GpuEntry { info, open: OnceLock::new() }).collect())
}

fn open_gpu(device: GpuDevice) -> Result<forja::Device, String> {
    let gpu = gpus().get(device.0).ok_or("no GPU found")?;
    gpu.open.get_or_init(|| forja::Device::open(&gpu.info.id).map_err(|e| e.to_string())).clone()
}

/// Opens a GPU before a model loads onto it and returns it with its memory as
/// it was before. `index` is a [`list_devices`] position; `None`, the best one.
pub fn init_gpu(index: Option<usize>) -> Result<(GpuDevice, Option<GpuMemory>), String> {
    let device = match index {
        None => GpuDevice::default(),
        Some(i) => i // 0 is the CPU
            .checked_sub(1)
            .filter(|&g| g < gpus().len())
            .map(GpuDevice)
            .ok_or_else(|| format!("device {i} is not a GPU (see `transcribe devices`)"))?,
    };
    let memory = gpus().get(device.0).and_then(|g| forja::Device::memory(&g.info.id));
    open_gpu(device).map(|_| (device, memory))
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

/// Enumerate available devices: always the CPU, then the hardware GPUs, the
/// default one first.
pub fn list_devices() -> Vec<DeviceInfo> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let cpu = DeviceInfo { kind: BackendKind::Cpu, id: "cpu".into(), name: format!("cpu ({threads} threads)"), memory: None };
    let gpus = gpus().iter().map(|g| DeviceInfo { kind: BackendKind::Gpu, id: g.info.id.clone(), name: g.info.name.clone(), memory: forja::Device::memory(&g.info.id) });
    std::iter::once(cpu).chain(gpus).collect()
}

/// Opens the device at a [`list_devices`] position.
pub fn open_device(index: usize) -> Result<forja::Device, String> {
    match index {
        0 => Ok(forja::Device::cpu()),
        i => init_gpu(Some(i)).and_then(|(gpu, _)| open_gpu(gpu)),
    }
}

/// Pick a backend: `Gpu` if there is a hardware one, else `Cpu`.
pub fn pick_backend(prefer_gpu: bool) -> BackendKind {
    if prefer_gpu && !gpus().is_empty() {
        BackendKind::Gpu
    } else {
        BackendKind::Cpu
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_index_must_name_a_gpu() {
        assert!(init_gpu(Some(0)).is_err(), "0 is the CPU");
        assert!(init_gpu(Some(list_devices().len())).is_err());
    }

    #[test]
    fn gpus_are_ranked_and_rasterizers_left_out() {
        let all = [
            ("cpu", DeviceKind::Cpu, "CPU"),
            ("gpu:0", DeviceKind::SoftwareGpu, "llvmpipe (Vulkan)"),
            ("gpu:1", DeviceKind::IntegratedGpu, "a (Vulkan)"),
            ("gpu:2", DeviceKind::DiscreteGpu, "b (Dx12)"),
            ("gpu:3", DeviceKind::DiscreteGpu, "b (Vulkan)"),
            ("cuda:0", DeviceKind::Gpu, "b (CUDA)"),
        ];
        let all = all.map(|(id, kind, name)| forja::DeviceInfo { id: id.into(), kind, name: name.into(), status: forja::Status::Tested, pci: None, driver: String::new(), architecture: String::new() });
        let ids: Vec<String> = usable(all.into()).into_iter().map(|d| d.id).collect();
        assert_eq!(ids, ["gpu:3", "gpu:1"]);
    }
}

/// Limits the freed tensors that forja keeps for reuse to
/// `TRANSCRIBE_TENSOR_CACHE_MB` (default 64). That covers the small ones, where
/// allocating shows; with the allocator tuned as [`tune_allocator`] does, the
/// heap already keeps the large activations of long clips.
fn set_tensor_cache() {
    let mb = std::env::var("TRANSCRIBE_TENSOR_CACHE_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(64);
    forja::set_cpu_cache(mb << 20);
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
    set_tensor_cache();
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
