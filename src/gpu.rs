//! wgpu device setup and buffer helpers (lean port of the qwen3-asr-wgpu patterns).

use anyhow::{bail, Context, Result};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;
use wgpu::{Backends, Buffer, BufferUsages, Device, Instance, Queue};

/// Host time spent recording one dispatch (`nn::record`: bind group + enqueue)
/// and replaying the pending batch into a single compute pass. `MING_PROFILE`
/// is the only consumer, so an ordinary run pays one atomic load per dispatch.
pub static HOST_ENCODE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static HOST_ENCODE_OPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static HOST_PASS_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static HOST_PASS_OPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn host_timing_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MING_PROFILE").is_some())
}

pub fn add_encode(elapsed: std::time::Duration) {
    use std::sync::atomic::Ordering::Relaxed;
    HOST_ENCODE_NS.fetch_add(elapsed.as_nanos() as u64, Relaxed);
    HOST_ENCODE_OPS.fetch_add(1, Relaxed);
}

pub fn add_pass(elapsed: std::time::Duration) {
    use std::sync::atomic::Ordering::Relaxed;
    HOST_PASS_NS.fetch_add(elapsed.as_nanos() as u64, Relaxed);
    HOST_PASS_OPS.fetch_add(1, Relaxed);
}

/// `(encode_ms, ops, pass_ms, passes)` since the last call, then reset.
pub fn host_stats() -> (f64, u64, f64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let ns = HOST_ENCODE_NS.swap(0, Relaxed);
    let ops = HOST_ENCODE_OPS.swap(0, Relaxed);
    let pns = HOST_PASS_NS.swap(0, Relaxed);
    let pops = HOST_PASS_OPS.swap(0, Relaxed);
    (ns as f64 / 1e6, ops, pns as f64 / 1e6, pops)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubgroupTier {
    Warp32,
    Wave64,
    Generic,
    None,
}

#[derive(Clone, Debug)]
pub struct DeviceCaps {
    pub adapter_name: String,
    pub backend: &'static str,
    pub device_type: wgpu::DeviceType,
    pub subgroup_min_size: u32,
    pub subgroup_max_size: u32,
    pub subgroup_tier: SubgroupTier,
    pub has_subgroup: bool,
    pub has_f16: bool,
    pub has_pipeline_cache: bool,
    pub max_compute_workgroup_storage_size: u32,
    pub effective_max_binding: u64,
}

/// Device/Queue are shared between stages through an internal `Rc`; clones of
/// `Gpu` all address the same device and the same scratch/upload pools.
#[derive(Clone)]
pub struct Gpu {
    pub device: Device,
    pub queue: Queue,
    /// Informational, printed by `devices` and useful in logs.
    pub adapter_name: String,
    pub backend: &'static str,
    pub device_type: wgpu::DeviceType,
    pub caps: DeviceCaps,
    /// Serialises compute dispatches with reads and with host copies. Every
    /// clone shares this state so transient buffers can be recycled safely.
    state: Rc<GpuState>,
    pipeline_cache: Option<wgpu::PipelineCache>,
    pipeline_cache_path: Option<PathBuf>,
}

struct GpuState {
    dispatches: RefCell<Vec<PendingDispatch>>,
    pending_count: Cell<usize>,
    submit_count: Cell<u64>,
    arena: Buffer,
    arena_host: RefCell<Vec<u8>>,
    arena_used: Cell<usize>,
    alloc_count: Cell<u64>,
    dispatch_count: Cell<u64>,
    alloc_bytes: Cell<u64>,
    alloc_since_flush: Cell<u64>,
    peak_window: Cell<u64>,
    in_flight: Cell<u32>,
    inflight_bytes: Cell<u64>,
    max_pending: usize,
    primed: Cell<bool>,
    compute_free: RefCell<HashMap<u64, Vec<(Buffer, u64)>>>,
    readback: RefCell<Option<(Buffer, u64)>>,
    bulk_depth: Cell<usize>,
    bulk_stage: RefCell<Option<Buffer>>,
    bulk_used: Cell<u64>,
    bulk_copies: RefCell<Vec<(Buffer, u64, u64)>>,
}

struct PendingDispatch {
    pipeline: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    uniform_offset: u32,
    wgs_x: u32,
    wgs_y: u32,
}

/// Uniform slots are 256 B: the guaranteed minUniformBufferOffsetAlignment.
pub const UNIFORM_SLOT: usize = 256;
const ARENA_SLOTS: usize = 4096;

const MAX_PENDING: usize = 256;

/// Dispatches allowed in the very first submit of the process.
///
/// The P104 (Pascal, driver 572.75) faults the whole device when the first
/// submit carries more than ~50 dispatches: nvlddmkm event 153, then
/// `VK_ERROR_DEVICE_LOST` and any later readback fails with "buffer is
/// invalid". Every *later* submit is fine at the full 256 -- the trigger is
/// the cold first command buffer, not the size of steady-state batches (a
/// one-off flush at dispatch 8/12/25 makes A4 pass 15/15, at 64 it fails
/// 4/5, and splitting every batch to 32 also works). One extra submit+drain
/// per process buys a reliable first dispatch wave, so the cap stays small
/// and device independent (PROGRESS 0.18).
///
/// 24 was not small enough once the VAE encoder is resident (`worker` loads it
/// eagerly): the extra ~840 MiB moves the cold-buffer threshold from ~50 down
/// to ~16 dispatches. Measured on the same card with the encoder loaded, first
/// submit at 4/8/12 dispatches: 12/12 runs clean; at 16/20/24: 8/8 lose the
/// device (`worker` therefore panicked on its first request while `synth`,
/// which skips the encoder unless a prompt transcript is given, ran fine).
/// 8 keeps a factor-of-two margin below the measured 16 and still costs one
/// submit+drain per process.
const FIRST_SUBMIT_MAX: usize = 8;

fn max_in_flight() -> u32 {
    std::env::var("MING_IN_FLIGHT")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|v| *v > 0)
        .unwrap_or(MAX_IN_FLIGHT)
}
/// Submits kept in flight before a blocking wait. Four is enough to overlap the
/// CPU's recording with the GPU's execution; deeper queues buy ~2% and showed
/// rare device-lost flakes under full-suite load on the P104.
const MAX_IN_FLIGHT: u32 = 4;
/// ... and a byte ceiling, so the VAE decoder's multi-hundred-MB windows do not
/// stack up on a small card.
const MAX_INFLIGHT_BYTES: u64 = 512 << 20;

/// The native compute backends of this OS, best first. Vulkan is the tested
/// path on Pascal and the fastest to enumerate; Metal is what macOS exposes.
///
/// `Gl` is deliberately absent. On Windows the GL backend is WGL: creating its
/// `Instance` starts a hidden-window helper thread and loads `opengl32.dll` plus
/// the vendor's *OpenGL* ICD (Intel's `igxelpgicd64.dll`, for example) even when
/// nothing ever drives it. That load must not happen in a Vulkan run at all - an
/// unused GL instance outlives the probe (the device keeps the whole
/// `wgpu_core::Global`, and with it every initialized backend, alive for the
/// process), and that OpenGL ICD then faults while unloading itself inside
/// `LdrShutdownProcess`. GL is still offered, one tier down.
pub fn primary_backends() -> Vec<wgpu::Backend> {
    if cfg!(any(target_os = "macos", target_os = "ios")) {
        vec![wgpu::Backend::Metal, wgpu::Backend::Vulkan]
    } else {
        vec![wgpu::Backend::Vulkan, wgpu::Backend::Metal]
    }
}

/// The last-resort backend tier, probed only when the native tier found nothing.
pub fn fallback_backends() -> Vec<wgpu::Backend> {
    vec![wgpu::Backend::Gl]
}

#[cfg(target_os = "macos")]
fn backend_rank(b: wgpu::Backend) -> u8 {
    match b {
        wgpu::Backend::Metal => 0,
        wgpu::Backend::Vulkan => 1,
        wgpu::Backend::Dx12 => 2,
        wgpu::Backend::Gl => 3,
        _ => 4,
    }
}

#[cfg(not(target_os = "macos"))]
fn backend_rank(b: wgpu::Backend) -> u8 {
    match b {
        wgpu::Backend::Vulkan => 0,
        wgpu::Backend::Metal => 1,
        wgpu::Backend::Dx12 => 2,
        wgpu::Backend::Gl => 3,
        _ => 4,
    }
}

fn backend_label(b: wgpu::Backend) -> &'static str {
    match b {
        wgpu::Backend::Vulkan => "vulkan",
        wgpu::Backend::Metal => "metal",
        wgpu::Backend::Dx12 => "dx12",
        wgpu::Backend::Gl => "gl",
        _ => "other",
    }
}

/// One probing tier: the backends to try, in this order, each in its own
/// single-backend `wgpu::Instance`. A tier is only reached when *every* backend
/// of the tier above it exposed zero adapters.
#[derive(Debug, PartialEq, Eq)]
pub struct BackendTier {
    pub backends: Vec<wgpu::Backend>,
}

/// Which backends to initialize for `pref`, best tier first.
///
/// An explicit `vulkan` / `metal` / `dx12` / `gl` pins the plan to that one
/// backend and nothing else is ever initialized. Everything else (`auto`,
/// `cuda:0`, `igpu`, a name substring, `#N`) is unpinned: the OS's native
/// compute backends first, `Gl` only if those expose no adapter at all. Pure, so
/// the tiering is testable without a GPU.
pub fn backend_plan(pref: Option<&DevicePref>) -> Vec<BackendTier> {
    match pref {
        Some(DevicePref::Backend(backend, _)) => vec![BackendTier {
            backends: vec![*backend],
        }],
        Some(_) | None => vec![
            BackendTier {
                backends: primary_backends(),
            },
            BackendTier {
                backends: fallback_backends(),
            },
        ],
    }
}

/// Human-readable plan, e.g. `vulkan/metal, then gl`.
fn plan_label(plan: &[BackendTier]) -> String {
    plan.iter()
        .map(|tier| {
            tier.backends
                .iter()
                .map(|backend| backend_label(*backend))
                .collect::<Vec<_>>()
                .join("/")
        })
        .collect::<Vec<_>>()
        .join(", then ")
}

/// Which class of adapter to run on. `--device` maps onto this: `cuda:0` is
/// what `infer.py` gets on the reference side and means the discrete GPU,
/// `cpu` is the software rasteriser (WARP / lavapipe), and `igpu` pins the
/// integrated one (handy for A/B). Explicit backend, index and name pins are
/// available for heterogeneous machines.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DevicePref {
    /// Discrete first, then integrated. What production should use.
    Auto,
    Discrete,
    Integrated,
    Cpu,
    /// Backend plus optional zero-based index within that backend.
    Backend(wgpu::Backend, Option<usize>),
    /// Zero-based index into the adapter enumeration.
    Index(usize),
    /// Case-insensitive adapter-name substring.
    Name(String),
}

impl DevicePref {
    pub fn parse(s: &str) -> Result<Self> {
        let s = s.trim().to_ascii_lowercase();
        let index = |part: &str| -> Result<Option<usize>> {
            if part.is_empty() {
                Ok(None)
            } else {
                part.parse::<usize>()
                    .map(Some)
                    .map_err(|_| anyhow::anyhow!("invalid adapter index in --device {s:?}"))
            }
        };
        Ok(match s.as_str() {
            "" | "auto" | "gpu" => Self::Auto,
            "cpu" => Self::Cpu,
            "igpu" | "integrated" | "intel" | "i" => Self::Integrated,
            "d" | "discrete" | "dgpu" | "nvidia" => Self::Discrete,
            other if other.starts_with("cuda") => Self::Discrete,
            other if other.starts_with('#') => Self::Index(other[1..].parse()?),
            "vulkan" => Self::Backend(wgpu::Backend::Vulkan, None),
            "metal" => Self::Backend(wgpu::Backend::Metal, None),
            "dx12" => Self::Backend(wgpu::Backend::Dx12, None),
            other if other == "gl" || other == "gles" => Self::Backend(wgpu::Backend::Gl, None),
            other if other.starts_with("vulkan:") => {
                Self::Backend(wgpu::Backend::Vulkan, index(&other[7..])?)
            }
            other if other.starts_with("metal:") => {
                Self::Backend(wgpu::Backend::Metal, index(&other[6..])?)
            }
            other if other.starts_with("dx12:") => {
                Self::Backend(wgpu::Backend::Dx12, index(&other[5..])?)
            }
            other if other.starts_with("gl:") => {
                Self::Backend(wgpu::Backend::Gl, index(&other[3..])?)
            }
            other if other.starts_with("gles:") => {
                Self::Backend(wgpu::Backend::Gl, index(&other[5..])?)
            }
            other if other.len() > 2 => Self::Name(other.to_string()),
            other => anyhow::bail!(
                "unknown --device {other:?}: use cuda:0 (discrete), igpu (integrated), cpu, \
                 vulkan[:N], metal[:N], gl[:N], #N or an adapter-name substring"
            ),
        })
    }

    fn type_rank(&self, t: wgpu::DeviceType) -> u8 {
        let is = |want: wgpu::DeviceType| t == want;
        match self {
            // Explicit pins still fall back gracefully (rank 1) if the class
            // is absent, except for CPU, where a GPU would be a surprise.
            DevicePref::Cpu => {
                if is(wgpu::DeviceType::Cpu) { 0 } else { 9 }
            }
            DevicePref::Discrete => {
                if is(wgpu::DeviceType::DiscreteGpu) {
                    0
                } else if is(wgpu::DeviceType::Cpu) {
                    9
                } else {
                    1
                }
            }
            DevicePref::Integrated => {
                if is(wgpu::DeviceType::IntegratedGpu) {
                    0
                } else if is(wgpu::DeviceType::Cpu) {
                    9
                } else {
                    1
                }
            }
            DevicePref::Auto => match t {
                wgpu::DeviceType::DiscreteGpu => 0,
                wgpu::DeviceType::IntegratedGpu => 1,
                wgpu::DeviceType::VirtualGpu => 2,
                wgpu::DeviceType::Cpu => 9,
                wgpu::DeviceType::Other => 3,
            },
            DevicePref::Backend(..) | DevicePref::Index(_) | DevicePref::Name(_) => 0,
        }
    }
}

/// Enumerate one backend's adapters, in an `Instance` that initializes that
/// backend and no other.
///
/// The instance is returned with its adapters because it has to outlive them
/// (`Adapter` needs the driver context it was enumerated from). Handing it back
/// instead of keeping it in a long-lived struct is what lets a losing backend be
/// torn down before the next one is initialized.
fn probe_backend(backend: wgpu::Backend) -> (Instance, Vec<wgpu::Adapter>) {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    let backends = Backends::from(backend);
    desc.backends = backends;
    let instance = Instance::new(desc);
    let adapters = pollster::block_on(instance.enumerate_adapters(backends));
    (instance, adapters)
}

/// Walk the plan and return the first backend that exposes an adapter.
///
/// Tiers are all-or-nothing: the fallback tier is only initialized when the
/// native tier reported no adapter at all. That is what keeps a `#N` index out
/// of range, or a name substring that matches nothing, from silently taking the
/// process through the GL backend - such a miss is reported against the native
/// adapter list instead.
fn probe_plan(plan: &[BackendTier]) -> Option<(Instance, Vec<wgpu::Adapter>)> {
    for tier in plan {
        for &backend in &tier.backends {
            let (instance, adapters) = probe_backend(backend);
            if !adapters.is_empty() {
                return Some((instance, adapters));
            }
            // Nothing here: drop the instance (and its backend's driver state)
            // before the next backend is initialized.
            drop(instance);
        }
    }
    None
}

/// No adapter was enumerated for any backend in the plan.
fn no_probed_adapter(pref: &DevicePref, plan: &[BackendTier]) -> anyhow::Error {
    anyhow::anyhow!(
        "no wgpu adapter found for {pref:?} (probed {}); use cuda:0 (discrete), \
         igpu (integrated), cpu, vulkan[:N], metal[:N], gl[:N], #N or an \
         adapter-name substring",
        plan_label(plan)
    )
}

fn adapter_info(adapter: &wgpu::Adapter) -> (wgpu::AdapterInfo, wgpu::Limits) {
    (adapter.get_info(), adapter.limits())
}

fn available_adapters(adapters: &[wgpu::Adapter]) -> String {
    adapters
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let (info, limits) = adapter_info(a);
            format!(
                "  #{i} [{}] {} ({:?}, {} MiB max storage)",
                info.backend,
                info.name,
                info.device_type,
                limits.max_storage_buffer_binding_size >> 20
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Every adapter on this machine, in the order `#N` index them.
///
/// Probed exactly like [`Gpu::with_pref`] opens one: native compute backends
/// first, `Gl` only when they expose nothing at all.
pub fn list_adapters() -> Vec<String> {
    let plan = backend_plan(None);
    let Some((_probe, adapters)) = probe_plan(&plan) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (idx, adapter) in adapters.iter().enumerate() {
        let (info, limits) = adapter_info(adapter);
        let features = adapter.features();
        let subgroup = if features.contains(wgpu::Features::SUBGROUP) && info.subgroup_min_size > 0 {
            format!(
                "{}..{} [{:?}]",
                info.subgroup_min_size,
                info.subgroup_max_size,
                subgroup_tier(info.subgroup_min_size, info.subgroup_max_size)
            )
        } else {
            "none [None]".to_string()
        };
        out.push(format!(
            "#{idx} [{}] {} ({:?}, {} MiB max storage, wg_shm={} B, subgroup={}, f16={}, pipeline_cache={})",
            info.backend,
            info.name,
            info.device_type,
            limits.max_storage_buffer_binding_size >> 20,
            limits.max_compute_workgroup_storage_size,
            subgroup,
            features.contains(wgpu::Features::SHADER_F16),
            features.contains(wgpu::Features::PIPELINE_CACHE),
        ));
    }
    out
}

fn subgroup_tier(min: u32, max: u32) -> SubgroupTier {
    if min == 32 && max == 32 {
        SubgroupTier::Warp32
    } else if min == 64 && max == 64 {
        SubgroupTier::Wave64
    } else if min > 0 {
        SubgroupTier::Generic
    } else {
        SubgroupTier::None
    }
}

fn cache_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("MING_PIPELINE_CACHE_DIR") {
        if !dir.is_empty() {
            return PathBuf::from(dir);
        }
    }
    #[cfg(windows)]
    {
        if let Ok(dir) = std::env::var("LOCALAPPDATA") {
            return PathBuf::from(dir).join("ming-tts-wgpu").join("pipeline_cache");
        }
    }
    #[cfg(unix)]
    {
        if let Ok(dir) = std::env::var("XDG_CACHE_HOME") {
            if !dir.is_empty() {
                return PathBuf::from(dir).join("ming-tts-wgpu").join("pipeline_cache");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home).join(".cache").join("ming-tts-wgpu").join("pipeline_cache");
        }
    }
    std::env::temp_dir().join("ming-tts-wgpu-cache")
}

fn cache_file_name(info: &wgpu::AdapterInfo) -> String {
    let identity = format!(
        "{:?}|{}|{:?}|{:?}|{}|{}",
        info.backend,
        info.name,
        info.vendor,
        info.device,
        info.driver,
        info.driver_info,
    );
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in identity.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    format!("pipeline_{h:016x}.bin")
}

const BULK_STAGE_SIZE: u64 = 64 << 20;
const MAX_POOLED_BYTES: u64 = 128 << 20;
const MAX_BUCKET_BUFFERS: usize = 8;

fn bucket_for(size: u64) -> u64 {
    size.max(256).next_power_of_two()
}

impl Gpu {
    pub fn with_pref(pref: DevicePref) -> Result<Self> {
        // One backend per `wgpu::Instance`, and only the backends the plan
        // needs: a losing backend's instance - and the driver it loaded - is
        // dropped while probing, so the device below is the only thing that
        // keeps a backend alive. `_probe` is that winning instance; the
        // `Device` shares its `wgpu_core::Global`, so it stays loaded for as
        // long as the device does and no further.
        let plan = backend_plan(Some(&pref));
        let (_probe, adapters) = probe_plan(&plan).ok_or_else(|| no_probed_adapter(&pref, &plan))?;
        let picked = match &pref {
            DevicePref::Index(i) => adapters
                .get(*i)
                .cloned()
                .with_context(|| format!("adapter #{i} not found; available:\n{}", available_adapters(&adapters)))?,
            DevicePref::Name(needle) => adapters
                .iter()
                .find(|a| a.get_info().name.to_ascii_lowercase().contains(&needle.to_ascii_lowercase()))
                .cloned()
                .with_context(|| format!("no adapter name contains {needle:?}; available:\n{}", available_adapters(&adapters)))?,
            DevicePref::Backend(backend, nth) => {
                let matches = adapters
                    .iter()
                    .filter(|a| a.get_info().backend == *backend)
                    .cloned()
                    .collect::<Vec<_>>();
                let adapter = match nth {
                    Some(i) => matches
                        .get(*i)
                        .cloned()
                        .with_context(|| format!("no adapter #{i} for {backend:?}; available:\n{}", available_adapters(&adapters)))?,
                    None => matches
                        .into_iter()
                        .min_by_key(|a| DevicePref::Auto.type_rank(a.get_info().device_type))
                        .with_context(|| format!("no {backend:?} adapter found; available:\n{}", available_adapters(&adapters)))?,
                };
                adapter
            }
            DevicePref::Auto | DevicePref::Discrete | DevicePref::Integrated | DevicePref::Cpu => {
                let mut picked: Option<((u8, u8), wgpu::Adapter)> = None;
                for adapter in &adapters {
                    let info = adapter.get_info();
                    let tr = pref.type_rank(info.device_type);
                    if tr == 9 {
                        continue;
                    }
                    let rank = (tr, backend_rank(info.backend));
                    if picked.as_ref().is_none_or(|(best, _)| rank < *best) {
                        picked = Some((rank, adapter.clone()));
                    }
                }
                if pref == DevicePref::Cpu && picked.is_none() {
                    bail!(
                        "--device cpu needs a software adapter (Vulkan lavapipe or DX12 WARP), \
                         and none is visible on this machine; use cuda:0 or igpu instead"
                    );
                }
                picked
                    .context("no usable GPU adapter found")
                    .map(|(_, a)| a)?
            }
        };
        let adapter = picked;
        let info = adapter.get_info();
        let limits = adapter.limits();
        let features = adapter.features();
        let no_subgroup = std::env::var("MING_NO_SUBGROUP").as_deref() == Ok("1");
        let has_subgroup = !no_subgroup
            && features.contains(wgpu::Features::SUBGROUP)
            && info.subgroup_min_size > 0;
        let mut required_features = wgpu::Features::empty();
        if has_subgroup {
            required_features |= wgpu::Features::SUBGROUP;
        }
        if features.contains(wgpu::Features::PIPELINE_CACHE)
            && std::env::var("MING_NO_PIPELINE_CACHE").as_deref() != Ok("1")
        {
            required_features |= wgpu::Features::PIPELINE_CACHE;
        }
        let has_f16 = features.contains(wgpu::Features::SHADER_F16);
        if has_f16 {
            required_features |= wgpu::Features::SHADER_F16;
        }
        let caps = DeviceCaps {
            adapter_name: info.name.clone(),
            backend: backend_label(info.backend),
            device_type: info.device_type,
            subgroup_min_size: info.subgroup_min_size,
            subgroup_max_size: info.subgroup_max_size,
            subgroup_tier: if has_subgroup {
                subgroup_tier(info.subgroup_min_size, info.subgroup_max_size)
            } else {
                SubgroupTier::None
            },
            has_subgroup,
            has_f16,
            has_pipeline_cache: required_features.contains(wgpu::Features::PIPELINE_CACHE),
            max_compute_workgroup_storage_size: limits.max_compute_workgroup_storage_size,
            effective_max_binding: limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size) as u64,
        };
        let (device, queue) = pollster::block_on(async {
            adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("ming-tts"),
                    required_features,
                    // Take what the adapter offers instead of wgpu's conservative
                    // baseline: bigger workgroups and storage bindings become
                    // available on capable cards without changing any shader.
                    required_limits: adapter.limits(),
                    ..Default::default()
                })
                .await
        })
        .context("request_device failed")?;
        // Keep one submit small enough that no single command buffer can sit
        // near the Windows TDR watchdog (~2 s): 256 dispatches is a few ms of
        // GPU work on any supported device, and it is also the batch size at
        // which the driver's lazy pipeline compilation stays bounded. Device
        // independent on purpose -- vendor-specific batching is a footgun.
        let max_pending = std::env::var("MING_MAX_PENDING")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|v| *v > 0)
            .unwrap_or(MAX_PENDING);
        let arena = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniform arena"),
            size: (UNIFORM_SLOT * ARENA_SLOTS) as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (pipeline_cache, pipeline_cache_path) = if caps.has_pipeline_cache {
            let path = cache_dir().join(cache_file_name(&info));
            let data = std::fs::read(&path).ok();
            let cache = unsafe {
                device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                    label: Some("ming-tts"),
                    data: data.as_deref(),
                    fallback: true,
                })
            };
            (Some(cache), Some(path))
        } else {
            (None, None)
        };
        Ok(Self {
            device,
            queue,
            adapter_name: info.name,
            backend: caps.backend,
            device_type: info.device_type,
            caps,
            state: Rc::new(GpuState {
                dispatches: RefCell::new(Vec::new()),
                pending_count: Cell::new(0),
                submit_count: Cell::new(0),
                arena,
                arena_host: RefCell::new(Vec::new()),
                arena_used: Cell::new(0),
                alloc_count: Cell::new(0),
                dispatch_count: Cell::new(0),
                alloc_bytes: Cell::new(0),
                alloc_since_flush: Cell::new(0),
                peak_window: Cell::new(0),
                in_flight: Cell::new(0),
                inflight_bytes: Cell::new(0),
                max_pending,
                primed: Cell::new(false),
                compute_free: RefCell::new(HashMap::new()),
                readback: RefCell::new(None),
                bulk_depth: Cell::new(0),
                bulk_stage: RefCell::new(None),
                bulk_used: Cell::new(0),
                bulk_copies: RefCell::new(Vec::new()),
            }),
            pipeline_cache,
            pipeline_cache_path,
        })
    }

    pub fn pipeline_cache(&self) -> Option<&wgpu::PipelineCache> {
        self.pipeline_cache.as_ref()
    }

    pub fn save_pipeline_cache(&self) {
        let (Some(cache), Some(path)) = (&self.pipeline_cache, &self.pipeline_cache_path) else {
            return;
        };
        let Some(data) = cache.get_data() else {
            return;
        };
        if path.parent().is_some_and(|p| std::fs::create_dir_all(p).is_err()) {
            return;
        }
        let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
        if std::fs::write(&tmp, data).is_err() {
            return;
        }
        let _ = std::fs::rename(&tmp, path).or_else(|_| {
            let _ = std::fs::remove_file(path);
            std::fs::rename(&tmp, path)
        });
    }

    pub fn buffer(&self, size: u64, usage: BufferUsages, label: &str) -> Buffer {
        self.raw_buffer(size, usage, label)
    }

    /// Every real `device.create_buffer` goes through here so alloc counters
    /// include staging, readback and pooled misses.
    fn raw_buffer(&self, size: u64, usage: BufferUsages, label: &str) -> Buffer {
        self.raw_buffer_mapped(size, usage, label, false)
    }

    fn raw_buffer_mapped(
        &self,
        size: u64,
        usage: BufferUsages,
        label: &str,
        mapped_at_creation: bool,
    ) -> Buffer {
        let size = size.max(1);
        self.state.alloc_count.set(self.state.alloc_count.get() + 1);
        self.state.alloc_bytes.set(self.state.alloc_bytes.get() + size);
        self.state
            .alloc_since_flush
            .set(self.state.alloc_since_flush.get() + size);
        self.state
            .inflight_bytes
            .set(self.state.inflight_bytes.get() + size);
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation,
        })
    }

    /// (cumulative bytes, peak bytes allocated in one flush window).
    pub fn mem_stats(&self) -> (u64, u64) {
        (self.state.alloc_bytes.get(), self.state.peak_window.get())
    }

    /// Human-readable adapter identity, printed once per synthesis so the log
    /// always says which device the numbers belong to.
    pub fn describe(&self) -> String {
        format!(
            "{} / {} ({:?})",
            self.backend, self.adapter_name, self.device_type
        )
    }

    /// (buffers created, dispatches recorded, submits) since process start.
    pub fn counters(&self) -> (u64, u64) {
        (self.state.alloc_count.get(), self.state.dispatch_count.get())
    }

    pub fn submit_count(&self) -> u64 {
        self.state.submit_count.get()
    }

    pub fn storage(&self, size: u64, label: &str) -> Buffer {
        self.buffer(
            size,
            BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            label,
        )
    }

    /// Compute-only scratch buffer. The buffer is returned to a size-bucketed
    /// pool on `Drop`; it must never be used as a `queue.write_buffer` target.
    pub fn alloc_scratch(&self, size: u64, label: &str) -> PooledBuf {
        let bucket = bucket_for(size);
        let buffer = self
            .state
            .compute_free
            .borrow_mut()
            .get_mut(&bucket)
            .and_then(|v| v.pop())
            .map(|(b, _)| b)
            .unwrap_or_else(|| {
                self.buffer(
                    bucket,
                    BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                    label,
                )
            });
        PooledBuf {
            gpu: self.clone(),
            buffer,
            bucket,
            size,
        }
    }

    pub fn clear_scratch_pool(&self) {
        self.state.compute_free.borrow_mut().clear();
    }

    fn recycle_scratch(&self, buffer: Buffer, bucket: u64, size: u64) {
        if bucket > MAX_POOLED_BYTES {
            return;
        }
        let mut free = self.state.compute_free.borrow_mut();
        let list = free.entry(bucket).or_default();
        if list.len() < MAX_BUCKET_BUFFERS {
            list.push((buffer, size));
        }
    }

    pub fn begin_bulk_upload(&self) {
        let depth = self.state.bulk_depth.get();
        if depth == 0 {
            let stage = self.raw_buffer_mapped(
                BULK_STAGE_SIZE,
                BufferUsages::COPY_SRC | BufferUsages::MAP_WRITE,
                "bulk-upload-stage",
                true,
            );
            *self.state.bulk_stage.borrow_mut() = Some(stage);
            self.state.bulk_used.set(0);
            self.state.bulk_copies.borrow_mut().clear();
        }
        self.state.bulk_depth.set(depth + 1);
    }

    pub fn end_bulk_upload(&self) {
        let depth = self.state.bulk_depth.get();
        if depth == 0 {
            return;
        }
        if depth > 1 {
            self.state.bulk_depth.set(depth - 1);
            return;
        }
        let _ = self.flush_bulk_stage(false);
        self.state.bulk_depth.set(0);
        *self.state.bulk_stage.borrow_mut() = None;
        self.wait_idle();
    }

    fn flush_bulk_stage(&self, remap: bool) -> Result<()> {
        let copies = std::mem::take(&mut *self.state.bulk_copies.borrow_mut());
        self.state.bulk_used.set(0);
        let stage = self.state.bulk_stage.borrow();
        let Some(stage) = stage.as_ref() else {
            return Ok(());
        };
        if copies.is_empty() {
            if !remap {
                stage.unmap();
            }
            return Ok(());
        }
        stage.unmap();
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("bulk upload"),
        });
        for (dst, src_off, len) in copies {
            enc.copy_buffer_to_buffer(stage, src_off, &dst, 0, len);
        }
        // Pure copies: do not touch pending_count/primed, which protect the
        // first *compute* submit on the P104.
        self.queue.submit(Some(enc.finish()));
        if remap {
            let (tx, rx) = std::sync::mpsc::channel();
            stage.map_async(wgpu::MapMode::Write, .., move |r| {
                tx.send(r).ok();
            });
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            rx.recv()
                .map_err(|e| anyhow::anyhow!("bulk map channel: {e}"))?
                .map_err(|e| anyhow::anyhow!("bulk map failed: {e}"))?;
        }
        Ok(())
    }

    fn write_bytes_direct(&self, dst: &Buffer, bytes: &[u8], padded_size: u64) {
        if bytes.len() as u64 == padded_size {
            self.queue.write_buffer(dst, 0, bytes);
        } else {
            let mut padded = vec![0u8; padded_size as usize];
            padded[..bytes.len()].copy_from_slice(bytes);
            self.queue.write_buffer(dst, 0, &padded);
        }
    }

    fn stage_bytes(&self, bytes: &[u8], label: &str) -> Buffer {
        let size = (((bytes.len() + 3) & !3) as u64).max(4);
        let dst = self.storage(size, label);
        if self.state.bulk_depth.get() == 0 {
            self.write_bytes_direct(&dst, bytes, size);
            return dst;
        }
        if size > BULK_STAGE_SIZE {
            if self.state.bulk_used.get() > 0 {
                let _ = self.flush_bulk_stage(true);
            }
            self.write_bytes_direct(&dst, bytes, size);
            return dst;
        }
        let mut used = self.state.bulk_used.get();
        if used + size > BULK_STAGE_SIZE {
            let _ = self.flush_bulk_stage(true);
            used = 0;
        }
        {
            let stage_ref = self.state.bulk_stage.borrow();
            let stage = stage_ref.as_ref().expect("bulk staging buffer active");
            let mut view = stage
                .get_mapped_range_mut(used..used + size)
                .expect("bulk stage is mapped");
            view.slice(..bytes.len()).copy_from_slice(bytes);
            let pad = size as usize - bytes.len();
            if pad > 0 {
                view.slice(bytes.len()..).copy_from_slice(&[0u8; 4][..pad]);
            }
        }
        self.state.bulk_used.set(used + size);
        self.state
            .bulk_copies
            .borrow_mut()
            .push((dst.clone(), used, size));
        dst
    }

    /// Upload raw bytes, padding an odd bf16 tail to a u32 boundary. Bulk
    /// calls copy straight into the mapped 64 MiB staging buffer with zero
    /// intermediate heap copy; standalone uploads use `queue.write_buffer`.
    pub fn upload_bf16_bytes(&self, bytes: &[u8], label: &str) -> Buffer {
        self.stage_bytes(bytes, label)
    }

    pub fn upload_f32(&self, data: &[f32], label: &str) -> Buffer {
        self.stage_bytes(bytemuck::cast_slice(data), label)
    }

    /// Overwrite an existing buffer (no allocation, no extra bind group).
    pub fn write_f32(&self, buf: &Buffer, data: &[f32]) {
        self.queue.write_buffer(buf, 0, bytemuck::cast_slice(data));
    }

    pub fn upload_u32(&self, data: &[u32], label: &str) -> Buffer {
        self.stage_bytes(bytemuck::cast_slice(data), label)
    }

    pub fn read_f32(&self, buf: &Buffer, len: usize) -> Result<Vec<f32>> {
        self.read_f32_offset(buf, len, 0)
    }

    pub fn read_f32_offset(&self, buf: &Buffer, len: usize, offset: u64) -> Result<Vec<f32>> {
        if len == 0 {
            return Ok(Vec::new());
        }
        self.flush();
        let size = (len * 4) as u64;
        let need = size.next_power_of_two().max(65536);
        let existing = self.state.readback.borrow().as_ref().is_some_and(|(_, cap)| *cap >= size);
        if !existing {
            let stage = self.raw_buffer(
                need,
                BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                "readback",
            );
            *self.state.readback.borrow_mut() = Some((stage, need));
        }
        let stage = self.state.readback.borrow().as_ref().unwrap().0.clone();
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("read") });
        enc.copy_buffer_to_buffer(buf, offset, &stage, 0, size);
        self.queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        let slice = stage.slice(..size);
        slice.map_async(wgpu::MapMode::Read, move |r| {
            tx.send(r).ok();
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| anyhow::anyhow!("map channel: {e}"))?
            .map_err(|e| anyhow::anyhow!("map failed: {e}"))?;
        let out = bytemuck::cast_slice(&slice.get_mapped_range()?).to_vec();
        stage.unmap();
        Ok(out)
    }

    /// Record a dispatch into the pending batch.
    ///
    /// The batch is replayed into ONE compute pass at flush time. That is not
    /// a micro-optimisation: a pass per dispatch made every kernel pay the
    /// full pipeline-drain latency (a 3-token DiT forward measured 17 ms with
    /// ~110 dispatches, i.e. ~150 us each for ~3.5 us of arithmetic), which
    /// is the same launch-latency problem the CUDA build solved with CUDA graphs.
    /// WebGPU guarantees each dispatch sees the previous one's writes, so the
    /// ordering is preserved.
    /// Reserve a uniform slot, copying the bytes into the arena's host staging
    /// area. Returns the byte offset to pass as a dynamic bind-group offset.
    pub fn alloc_uniform(&self, data: &[u8]) -> u32 {
        if data.len() > UNIFORM_SLOT {
            panic!("uniform block of {} B exceeds the {UNIFORM_SLOT} B slot", data.len());
        }
        let mut used = self.state.arena_used.get();
        if used + UNIFORM_SLOT > UNIFORM_SLOT * ARENA_SLOTS {
            self.flush();
            used = 0;
        }
        let mut host = self.state.arena_host.borrow_mut();
        if host.len() < used + UNIFORM_SLOT {
            host.resize(used + UNIFORM_SLOT, 0);
        }
        host[used..used + data.len()].copy_from_slice(data);
        for b in &mut host[used + data.len()..used + UNIFORM_SLOT] {
            *b = 0;
        }
        self.state.arena_used.set(used + UNIFORM_SLOT);
        used as u32
    }

    pub fn arena_buffer(&self) -> &Buffer {
        &self.state.arena
    }

    pub fn flush(&self) {
        if !self.submit_pending() {
            return;
        }
        let n = self.state.in_flight.get() + 1;
        self.state.in_flight.set(n);
        if n >= max_in_flight() || self.state.inflight_bytes.get() >= MAX_INFLIGHT_BYTES {
            self.wait_idle();
        } else {
            // Non-blocking: advance callbacks, let the driver start the batch,
            // and return so the CPU can record the next one while it runs.
            let _ = self.device.poll(wgpu::PollType::Poll);
        }
    }

    /// Submit and block until the queue is empty (timing, readbacks, OOM
    /// pressure). Also the only place the in-flight counters reset.
    pub fn flush_wait(&self) {
        self.submit_pending();
        self.wait_idle();
    }

    fn wait_idle(&self) {
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        self.state.in_flight.set(0);
        self.state.inflight_bytes.set(0);
    }

    /// Upload the uniform arena, replay the recorded dispatches into one
    /// compute pass and submit. Returns false when there was nothing pending.
    fn submit_pending(&self) -> bool {
        // Upload every uniform written since the last flush in one go, before
        // the batch that reads them is submitted.
        let used = self.state.arena_used.get();
        if used > 0 {
            let host = self.state.arena_host.borrow();
            self.queue.write_buffer(&self.state.arena, 0, &host[..used]);
        }
        self.state.arena_used.set(0);
        // Everything recorded since the previous flush is about to become
        // recyclable, so this is the point where the live set peaks.
        let window = self.state.alloc_since_flush.get();
        if window > self.state.peak_window.get() {
            self.state.peak_window.set(window);
        }
        self.state.alloc_since_flush.set(0);
        let mut dq = self.state.dispatches.borrow_mut();
        if dq.is_empty() {
            return false;
        }
        let pass_started = host_timing_on().then(std::time::Instant::now);
        let mut enc = self.device.create_command_encoder(
            &wgpu::CommandEncoderDescriptor { label: Some("batch") },
        );
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            for d in dq.iter() {
                pass.set_pipeline(&d.pipeline);
                pass.set_bind_group(0, &d.bind, &[d.uniform_offset]);
                pass.dispatch_workgroups(d.wgs_x, d.wgs_y, 1);
            }
        }
        dq.clear();
        self.queue.submit(Some(enc.finish()));
        if let Some(started) = pass_started {
            add_pass(started.elapsed());
        }
        self.state.submit_count.set(self.state.submit_count.get() + 1);
        self.state.pending_count.set(0);
        // A small batch flushed by an early readback is still the cold first
        // compute submit: drain it before any later batch is recorded.
        if !self.state.primed.get() {
            self.state.primed.set(true);
            self.wait_idle();
        }
        true
    }

    pub fn run2d(
        &self,
        pipeline: &wgpu::ComputePipeline,
        bind: &wgpu::BindGroup,
        uniform_offset: u32,
        wgs_x: u32,
        wgs_y: u32,
    ) {
        let started = host_timing_on().then(std::time::Instant::now);
        self.state.dispatch_count.set(self.state.dispatch_count.get() + 1);
        {
            let mut dq = self.state.dispatches.borrow_mut();
            dq.push(PendingDispatch {
                pipeline: pipeline.clone(),
                bind: bind.clone(),
                uniform_offset,
                wgs_x,
                wgs_y,
            });
        }
        let n = self.state.pending_count.get() + 1;
        self.state.pending_count.set(n);
        if let Some(started) = started {
            add_encode(started.elapsed());
        }
        if !self.state.primed.get() {
            if n >= FIRST_SUBMIT_MAX {
                self.state.primed.set(true);
                self.flush();
                self.wait_idle();
            }
        } else if n.is_multiple_of(self.state.max_pending) {
            self.flush();
        }
    }
}

/// Either a plain owned buffer (weights, persistent scratch, host uploads) or
/// a pooled compute scratch buffer. Deref keeps call sites buffer-shaped while
/// retaining the pooled owner until the last use.
pub enum BufRef {
    Owned(Buffer),
    Pooled(PooledBuf),
}

impl std::ops::Deref for BufRef {
    type Target = Buffer;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Owned(b) => b,
            Self::Pooled(b) => b,
        }
    }
}

impl AsRef<Buffer> for BufRef {
    fn as_ref(&self) -> &Buffer {
        self
    }
}

impl std::fmt::Debug for BufRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Owned(b) => f.debug_tuple("Owned").field(b).finish(),
            Self::Pooled(b) => f.debug_tuple("Pooled").field(b).finish(),
        }
    }
}

/// RAII compute scratch buffer. Kept separate from host-upload staging: a
/// `compute_free` buffer is only ever written by compute dispatches, which WebGPU
/// executes in queue order after every earlier reader.
pub struct PooledBuf {
    gpu: Gpu,
    buffer: Buffer,
    bucket: u64,
    size: u64,
}

impl std::ops::Deref for PooledBuf {
    type Target = Buffer;

    fn deref(&self) -> &Self::Target {
        &self.buffer
    }
}

impl AsRef<Buffer> for PooledBuf {
    fn as_ref(&self) -> &Buffer {
        &self.buffer
    }
}

impl std::fmt::Debug for PooledBuf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PooledBuf")
            .field("bucket", &self.bucket)
            .field("size", &self.size)
            .finish()
    }
}

impl Drop for PooledBuf {
    fn drop(&mut self) {
        self.gpu.recycle_scratch(self.buffer.clone(), self.bucket, self.size);
    }
}

/// RAII guard for a nested bulk-upload window.
pub(crate) struct BulkGuard(Gpu);

impl Drop for BulkGuard {
    fn drop(&mut self) {
        self.0.end_bulk_upload();
    }
}

pub(crate) fn bulk_guard(gpu: &Gpu) -> BulkGuard {
    gpu.begin_bulk_upload();
    BulkGuard(gpu.clone())
}

#[cfg(test)]
mod backend_plan_tests {
    use super::*;

    /// The plan as `[backends per tier]`, for readable assertions.
    fn tiers(plan: &[BackendTier]) -> Vec<Vec<wgpu::Backend>> {
        plan.iter().map(|tier| tier.backends.clone()).collect()
    }

    #[test]
    fn explicit_backend_plans_init_that_backend_alone() {
        for (spec, api) in [
            ("vulkan", wgpu::Backend::Vulkan),
            ("vulkan:1", wgpu::Backend::Vulkan),
            ("metal", wgpu::Backend::Metal),
            ("metal:0", wgpu::Backend::Metal),
            ("dx12", wgpu::Backend::Dx12),
            ("gl", wgpu::Backend::Gl),
            ("gles:2", wgpu::Backend::Gl),
        ] {
            let pref = DevicePref::parse(spec).unwrap();
            assert!(
                matches!(pref, DevicePref::Backend(..)),
                "{spec}: {pref:?}"
            );
            let plan = backend_plan(Some(&pref));
            assert_eq!(tiers(&plan), vec![vec![api]], "{spec}: {plan:?}");
        }
    }

    #[test]
    fn unpinned_prefs_put_the_native_tier_before_gl() {
        let default = backend_plan(None);
        assert_eq!(
            tiers(&default),
            vec![primary_backends(), vec![wgpu::Backend::Gl]],
            "auto / cuda / igpu / #N / name must try native backends first, GL last"
        );
        // Every unpinned spelling resolves to the same plan: only an explicit
        // backend pins one.
        for spec in ["auto", "cpu", "igpu", "d", "cuda:0", "#2", "p104"] {
            let pref = DevicePref::parse(spec).unwrap();
            assert_eq!(backend_plan(Some(&pref)), default, "{spec}");
        }
        assert_eq!(backend_plan(Some(&DevicePref::Auto)), default);
    }

    #[test]
    fn native_tier_is_os_ordered_and_excludes_gl() {
        let apple = cfg!(any(target_os = "macos", target_os = "ios"));
        let expected = if apple {
            vec![wgpu::Backend::Metal, wgpu::Backend::Vulkan]
        } else {
            vec![wgpu::Backend::Vulkan, wgpu::Backend::Metal]
        };
        assert_eq!(primary_backends(), expected);
        assert!(!primary_backends().contains(&wgpu::Backend::Gl));
        // Tier order has to agree with the `--device` ranking, or the adapter
        // `auto` picks would not be `#0`. (iOS takes the non-Apple
        // `backend_rank` arm, which is the one order this check would flag.)
        if !cfg!(target_os = "ios") {
            let ranks: Vec<u8> = primary_backends()
                .iter()
                .map(|backend| backend_rank(*backend))
                .collect();
            assert!(ranks.windows(2).all(|pair| pair[0] <= pair[1]), "{ranks:?}");
        }
        assert!(backend_rank(primary_backends()[0]) < backend_rank(wgpu::Backend::Gl));
    }

    #[test]
    fn gl_is_a_lower_tier_than_every_native_backend() {
        assert_eq!(fallback_backends(), vec![wgpu::Backend::Gl]);
        let plan = backend_plan(None);
        assert_eq!(plan.len(), 2, "native tier + fallback tier: {plan:?}");
        assert_eq!(plan[1].backends, vec![wgpu::Backend::Gl]);
        // GL is not a member of the tier probed first, so a native adapter always
        // wins: the fallback tier is only reached when the native tier is empty.
        assert!(plan[0]
            .backends
            .iter()
            .all(|backend| *backend != wgpu::Backend::Gl));
    }

    #[test]
    fn no_backend_is_probed_twice() {
        let explicit_gl = DevicePref::parse("gl").unwrap();
        for plan in [
            backend_plan(None),
            backend_plan(Some(&DevicePref::Auto)),
            backend_plan(Some(&explicit_gl)),
        ] {
            let mut seen: Vec<wgpu::Backend> = Vec::new();
            for tier in &plan {
                assert!(!tier.backends.is_empty(), "empty tier probes nothing");
                for backend in &tier.backends {
                    assert!(!seen.contains(backend), "{backend:?} probed twice");
                    seen.push(*backend);
                }
            }
        }
    }
}
