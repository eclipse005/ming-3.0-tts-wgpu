//! Thin dispatch wrappers around the WGSL kernels.
//!
//! Every kernel takes one uniform block at binding 0. That block lives in a
//! single device-wide arena (`Gpu::alloc_uniform`) and is addressed by a
//! dynamic offset, so recording a dispatch costs no buffer creation and no
//! queue write -- two costs that used to total ~10.5 us per dispatch, i.e.
//! ~1.2 ms in every DiT forward.

use crate::gpu::{Gpu, UNIFORM_SLOT};
use std::cell::RefCell;
use std::collections::HashMap;
use wgpu::{BindGroup, BindGroupLayout, Buffer, ComputePipeline, ShaderModuleDescriptor};

fn make_pipeline(
    gpu: &Gpu,
    src: &str,
    storage_ro: usize,
    storage_rw: usize,
) -> (BindGroupLayout, ComputePipeline) {
    let module = gpu.device.create_shader_module(ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let mut entries = vec![wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: wgpu::BufferSize::new(UNIFORM_SLOT as u64),
        },
        count: None,
    }];
    for i in 0..storage_ro {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: (i + 1) as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
    }
    for i in 0..storage_rw {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: (storage_ro + i + 1) as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
    }
    let bgl = gpu
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &entries,
        });
    let pipeline = gpu
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: Some(
                &gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: None,
                    bind_group_layouts: &[Some(&bgl)],
                    immediate_size: 0,
                }),
            ),
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache: gpu.pipeline_cache(),
        });
    (bgl, pipeline)
}

/// Record one dispatch: uniform block -> arena slot, bind, enqueue.
#[allow(clippy::too_many_arguments)] // orthogonal shape/cache arguments
fn record(
    gpu: &Gpu,
    bgl: &BindGroupLayout,
    pipe: &ComputePipeline,
    uni: &[u8],
    ro: &[&Buffer],
    rw: &[&Buffer],
    wx: u32,
    wy: u32,
) {
    let (bind, offset) = make_bind(gpu, bgl, uni, ro, rw);
    gpu.run2d(pipe, &bind, offset, wx, wy);
}

/// Build one bind group. The uniform slot index is returned separately because
/// it is passed as a dynamic offset, not baked into the group.
fn make_bind(
    gpu: &Gpu,
    bgl: &BindGroupLayout,
    uni: &[u8],
    ro: &[&Buffer],
    rw: &[&Buffer],
) -> (wgpu::BindGroup, u32) {
    let offset = gpu.alloc_uniform(uni);
        let mut entries = Vec::with_capacity(1 + ro.len() + rw.len());
    entries.push(wgpu::BindGroupEntry {
        binding: 0,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: gpu.arena_buffer(),
            offset: 0,
            size: wgpu::BufferSize::new(UNIFORM_SLOT as u64),
        }),
    });
    for (i, b) in ro.iter().enumerate() {
        entries.push(wgpu::BindGroupEntry {
            binding: (i + 1) as u32,
            resource: b.as_entire_binding(),
        });
    }
    for (i, b) in rw.iter().enumerate() {
        entries.push(wgpu::BindGroupEntry {
            binding: (ro.len() + i + 1) as u32,
            resource: b.as_entire_binding(),
        });
    }
    let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: bgl,
        entries: &entries,
    });
    (bind, offset)
}

/// A cached bind group together with the identity of every buffer it binds.
/// Bind groups are only reusable while all of those buffers are identical.
struct CachedBind {
    ro: Vec<Buffer>,
    rw: Vec<Buffer>,
    bind: BindGroup,
}

pub(crate) struct Kernel {
    pub bgl: BindGroupLayout,
    pub pipe: ComputePipeline,
    /// Groups for callers whose buffers live for the whole model. The caller's
    /// key must identify the buffer set, not merely the operation.
    cache: RefCell<HashMap<u64, CachedBind>>,
}

pub(crate) fn kernel(gpu: &Gpu, src: &str, storage_ro: usize) -> Kernel {
    kernel_rw(gpu, src, storage_ro, 1)
}

pub(crate) fn kernel_rw(gpu: &Gpu, src: &str, storage_ro: usize, storage_rw: usize) -> Kernel {
    dump_wgsl(src);
    let (bgl, pipe) = make_pipeline(gpu, src, storage_ro, storage_rw);
    Kernel {
        bgl,
        pipe,
        cache: RefCell::new(HashMap::new()),
    }
}

/// MING_DUMP_WGSL=<dir> writes every compiled source into the dir, named by a
/// hash of its text. That is how a shader refactor is proven to be a pure code
/// move: dump before and after and compare the two directories (PROGRESS 0.16).
fn dump_wgsl(src: &str) {
    let Ok(dir) = std::env::var("MING_DUMP_WGSL") else {
        return;
    };
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in src.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    std::fs::create_dir_all(&dir).ok();
    std::fs::write(format!("{dir}/{h:016x}.wgsl"), src).ok();
}

impl Kernel {
    /// uniform bytes, read-only buffers in binding order 1.., rw output last.
    pub fn run(
        &self,
        gpu: &Gpu,
        uni: &[u8],
        ro: &[&Buffer],
        rw: &Buffer,
        wx: u32,
        wy: u32,
    ) {
        self.run_rw(gpu, uni, ro, &[rw], wx, wy);
    }

    /// Multiple read-write storage bindings, in binding order after `ro`.
    pub fn run_rw(
        &self,
        gpu: &Gpu,
        uni: &[u8],
        ro: &[&Buffer],
        rw: &[&Buffer],
        wx: u32,
        wy: u32,
    ) {
        record(gpu, &self.bgl, &self.pipe, uni, ro, rw, wx, wy);
    }

    /// Record a dispatch, reusing the bind group previously stored under `key`.
    ///
    /// The caller must keep the same buffer set for a key. DiT uses persistent
    /// scratch and immutable weights, so its groups survive all CFM steps;
    /// one-shot paths must keep using [`Self::run`].
    #[allow(clippy::too_many_arguments)] // orthogonal shape/cache arguments
    pub fn run_cached(
        &self,
        gpu: &Gpu,
        key: u64,
        uni: &[u8],
        ro: &[&Buffer],
        rw: &Buffer,
        wx: u32,
        wy: u32,
    ) {
        self.run_cached_rw(gpu, key, uni, ro, &[rw], wx, wy);
    }

    /// Cached variant with multiple read-write storage bindings.
    #[allow(clippy::too_many_arguments)] // orthogonal shape/cache arguments
    pub fn run_cached_rw(
        &self,
        gpu: &Gpu,
        key: u64,
        uni: &[u8],
        ro: &[&Buffer],
        rw: &[&Buffer],
        wx: u32,
        wy: u32,
    ) {

        static CACHE_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let cache_on = *CACHE_ON.get_or_init(|| std::env::var("MING_BIND_CACHE").as_deref() != Ok("0"));
        if cache_on {
            let mut cache = self.cache.borrow_mut();
            if let Some(entry) = cache.get(&key) {
                if entry.ro.len() == ro.len()
                    && entry.rw.len() == rw.len()
                    && entry.ro.iter().zip(ro.iter()).all(|(a, b)| a == *b)
                    && entry.rw.iter().zip(rw.iter()).all(|(a, b)| a == *b)
                {
                    let bind = entry.bind.clone();
                    drop(cache);
                    let offset = gpu.alloc_uniform(uni);
                    gpu.run2d(&self.pipe, &bind, offset, wx, wy);
                    return;
                }
            }
            let (bind, offset) = make_bind(gpu, &self.bgl, uni, ro, rw);
            cache.insert(
                key,
                CachedBind {
                    ro: ro.iter().map(|b| (*b).clone()).collect(),
                    rw: rw.iter().map(|b| (*b).clone()).collect(),
                    bind: bind.clone(),
                },
            );
            drop(cache);
            gpu.run2d(&self.pipe, &bind, offset, wx, wy);
            return;
        }
        let (bind, offset) = make_bind(gpu, &self.bgl, uni, ro, rw);
        gpu.run2d(&self.pipe, &bind, offset, wx, wy);
    }
}
