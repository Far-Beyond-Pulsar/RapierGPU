//! The integration compute kernel.

use crate::gpu::RigidBodyGpuBuffer;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct IntegrationParams {
    gravity: [f32; 3],
    dt: f32,
    body_count: u32,
    dim: u32,
    clear_forces: u32,
    _padding: u32,
}

/// Integrates the bodies of a [`RigidBodyGpuBuffer`] on the GPU.
pub struct GpuIntegrator {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

impl GpuIntegrator {
    /// Creates the compute pipeline.
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Integration shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/integration.wgsl").into()),
        });
        let entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let mut entries = vec![entry(0, wgpu::BufferBindingType::Uniform)];
        for binding in 1..=7 {
            // The constants, bound last, are only read.
            entries.push(entry(
                binding,
                wgpu::BufferBindingType::Storage {
                    read_only: binding == 7,
                },
            ));
        }
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Integration bindings"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Integration layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Integration pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: "main",
            compilation_options: Default::default(),
            cache: None,
        });

        Self {
            pipeline,
            bind_group_layout,
        }
    }

    /// Advances every moving body by `dt`. With `clear_forces`, the external forces and
    /// torques are zeroed afterwards; without it they keep acting, as
    /// `RigidBody::add_force` does on the CPU. In 2D, `gravity[2]` is ignored.
    pub fn integrate(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        gpu_buffer: &RigidBodyGpuBuffer,
        dt: f32,
        gravity: [f32; 3],
        clear_forces: bool,
    ) {
        if gpu_buffer.body_count == 0 {
            return;
        }
        let params = IntegrationParams {
            gravity,
            dt,
            body_count: gpu_buffer.body_count as u32,
            dim: if cfg!(feature = "dim2") { 2 } else { 3 },
            clear_forces: clear_forces as u32,
            _padding: 0,
        };
        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Integration params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let entries: Vec<_> = std::iter::once(&params_buffer)
            .chain(gpu_buffer.buffers())
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Integration bind group"),
            layout: &self.bind_group_layout,
            entries: &entries,
        });

        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups((gpu_buffer.body_count as u32).div_ceil(64), 1, 1);
        }
        let _ = queue.submit(Some(encoder.finish()));
    }
}
