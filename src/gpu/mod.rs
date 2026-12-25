//! Rigid body integration in WGPU compute shaders (feature `gpu-acceleration`, `f32` only).
//!
//! [`GpuIntegrator`] computes, for bodies that stay on the GPU, what a step of the
//! physics pipeline with one solver iteration computes for bodies without contacts or
//! joints: external forces and gravity, the pose update about the center of mass, then
//! damping. Collision detection, contacts, joints, CCD, sleeping and gyroscopic forces
//! stay on the CPU and are not part of it.
//!
//! ```no_run
//! # #[cfg(feature = "dim3")]
//! # fn example(bodies: &rapier3d::dynamics::RigidBodySet) {
//! use rapier3d::gpu::{BufferManager, GpuContext, GpuIntegrator};
//!
//! let context = GpuContext::new().expect("no GPU");
//! let manager = BufferManager::new(context.device.clone(), context.queue.clone());
//! let mut buffer = manager.create_rigid_body_buffer(bodies.len());
//! manager.upload_rigid_bodies(bodies, &mut buffer);
//! let integrator = GpuIntegrator::new(&context.device);
//! let gravity = [0.0, -9.81, 0.0];
//! integrator.integrate(&context.device, &context.queue, &buffer, 1.0 / 60.0, gravity, false);
//! let state = manager.download_full_state(&buffer);
//! # }
//! ```

mod buffer_manager;
mod device;
mod integrator;
mod resident_state;
#[cfg(test)]
mod tests;

pub use buffer_manager::{
    BufferManager, GpuBodyConstants, GpuFullState, GpuRotation, GpuVector3, RigidBodyGpuBuffer,
};
pub use device::{GpuContext, GpuError};
pub use integrator::GpuIntegrator;
pub use resident_state::GpuResidentState;

/// Re-export of the WGPU version this module uses.
pub use wgpu;
