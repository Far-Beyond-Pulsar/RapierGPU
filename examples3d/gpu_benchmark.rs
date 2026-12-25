//! Time of one step of free-falling bodies: GPU integration against the CPU pipeline.
//!
//! `cargo run --release -p rapier-examples-3d --bin gpu_benchmark --features gpu-acceleration`
//!
//! The GPU side only integrates (no collision detection or contacts), and its bodies stay
//! on the GPU between steps.

use rapier3d::gpu::{BufferManager, GpuContext, GpuIntegrator, wgpu};
use rapier3d::prelude::*;
use std::time::Instant;

const STEPS: usize = 100;

fn main() {
    let context = match GpuContext::new() {
        Ok(context) => context,
        Err(error) => return println!("No GPU: {error}"),
    };
    println!("Adapter: {}", context.adapter_info().name);

    let manager = BufferManager::new(context.device.clone(), context.queue.clone());
    let integrator = GpuIntegrator::new(&context.device);
    let gravity = Vector::new(0.0, -9.81, 0.0);
    let parameters = IntegrationParameters::default();

    for count in [1_000, 10_000, 100_000] {
        let mut bodies = RigidBodySet::new();
        for i in 0..count {
            let position = Vector::new((i % 100) as f32, 0.0, (i / 100) as f32) * 3.0;
            let _ = bodies.insert(
                RigidBodyBuilder::dynamic()
                    .translation(position)
                    .additional_mass(1.0)
                    .can_sleep(false),
            );
        }

        let mut buffer = manager.create_rigid_body_buffer(count);
        manager.upload_rigid_bodies(&bodies, &mut buffer);
        let start = Instant::now();
        for _ in 0..STEPS {
            integrator.integrate(
                &context.device,
                &context.queue,
                &buffer,
                parameters.dt,
                [gravity.x, gravity.y, gravity.z],
                false,
            );
        }
        let _ = context.device.poll(wgpu::Maintain::Wait);
        let gpu = start.elapsed().as_secs_f64() * 1000.0 / STEPS as f64;

        let mut pipeline = PhysicsPipeline::new();
        let mut islands = IslandManager::new();
        let mut broad_phase = DefaultBroadPhase::new();
        let mut narrow_phase = NarrowPhase::new();
        let mut colliders = ColliderSet::new();
        let mut impulse_joints = ImpulseJointSet::new();
        let mut multibody_joints = MultibodyJointSet::new();
        let mut ccd = CCDSolver::new();
        let start = Instant::now();
        for _ in 0..STEPS {
            pipeline.step(
                gravity,
                &parameters,
                &mut islands,
                &mut broad_phase,
                &mut narrow_phase,
                &mut bodies,
                &mut colliders,
                &mut impulse_joints,
                &mut multibody_joints,
                &mut ccd,
                &(),
                &(),
            );
        }
        let cpu = start.elapsed().as_secs_f64() * 1000.0 / STEPS as f64;

        println!("{count:>7} bodies: GPU {gpu:.3} ms, CPU {cpu:.3} ms per step");
    }
}
