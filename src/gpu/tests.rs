//! Parity with the physics pipeline, on a software adapter so no graphics card is needed.

use super::{BufferManager, GpuContext, GpuIntegrator, GpuResidentState};
use crate::math::Vector;
use crate::prelude::*;

const DT: f32 = 1.0 / 60.0;

fn software_context() -> Option<GpuContext> {
    // DX12 has WARP and Vulkan may have llvmpipe or SwiftShader; all run on the CPU.
    [wgpu::Backends::DX12, wgpu::Backends::VULKAN]
        .into_iter()
        .find_map(|backends| {
            pollster::block_on(GpuContext::with_adapter_options(backends, true)).ok()
        })
}

macro_rules! software_or_skip {
    () => {
        match software_context() {
            Some(context) => context,
            None => {
                std::eprintln!("skipped: no software adapter");
                return;
            }
        }
    };
}

fn vector(x: f32, y: f32) -> Vector {
    let mut v = Vector::ZERO;
    v.x = x;
    v.y = y;
    v
}

fn gravity() -> [f32; 3] {
    [0.0, -9.81, 0.0]
}

/// Bodies far apart, with everything integration reads set to something non-trivial.
fn scene() -> (RigidBodySet, ColliderSet) {
    let mut bodies = RigidBodySet::new();
    let mut colliders = ColliderSet::new();

    for i in 0..12 {
        let x = i as f32 * 50.0;
        let builder = match i {
            0 => RigidBodyBuilder::fixed(),
            1 => RigidBodyBuilder::kinematic_velocity_based(),
            _ => RigidBodyBuilder::dynamic(),
        };
        let mut builder = builder
            .translation(vector(x, 10.0))
            .linvel(vector(1.0, -2.0))
            .can_sleep(false);
        if i == 3 {
            builder = builder.linear_damping(0.7).angular_damping(1.3);
        }
        if i == 4 {
            builder = builder.gravity_scale(0.25);
        }
        if i == 5 {
            builder = builder.locked_axes(LockedAxes::TRANSLATION_LOCKED_Y);
        }
        if i == 6 {
            builder = builder.lock_rotations();
        }
        #[cfg(feature = "dim3")]
        {
            builder = builder
                .rotation(Vector::new(0.3, -0.5, 0.2 * i as f32))
                .angvel(Vector::new(0.4, 1.1, -0.7));
            if i == 7 {
                builder = builder.locked_axes(LockedAxes::ROTATION_LOCKED_X);
            }
        }
        #[cfg(feature = "dim2")]
        {
            builder = builder.rotation(0.2 * i as f32).angvel(1.1);
        }
        let handle = bodies.insert(builder);

        // Uneven box away from the body origin: a center of mass and inertia frame.
        #[cfg(feature = "dim3")]
        let collider = ColliderBuilder::cuboid(0.5, 0.2, 0.1).translation(Vector::new(0.3, 0.1, 0.2));
        #[cfg(feature = "dim2")]
        let collider = ColliderBuilder::cuboid(0.5, 0.2).translation(vector(0.3, 0.1));
        let _ = colliders.insert_with_parent(collider, handle, &mut bodies);

        let body = &mut bodies[handle];
        if i >= 2 {
            body.add_force(vector(0.2, 0.5), true);
            #[cfg(feature = "dim3")]
            body.add_torque(Vector::new(0.01, -0.02, 0.03), true);
            #[cfg(feature = "dim2")]
            body.add_torque(0.03, true);
        }
        body.recompute_mass_properties_from_colliders(&colliders);
    }

    (bodies, colliders)
}

fn step_cpu(bodies: &mut RigidBodySet, colliders: &mut ColliderSet, steps: usize) {
    let mut pipeline = PhysicsPipeline::new();
    let parameters = IntegrationParameters {
        dt: DT,
        num_solver_iterations: 1,
        ..Default::default()
    };
    let mut islands = IslandManager::new();
    let mut broad_phase = DefaultBroadPhase::new();
    let mut narrow_phase = NarrowPhase::new();
    let mut impulse_joints = ImpulseJointSet::new();
    let mut multibody_joints = MultibodyJointSet::new();
    let mut ccd = CCDSolver::new();
    let [x, y, _] = gravity();

    for _ in 0..steps {
        pipeline.step(
            vector(x, y),
            &parameters,
            &mut islands,
            &mut broad_phase,
            &mut narrow_phase,
            bodies,
            colliders,
            &mut impulse_joints,
            &mut multibody_joints,
            &mut ccd,
            &(),
            &(),
        );
    }
}

#[test]
fn integration_matches_the_pipeline() {
    let context = software_or_skip!();
    let (mut bodies, mut colliders) = scene();

    let manager = BufferManager::new(context.device.clone(), context.queue.clone());
    let mut buffer = manager.create_rigid_body_buffer(bodies.len());
    manager.upload_rigid_bodies(&bodies, &mut buffer);
    let integrator = GpuIntegrator::new(&context.device);
    for _ in 0..30 {
        integrator.integrate(&context.device, &context.queue, &buffer, DT, gravity(), false);
    }
    let gpu = manager.download_full_state(&buffer);

    step_cpu(&mut bodies, &mut colliders, 30);

    let close = |a: f32, b: f32, what: &str, i: usize| {
        assert!((a - b).abs() < 2.0e-3, "body {i} {what}: cpu {a}, gpu {b}");
    };
    for (i, (_, body)) in bodies.iter().enumerate() {
        let t = body.translation();
        close(t.x, gpu.positions[i].x, "x", i);
        close(t.y, gpu.positions[i].y, "y", i);
        close(body.linvel().x, gpu.lin_velocities[i].x, "vx", i);
        close(body.linvel().y, gpu.lin_velocities[i].y, "vy", i);
        #[cfg(feature = "dim3")]
        {
            close(t.z, gpu.positions[i].z, "z", i);
            let w = body.angvel();
            close(w.x, gpu.ang_velocities[i].x, "wx", i);
            close(w.y, gpu.ang_velocities[i].y, "wy", i);
            close(w.z, gpu.ang_velocities[i].z, "wz", i);
            let q = body.rotation();
            let g = gpu.rotations[i];
            let dot = q.x * g[0] + q.y * g[1] + q.z * g[2] + q.w * g[3];
            close(dot.abs(), 1.0, "rotation", i);
        }
        #[cfg(feature = "dim2")]
        {
            close(body.angvel(), gpu.ang_velocities[i].z, "w", i);
            let angle = gpu.rotations[i][0];
            close(body.rotation().angle().sin(), angle.sin(), "sin", i);
            close(body.rotation().angle().cos(), angle.cos(), "cos", i);
        }
    }
    assert!((bodies.iter().nth(2).unwrap().1.translation().y - 10.0).abs() > 0.5);
}

#[test]
fn resident_bodies_keep_their_gpu_state() {
    let context = software_or_skip!();
    let mut bodies = RigidBodySet::new();
    let handles: std::vec::Vec<_> = (0..3)
        .map(|i| {
            bodies.insert(
                RigidBodyBuilder::dynamic()
                    .translation(vector(i as f32, 0.0))
                    .linvel(vector(0.0, 1.0 + i as f32))
                    .additional_mass(1.0),
            )
        })
        .collect();

    // Room for one, so the buffers grow twice.
    let mut state = GpuResidentState::new(context.device.clone(), context.queue.clone(), 1);
    let integrator = GpuIntegrator::new(&context.device);
    let step = |state: &GpuResidentState| {
        integrator.integrate(
            &context.device,
            &context.queue,
            state.gpu_buffer(),
            DT,
            [0.0; 3],
            false,
        )
    };

    state.mark_added(handles[0]);
    state.sync_to_gpu(&bodies);
    step(&state);
    state.mark_added(handles[1]);
    state.mark_added(handles[2]);
    state.sync_to_gpu(&bodies);
    step(&state);

    // The last body moves into the freed slot with the state the GPU computed.
    state.mark_removed(handles[0]);
    state.sync_to_gpu(&bodies);
    step(&state);

    assert_eq!(state.body_count(), 2);
    let (positions, _) = state.readback_for_rendering();
    for (i, steps) in [(1, 2.0), (2, 2.0)] {
        let index = state.index_of(handles[i]).unwrap();
        let expected = (1.0 + i as f32) * DT * steps;
        assert!(
            (positions[index].y - expected).abs() < 1.0e-5,
            "body {i}: {} instead of {expected}",
            positions[index].y
        );
    }
}
