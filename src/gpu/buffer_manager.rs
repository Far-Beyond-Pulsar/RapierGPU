//! GPU buffers holding the rigid bodies, and the transfers to and from them.

use crate::dynamics::{LockedAxes, RigidBody, RigidBodySet, RigidBodyType};
use bytemuck::{Pod, Zeroable};
use std::sync::Arc;

/// A vector padded to 16 bytes. In 2D, `z` is 0 for linear values and the angle for
/// angular ones.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GpuVector3 {
    /// First component.
    pub x: f32,
    /// Second component.
    pub y: f32,
    /// Third component.
    pub z: f32,
    /// Padding.
    pub _padding: f32,
}

/// A rotation: a quaternion `[x, y, z, w]` in 3D, `[angle, 0, 0, 0]` in 2D.
pub type GpuRotation = [f32; 4];

/// The properties of a body that integration reads and never writes.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GpuBodyConstants {
    /// Local center of mass; `w` is 1 if the body moves, 0 if it must not be touched.
    pub local_com: [f32; 4],
    /// Rotation from the principal inertia axes to the body axes.
    pub principal_frame: [f32; 4],
    /// Principal inverse inertia; `w` holds the locked world rotation axes as bits.
    pub inv_inertia: [f32; 4],
    /// Inverse mass per world axis (0 on locked axes); `w` is the gravity scale.
    pub mass: [f32; 4],
    /// Linear and angular damping.
    pub damping: [f32; 4],
}

/// Rigid body data as a structure of arrays.
pub struct RigidBodyGpuBuffer {
    /// Body translations.
    pub positions_buffer: wgpu::Buffer,
    /// Body rotations.
    pub rotations_buffer: wgpu::Buffer,
    /// Linear velocities of the centers of mass.
    pub lin_velocities_buffer: wgpu::Buffer,
    /// Angular velocities.
    pub ang_velocities_buffer: wgpu::Buffer,
    /// External forces (gravity excluded).
    pub forces_buffer: wgpu::Buffer,
    /// External torques.
    pub torques_buffer: wgpu::Buffer,
    /// [`GpuBodyConstants`] per body.
    pub constants_buffer: wgpu::Buffer,
    /// Number of bodies in use.
    pub body_count: usize,
    /// Number of bodies there is room for.
    pub capacity: usize,
}

const STRIDES: [usize; 7] = [16, 16, 16, 16, 16, 16, size_of::<GpuBodyConstants>()];

impl RigidBodyGpuBuffer {
    pub(crate) fn buffers(&self) -> [&wgpu::Buffer; 7] {
        [
            &self.positions_buffer,
            &self.rotations_buffer,
            &self.lin_velocities_buffer,
            &self.ang_velocities_buffer,
            &self.forces_buffer,
            &self.torques_buffer,
            &self.constants_buffer,
        ]
    }
}

/// The four arrays integration writes, as read back from the GPU.
#[derive(Default)]
pub struct GpuFullState {
    /// Body translations.
    pub positions: Vec<GpuVector3>,
    /// Body rotations.
    pub rotations: Vec<GpuRotation>,
    /// Linear velocities.
    pub lin_velocities: Vec<GpuVector3>,
    /// Angular velocities.
    pub ang_velocities: Vec<GpuVector3>,
}

/// One body in the layout of the buffers, in the order of `RigidBodyGpuBuffer::buffers`.
struct BodyData {
    state: [[f32; 4]; 6],
    constants: GpuBodyConstants,
}

fn body_data(body: &RigidBody) -> BodyData {
    let pose = body.position();
    let mprops = &body.mass_properties().local_mprops;
    let dynamic = body.body_type() == RigidBodyType::Dynamic;
    let moves = body.is_enabled()
        && !body.is_sleeping()
        && matches!(
            body.body_type(),
            RigidBodyType::Dynamic | RigidBodyType::KinematicVelocityBased
        );
    let locked = body.locked_axes();
    let inv_mass = |axis: LockedAxes| {
        if dynamic && !locked.contains(axis) {
            mprops.inv_mass
        } else {
            0.0
        }
    };
    let locked_bit = |axis: LockedAxes, bit: u32| {
        if !dynamic || locked.contains(axis) {
            bit
        } else {
            0
        }
    };

    let t = pose.translation;
    let v = body.linvel();
    let f = body.user_force();
    let com = mprops.local_com;

    #[cfg(feature = "dim3")]
    {
        let r = pose.rotation;
        let w = body.angvel();
        let torque = body.user_torque();
        let q = mprops.principal_inertia_local_frame;
        let i = mprops.inv_principal_inertia;
        let locks = locked_bit(LockedAxes::ROTATION_LOCKED_X, 1)
            | locked_bit(LockedAxes::ROTATION_LOCKED_Y, 2)
            | locked_bit(LockedAxes::ROTATION_LOCKED_Z, 4);
        BodyData {
            state: [
                [t.x, t.y, t.z, 0.0],
                [r.x, r.y, r.z, r.w],
                [v.x, v.y, v.z, 0.0],
                [w.x, w.y, w.z, 0.0],
                [f.x, f.y, f.z, 0.0],
                [torque.x, torque.y, torque.z, 0.0],
            ],
            constants: GpuBodyConstants {
                local_com: [com.x, com.y, com.z, moves as u32 as f32],
                principal_frame: [q.x, q.y, q.z, q.w],
                inv_inertia: [i.x, i.y, i.z, locks as f32],
                mass: [
                    inv_mass(LockedAxes::TRANSLATION_LOCKED_X),
                    inv_mass(LockedAxes::TRANSLATION_LOCKED_Y),
                    inv_mass(LockedAxes::TRANSLATION_LOCKED_Z),
                    body.gravity_scale(),
                ],
                damping: [body.linear_damping(), body.angular_damping(), 0.0, 0.0],
            },
        }
    }
    #[cfg(feature = "dim2")]
    {
        let locks = locked_bit(LockedAxes::ROTATION_LOCKED_Z, 4);
        BodyData {
            state: [
                [t.x, t.y, 0.0, 0.0],
                [pose.rotation.angle(), 0.0, 0.0, 0.0],
                [v.x, v.y, 0.0, 0.0],
                [0.0, 0.0, body.angvel(), 0.0],
                [f.x, f.y, 0.0, 0.0],
                [0.0, 0.0, body.user_torque(), 0.0],
            ],
            constants: GpuBodyConstants {
                local_com: [com.x, com.y, 0.0, moves as u32 as f32],
                principal_frame: [0.0, 0.0, 0.0, 1.0],
                inv_inertia: [0.0, 0.0, mprops.inv_principal_inertia, locks as f32],
                mass: [
                    inv_mass(LockedAxes::TRANSLATION_LOCKED_X),
                    inv_mass(LockedAxes::TRANSLATION_LOCKED_Y),
                    0.0,
                    body.gravity_scale(),
                ],
                damping: [body.linear_damping(), body.angular_damping(), 0.0, 0.0],
            },
        }
    }
}

/// Creates the buffers and moves body data between the CPU and the GPU.
pub struct BufferManager {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
}

impl BufferManager {
    /// Creates a new buffer manager.
    pub fn new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Self {
        Self { device, queue }
    }

    /// Creates GPU buffers with room for `capacity` bodies.
    pub fn create_rigid_body_buffer(&self, capacity: usize) -> RigidBodyGpuBuffer {
        let capacity = capacity.max(1);
        let create = |label: &str, stride: usize| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (stride * capacity) as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };

        RigidBodyGpuBuffer {
            positions_buffer: create("RigidBody positions", STRIDES[0]),
            rotations_buffer: create("RigidBody rotations", STRIDES[1]),
            lin_velocities_buffer: create("RigidBody linear velocities", STRIDES[2]),
            ang_velocities_buffer: create("RigidBody angular velocities", STRIDES[3]),
            forces_buffer: create("RigidBody forces", STRIDES[4]),
            torques_buffer: create("RigidBody torques", STRIDES[5]),
            constants_buffer: create("RigidBody constants", STRIDES[6]),
            body_count: 0,
            capacity,
        }
    }

    /// Uploads all bodies, in the iteration order of the set. Bodies beyond the
    /// capacity are left out.
    ///
    /// Mass properties are read as the body holds them: call
    /// `RigidBody::recompute_mass_properties_from_colliders` if the set was never stepped.
    pub fn upload_rigid_bodies(&self, bodies: &RigidBodySet, gpu_buffer: &mut RigidBodyGpuBuffer) {
        if bodies.len() > gpu_buffer.capacity {
            log::warn!(
                "Body count ({}) exceeds GPU buffer capacity ({}). Truncating.",
                bodies.len(),
                gpu_buffer.capacity
            );
        }
        gpu_buffer.body_count = bodies.len().min(gpu_buffer.capacity);

        let data: Vec<_> = bodies
            .iter()
            .take(gpu_buffer.body_count)
            .map(|(_, body)| body_data(body))
            .collect();
        if data.is_empty() {
            return;
        }

        let buffers = gpu_buffer.buffers();
        for (array, buffer) in buffers[..6].iter().enumerate() {
            let values: Vec<[f32; 4]> = data.iter().map(|b| b.state[array]).collect();
            self.queue
                .write_buffer(buffer, 0, bytemuck::cast_slice(&values));
        }
        let constants: Vec<_> = data.iter().map(|b| b.constants).collect();
        self.queue
            .write_buffer(buffers[6], 0, bytemuck::cast_slice(&constants));
    }

    /// Uploads one body into the given slot.
    pub(crate) fn upload_body(&self, index: usize, body: &RigidBody, gpu_buffer: &RigidBodyGpuBuffer) {
        let data = body_data(body);
        let buffers = gpu_buffer.buffers();
        for (array, buffer) in buffers[..6].iter().enumerate() {
            self.queue.write_buffer(
                buffer,
                (index * STRIDES[array]) as u64,
                bytemuck::bytes_of(&data.state[array]),
            );
        }
        self.queue.write_buffer(
            buffers[6],
            (index * STRIDES[6]) as u64,
            bytemuck::bytes_of(&data.constants),
        );
    }

    /// Copies the first `count` bodies of one set of buffers into another.
    pub(crate) fn copy_bodies(&self, from: &RigidBodyGpuBuffer, to: &RigidBodyGpuBuffer, count: usize) {
        if count == 0 {
            return;
        }
        let mut encoder = self.device.create_command_encoder(&Default::default());
        for ((from, to), stride) in from.buffers().iter().zip(to.buffers()).zip(STRIDES) {
            encoder.copy_buffer_to_buffer(from, 0, to, 0, (count * stride) as u64);
        }
        let _ = self.queue.submit(Some(encoder.finish()));
    }

    /// Moves the body in slot `from` to slot `to`, keeping the state held on the GPU.
    pub(crate) fn move_body(&self, from: usize, to: usize, gpu_buffer: &RigidBodyGpuBuffer) {
        if from == to {
            return;
        }
        // A buffer cannot be copied onto itself: go through a temporary one.
        let temporary = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("RigidBody move"),
            size: STRIDES[6] as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        for (buffer, stride) in gpu_buffer.buffers().iter().zip(STRIDES) {
            let mut encoder = self.device.create_command_encoder(&Default::default());
            let size = stride as u64;
            encoder.copy_buffer_to_buffer(buffer, from as u64 * size, &temporary, 0, size);
            encoder.copy_buffer_to_buffer(&temporary, 0, buffer, to as u64 * size, size);
            let _ = self.queue.submit(Some(encoder.finish()));
        }
    }

    fn read<T: Pod>(&self, buffer: &wgpu::Buffer, count: usize) -> Vec<T> {
        if count == 0 {
            return Vec::new();
        }
        let size = (count * size_of::<T>()) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("RigidBody readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, size);
        let _ = self.queue.submit(Some(encoder.finish()));
        staging.slice(..).map_async(wgpu::MapMode::Read, |result| {
            result.expect("Failed to map the readback buffer");
        });
        let _ = self.device.poll(wgpu::Maintain::Wait);
        let values = bytemuck::cast_slice(&staging.slice(..).get_mapped_range()).to_vec();
        staging.unmap();
        values
    }

    /// Reads back positions and linear velocities.
    pub fn download_rigid_bodies(
        &self,
        gpu_buffer: &RigidBodyGpuBuffer,
    ) -> (Vec<GpuVector3>, Vec<GpuVector3>) {
        let n = gpu_buffer.body_count;
        (
            self.read(&gpu_buffer.positions_buffer, n),
            self.read(&gpu_buffer.lin_velocities_buffer, n),
        )
    }

    /// Reads back positions, rotations and both velocities.
    pub fn download_full_state(&self, gpu_buffer: &RigidBodyGpuBuffer) -> GpuFullState {
        let n = gpu_buffer.body_count;
        GpuFullState {
            positions: self.read(&gpu_buffer.positions_buffer, n),
            rotations: self.read(&gpu_buffer.rotations_buffer, n),
            lin_velocities: self.read(&gpu_buffer.lin_velocities_buffer, n),
            ang_velocities: self.read(&gpu_buffer.ang_velocities_buffer, n),
        }
    }
}
