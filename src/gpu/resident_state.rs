//! Rigid bodies kept on the GPU, with only the changed ones uploaded.

use super::buffer_manager::{BufferManager, GpuVector3, RigidBodyGpuBuffer};
use crate::dynamics::{RigidBodyHandle, RigidBodySet};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Rigid body state that lives on the GPU.
///
/// The GPU state is the current one: a body is overwritten from the CPU only when it
/// was added or marked as modified.
pub struct GpuResidentState {
    buffer_manager: BufferManager,
    gpu_buffer: RigidBodyGpuBuffer,
    handle_to_index: HashMap<RigidBodyHandle, usize>,
    /// The handle in every slot.
    slots: Vec<RigidBodyHandle>,
    added: Vec<RigidBodyHandle>,
    modified: HashSet<RigidBodyHandle>,
    removed: Vec<RigidBodyHandle>,
}

impl GpuResidentState {
    /// Creates an empty state.
    pub fn new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>, initial_capacity: usize) -> Self {
        let buffer_manager = BufferManager::new(device, queue);
        let gpu_buffer = buffer_manager.create_rigid_body_buffer(initial_capacity);
        Self {
            buffer_manager,
            gpu_buffer,
            handle_to_index: HashMap::new(),
            slots: Vec::new(),
            added: Vec::new(),
            modified: HashSet::new(),
            removed: Vec::new(),
        }
    }

    /// Marks a body as added: it is uploaded on the next sync.
    pub fn mark_added(&mut self, handle: RigidBodyHandle) {
        self.added.push(handle);
    }

    /// Marks a body as changed on the CPU: it is uploaded again on the next sync.
    pub fn mark_modified(&mut self, handle: RigidBodyHandle) {
        let _ = self.modified.insert(handle);
    }

    /// Marks a body as removed: its slot is freed on the next sync.
    pub fn mark_removed(&mut self, handle: RigidBodyHandle) {
        self.added.retain(|h| *h != handle);
        let _ = self.modified.remove(&handle);
        self.removed.push(handle);
    }

    /// Applies the marked changes to the GPU buffers.
    pub fn sync_to_gpu(&mut self, bodies: &RigidBodySet) {
        for handle in std::mem::take(&mut self.removed) {
            if let Some(index) = self.handle_to_index.remove(&handle) {
                // The last body takes the freed slot.
                let last = self.slots.len() - 1;
                self.buffer_manager.move_body(last, index, &self.gpu_buffer);
                let _ = self.slots.swap_remove(index);
                if let Some(moved) = self.slots.get(index) {
                    let _ = self.handle_to_index.insert(*moved, index);
                }
            }
        }

        for handle in std::mem::take(&mut self.added) {
            if bodies.get(handle).is_none() || self.handle_to_index.contains_key(&handle) {
                continue;
            }
            if self.slots.len() >= self.gpu_buffer.capacity {
                self.grow();
            }
            let _ = self.handle_to_index.insert(handle, self.slots.len());
            self.slots.push(handle);
            let _ = self.modified.insert(handle);
        }

        for handle in self.modified.drain() {
            if let (Some(index), Some(body)) =
                (self.handle_to_index.get(&handle), bodies.get(handle))
            {
                self.buffer_manager
                    .upload_body(*index, body, &self.gpu_buffer);
            }
        }
        self.gpu_buffer.body_count = self.slots.len();
    }

    fn grow(&mut self) {
        let bigger = self
            .buffer_manager
            .create_rigid_body_buffer(self.gpu_buffer.capacity * 2);
        self.buffer_manager
            .copy_bodies(&self.gpu_buffer, &bigger, self.slots.len());
        self.gpu_buffer = bigger;
    }

    /// The slot of a body in the buffers, once synced.
    pub fn index_of(&self, handle: RigidBodyHandle) -> Option<usize> {
        self.handle_to_index.get(&handle).copied()
    }

    /// Reads back positions and linear velocities, by slot.
    pub fn readback_for_rendering(&self) -> (Vec<GpuVector3>, Vec<GpuVector3>) {
        self.buffer_manager.download_rigid_bodies(&self.gpu_buffer)
    }

    /// The buffers, for [`super::GpuIntegrator::integrate`].
    pub fn gpu_buffer(&self) -> &RigidBodyGpuBuffer {
        &self.gpu_buffer
    }

    /// Number of bodies on the GPU.
    pub fn body_count(&self) -> usize {
        self.slots.len()
    }
}
