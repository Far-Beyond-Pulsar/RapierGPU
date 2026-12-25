// Symplectic Euler for rigid bodies without contacts, in the order of the CPU solver:
// velocities from external forces, pose from the velocities (about the center of mass,
// linearized rotation), then damping of the velocities.

struct Params {
    gravity: vec3<f32>,
    dt: f32,
    body_count: u32,
    dim: u32,
    clear_forces: u32,
    _padding: u32,
}

struct Constants {
    // Local center of mass; w is 1 if the body moves.
    local_com: vec4<f32>,
    principal_frame: vec4<f32>,
    // Principal inverse inertia; w: locked world rotation axes as bits.
    inv_inertia: vec4<f32>,
    // Inverse mass per world axis; w: gravity scale.
    mass: vec4<f32>,
    damping: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> positions: array<vec4<f32>>;
// Quaternions in 3D; the angle in x in 2D.
@group(0) @binding(2) var<storage, read_write> rotations: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> lin_velocities: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> ang_velocities: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> forces: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> torques: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> constants: array<Constants>;

fn quat_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz),
        a.w * b.w - dot(a.xyz, b.xyz),
    );
}

fn rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let uv = cross(q.xyz, v);
    return v + (uv * q.w + cross(q.xyz, uv)) * 2.0;
}

fn inverse_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return rotate(vec4<f32>(-q.xyz, q.w), v);
}

fn pose_rotate(r: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    if (params.dim == 2u) {
        let c = cos(r.x);
        let s = sin(r.x);
        return vec3<f32>(c * v.x - s * v.y, s * v.x + c * v.y, 0.0);
    }
    return rotate(r, v);
}

fn angular_acceleration(c: Constants, r: vec4<f32>, torque: vec3<f32>) -> vec3<f32> {
    let locks = u32(c.inv_inertia.w);
    let free_axes = vec3<f32>(
        f32((locks & 1u) == 0u),
        f32((locks & 2u) == 0u),
        f32((locks & 4u) == 0u),
    );
    if (params.dim == 2u) {
        return vec3<f32>(0.0, 0.0, torque.z * c.inv_inertia.z * free_axes.z);
    }
    let frame = quat_mul(r, c.principal_frame);
    let principal = inverse_rotate(frame, torque * free_axes) * c.inv_inertia.xyz;
    return rotate(frame, principal) * free_axes;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= params.body_count) {
        return;
    }
    let c = constants[i];
    if (c.local_com.w == 0.0) {
        return;
    }

    var rotation = rotations[i];
    let gravity = params.gravity * c.mass.w * vec3<f32>(c.mass.xyz > vec3<f32>(0.0));
    var linvel = lin_velocities[i].xyz + (forces[i].xyz * c.mass.xyz + gravity) * params.dt;
    var angvel = ang_velocities[i].xyz
        + angular_acceleration(c, rotation, torques[i].xyz) * params.dt;

    let com = positions[i].xyz + pose_rotate(rotation, c.local_com.xyz) + linvel * params.dt;
    if (params.dim == 2u) {
        rotation.x += atan(angvel.z * params.dt);
    } else {
        let spin = vec4<f32>(angvel * (params.dt * 0.5), 0.0);
        rotation = normalize(rotation + quat_mul(spin, rotation));
    }
    positions[i] = vec4<f32>(com - pose_rotate(rotation, c.local_com.xyz), 0.0);
    rotations[i] = rotation;

    linvel = linvel * (1.0 / (1.0 + params.dt * c.damping.x));
    angvel = angvel * (1.0 / (1.0 + params.dt * c.damping.y));
    lin_velocities[i] = vec4<f32>(linvel, 0.0);
    ang_velocities[i] = vec4<f32>(angvel, 0.0);

    if (params.clear_forces != 0u) {
        forces[i] = vec4<f32>(0.0);
        torques[i] = vec4<f32>(0.0);
    }
}
