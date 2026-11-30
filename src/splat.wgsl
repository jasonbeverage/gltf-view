// Gaussian splats (KHR_gaussian_splatting): one instanced quad per Gaussian,
// drawn back to front through a CPU-sorted index buffer.

const PI: f32 = 3.14159265;
/// Quad half-size in standard deviations.
const EXTENT: f32 = 3.0;
/// Leaf transmission: how much light from behind a splat reaches the viewer side.
const TRANSMISSION: f32 = 0.3;

struct Camera {
    view_proj: mat4x4f,
    eye: vec4f,
    key_dir: vec4f,   // xyz towards light, w intensity
    fill_dir: vec4f,
    params: vec4f,    // x exposure, y environment intensity
    sky: vec4f,
    ground: vec4f,
}
@group(0) @binding(0) var<uniform> cam: Camera;

struct SplatDraw {
    model_view: mat4x4f,
    proj: mat4x4f,
    model: mat4x4f,
    screen: vec4f,    // viewport width, height, focal length in pixels (x, y)
    flags: vec4u,     // x: 1 = lit with normals and AO
}
struct Splat {
    pos: vec3f,
    opacity: f32,
    cov_a: vec3f,     // covariance xx, xy, xz
    ao: f32,
    cov_b: vec3f,     // covariance yy, yz, zz
    pad0: f32,
    color: vec3f,     // linear RGB
    pad1: f32,
    normal: vec3f,
    pad2: f32,
}
@group(1) @binding(0) var<uniform> draw: SplatDraw;
@group(1) @binding(1) var<storage, read> splats: array<Splat>;
@group(1) @binding(2) var<storage, read> order: array<u32>;

struct VOut {
    @builtin(position) clip: vec4f,
    @location(0) q: vec2f,
    @location(1) color: vec4f,
}

// Khronos PBR Neutral tone mapper (same as the mesh shader).
fn tonemap(c_in: vec3f) -> vec3f {
    let start = 0.76;
    let desat = 0.15;
    let x = min(c_in.r, min(c_in.g, c_in.b));
    let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
    var c = c_in - offset;
    let peak = max(c.r, max(c.g, c.b));
    if peak < start {
        return c;
    }
    let d = 1.0 - start;
    let new_peak = 1.0 - d * d / (peak + d - start);
    c *= new_peak / peak;
    let g = 1.0 - 1.0 / (desat * (peak - new_peak) + 1.0);
    return mix(c, vec3f(new_peak), g);
}

fn wrap_light(n: vec3f, l: vec4f) -> f32 {
    let ndl = dot(n, l.xyz);
    return (max(ndl, 0.0) + TRANSMISSION * max(-ndl, 0.0)) * l.w / PI;
}

@vertex
fn vs_splat(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VOut {
    var o: VOut;
    // Outside the clip volume: the quad is discarded.
    o.clip = vec4f(0.0, 0.0, 2.0, 1.0);
    o.q = vec2f(0.0);
    o.color = vec4f(0.0);

    let s = splats[order[iid]];
    let view = draw.model_view * vec4f(s.pos, 1.0);
    let clip = draw.proj * view;
    // Behind the eye or in front of the near plane (reverse Z).
    if clip.w <= 0.0 || clip.z > clip.w {
        return o;
    }

    // Project the 3D covariance to a 2D screen-space covariance (EWA splatting).
    let w = mat3x3f(draw.model_view[0].xyz, draw.model_view[1].xyz, draw.model_view[2].xyz);
    let cov = mat3x3f(
        vec3f(s.cov_a.x, s.cov_a.y, s.cov_a.z),
        vec3f(s.cov_a.y, s.cov_b.x, s.cov_b.y),
        vec3f(s.cov_a.z, s.cov_b.y, s.cov_b.z),
    );
    let cov_view = w * cov * transpose(w);
    let f = draw.screen.zw;
    let z = view.z; // negative in front of the camera
    let j0 = vec3f(f.x / -z, 0.0, f.x * view.x / (z * z));
    let j1 = vec3f(0.0, f.y / -z, f.y * view.y / (z * z));
    // 0.3 px low-pass so tiny splats still cover a pixel.
    let a = dot(j0, cov_view * j0) + 0.3;
    let b = dot(j0, cov_view * j1);
    let d = dot(j1, cov_view * j1) + 0.3;

    let mid = 0.5 * (a + d);
    let radius = sqrt(max(mid * mid - (a * d - b * b), 0.0));
    let l1 = mid + radius;
    let l2 = max(mid - radius, 0.05);
    var v1 = vec2f(b, l1 - a);
    if dot(v1, v1) < 1e-12 {
        v1 = select(vec2f(0.0, 1.0), vec2f(1.0, 0.0), a >= d);
    }
    v1 = normalize(v1);
    let v2 = vec2f(-v1.y, v1.x);
    let r1 = min(sqrt(l1), 1024.0);
    let r2 = min(sqrt(l2), 1024.0);

    let ndc = clip.xy / clip.w;
    let reach = EXTENT * r1 * 2.0 / draw.screen.xy;
    if any(abs(ndc) > vec2f(1.0) + reach) {
        return o;
    }

    let corner = vec2f(f32(vid & 1u), f32(vid >> 1u)) * 2.0 - 1.0;
    let q = corner * EXTENT;
    let offset_px = v1 * (r1 * q.x) + v2 * (r2 * q.y);
    o.clip = vec4f(clip.xy + offset_px * 2.0 / draw.screen.xy * clip.w, clip.zw);
    o.q = q;

    var color = s.color;
    if draw.flags.x == 1u {
        let n = normalize((draw.model * vec4f(s.normal, 0.0)).xyz);
        let hemi = mix(cam.ground.rgb, cam.sky.rgb, 0.5 + 0.5 * n.y);
        let light = s.ao * hemi * cam.params.y + vec3f(wrap_light(n, cam.key_dir) + wrap_light(n, cam.fill_dir));
        color = tonemap(s.color * light * cam.params.x);
    }
    o.color = vec4f(color, s.opacity);
    return o;
}

@fragment
fn fs_splat(in: VOut) -> @location(0) vec4f {
    let alpha = in.color.a * exp(-0.5 * dot(in.q, in.q));
    if alpha < 1.0 / 255.0 {
        discard;
    }
    return vec4f(in.color.rgb, alpha);
}
