//! Tiled BF16-weight GEMM: 64 rows x 64 tokens per workgroup.

/// Tiled prefill GEMM: 64 tokens x 64 weight rows x 16 K per workgroup.
///
/// The generic prefill kernel dispatches one workgroup per (weight row, token).
/// It has excellent token parallelism, but each workgroup reads the row's
/// weights itself; the reads only stay cheap while they hit L2. Here a 16x16
/// workgroup owns four token rows and four output columns, and a full K tile
/// of weights is copied to shared memory once. Weight rows in the checkpoint
/// are [rows, K], so the copy transposes into shared [K, 64] for vec4 reads.
///
/// Any `rows >= 1` and `K % 16 == 0` are supported; the row tail is guarded in
/// the epilogue instead of restricting the dispatch to whole 64-row tiles.
pub const GEMM_BF16_64X64: &str = r#"
struct Params { rows: u32, k: u32, n_tok: u32, kg: u32, }  // kg = K / 8
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;  // [rows, kg], 8 bf16 each
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;  // [T, K / 4]
@group(0) @binding(3) var<storage, read> b: array<f32>;        // [rows]
@group(0) @binding(4) var<storage, read_write> y: array<f32>;  // [T, rows]

var<workgroup> sa: array<vec4<f32>, 320>;  // [64 tokens, 5 vec4], one pad
var<workgroup> sb: array<f32, 1088>;       // [16 K, 68 N], four pads

fn bf_lo(u: u32) -> f32 { return bitcast<f32>((u & 0xFFFFu) << 16u); }
fn bf_hi(u: u32) -> f32 { return bitcast<f32>(u & 0xFFFF0000u); }

@compute @workgroup_size(16, 16)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let n0 = wg.x * 64u;
    let tok0 = wg.y * 64u;
    let tid = li;
    let ktiles = p.k / 16u;
    let k4 = p.k / 4u;
    var c0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0);

    for (var kt = 0u; kt < ktiles; kt = kt + 1u) {
        if (tid < 128u) {
            let nloc = tid / 2u;
            let kv = tid % 2u;
            let grow = n0 + nloc;
            var wv = vec4<u32>(0u);
            if (grow < p.rows) {
                wv = w[grow * p.kg + kt * 2u + kv];
            }
            let base = kv * 8u;
            sb[(base + 0u) * 68u + nloc] = bf_lo(wv.x);
            sb[(base + 1u) * 68u + nloc] = bf_hi(wv.x);
            sb[(base + 2u) * 68u + nloc] = bf_lo(wv.y);
            sb[(base + 3u) * 68u + nloc] = bf_hi(wv.y);
            sb[(base + 4u) * 68u + nloc] = bf_lo(wv.z);
            sb[(base + 5u) * 68u + nloc] = bf_hi(wv.z);
            sb[(base + 6u) * 68u + nloc] = bf_lo(wv.w);
            sb[(base + 7u) * 68u + nloc] = bf_hi(wv.w);
        }
        let tok = tid / 4u;
        let ak = tid % 4u;
        let gtok = tok0 + tok;
        var v = vec4<f32>(0.0);
        if (gtok < p.n_tok) {
            v = x[gtok * k4 + kt * 4u + ak];
        }
        sa[tok * 5u + ak] = v;
        workgroupBarrier();

        let ni = lid.x * 4u;
        for (var kv = 0u; kv < 4u; kv = kv + 1u) {
            let kb = kv * 4u;
            let b0 = vec4<f32>(sb[(kb + 0u) * 68u + ni], sb[(kb + 0u) * 68u + ni + 1u], sb[(kb + 0u) * 68u + ni + 2u], sb[(kb + 0u) * 68u + ni + 3u]);
            let b1 = vec4<f32>(sb[(kb + 1u) * 68u + ni], sb[(kb + 1u) * 68u + ni + 1u], sb[(kb + 1u) * 68u + ni + 2u], sb[(kb + 1u) * 68u + ni + 3u]);
            let b2 = vec4<f32>(sb[(kb + 2u) * 68u + ni], sb[(kb + 2u) * 68u + ni + 1u], sb[(kb + 2u) * 68u + ni + 2u], sb[(kb + 2u) * 68u + ni + 3u]);
            let b3 = vec4<f32>(sb[(kb + 3u) * 68u + ni], sb[(kb + 3u) * 68u + ni + 1u], sb[(kb + 3u) * 68u + ni + 2u], sb[(kb + 3u) * 68u + ni + 3u]);
            let a0 = sa[lid.y * 5u + kv];
            let a1 = sa[(lid.y + 16u) * 5u + kv];
            let a2 = sa[(lid.y + 32u) * 5u + kv];
            let a3 = sa[(lid.y + 48u) * 5u + kv];
            c0 = c0 + a0.x * b0 + a0.y * b1 + a0.z * b2 + a0.w * b3;
            c1 = c1 + a1.x * b0 + a1.y * b1 + a1.z * b2 + a1.w * b3;
            c2 = c2 + a2.x * b0 + a2.y * b1 + a2.z * b2 + a2.w * b3;
            c3 = c3 + a3.x * b0 + a3.y * b1 + a3.z * b2 + a3.w * b3;
        }
        workgroupBarrier();
    }

    let gn = n0 + lid.x * 4u;
    let last_row = p.rows - 1u;
    let bv = vec4<f32>(
        select(0.0, b[min(gn, last_row)], gn < p.rows),
        select(0.0, b[min(gn + 1u, last_row)], gn + 1u < p.rows),
        select(0.0, b[min(gn + 2u, last_row)], gn + 2u < p.rows),
        select(0.0, b[min(gn + 3u, last_row)], gn + 3u < p.rows),
    );
    let t0 = tok0 + lid.y;
    let t1 = tok0 + lid.y + 16u;
    let t2 = tok0 + lid.y + 32u;
    let t3 = tok0 + lid.y + 48u;
    if (t0 < p.n_tok) {
        let o = c0 + bv;
        let d = t0 * p.rows + gn;
        if (gn < p.rows) { y[d] = o.x; }
        if (gn + 1u < p.rows) { y[d + 1u] = o.y; }
        if (gn + 2u < p.rows) { y[d + 2u] = o.z; }
        if (gn + 3u < p.rows) { y[d + 3u] = o.w; }
    }
    if (t1 < p.n_tok) {
        let o = c1 + bv;
        let d = t1 * p.rows + gn;
        if (gn < p.rows) { y[d] = o.x; }
        if (gn + 1u < p.rows) { y[d + 1u] = o.y; }
        if (gn + 2u < p.rows) { y[d + 2u] = o.z; }
        if (gn + 3u < p.rows) { y[d + 3u] = o.w; }
    }
    if (t2 < p.n_tok) {
        let o = c2 + bv;
        let d = t2 * p.rows + gn;
        if (gn < p.rows) { y[d] = o.x; }
        if (gn + 1u < p.rows) { y[d + 1u] = o.y; }
        if (gn + 2u < p.rows) { y[d + 2u] = o.z; }
        if (gn + 3u < p.rows) { y[d + 3u] = o.w; }
    }
    if (t3 < p.n_tok) {
        let o = c3 + bv;
        let d = t3 * p.rows + gn;
        if (gn < p.rows) { y[d] = o.x; }
        if (gn + 1u < p.rows) { y[d + 1u] = o.y; }
        if (gn + 2u < p.rows) { y[d + 2u] = o.z; }
        if (gn + 3u < p.rows) { y[d + 3u] = o.w; }
    }
}
"#;

/// Weights-only f16 GEMM tile. The checkpoint weights are checked-converted
/// to binary16 on the CPU and widened to f32 immediately in the shader; every
/// activation, accumulator and output stays f32.
pub const GEMM_F16W_64X64: &str = r#"enable f16;
struct Params { rows: u32, k: u32, n_tok: u32, _pad: u32, }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> w: array<vec4<f16>>;  // [rows, k / 4]
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;  // [T, K / 4], f32 activations
@group(0) @binding(3) var<storage, read> b: array<f32>;        // [rows], f32 bias
@group(0) @binding(4) var<storage, read_write> y: array<f32>;  // [T, rows], f32 output

var<workgroup> sa: array<vec4<f32>, 320>;  // [64 tokens, 5 vec4], one pad
var<workgroup> sb: array<f32, 1088>;       // [16 K, 68 N], four pads: 9472 B total

@compute @workgroup_size(16, 16)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let n0 = wg.x * 64u;
    let tok0 = wg.y * 64u;
    let tid = li;
    let ktiles = p.k / 16u;
    let k4 = p.k / 4u;
    var c0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0);

    for (var kt = 0u; kt < ktiles; kt = kt + 1u) {
        // All 256 threads load exactly one f16 vector; widen to f32 at once.
        let nloc = tid / 4u;
        let kv = tid % 4u;
        let grow = n0 + nloc;
        var wf = vec4<f32>(0.0);
        if (grow < p.rows) {
            wf = vec4<f32>(w[grow * k4 + kt * 4u + kv]);
        }
        let base = kv * 4u;
        sb[(base + 0u) * 68u + nloc] = wf.x;
        sb[(base + 1u) * 68u + nloc] = wf.y;
        sb[(base + 2u) * 68u + nloc] = wf.z;
        sb[(base + 3u) * 68u + nloc] = wf.w;

        let tok = tid / 4u;
        let ak = tid % 4u;
        let gtok = tok0 + tok;
        var v = vec4<f32>(0.0);
        if (gtok < p.n_tok) {
            v = x[gtok * k4 + kt * 4u + ak];
        }
        sa[tok * 5u + ak] = v;
        workgroupBarrier();

        let ni = lid.x * 4u;
        for (var kvi = 0u; kvi < 4u; kvi = kvi + 1u) {
            let kb = kvi * 4u;
            let b0 = vec4<f32>(sb[(kb + 0u) * 68u + ni], sb[(kb + 0u) * 68u + ni + 1u], sb[(kb + 0u) * 68u + ni + 2u], sb[(kb + 0u) * 68u + ni + 3u]);
            let b1 = vec4<f32>(sb[(kb + 1u) * 68u + ni], sb[(kb + 1u) * 68u + ni + 1u], sb[(kb + 1u) * 68u + ni + 2u], sb[(kb + 1u) * 68u + ni + 3u]);
            let b2 = vec4<f32>(sb[(kb + 2u) * 68u + ni], sb[(kb + 2u) * 68u + ni + 1u], sb[(kb + 2u) * 68u + ni + 2u], sb[(kb + 2u) * 68u + ni + 3u]);
            let b3 = vec4<f32>(sb[(kb + 3u) * 68u + ni], sb[(kb + 3u) * 68u + ni + 1u], sb[(kb + 3u) * 68u + ni + 2u], sb[(kb + 3u) * 68u + ni + 3u]);
            let a0 = sa[lid.y * 5u + kvi];
            let a1 = sa[(lid.y + 16u) * 5u + kvi];
            let a2 = sa[(lid.y + 32u) * 5u + kvi];
            let a3 = sa[(lid.y + 48u) * 5u + kvi];
            c0 = c0 + a0.x * b0 + a0.y * b1 + a0.z * b2 + a0.w * b3;
            c1 = c1 + a1.x * b0 + a1.y * b1 + a1.z * b2 + a1.w * b3;
            c2 = c2 + a2.x * b0 + a2.y * b1 + a2.z * b2 + a2.w * b3;
            c3 = c3 + a3.x * b0 + a3.y * b1 + a3.z * b2 + a3.w * b3;
        }
        workgroupBarrier();
    }

    let gn = n0 + lid.x * 4u;
    let last_row = p.rows - 1u;
    let bv = vec4<f32>(
        select(0.0, b[min(gn, last_row)], gn < p.rows),
        select(0.0, b[min(gn + 1u, last_row)], gn + 1u < p.rows),
        select(0.0, b[min(gn + 2u, last_row)], gn + 2u < p.rows),
        select(0.0, b[min(gn + 3u, last_row)], gn + 3u < p.rows),
    );
    let t0 = tok0 + lid.y;
    let t1 = tok0 + lid.y + 16u;
    let t2 = tok0 + lid.y + 32u;
    let t3 = tok0 + lid.y + 48u;
    if (t0 < p.n_tok) {
        let o = c0 + bv;
        let d = t0 * p.rows + gn;
        if (gn < p.rows) { y[d] = o.x; }
        if (gn + 1u < p.rows) { y[d + 1u] = o.y; }
        if (gn + 2u < p.rows) { y[d + 2u] = o.z; }
        if (gn + 3u < p.rows) { y[d + 3u] = o.w; }
    }
    if (t1 < p.n_tok) {
        let o = c1 + bv;
        let d = t1 * p.rows + gn;
        if (gn < p.rows) { y[d] = o.x; }
        if (gn + 1u < p.rows) { y[d + 1u] = o.y; }
        if (gn + 2u < p.rows) { y[d + 2u] = o.z; }
        if (gn + 3u < p.rows) { y[d + 3u] = o.w; }
    }
    if (t2 < p.n_tok) {
        let o = c2 + bv;
        let d = t2 * p.rows + gn;
        if (gn < p.rows) { y[d] = o.x; }
        if (gn + 1u < p.rows) { y[d + 1u] = o.y; }
        if (gn + 2u < p.rows) { y[d + 2u] = o.z; }
        if (gn + 3u < p.rows) { y[d + 3u] = o.w; }
    }
    if (t3 < p.n_tok) {
        let o = c3 + bv;
        let d = t3 * p.rows + gn;
        if (gn < p.rows) { y[d] = o.x; }
        if (gn + 1u < p.rows) { y[d + 1u] = o.y; }
        if (gn + 2u < p.rows) { y[d + 2u] = o.z; }
        if (gn + 3u < p.rows) { y[d + 3u] = o.w; }
    }
}
"#;
