//! RoPE, attention and the KV-cache write.

pub const ROPE: &str = r#"
// row_base shifts only the ROW addressed in the activation (and the table for
// the position stays pos_base + token): batched branches need positions
// 0..n-1 each while living at different rows of one buffer.
struct Params { n_heads: u32, pos_base: u32, interleaved: u32, row_base: u32, }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> cos_t: array<f32>;  // [512, 32]
@group(0) @binding(2) var<storage, read> sin_t: array<f32>;
@group(0) @binding(3) var<storage, read_write> q: array<f32>; // [T, n_heads*64]
@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let token = wg.x;
    let pos = p.pos_base + token;
    let row = p.row_base + token;
    let c = cos_t[pos * 32u + (lid.x % 32u)];
    let s = sin_t[pos * 32u + (lid.x % 32u)];
    var idx = lid.x;
    loop {
        if (idx >= p.n_heads * 32u) { break; }
        let head = idx / 32u;
        let hd = idx % 32u;
        let base = row * p.n_heads * 64u + head * 64u;
        let d1 = select(base + hd, base + hd * 2u, p.interleaved > 0u);
        let d2 = select(d1 + 32u, d1 + 1u, p.interleaved > 0u);
        let x1 = q[d1];
        let x2 = q[d2];
        q[d1] = x1 * c - x2 * s;
        q[d2] = x2 * c + x1 * s;
        idx = idx + 256u;
    }
}
"#;

/// Tiled online-softmax attention with unbounded context length.
/// The original kernel kept all scores in 512-slot workgroup scratch ("the"
/// old 512-token limit); this one owns 16 positions at a time, so the only
/// bound is the KV cache capacity. f32 state is rescaled once per tile.
fn flash_attention_template(subgroup: bool) -> String {
    let builtins = if subgroup {
        "    @builtin(subgroup_size) sg_size: u32,\n    @builtin(subgroup_invocation_id) sg_id: u32,\n"
    } else {
        ""
    };
    let shared = if subgroup {
        "var<workgroup> q_sh: array<f32, 64>;\nvar<workgroup> k_tile: array<array<f32, 64>, 16>;\nvar<workgroup> sc: array<f32, 16>;\n"
    } else {
        "var<workgroup> q_sh: array<f32, 64>;\nvar<workgroup> k_tile: array<array<f32, 64>, 16>;\nvar<workgroup> sc: array<f32, 16>;\nvar<workgroup> red: array<f32, 64>;\n"
    };
    let tile_setup = if subgroup {
        "    let sub = sg_id % 4u;\n    let row_j = (lid.x / sg_size) * (sg_size / 4u) + sg_id / 4u;\n"
    } else {
        "    let sub = d % 4u;\n    let row_j = d / 4u;\n"
    };
    let tile_reduce = if subgroup {
        r#"    var part = 0.0;
    if (row_j < tile_n) {
        let dd0 = sub * 16u;
        for (var k = 0u; k < 16u; k = k + 1u) {
            part = part + q_sh[dd0 + k] * k_tile[row_j][dd0 + k];
        }
    }
    part = part + subgroupShuffleXor(part, 2u);
    part = part + subgroupShuffleXor(part, 1u);
    if (sub == 0u && row_j < tile_n) { sc[row_j] = part * p.scale; }
    workgroupBarrier();
"#
    } else {
        r#"    var part = 0.0;
    if (row_j < tile_n) {
        let dd0 = sub * 16u;
        for (var k = 0u; k < 16u; k = k + 1u) {
            part = part + q_sh[dd0 + k] * k_tile[row_j][dd0 + k];
        }
    }
    red[d] = part;
    workgroupBarrier();
    if (sub < 2u) { red[d] = red[d] + red[d + 2u]; }
    workgroupBarrier();
    if (sub == 0u && row_j < tile_n) { sc[row_j] = (red[d] + red[d + 1u]) * p.scale; }
    workgroupBarrier();
"#
    };
    format!(
        r#"struct Params {{
    t_q: u32,
    q_pos_base: u32,
    heads_per_kv: u32,
    scale: f32,
    full: u32,
    qpos_max: u32,
    stride: u32,
    window: u32,
    cap: u32,
    group: u32,
}}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> kc: array<f32>;
@group(0) @binding(3) var<storage, read> vc: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
{shared}
@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
{builtins}) {{
    let head = wg.x;
    let t = wg.y;
    let d = lid.x;
    let kvh = head / p.heads_per_kv;
    var qpos = p.q_pos_base + t;
    if (p.full > 0u) {{ qpos = p.qpos_max; }}
    var lo = select(0u, max(qpos, p.window - 1u) - (p.window - 1u), p.window > 0u);
    if (p.group > 0u) {{
        let g = t / p.group;
        lo = g * p.group;
        qpos = lo + p.group - 1u;
    }}
    let qbase = t * p.stride + head * 64u;
    let kbase = kvh * p.cap * 64u;
    q_sh[d] = q[qbase + d];
    workgroupBarrier();
    var m: f32 = -3.0e38;
    var l: f32 = 0.0;
    var acc: f32 = 0.0;
    var base = lo;
    loop {{
        if (base > qpos) {{ break; }}
        let tile_n = min(16u, qpos - base + 1u);
        for (var j = 0u; j < tile_n; j = j + 1u) {{
            k_tile[j][d] = kc[kbase + (base + j) * 64u + d];
        }}
        workgroupBarrier();
        // 4 lanes cooperate on a score row. The subgroup mapping keeps each
        // 4-lane group inside one subgroup for sg_size in {{8,16,32,64}}.
{tile_setup}{tile_reduce}        var tile_max = sc[0];
        for (var j = 1u; j < tile_n; j = j + 1u) {{
            tile_max = max(tile_max, sc[j]);
        }}
        let new_m = max(m, tile_max);
        let alpha = select(exp(m - new_m), 0.0, l == 0.0);
        acc = acc * alpha;
        l = l * alpha;
        m = new_m;
        for (var j = 0u; j < tile_n; j = j + 1u) {{
            let wv = exp(sc[j] - m);
            l = l + wv;
            acc = acc + wv * vc[kbase + (base + j) * 64u + d];
        }}
        workgroupBarrier();
        base = base + 16u;
    }}
    y[qbase + d] = acc / l;
}}
"#,
        shared = shared,
        builtins = builtins,
        tile_setup = tile_setup,
        tile_reduce = tile_reduce,
    )
}

pub fn flash_attention_f32(subgroup: bool) -> String {
    flash_attention_template(subgroup)
}

pub fn flash_attention_sg_f32() -> String {
    flash_attention_template(true)
}

/// Scalar attention for software adapters (DX12 WARP / lavapipe).
///
/// Same maths as the original flash attention, but it deliberately avoids the tree
/// reductions: some software rasterisers mis-execute workgroupBarrier inside
/// a loop and then read uninitialised scratch, which showed up as all-NaN
/// attention rows on WARP while q/k/v and the RMSNorm (unrolled barriers) were
/// fine. Each lane scans the score scratch itself -- 64x redundant max/sum, but
/// correct, and this path only ever runs on CPUs.
pub const ATTEND_SIMPLE: &str = r#"
struct Params {
    t_q: u32, q_pos_base: u32, heads_per_kv: u32, scale: f32,
    full: u32, qpos_max: u32, stride: u32, window: u32,
    cap: u32, group: u32,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> kc: array<f32>;
@group(0) @binding(3) var<storage, read> vc: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> sc: array<f32, 512>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let head = wg.x;
    let t = wg.y;
    let kvh = head / p.heads_per_kv;
    var qpos = p.q_pos_base + t;
    if (p.full > 0u) { qpos = p.qpos_max; }
    var lo = select(0u, max(qpos, p.window - 1u) - (p.window - 1u), p.window > 0u);
    if (p.group > 0u) {
        let g = t / p.group;
        lo = g * p.group;
        qpos = lo + p.group - 1u;
    }
    let qbase = t * p.stride + head * 64u;
    let kbase = kvh * p.cap * 64u;
    let d = lid.x;

    // Scores: lane d owns positions d, d+64, ...
    var pos = d;
    loop {
        if (pos > qpos) { break; }
        if (pos >= lo) {
            var s = 0.0;
            var dd = 0u;
            loop {
                if (dd >= 64u) { break; }
                s = s + q[qbase + dd] * kc[kbase + pos * 64u + dd];
                dd = dd + 1u;
            }
            sc[pos - lo] = s * p.scale;
        }
        pos = pos + 64u;
    }
    workgroupBarrier();

    // Every lane scans the window itself: no reduction, no barriers in loops.
    var m = -3.0e38;
    pos = lo;
    loop {
        if (pos > qpos) { break; }
        m = max(m, sc[pos - lo]);
        pos = pos + 1u;
    }
    var denom = 0.0;
    pos = lo;
    loop {
        if (pos > qpos) { break; }
        denom = denom + exp(sc[pos - lo] - m);
        pos = pos + 1u;
    }
    var acc = 0.0;
    pos = lo;
    loop {
        if (pos > qpos) { break; }
        acc = acc + (exp(sc[pos - lo] - m) / denom) * vc[kbase + pos * 64u + d];
        pos = pos + 1u;
    }
    y[qbase + d] = acc;
}
"#;

/// Copy k or v for one token per workgroup into the head-major cache:
/// cache[((h * cap) + pos) * 64 + d] = src[token * (n_kv*64) + h * 64 + d].
pub const KV_WRITE: &str = r#"
struct Params { pos_base: u32, cap: u32, n_kv: u32, }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;   // [T, n_kv*64]
@group(0) @binding(2) var<storage, read_write> cache: array<f32>;
@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let token = wg.x;
    let pos = p.pos_base + token;
    var idx = lid.x;
    let total = p.n_kv * 64u;
    loop {
        if (idx >= total) { break; }
        let h = idx / 64u;
        let d = idx % 64u;
        cache[(h * p.cap + pos) * 64u + d] = src[token * total + idx];
        idx = idx + 256u;
    }
}
"#;
