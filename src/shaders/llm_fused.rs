//! Fused LLM decode kernels: single-token norm+GEMV, grouped RoPE/GQA with a
//! tiled online softmax and a race-free KV write, GEMV+residual, SiLU+down,
//! plus the prefill helpers for packed qkv / gate_up rows.
//!
//! Every entry is registered in `shaders::all_shaders()` so Naga validates the
//! portable and subgroup variants on every host/test run.

fn bf16_helpers() -> &'static str {
    r#"
fn bf_lo(u: u32) -> f32 { return bitcast<f32>((u & 0xFFFFu) << 16u); }
fn bf_hi(u: u32) -> f32 { return bitcast<f32>(u & 0xFFFF0000u); }
"#
}

/// 8 lanes per output row, 2 rows per lane group. The subgroup layout keeps a
/// row group inside one subgroup for every subgroup size in {8,16,32,64}.
fn lane8(subgroup: bool) -> (&'static str, &'static str) {
    if subgroup {
        (
            "    let lane = sg_id % 8u;\n    let rl = (lid.x / sg_size) * (sg_size / 8u) + sg_id / 8u;\n",
            "    @builtin(subgroup_size) sg_size: u32,\n    @builtin(subgroup_invocation_id) sg_id: u32,\n",
        )
    } else {
        ("    let lane = lid.x % 8u;\n    let rl = lid.x / 8u;\n", "")
    }
}

/// Reduce the eight per-row partials into `s0` / `s1` (one output value per
/// row). Portable uses half-stride adds with barriers; subgroup uses XOR shuffles
/// inside the low three subgroup lanes and needs no shared memory.
fn sum8(subgroup: bool, rows_per_wg: u32) -> (String, String, String) {
    if subgroup {
        (
            String::new(),
            String::from(
                "    var s0 = a0_0 + a0_1 + a0_2 + a0_3;\n\
                 \x20   var s1 = a1_0 + a1_1 + a1_2 + a1_3;\n",
            ),
            String::from(
                "    s0 = s0 + subgroupShuffleXor(s0, 4u);\n\
                 \x20   s0 = s0 + subgroupShuffleXor(s0, 2u);\n\
                 \x20   s0 = s0 + subgroupShuffleXor(s0, 1u);\n\
                 \x20   s1 = s1 + subgroupShuffleXor(s1, 4u);\n\
                 \x20   s1 = s1 + subgroupShuffleXor(s1, 2u);\n\
                 \x20   s1 = s1 + subgroupShuffleXor(s1, 1u);\n",
            ),
        )
    } else {
        (
            format!("var<workgroup> ar: array<array<f32, 8>, {rows_per_wg}>;\n"),
            String::from(
                "    ar[rl * 2u][lane] = a0_0 + a0_1 + a0_2 + a0_3;\n\
                 \x20   ar[rl * 2u + 1u][lane] = a1_0 + a1_1 + a1_2 + a1_3;\n",
            ),
            String::from(
                "    workgroupBarrier();\n\
                 \x20   var s = 4u;\n\
                 \x20   loop {\n\
                 \x20       if (s == 0u) { break; }\n\
                 \x20       if (lane < s) {\n\
                 \x20           ar[rl * 2u][lane] = ar[rl * 2u][lane] + ar[rl * 2u][lane + s];\n\
                 \x20           ar[rl * 2u + 1u][lane] = ar[rl * 2u + 1u][lane] + ar[rl * 2u + 1u][lane + s];\n\
                 \x20       }\n\
                 \x20       workgroupBarrier();\n\
                 \x20       s = s / 2u;\n\
                 \x20   }\n\
                 \x20   let s0 = ar[rl * 2u][0];\n\
                 \x20   let s1 = ar[rl * 2u + 1u][0];\n",
            ),
        )
    }
}

fn accumulators() -> &'static str {
    "    var a0_0 = 0.0;\n    var a0_1 = 0.0;\n    var a0_2 = 0.0;\n    var a0_3 = 0.0;\n\
     \x20   var a1_0 = 0.0;\n    var a1_1 = 0.0;\n    var a1_2 = 0.0;\n    var a1_3 = 0.0;\n"
}

/// Standard 8-lane vec4 BF16 dot: each `vec4<u32>` holds 8 bf16 weights,
/// paired with two `vec4<f32>` activation granules.
fn dot_fma() -> &'static str {
    r#"            a0_0 = a0_0 + bf_lo(w0.x) * xa.x + bf_hi(w0.x) * xa.y;
            a0_1 = a0_1 + bf_lo(w0.y) * xa.z + bf_hi(w0.y) * xa.w;
            a0_2 = a0_2 + bf_lo(w0.z) * xb.x + bf_hi(w0.z) * xb.y;
            a0_3 = a0_3 + bf_lo(w0.w) * xb.z + bf_hi(w0.w) * xb.w;
            a1_0 = a1_0 + bf_lo(w1.x) * xa.x + bf_hi(w1.x) * xa.y;
            a1_1 = a1_1 + bf_lo(w1.y) * xa.z + bf_hi(w1.y) * xa.w;
            a1_2 = a1_2 + bf_lo(w1.z) * xb.x + bf_hi(w1.z) * xb.y;
            a1_3 = a1_3 + bf_lo(w1.w) * xb.z + bf_hi(w1.w) * xb.w;
"#
}

fn dot_fma_pair(w0: &str, w1: &str, xa: &str, xb: &str) -> String {
    format!(
        "            a0_0 = a0_0 + bf_lo({w0}.x) * {xa}.x + bf_hi({w0}.x) * {xa}.y;\n\
         \x20           a0_1 = a0_1 + bf_lo({w0}.y) * {xa}.z + bf_hi({w0}.y) * {xa}.w;\n\
         \x20           a0_2 = a0_2 + bf_lo({w0}.z) * {xb}.x + bf_hi({w0}.z) * {xb}.y;\n\
         \x20           a0_3 = a0_3 + bf_lo({w0}.w) * {xb}.z + bf_hi({w0}.w) * {xb}.w;\n\
         \x20           a1_0 = a1_0 + bf_lo({w1}.x) * {xa}.x + bf_hi({w1}.x) * {xa}.y;\n\
         \x20           a1_1 = a1_1 + bf_lo({w1}.y) * {xa}.z + bf_hi({w1}.y) * {xa}.w;\n\
         \x20           a1_2 = a1_2 + bf_lo({w1}.z) * {xb}.x + bf_hi({w1}.z) * {xb}.y;\n\
         \x20           a1_3 = a1_3 + bf_lo({w1}.w) * {xb}.z + bf_hi({w1}.w) * {xb}.w;\n"
    )
}

fn gemv_template(subgroup: bool) -> String {
    let (lanes, builtins) = lane8(subgroup);
    let (shared, assign, reduce) = sum8(subgroup, 16);
    let fma0 = dot_fma_pair("w0_0", "w1_0", "xa0", "xb0");
    let fma1 = dot_fma_pair("w0_1", "w1_1", "xa1", "xb1");
    let mut out = r#"struct Params { rows: u32, kg: u32, }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read> res: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
__SHARED____BF16__
@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
__BUILTINS__) {
__LANES__    let r0 = wg.x * 16u + rl * 2u;
    let wb0 = r0 * p.kg;
    let wb1 = select(wb0, (r0 + 1u) * p.kg, r0 + 1u < p.rows);
__ACCS__    if (r0 < p.rows) {
        var g = lane;
        // Unroll 2 granules (4 concurrent weight vec4<u32> loads) to hide DRAM latency.
        loop {
            if (g + 8u >= p.kg) { break; }
            let w0_0 = w[wb0 + g];
            let w1_0 = w[wb1 + g];
            let w0_1 = w[wb0 + g + 8u];
            let w1_1 = w[wb1 + g + 8u];
            let g4 = 2u * g;
            let xa0 = x[g4];
            let xb0 = x[g4 + 1u];
__FMA0__            let xa1 = x[g4 + 16u];
            let xb1 = x[g4 + 17u];
__FMA1__            g = g + 16u;
        }
        loop {
            if (g >= p.kg) { break; }
            let g4 = 2u * g;
            let xa = x[g4];
            let xb = x[g4 + 1u];
            let w0 = w[wb0 + g];
            let w1 = w[wb1 + g];
__FMA__            g = g + 8u;
        }
    }
__ASSIGN____REDUCE__    if (lane == 0u) {
        if (r0 < p.rows) { y[r0] = res[r0] + s0 + b[r0]; }
        if (r0 + 1u < p.rows) { let row = r0 + 1u; y[row] = res[row] + s1 + b[row]; }
    }
}
"#
    .to_string();
    out = out.replace("__SHARED__", &shared);
    out = out.replace("__BF16__", bf16_helpers());
    out = out.replace("__BUILTINS__", builtins);
    out = out.replace("__LANES__", lanes);
    out = out.replace("__ACCS__", accumulators());
    out = out.replace("__FMA0__", &fma0);
    out = out.replace("__FMA1__", &fma1);
    out = out.replace("__FMA__", dot_fma());
    out = out.replace("__ASSIGN__", &assign);
    out = out.replace("__REDUCE__", &reduce);
    out
}

/// RMSNorm + BF16 GEMV for `t = 1`, used for both `norm1 + qkv` and
/// `norm2 + gate_up`. The activation is normalised BEFORE the dot product so
/// a 7.44e4 residual outlier is scaled to O(1) before accumulation, and cached
/// in 4 KiB workgroup memory (`xn`) for `in_features <= 1024` so the 32 output
/// rows per workgroup share one pass over `x`/`nw`.
pub fn rmsnorm_gemv_t1_vec4(subgroup: bool) -> String {
    let (lanes, builtins) = lane8(subgroup);
    let (shared, assign, reduce) = sum8(subgroup, 32);
    let fma0 = dot_fma_pair("w0_0", "w1_0", "xa0", "xb0");
    let fma1 = dot_fma_pair("w0_1", "w1_1", "xa1", "xb1");
    let (norm_shared, norm): (String, String) = if subgroup {
        (
            "var<workgroup> sg_red: array<f32, 16>;\nvar<workgroup> inv_rms: f32;\nvar<workgroup> xn: array<vec4<f32>, 256>;\n".into(),
            r#"    let s = subgroupAdd(sq);
    if (sg_id == 0u) { sg_red[lid.x / sg_size] = s; }
    workgroupBarrier();
    if (lid.x == 0u) {
        let n_sg = (128u + sg_size - 1u) / sg_size;
        var tot = 0.0;
        for (var k = 0u; k < n_sg; k = k + 1u) { tot = tot + sg_red[k]; }
        inv_rms = 1.0 / sqrt(tot / f32(p.kg * 8u) + p.eps);
    }
    workgroupBarrier();
"#
            .into(),
        )
    } else {
        let mut tree = String::from("    rr[lid.x] = sq;\n    workgroupBarrier();\n");
        for step in [64u32, 32, 16, 8, 4, 2, 1] {
            tree.push_str(&format!(
                "    if (lid.x < {step}u) {{ rr[lid.x] = rr[lid.x] + rr[lid.x + {step}u]; }}\n    workgroupBarrier();\n"
            ));
        }
        tree.push_str(
            "    if (lid.x == 0u) { inv_rms = 1.0 / sqrt(rr[0] / f32(p.kg * 8u) + p.eps); }\n    workgroupBarrier();\n",
        );
        (
            "var<workgroup> rr: array<f32, 128>;\nvar<workgroup> inv_rms: f32;\nvar<workgroup> xn: array<vec4<f32>, 256>;\n".into(),
            tree,
        )
    };
    let mut out = r#"struct Params { rows: u32, kg: u32, eps: f32, _pad: u32, }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> nw: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> b: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
__NORM_SHARED____SUM_SHARED____BF16__
@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
__BUILTINS__) {
__LANES__    let r0 = wg.x * 32u + rl * 2u;
    let in4 = p.kg * 2u;
    let wb0 = r0 * p.kg;
    let wb1 = select(wb0, (r0 + 1u) * p.kg, r0 + 1u < p.rows);
    var sq: f32 = 0.0;
    for (var v = lid.x; v < in4; v = v + 128u) {
        let xv = x[v];
        sq = sq + dot(xv, xv);
    }
__NORM__    let sc = inv_rms;
    if (in4 <= 256u) {
        for (var v = lid.x; v < in4; v = v + 128u) {
            xn[v] = x[v] * (nw[v] * sc);
        }
    }
    workgroupBarrier();
__ACCS__    if (r0 < p.rows) {
        var g = lane;
        if (in4 <= 256u) {
            loop {
                if (g + 8u >= p.kg) { break; }
                let w0_0 = w[wb0 + g];
                let w1_0 = w[wb1 + g];
                let w0_1 = w[wb0 + g + 8u];
                let w1_1 = w[wb1 + g + 8u];
                let g4 = 2u * g;
                let xa0 = xn[g4];
                let xb0 = xn[g4 + 1u];
__FMA0__                let xa1 = xn[g4 + 16u];
                let xb1 = xn[g4 + 17u];
__FMA1__                g = g + 16u;
            }
            loop {
                if (g >= p.kg) { break; }
                let g4 = 2u * g;
                let xa = xn[g4];
                let xb = xn[g4 + 1u];
                let w0 = w[wb0 + g];
                let w1 = w[wb1 + g];
__FMA__                g = g + 8u;
            }
        } else {
            loop {
                if (g >= p.kg) { break; }
                let g4 = 2u * g;
                let xa = x[g4] * (nw[g4] * sc);
                let xb = x[g4 + 1u] * (nw[g4 + 1u] * sc);
                let w0 = w[wb0 + g];
                let w1 = w[wb1 + g];
__FMA__                g = g + 8u;
            }
        }
    }
__ASSIGN____REDUCE__    if (lane == 0u) {
        if (r0 < p.rows) { y[r0] = s0 + b[r0]; }
        if (r0 + 1u < p.rows) { let row = r0 + 1u; y[row] = s1 + b[row]; }
    }
}
"#
    .to_string();
    out = out.replace("__NORM_SHARED__", &norm_shared);
    out = out.replace("__SUM_SHARED__", &shared);
    out = out.replace("__BF16__", bf16_helpers());
    out = out.replace("__BUILTINS__", builtins);
    out = out.replace("__LANES__", lanes);
    out = out.replace("__NORM__", &norm);
    out = out.replace("__ACCS__", accumulators());
    out = out.replace("__FMA0__", &fma0);
    out = out.replace("__FMA1__", &fma1);
    out = out.replace("__FMA__", dot_fma());
    out = out.replace("__ASSIGN__", &assign);
    out = out.replace("__REDUCE__", &reduce);
    out
}

/// RoPE(Q,K) + race-free KV write + tiled online-softmax grouped attention in
/// one dispatch. `sc` is tile-local (16 entries), never `cap`-sized.
pub fn rope_kv_attend_gqa_t1(subgroup: bool) -> String {
    let builtins = if subgroup {
        "    @builtin(subgroup_size) sg_size: u32,\n    @builtin(subgroup_invocation_id) sg_id: u32,\n"
    } else {
        ""
    };
    let extra_shared = if subgroup {
        "var<workgroup> sg_red: array<f32, 8>;\nvar<workgroup> cur_score: f32;\n"
    } else {
        "var<workgroup> red: array<f32, 64>;\n"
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
    let cur_reduce: String = if subgroup {
        r#"    let sg_s = subgroupAdd(prod);
    if (sg_id == 0u) { sg_red[lid.x / sg_size] = sg_s; }
    workgroupBarrier();
    if (lid.x == 0u) {
        let n_sg = (64u + sg_size - 1u) / sg_size;
        var tot = 0.0;
        for (var k = 0u; k < n_sg; k = k + 1u) { tot = tot + sg_red[k]; }
        cur_score = tot * p.scale;
    }
    workgroupBarrier();
    let s_cur = cur_score;
"#
        .into()
    } else {
        let mut s = String::from("    red[d] = prod;\n    workgroupBarrier();\n");
        for step in [32u32, 16, 8, 4, 2, 1] {
            s.push_str(&format!(
                "    if (lid.x < {step}u) {{ red[lid.x] = red[lid.x] + red[lid.x + {step}u]; }}\n    workgroupBarrier();\n"
            ));
        }
        s.push_str("    let s_cur = red[0] * p.scale;\n");
        s
    };
    let mut out = r#"struct Params {
    pos: u32,
    heads_per_kv: u32,
    q_dim: u32,
    kv_dim: u32,
    cap: u32,
    scale: f32,
    _pad0: u32,
    _pad1: u32,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read> cos_t: array<f32>;
@group(0) @binding(3) var<storage, read> sin_t: array<f32>;
@group(0) @binding(4) var<storage, read_write> kc: array<f32>;
@group(0) @binding(5) var<storage, read_write> vc: array<f32>;
@group(0) @binding(6) var<storage, read_write> attn: array<f32>;
var<workgroup> q_sh: array<f32, 64>;
var<workgroup> k_cur: array<f32, 64>;
var<workgroup> v_cur: array<f32, 64>;
var<workgroup> k_tile: array<array<f32, 64>, 16>;
var<workgroup> sc: array<f32, 16>;
__EXTRA_SHARED__
@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
__BUILTINS__) {
    let head = wg.x;
    let kvh = head / p.heads_per_kv;
    let d = lid.x;
    if (d < 32u) {
        let c = cos_t[p.pos * 32u + d];
        let s = sin_t[p.pos * 32u + d];
        let qb = head * 64u;
        let q0 = qkv[qb + d];
        let q1 = qkv[qb + d + 32u];
        q_sh[d] = q0 * c - q1 * s;
        q_sh[d + 32u] = q1 * c + q0 * s;
        let kb = p.q_dim + kvh * 64u;
        let k0 = qkv[kb + d];
        let k1 = qkv[kb + d + 32u];
        k_cur[d] = k0 * c - k1 * s;
        k_cur[d + 32u] = k1 * c + k0 * s;
    }
    v_cur[d] = qkv[p.q_dim + p.kv_dim + kvh * 64u + d];
    workgroupBarrier();
    // Only the first query head of a KV group commits this position. No
    // workgroup reads kc/vc at p.pos: the local k_cur/v_cur are the source.
    if (head % p.heads_per_kv == 0u) {
        let kv_off = (kvh * p.cap + p.pos) * 64u + d;
        kc[kv_off] = k_cur[d];
        vc[kv_off] = v_cur[d];
    }
    var m: f32 = -3.0e38;
    var l: f32 = 0.0;
    var acc: f32 = 0.0;
    let kbase = kvh * p.cap * 64u;
    var base = 0u;
    loop {
        if (base >= p.pos) { break; }
        let tile_n = min(16u, p.pos - base);
        for (var j = 0u; j < tile_n; j = j + 1u) {
            k_tile[j][d] = kc[kbase + (base + j) * 64u + d];
        }
        workgroupBarrier();
__TILE_SETUP____TILE_REDUCE__        var tile_max = sc[0];
        for (var j = 1u; j < tile_n; j = j + 1u) {
            tile_max = max(tile_max, sc[j]);
        }
        let new_m = max(m, tile_max);
        let alpha = select(exp(m - new_m), 0.0, l == 0.0);
        acc = acc * alpha;
        l = l * alpha;
        m = new_m;
        for (var j = 0u; j < tile_n; j = j + 1u) {
            let wv = exp(sc[j] - m);
            l = l + wv;
            acc = acc + wv * vc[kbase + (base + j) * 64u + d];
        }
        workgroupBarrier(); // before the next iteration overwrites k_tile/sc
        base = base + 16u;
    }
    let prod = q_sh[d] * k_cur[d];
__CUR_REDUCE__    let new_m = max(m, s_cur);
    let alpha = select(exp(m - new_m), 0.0, l == 0.0);
    let w_cur = exp(s_cur - new_m);
    acc = acc * alpha + w_cur * v_cur[d];
    l = l * alpha + w_cur;
    attn[head * 64u + d] = acc / l;
}
"#
    .to_string();
    out = out.replace("__EXTRA_SHARED__", extra_shared);
    out = out.replace("__BUILTINS__", builtins);
    out = out.replace("__TILE_SETUP__", tile_setup);
    out = out.replace("__TILE_REDUCE__", tile_reduce);
    out = out.replace("__CUR_REDUCE__", &cur_reduce);
    out
}

/// SiLU(gate * up) fused with the down projection and the residual add.
pub fn silu_down_add_t1_vec4(subgroup: bool) -> String {
    let (lanes, builtins) = lane8(subgroup);
    let (shared, assign, reduce) = sum8(subgroup, 16);
    let activation = r#"            let in4 = p.kg * 2u;
            let ga = gu[g4];
            let gb = gu[g4 + 1u];
            let ua = gu[in4 + g4];
            let ub = gu[in4 + g4 + 1u];
            let xa = (ga / (vec4<f32>(1.0) + exp(-ga))) * ua;
            let xb = (gb / (vec4<f32>(1.0) + exp(-gb))) * ub;
"#;
    let mut out = r#"struct Params { rows: u32, kg: u32, }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> gu: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read> res: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
__SHARED____BF16__
@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
__BUILTINS__) {
__LANES__    let r0 = wg.x * 16u + rl * 2u;
    let wb0 = r0 * p.kg;
    let wb1 = select(wb0, (r0 + 1u) * p.kg, r0 + 1u < p.rows);
__ACCS__    if (r0 < p.rows) {
        var g = lane;
        loop {
            if (g >= p.kg) { break; }
            let g4 = 2u * g;
__ACTIVATION__            let w0 = w[wb0 + g];
            let w1 = w[wb1 + g];
__FMA__            g = g + 8u;
        }
    }
__ASSIGN____REDUCE__    if (lane == 0u) {
        if (r0 < p.rows) { y[r0] = res[r0] + s0 + b[r0]; }
        if (r0 + 1u < p.rows) { let row = r0 + 1u; y[row] = res[row] + s1 + b[row]; }
    }
}
"#
    .to_string();
    out = out.replace("__SHARED__", &shared);
    out = out.replace("__BF16__", bf16_helpers());
    out = out.replace("__BUILTINS__", builtins);
    out = out.replace("__LANES__", lanes);
    out = out.replace("__ACCS__", accumulators());
    out = out.replace("__ACTIVATION__", activation);
    out = out.replace("__FMA__", dot_fma());
    out = out.replace("__ASSIGN__", &assign);
    out = out.replace("__REDUCE__", &reduce);
    out
}

pub const SPLIT_QKV: &str = r#"
struct Params { t: u32, q_dim: u32, kv_dim: u32, _pad: u32, }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read_write> q: array<f32>;
@group(0) @binding(3) var<storage, read_write> k: array<f32>;
@group(0) @binding(4) var<storage, read_write> v: array<f32>;
@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let stride = p.q_dim + 2u * p.kv_dim;
    let i = wg.x * 256u + lid.x;
    if (i < p.t * stride) {
        let row = i / stride;
        let col = i % stride;
        let val = qkv[i];
        if (col < p.q_dim) {
            q[row * p.q_dim + col] = val;
        } else if (col < p.q_dim + p.kv_dim) {
            k[row * p.kv_dim + col - p.q_dim] = val;
        } else {
            v[row * p.kv_dim + col - p.q_dim - p.kv_dim] = val;
        }
    }
}
"#;

pub const SILU_MUL_PACKED: &str = r#"
struct Params { t: u32, ff: u32, }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> gu: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = wg.x * 256u + lid.x;
    if (i < p.t * p.ff) {
        let row = i / p.ff;
        let col = i % p.ff;
        let base = row * 2u * p.ff + col;
        let gate = gu[base];
        y[i] = (gate / (1.0 + exp(-gate))) * gu[base + p.ff];
    }
}
"#;

/// GEMV + residual add, t = 1 (o_proj and down_proj).
pub fn gemv_t1_add_vec4(subgroup: bool) -> String {
    gemv_template(subgroup)
}
