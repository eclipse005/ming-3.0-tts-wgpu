//! Fused DiT/Aggregator kernels: norm+GEMV, GEMV+residual, and grouped
//! RoPE+attention. Every generated variant is registered in `shaders::all_shaders()`.

fn bf16_helpers() -> &'static str {
    r#"
fn bf_lo(u: u32) -> f32 { return bitcast<f32>((u & 0xFFFFu) << 16u); }
fn bf_hi(u: u32) -> f32 { return bitcast<f32>(u & 0xFFFF0000u); }
"#
}

fn tanh_stable_helper() -> &'static str {
    r#"
fn tanh_stable(x: f32) -> f32 {
    let ax = abs(x);
    let e = exp(-2.0 * ax);
    let t = (1.0 - e) / (1.0 + e);
    return select(-t, t, x >= 0.0);
}
"#
}

fn subgroup_xor(accumulators: &[String]) -> String {
    let mut s = String::new();
    for acc in accumulators {
        s.push_str(&format!(
            "    {acc} = {acc} + subgroupShuffleXor({acc}, 4u);\n\
             \x20   {acc} = {acc} + subgroupShuffleXor({acc}, 2u);\n\
             \x20   {acc} = {acc} + subgroupShuffleXor({acc}, 1u);\n"
        ));
    }
    s
}

fn lane_setup(subgroup: bool) -> (&'static str, &'static str) {
    if subgroup {
        (
            "    let lane = sg_id % 8u;\n    let rl = (lid.x / sg_size) * (sg_size / 8u) + sg_id / 8u;\n",
            "    @builtin(subgroup_size) sg_size: u32,\n    @builtin(subgroup_invocation_id) sg_id: u32,\n",
        )
    } else {
        ("    let lane = lid.x % 8u;\n    let rl = lid.x / 8u;\n", "")
    }
}

fn gemma_fma(m: u32, t: u32, u: u32) -> String {
    format!(
        "        a{m}_{t} = a{m}_{t} + lo{m}_{u}_0*xa_{u}_{t}.x + hi{m}_{u}_0*xa_{u}_{t}.y \
         + lo{m}_{u}_1*xa_{u}_{t}.z + hi{m}_{u}_1*xa_{u}_{t}.w \
         + lo{m}_{u}_2*xb_{u}_{t}.x + hi{m}_{u}_2*xb_{u}_{t}.y \
         + lo{m}_{u}_3*xb_{u}_{t}.z + hi{m}_{u}_3*xb_{u}_{t}.w;\n"
    )
}

fn gemv_body(tok: u32, norm: bool) -> String {
    let mut body = String::new();
    body.push_str("        let g4 = 2u * g;\n");
    // Issue all 4 weight vec4<u32> loads upfront so DRAM latency is overlapped
    // while holding only 16 u32 registers, then unpack & FMA one granule `u`
    // at a time to keep live float registers well under Pascal's 64-reg cliff.
    for m in 0..2u32 {
        for u in 0..2u32 {
            let tail = if u == 0 {
                String::new()
            } else {
                " + 8u".to_string()
            };
            body.push_str(&format!("        let wv{m}_{u} = w[wb{m} + g{tail}];\n"));
        }
    }
    let comps = [
        ("x", "nwa", "x", "y"),
        ("y", "nwa", "z", "w"),
        ("z", "nwb", "x", "y"),
        ("w", "nwb", "z", "w"),
    ];
    for u in 0..2u32 {
        let tail = if u == 0 { 0u32 } else { 16u32 };
        if norm {
            body.push_str(&format!(
                "        let nwa{u} = nw[g4 + {tail}u];\n        let nwb{u} = nw[g4 + {tail}u + 1u];\n"
            ));
        }
        for m in 0..2u32 {
            for (j, (comp, nw_vec, nw_lo, nw_hi)) in comps.iter().enumerate() {
                if norm {
                    body.push_str(&format!(
                        "        let lo{m}_{u}_{j} = bf_lo(wv{m}_{u}.{comp}) * {nw_vec}{u}.{nw_lo};\n\
                         \x20       let hi{m}_{u}_{j} = bf_hi(wv{m}_{u}.{comp}) * {nw_vec}{u}.{nw_hi};\n"
                    ));
                } else {
                    body.push_str(&format!(
                        "        let lo{m}_{u}_{j} = bf_lo(wv{m}_{u}.{comp});\n\
                         \x20       let hi{m}_{u}_{j} = bf_hi(wv{m}_{u}.{comp});\n"
                    ));
                }
            }
        }
        for t in 0..tok {
            body.push_str(&format!(
                "        let xa_{u}_{t} = x[{t}u * in4 + g4 + {tail}u];\n\
                 \x20       let xb_{u}_{t} = x[{t}u * in4 + g4 + {tail}u + 1u];\n"
            ));
            for m in 0..2u32 {
                body.push_str(&gemma_fma(m, t, u));
            }
        }
    }
    body
}

fn acc_parts(tok: u32) -> (String, String, String) {
    let mut decl = String::new();
    let mut names = Vec::new();
    let mut assign = String::new();
    for m in 0..2u32 {
        for t in 0..tok {
            decl.push_str(&format!("    var a{m}_{t} = 0.0;\n"));
            let name = format!("sum_{m}_{t}");
            decl.push_str(&format!("    var {name}: f32;\n"));
            assign.push_str(&format!("    {name} = a{m}_{t};\n"));
            names.push(name);
        }
    }
    (decl, assign, subgroup_xor(&names))
}

fn portable_reduce(tok: u32, rows_per_wg: u32) -> (String, String) {
    let mut reduce = String::new();
    for m in 0..2u32 {
        for t in 0..tok {
            reduce.push_str(&format!(
                "    ar[rl * 2u + {m}u][{t}u][lane] = sum_{m}_{t};\n"
            ));
        }
    }
    reduce.push_str("    workgroupBarrier();\n");
    for step in [4u32, 2, 1] {
        reduce.push_str(&format!("    if (lane < {step}u) {{\n"));
        for m in 0..2u32 {
            for t in 0..tok {
                reduce.push_str(&format!(
                    "        ar[rl * 2u + {m}u][{t}u][lane] = ar[rl * 2u + {m}u][{t}u][lane] + ar[rl * 2u + {m}u][{t}u][lane + {step}u];\n"
                ));
            }
        }
        reduce.push_str("    }\n    workgroupBarrier();\n");
    }
    for m in 0..2u32 {
        for t in 0..tok {
            reduce.push_str(&format!("    sum_{m}_{t} = ar[rl * 2u + {m}u][{t}u][0];\n"));
        }
    }
    (
        format!("var<workgroup> ar: array<array<array<f32, 8>, {tok}>, {rows_per_wg}>;\n"),
        reduce,
    )
}

pub fn rmsnorm_gemv_vec4(tok: u32, epilogue: &str, subgroup: bool) -> String {
    assert!(tok == 2 || tok == 6);
    assert!(matches!(epilogue, "none" | "gelu" | "gelu_stable"));
    let (acc_decl, sum_assign, sg_reduce) = acc_parts(tok);
    let body = gemv_body(tok, true);
    let (shared, norm, reduce) = if subgroup {
        let mut norm = String::new();
        for t in 0..tok {
            norm.push_str(&format!(
                "    let s{t} = subgroupAdd(sq_{t});\n    if (sg_id == 0u) {{ sg_red[sg_idx * {tok}u + {t}u] = s{t}; }}\n"
            ));
        }
        norm.push_str("    workgroupBarrier();\n    if (lid.x == 0u) {\n");
        norm.push_str("        let n_sg = (128u + sg_size - 1u) / sg_size;\n");
        for t in 0..tok {
            norm.push_str(&format!("        var tot{t} = 0.0;\n"));
            norm.push_str(&format!(
                "        for (var k = 0u; k < n_sg; k = k + 1u) {{ tot{t} = tot{t} + sg_red[k * {tok}u + {t}u]; }}\n"
            ));
            norm.push_str(&format!(
                "        inv_rms[{t}u] = 1.0 / sqrt(tot{t} / f32(p.kg * 8u) + p.eps);\n"
            ));
        }
        norm.push_str("    }\n    workgroupBarrier();\n");
        (
            format!(
                "var<workgroup> sg_red: array<f32, {}>;\nvar<workgroup> inv_rms: array<f32, {tok}>;\n",
                16 * tok
            ),
            norm,
            sg_reduce,
        )
    } else {
        let mut norm = String::new();
        for t in 0..tok {
            norm.push_str(&format!("    rr[{t}u][lid.x] = sq_{t};\n"));
        }
        norm.push_str("    workgroupBarrier();\n");
        let mut step = 64u32;
        while step >= 1 {
            norm.push_str(&format!("    if (lid.x < {step}u) {{\n"));
            for t in 0..tok {
                norm.push_str(&format!(
                    "        rr[{t}u][lid.x] = rr[{t}u][lid.x] + rr[{t}u][lid.x + {step}u];\n"
                ));
            }
            norm.push_str("    }\n    workgroupBarrier();\n");
            step /= 2;
        }
        norm.push_str("    if (lid.x == 0u) {\n");
        for t in 0..tok {
            norm.push_str(&format!(
                "        inv_rms[{t}u] = 1.0 / sqrt(rr[{t}u][0] / f32(p.kg * 8u) + p.eps);\n"
            ));
        }
        norm.push_str("    }\n    workgroupBarrier();\n");
        let (ar, red) = portable_reduce(tok, 32);
        (
            format!(
                "var<workgroup> rr: array<array<f32, 128>, {tok}>;\n{ar}var<workgroup> inv_rms: array<f32, {tok}>;\n"
            ),
            norm,
            red,
        )
    };

    let (lane_setup, extra_builtins) = lane_setup(subgroup);
    let sq_decl = (0..tok)
        .map(|t| format!("    var sq_{t}: f32 = 0.0;\n"))
        .collect::<String>();
    let token_loads = (0..tok)
        .map(|t| format!("        let x{t} = x[{t}u * in4 + v];\n"))
        .collect::<String>();
    let sq_loop = (0..tok)
        .map(|t| format!("        sq_{t} = sq_{t} + dot(x{t}, x{t});\n"))
        .collect::<String>();
    let mut store = String::new();
    for m in 0..2u32 {
        let row = if m == 0 {
            "r0".to_string()
        } else {
            "r0 + 1u".to_string()
        };
        store.push_str(&format!("        if (lane == 0u && {row} < p.rows) {{\n            let row = {row};\n            let bias = b[row];\n"));
        for t in 0..tok {
            let pre = format!("pre_{m}_{t}");
            store.push_str(&format!(
                "            let {pre} = sum_{m}_{t} * inv_rms[{t}u] + bias;\n"
            ));
            let val = match epilogue {
                "none" => pre.clone(),
                "gelu" | "gelu_stable" => {
                    let v = format!("gelu_{m}_{t}");
                    let arg = format!(
                        "{pre} * 0.7978845608028654 * (1.0 + {pre} * {pre} * 0.044715)"
                    );
                    let expr = if epilogue == "gelu" {
                        // Clamp before native tanh so Metal/WARP backends whose
                        // tanh lowers to sinh/cosh never produce inf/inf = NaN;
                        // tanh(±15.0) is already bit-exact ±1.0 in f32.
                        format!("tanh(clamp({arg}, -15.0, 15.0))")
                    } else {
                        format!("tanh_stable({arg})")
                    };
                    store.push_str(&format!(
                        "            let {v} = 0.5 * {pre} * (1.0 + {expr});\n"
                    ));
                    v
                }
                _ => unreachable!(),
            };
            store.push_str(&format!("            y[{t}u * p.rows + row] = {val};\n"));
        }
        store.push_str("        }\n");
    }
    let sg_idx = if subgroup {
        "    let sg_idx = lid.x / sg_size;\n"
    } else {
        ""
    };
    let stable = if epilogue == "gelu_stable" {
        tanh_stable_helper()
    } else {
        ""
    };
    format!(
        r#"struct Params {{ rows: u32, kg: u32, eps: f32, _pad: u32, }}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> nw: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> b: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
{shared}{bf16}{stable}
@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
{extra_builtins}) {{
{lane_setup}    let r0 = wg.x * 32u + rl * 2u;
    let in4 = p.kg * 2u;
{sq_decl}    for (var v = lid.x; v < in4; v = v + 128u) {{
{token_loads}{sq_loop}    }}
{sg_idx}    // Cooperative RMSNorm for all {tok} rows of this batch.
{norm}{acc_decl}    if (r0 < p.rows) {{
        let wb0 = r0 * p.kg;
        let wb1 = select(wb0, (r0 + 1u) * p.kg, r0 + 1u < p.rows);
        var g = lane;
        loop {{
            if (g >= p.kg) {{ break; }}
{body}            g = g + 16u;
        }}
    }}
{sum_assign}{reduce}    // Bias first, then the selected epilogue.
{store}}}
"#,
        bf16 = bf16_helpers(),
    )
}

pub fn gemv_add_vec4(tok: u32, subgroup: bool) -> String {
    assert!(tok == 2 || tok == 6);
    let (acc_decl, sum_assign, sg_reduce) = acc_parts(tok);
    let body = gemv_body(tok, false);
    let (shared, reduce) = if subgroup {
        (String::new(), sg_reduce)
    } else {
        portable_reduce(tok, 16)
    };
    let mut store = String::new();
    for m in 0..2u32 {
        let row = if m == 0 {
            "r0".to_string()
        } else {
            "r0 + 1u".to_string()
        };
        store.push_str(&format!("        if (lane == 0u && {row} < p.rows) {{\n            let row = {row};\n            let bias = b[row];\n"));
        for t in 0..tok {
            store.push_str(&format!(
                "            y[{t}u * p.rows + row] = res[{t}u * p.rows + row] + sum_{m}_{t} + bias;\n"
            ));
        }
        store.push_str("        }\n");
    }
    let (lane_setup, extra_builtins) = lane_setup(subgroup);
    format!(
        r#"struct Params {{ rows: u32, kg: u32, }}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read> res: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
{shared}{bf16}
@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
{extra_builtins}) {{
{lane_setup}    let r0 = wg.x * 16u + rl * 2u;
    let in4 = p.kg * 2u;
{acc_decl}    if (r0 < p.rows) {{
        let wb0 = r0 * p.kg;
        let wb1 = select(wb0, (r0 + 1u) * p.kg, r0 + 1u < p.rows);
        var g = lane;
        loop {{
            if (g >= p.kg) {{ break; }}
{body}            g = g + 16u;
        }}
    }}
{sum_assign}{reduce}{store}}}
"#,
        bf16 = bf16_helpers(),
    )
}

/// Grouped GPT-J RoPE + full attention with no KV cache.
pub fn small_group_rope_attend(subgroup: bool) -> String {
    let mut qk_rotate = String::new();
    let shared = if subgroup {
        qk_rotate.push_str("    let partial_sum = subgroupAdd(q0 * k0 + q1 * k1);\n");
        qk_rotate.push_str("    if (sg_id == 0u) { sg_red[lid.x / sg_size] = partial_sum; }\n");
        qk_rotate.push_str("    workgroupBarrier();\n    var tot = 0.0;\n");
        qk_rotate.push_str(
            "    if (lid.x == 0u) {\n        let n_sg = (32u + sg_size - 1u) / sg_size;\n",
        );
        qk_rotate.push_str("        for (var k = 0u; k < n_sg; k = k + 1u) { tot = tot + sg_red[k]; }\n        sc[k_pos] = tot * p.scale;\n    }\n    workgroupBarrier();\n");
        "var<workgroup> sg_red: array<f32, 4>;\nvar<workgroup> sc: array<f32, 4>;\nvar<workgroup> wgt: array<f32, 4>;\n".to_string()
    } else {
        qk_rotate.push_str("    red[lid.x] = q0 * k0 + q1 * k1;\n    workgroupBarrier();\n");
        for step in [16u32, 8, 4, 2, 1] {
            qk_rotate.push_str(&format!(
                "    if (lid.x < {step}u) {{ red[lid.x] = red[lid.x] + red[lid.x + {step}u]; }}\n    workgroupBarrier();\n"
            ));
        }
        qk_rotate.push_str(
            "    if (lid.x == 0u) { sc[k_pos] = red[0] * p.scale; }\n    workgroupBarrier();\n",
        );
        "var<workgroup> red: array<f32, 32>;\nvar<workgroup> sc: array<f32, 4>;\nvar<workgroup> wgt: array<f32, 4>;\n".to_string()
    };
    let extra_builtins = if subgroup {
        "    @builtin(subgroup_size) sg_size: u32,\n    @builtin(subgroup_invocation_id) sg_id: u32,\n"
    } else {
        ""
    };
    format!(
        r#"struct Params {{ group: u32, n_heads: u32, scale: f32, _pad: u32, }}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read> cos_t: array<f32>;
@group(0) @binding(3) var<storage, read> sin_t: array<f32>;
@group(0) @binding(4) var<storage, read_write> attn: array<f32>;
{shared}
@compute @workgroup_size(32)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
{extra_builtins}) {{
    let head = wg.x;
    let q_row = wg.y;
    let g = p.group;
    let i = lid.x;
    let gbase = (q_row / g) * g;
    let q_pos = q_row - gbase;
    let hstride = p.n_heads * 64u;
    let qkv_stride = 3u * hstride;
    let qbase = q_row * qkv_stride + head * 64u + 2u * i;
    let qc = cos_t[q_pos * 32u + i];
    let qs = sin_t[q_pos * 32u + i];
    let q0v = qkv[qbase];
    let q1v = qkv[qbase + 1u];
    let q0 = q0v * qc - q1v * qs;
    let q1 = q1v * qc + q0v * qs;
    for (var k_pos = 0u; k_pos < g; k_pos = k_pos + 1u) {{
        let k_row = gbase + k_pos;
        let kbase = k_row * qkv_stride + hstride + head * 64u + 2u * i;
        let kc = cos_t[k_pos * 32u + i];
        let ks = sin_t[k_pos * 32u + i];
        let k0v = qkv[kbase];
        let k1v = qkv[kbase + 1u];
        let k0 = k0v * kc - k1v * ks;
        let k1 = k1v * kc + k0v * ks;
{qk_rotate}    }}
    var mx = sc[0];
    for (var k = 1u; k < g; k = k + 1u) {{ mx = max(mx, sc[k]); }}
    if (lid.x == 0u) {{
        for (var k = 0u; k < g; k = k + 1u) {{ wgt[k] = exp(sc[k] - mx); }}
    }}
    workgroupBarrier();
    var den = 0.0;
    for (var k = 0u; k < g; k = k + 1u) {{ den = den + wgt[k]; }}
    var acc0 = 0.0;
    var acc1 = 0.0;
    for (var k_pos = 0u; k_pos < g; k_pos = k_pos + 1u) {{
        let k_row = gbase + k_pos;
        let vbase = k_row * qkv_stride + 2u * hstride + head * 64u + 2u * i;
        let wv = wgt[k_pos];
        acc0 = acc0 + wv * qkv[vbase];
        acc1 = acc1 + wv * qkv[vbase + 1u];
    }}
    let ybase = q_row * hstride + head * 64u + 2u * i;
    attn[ybase] = acc0 / den;
    attn[ybase + 1u] = acc1 / den;
}}
"#
    )
}
