//! Registry of every WGSL shader used by the engine, plus static validation.
//!
//! `gpu_check` and the headless test suite use this module so a shader cannot
//! be compiled by wgpu behind a backend-specific parse path and silently fail
//! elsewhere. Naga validates syntax, types and barrier uniformity; the layout
//! check enforces the conservative 16 KiB `var<workgroup>` ceiling.

use anyhow::{anyhow, bail, Context, Result};

mod attention;
mod dit_fused;
mod elementwise;
mod gemv;
mod gemv_t1;
mod gemv_t6;
mod llm_fused;
mod prefill;

pub use attention::{flash_attention_f32, flash_attention_sg_f32, ATTEND_SIMPLE, KV_WRITE, ROPE};
pub use dit_fused::{gemv_add_vec4, rmsnorm_gemv_vec4, small_group_rope_attend};
pub use elementwise::{
    ADD, APPEND_LATENT_HIST, CFM_STEP, EXTRACT_STRIDED_ROWS, GELU_TANH, GELU_TANH_STABLE,
    LINEAR_UPSAMPLE, PACK3, PACK6, PACK_AGG_BATCH, PACK_CLS_ROWS, RMSNORM, RMSNORM_SG,
    RMSNORM_TWO_ROWS, RMSNORM_TWO_ROWS_SG, SILU_MUL, STOP_HEAD_F32, STOP_HEAD_F32_SG,
};
pub use gemv::{GEMV_BF16W, GEMV_MROW, GEMV_MROW_T4, GEMV_MROW_T8};
pub use gemv_t1::{gemv_t1_vec4, gemv_t1_vec4_sg};
pub use gemv_t6::{gemv_t6_vec4, gemv_t6_vec4_sg, GEMV_V4_T6};
pub use llm_fused::{
    gemv_t1_add_vec4, rmsnorm_gemv_t1_vec4, rope_kv_attend_gqa_t1, silu_down_add_t1_vec4,
    SILU_MUL_PACKED, SPLIT_QKV,
};
pub use prefill::{GEMM_BF16_64X64, GEMM_F16W_64X64};

pub struct ShaderSpec {
    pub name: String,
    pub wgsl: String,
    pub uses_subgroup: bool,
    pub uses_f16: bool,
}

fn spec(name: &str, wgsl: &str) -> ShaderSpec {
    ShaderSpec {
        name: name.to_string(),
        wgsl: wgsl.to_string(),
        uses_subgroup: wgsl.contains("subgroup"),
        // `bf16` contains the substring `f16`, so require a word boundary.
        uses_f16: wgsl.match_indices("f16").any(|(i, _)| {
            i == 0
                || (!wgsl.as_bytes()[i - 1].is_ascii_alphanumeric()
                    && wgsl.as_bytes()[i - 1] != b'_')
        }),
    }
}

/// Every shader constant and generated variant compiled anywhere in the crate.
pub fn all_shaders() -> Vec<ShaderSpec> {
    vec![
        spec("RMSNORM", RMSNORM),
        spec("RMSNORM_SG", RMSNORM_SG),
        spec("RMSNORM_TWO_ROWS", RMSNORM_TWO_ROWS),
        spec("RMSNORM_TWO_ROWS_SG", RMSNORM_TWO_ROWS_SG),
        spec("STOP_HEAD_F32", STOP_HEAD_F32),
        spec("STOP_HEAD_F32_SG", STOP_HEAD_F32_SG),
        spec("SILU_MUL", SILU_MUL),
        spec("ADD", ADD),
        spec("PACK3", PACK3),
        spec("PACK6", PACK6),
        spec("GELU_TANH", GELU_TANH),
        spec("GELU_TANH_STABLE", GELU_TANH_STABLE),
        spec("CFM_STEP", CFM_STEP),
        spec("APPEND_LATENT_HIST", APPEND_LATENT_HIST),
        spec("LINEAR_UPSAMPLE", LINEAR_UPSAMPLE),
        spec("PACK_CLS_ROWS", PACK_CLS_ROWS),
        spec("EXTRACT_STRIDED_ROWS", EXTRACT_STRIDED_ROWS),
        spec("PACK_AGG_BATCH", PACK_AGG_BATCH),
        spec("ROPE", ROPE),
        spec("FLASH_ATTENTION_F32", &flash_attention_f32(false)),
        spec("FLASH_ATTENTION_SG_F32", &flash_attention_sg_f32()),
        spec("ATTEND_SIMPLE", ATTEND_SIMPLE),
        spec("KV_WRITE", KV_WRITE),
        spec("GEMV_BF16W", GEMV_BF16W),
        spec("GEMV_MROW", GEMV_MROW),
        spec("GEMV_MROW_T4", GEMV_MROW_T4),
        spec("GEMV_MROW_T8", GEMV_MROW_T8),
        spec("GEMV_V4_T6", GEMV_V4_T6),
        spec("GEMM_BF16_64X64", GEMM_BF16_64X64),
        spec("GEMM_F16W_64X64", GEMM_F16W_64X64),
        spec("gemv_t1_vec4(8,128,2)", &gemv_t1_vec4(8, 128, 2)),
        spec(
            "gemv_t1_vec4_sg(8,128,2)",
            &gemv_t1_vec4_sg(8, 128, 2, true),
        ),
        spec(
            "gemv_t6_vec4(8,128,2,2,false,6)",
            &gemv_t6_vec4(8, 128, 2, 2, false, 6),
        ),
        spec(
            "gemv_t6_vec4_sg(8,128,2,2,false,6)",
            &gemv_t6_vec4_sg(8, 128, 2, 2, false, 6, true),
        ),
        spec(
            "gemv_t6_vec4(8,128,2,2,true,12)",
            &gemv_t6_vec4(8, 128, 2, 2, true, 12),
        ),
        spec(
            "gemv_t6_vec4_sg(8,128,2,2,true,12)",
            &gemv_t6_vec4_sg(8, 128, 2, 2, true, 12, true),
        ),
        spec("rmsnorm_gemv_t6", &rmsnorm_gemv_vec4(6, "none", false)),
        spec("rmsnorm_gemv_t6_sg", &rmsnorm_gemv_vec4(6, "none", true)),
        spec("rmsnorm_gemv_t6_gelu", &rmsnorm_gemv_vec4(6, "gelu", false)),
        spec(
            "rmsnorm_gemv_t6_gelu_sg",
            &rmsnorm_gemv_vec4(6, "gelu", true),
        ),
        spec(
            "rmsnorm_gemv_t6_gelu_stable",
            &rmsnorm_gemv_vec4(6, "gelu_stable", false),
        ),
        spec(
            "rmsnorm_gemv_t6_gelu_stable_sg",
            &rmsnorm_gemv_vec4(6, "gelu_stable", true),
        ),
        spec("rmsnorm_gemv_t2", &rmsnorm_gemv_vec4(2, "none", false)),
        spec("rmsnorm_gemv_t2_sg", &rmsnorm_gemv_vec4(2, "none", true)),
        spec("rmsnorm_gemv_t2_gelu", &rmsnorm_gemv_vec4(2, "gelu", false)),
        spec(
            "rmsnorm_gemv_t2_gelu_sg",
            &rmsnorm_gemv_vec4(2, "gelu", true),
        ),
        spec(
            "rmsnorm_gemv_t2_gelu_stable",
            &rmsnorm_gemv_vec4(2, "gelu_stable", false),
        ),
        spec(
            "rmsnorm_gemv_t2_gelu_stable_sg",
            &rmsnorm_gemv_vec4(2, "gelu_stable", true),
        ),
        spec("gemv_t6_add", &gemv_add_vec4(6, false)),
        spec("gemv_t6_add_sg", &gemv_add_vec4(6, true)),
        spec("gemv_t2_add", &gemv_add_vec4(2, false)),
        spec("gemv_t2_add_sg", &gemv_add_vec4(2, true)),
        spec("small_group_rope_attend", &small_group_rope_attend(false)),
        spec("small_group_rope_attend_sg", &small_group_rope_attend(true)),
        spec("rmsnorm_gemv_t1", &rmsnorm_gemv_t1_vec4(false)),
        spec("rmsnorm_gemv_t1_sg", &rmsnorm_gemv_t1_vec4(true)),
        spec("rope_kv_attend_gqa_t1", &rope_kv_attend_gqa_t1(false)),
        spec("rope_kv_attend_gqa_t1_sg", &rope_kv_attend_gqa_t1(true)),
        spec("gemv_t1_add", &gemv_t1_add_vec4(false)),
        spec("gemv_t1_add_sg", &gemv_t1_add_vec4(true)),
        spec("silu_down_add_t1", &silu_down_add_t1_vec4(false)),
        spec("silu_down_add_t1_sg", &silu_down_add_t1_vec4(true)),
        spec("SPLIT_QKV", SPLIT_QKV),
        spec("SILU_MUL_PACKED", SILU_MUL_PACKED),
    ]
}

/// Parse, fully validate and measure a shader's total workgroup storage.
/// Returns the laid-out byte count (sum of aligned sizes of all workgroup
/// globals). No device or adapter is required.
pub fn validate_shader_wgsl(spec: &ShaderSpec) -> Result<u32> {
    if spec.wgsl.contains("enable subgroups") {
        bail!(
            "{} uses `enable subgroups`, which Naga/wgpu 30 reject",
            spec.name
        );
    }
    let module = naga::front::wgsl::parse_str(&spec.wgsl).map_err(|e| {
        anyhow!(
            "{}: WGSL parse: {}",
            spec.name,
            e.emit_to_string(&spec.wgsl)
        )
    })?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::SHADER_FLOAT16 | naga::valid::Capabilities::SUBGROUP,
    );
    validator
        .validate(&module)
        .with_context(|| format!("{}: Naga validation", spec.name))?;
    let ctx = module.to_ctx();
    let mut layouter = naga::proc::Layouter::default();
    layouter
        .update(ctx)
        .with_context(|| format!("{}: workgroup layout", spec.name))?;
    let mut total = 0u32;
    for (_, global) in module.global_variables.iter() {
        if global.space == naga::AddressSpace::WorkGroup {
            let layout = layouter[global.ty];
            total = total
                .checked_add(layout.to_stride())
                .ok_or_else(|| anyhow!("{}: workgroup-size overflow", spec.name))?;
        }
    }
    if total > 16_384 {
        bail!(
            "{}: workgroup storage {} B exceeds the 16,384 B limit",
            spec.name,
            total
        );
    }
    // All current shaders initialise every workgroup element they later read.
    // The shader registry is the single place where a future exception must be
    // reviewed explicitly.
    let _ = &module;
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_shaders_are_valid() {
        for spec in all_shaders() {
            validate_shader_wgsl(&spec).unwrap_or_else(|e| panic!("{}: {e:?}", spec.name));
        }
    }
}
