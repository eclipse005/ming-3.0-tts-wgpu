//! Headless Stage 1 checks: no GPU and no model weights required.

use ming_tts_wgpu::gpu::DevicePref;
use ming_tts_wgpu::shaders;
use ming_tts_wgpu::weights::{DType, Weights};

#[test]
fn all_shaders_pass_naga_and_16kib_limit() {
    let all = shaders::all_shaders();
    assert!(all.len() >= 27);
    for spec in &all {
        let bytes = shaders::validate_shader_wgsl(spec)
            .unwrap_or_else(|e| panic!("shader {}: {e:?}", spec.name));
        assert!(bytes <= 16_384, "shader {} uses {bytes} B", spec.name);
    }
}

#[test]
fn f16_shaders_only_widen_weights_and_keep_f32_state() {
    let all = shaders::all_shaders();
    let f16_shaders: Vec<_> = all.iter().filter(|s| s.uses_f16).collect();
    assert!(
        f16_shaders.iter().any(|s| s.name == "GEMM_F16W_64X64"),
        "GEMM_F16W_64X64 must be registered and use f16"
    );
    for spec in f16_shaders {
        assert!(
            spec.wgsl.starts_with("enable f16;"),
            "{} must declare `enable f16;` first",
            spec.name
        );
        assert!(
            spec.wgsl.contains("vec4<f32>("),
            "{} must explicitly widen loaded weights",
            spec.name
        );
        // FP16 storage is weights-only and read-only; no f16 outputs or
        // activations are ever declared.
        let read_write_f16 = spec.wgsl.contains("read_write> f16")
            || spec.wgsl.contains("read_write> vec4<f16>")
            || spec.wgsl.contains("read_write> array<f16>")
            || spec.wgsl.contains("read_write> array<vec4<f16>");
        assert!(
            !read_write_f16,
            "{} must not declare a read_write f16 storage buffer",
            spec.name
        );
    }
}

#[test]
fn device_pref_parse_all_forms() {
    use DevicePref::*;
    assert_eq!(DevicePref::parse("").unwrap(), Auto);
    assert_eq!(DevicePref::parse("auto").unwrap(), Auto);
    assert_eq!(DevicePref::parse("gpu").unwrap(), Auto);
    assert_eq!(DevicePref::parse("cpu").unwrap(), Cpu);
    assert_eq!(DevicePref::parse("igpu").unwrap(), Integrated);
    assert_eq!(DevicePref::parse("integrated").unwrap(), Integrated);
    assert_eq!(DevicePref::parse("intel").unwrap(), Integrated);
    assert_eq!(DevicePref::parse("d").unwrap(), Discrete);
    assert_eq!(DevicePref::parse("nvidia").unwrap(), Discrete);
    assert_eq!(DevicePref::parse("cuda:0").unwrap(), Discrete);
    assert_eq!(
        DevicePref::parse("vulkan").unwrap(),
        Backend(wgpu::Backend::Vulkan, None)
    );
    assert_eq!(
        DevicePref::parse("vulkan:1").unwrap(),
        Backend(wgpu::Backend::Vulkan, Some(1))
    );
    assert_eq!(
        DevicePref::parse("metal:0").unwrap(),
        Backend(wgpu::Backend::Metal, Some(0))
    );
    assert_eq!(
        DevicePref::parse("gl").unwrap(),
        Backend(wgpu::Backend::Gl, None)
    );
    assert_eq!(
        DevicePref::parse("gles:2").unwrap(),
        Backend(wgpu::Backend::Gl, Some(2))
    );
    assert_eq!(DevicePref::parse("#0").unwrap(), Index(0));
    assert_eq!(DevicePref::parse("#2").unwrap(), Index(2));
    assert_eq!(DevicePref::parse("P104").unwrap(), Name("p104".into()));
    assert!(DevicePref::parse("??").is_err());
}

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for v in values {
        let bits = (v.to_bits() >> 16) as u16;
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

#[test]
fn weights_zero_copy_roundtrip() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::temp_dir().join(format!("ming-stage1-weights-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("model.safetensors");
    let tensors = vec![
        (
            "f",
            "F32",
            vec![2usize, 2],
            [1.0f32, 2.0, 3.0, 4.0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        ),
        (
            "be",
            "BF16",
            vec![2usize, 2],
            bf16_bytes(&[1.0, 2.0, 3.0, 4.0]),
        ),
        ("bo", "BF16", vec![3usize], bf16_bytes(&[1.0, 2.0, 3.0])),
    ];
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in &tensors {
        header.insert(
            (*name).to_string(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [data.len(), data.len() + bytes.len()],
            }),
        );
        data.extend_from_slice(bytes);
    }
    let header = serde_json::to_string(&header)?;
    let mut file = Vec::new();
    file.extend_from_slice(&(header.len() as u64).to_le_bytes());
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(&data);
    std::fs::write(&path, &file)?;

    let w = Weights::load(&path)?;
    let f = w.get("f")?;
    assert_eq!(f.shape, &[2, 2]);
    assert_eq!(f.dtype, DType::F32);
    assert_eq!(f.to_f32()?, vec![1.0, 2.0, 3.0, 4.0]);

    let be = w.get("be")?;
    assert_eq!(be.dtype, DType::Bf16);
    assert_eq!(be.to_f32()?, vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(be.bf16_raw_bytes()?, bf16_bytes(&[1.0, 2.0, 3.0, 4.0]));
    assert_eq!(be.to_bf16_packed_u32()?.len(), 2);

    let bo = w.get("bo")?;
    assert_eq!(bo.to_f32()?, vec![1.0, 2.0, 3.0]);
    assert_eq!(bo.bf16_raw_bytes()?.len(), 6);
    assert_eq!(bo.to_bf16_packed_u32()?.len(), 2);
    std::fs::remove_dir_all(&dir)?;
    Ok(())
}
