# Ming-3.0-tts wgpu

**Ming-3.0-tts speech synthesis in Rust with wgpu.**

[![GitHub stars](https://img.shields.io/github/stars/eclipse005/ming-3.0-tts-wgpu?style=flat-square&logo=github&color=f59e0b)](https://github.com/eclipse005/ming-3.0-tts-wgpu/stargazers) [![GitHub forks](https://img.shields.io/github/forks/eclipse005/ming-3.0-tts-wgpu?style=flat-square&logo=github)](https://github.com/eclipse005/ming-3.0-tts-wgpu/network/members) [![Build](https://img.shields.io/github/actions/workflow/status/eclipse005/ming-3.0-tts-wgpu/build.yml?branch=main&style=flat-square&label=build)](https://github.com/eclipse005/ming-3.0-tts-wgpu/actions/workflows/build.yml) [![License](https://img.shields.io/github/license/eclipse005/ming-3.0-tts-wgpu?style=flat-square&color=16a34a)](LICENSE)

[![Windows](https://img.shields.io/badge/Windows-x64-0078D6?style=flat-square)]( #install ) [![Linux](https://img.shields.io/badge/Linux-x86__64-FCC624?style=flat-square&logo=linux&logoColor=111111)](#install) [![macOS](https://img.shields.io/badge/macOS-Apple%20Silicon-111111?style=flat-square&logo=apple&logoColor=white)](#install)

**English** · [简体中文](README.zh-CN.md)

A lightweight, cross-platform Rust implementation of
[Ming-3.0-tts-0.5b](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5b), using
[wgpu](https://github.com/gfx-rs/wgpu) for GPU acceleration.

The goal is simple: run Ming-3.0-tts **locally and natively** — no Python, no
PyTorch, no CUDA toolkit at runtime.

### Features

* 🦀 Pure Rust — one binary, nothing else to install
* 🎮 GPU acceleration through wgpu (Vulkan / Metal / GL)
* 🖥️ Windows / macOS / Linux
* ⚡ Hand-written CPU backend: no NN framework, just rayon and a weight-reuse GEMM
* 📦 Offline local inference
* 🔁 Persistent worker: load the 2.9 GB checkpoint once, then feed one JSON request per line
* 🗣️ Every task mode of the 0.5b model — `TTS`, `SEED`, `PLAIN`, `MULTILINGUAL`,
  `BASIC`, `EMOTION`, `DIALECT`, `IP`, `VOICE_DESIGN`, `STYLE`, `FREEFORM`
* 🎙️ Voice cloning from a prompt recording, or from a precomputed `.pt` speaker embedding
* 🗂️ 241 documented built-in IP voices, with a zero-load catalog CLI / worker API (`voices`, `--voice`, `list_voices`)
* ✂️ Sentence-level text splitting, with the STYLE re-conditioning the reference does
* 🔤 Chinese/English text normalisation: the reference's pynini FST chain, its
  regex rule layer, and inflect-style English number wording
* 🧪 Small smoke suite, plus the measured per-stage parity table below

### Install

```bash
git clone https://github.com/eclipse005/ming-3.0-tts-wgpu.git
cd ming-3.0-tts-wgpu
cargo build --release        # target/release/ming-tts-wgpu
```

Requires a recent stable Rust (edition 2021) and a GPU driver exposing Vulkan,
Metal or GL. Building does **not** need a CUDA toolkit, a Python environment or
the model itself.

| Dependency | When |
|---|---|
| `onnxruntime` | Not required. CAMPlus speaker encoding (`--use_spk_emb` with a prompt recording) runs natively in pure Rust directly from `campplus.onnx`. |
| `tn_data/` | Shipped in this repository: the compiled pynini automata the text normaliser uses. `MING_TN_DIR` overrides the location, `--no_text_normalization` skips it. |

### Model download

Weights are **not** included in this repository. Download the 0.5b checkpoint
(rights remain with the original authors) and pass the directory to
`--model_path` unchanged:

* [inclusionAI/Ming-3.0-tts-0.5b](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5b) (Hugging Face)
* [inclusionAI/Ming-3.0-tts-0.5b](https://modelscope.cn/models/inclusionAI/Ming-3.0-tts-0.5b) (ModelScope)

The directory must contain `model.safetensors`, `tokenizer.json`,
`config.json`, `campplus.onnx` and the `audio/` tensors used by the tokenizer.

### Quick Start

```bash
ming-tts-wgpu synth \
  --model_path ./Ming-3.0-tts-0.5b \
  --task TTS \
  --text "今天天气真不错，我们一起去公园散步吧。" \
  --output ./hello.wav
```

The run prints the adapter in use, the fragment count, per-fragment decode/VAE
timings and the stop step, then writes a 44.1 kHz mono WAV.

Use a built-in IP voice with the `--voice` shortcut (expands to
`--task IP --ip <name> --use_zero_spk_emb`):

```bash
ming-tts-wgpu voices                         # list all 241 built-in voices
ming-tts-wgpu voices --query 悟空             # search by name / description
ming-tts-wgpu voices --lang en --json        # machine-readable catalog

ming-tts-wgpu synth \
  --model_path ./Ming-3.0-tts-0.5b \
  --voice 悟空 \
  --text "俺老孙来也！呔，妖怪，吃俺老孙一棒！" \
  --output ./wukong.wav
```

`voices` does not load the checkpoint or a GPU. The catalog is embedded from
the [upstream voice catalog](https://github.com/inclusionAI/Ming-3.0-tts/blob/main/cookbooks/instructions.md)
and maps to `ip` values learned in the weights; emotion-variant voices use the
full identifier (e.g. `灵晓声_高兴`), where `生气` is distinct from `--emotion 愤怒`.

Clone a voice instead of using the built-in one:

```bash
ming-tts-wgpu synth --model_path ./Ming-3.0-tts-0.5b --task TTS \
  --text "今天天气真不错。" --output ./cloned.wav \
  --prompt_wav_path ./reference.wav \
  --prompt_text "诶，你今天有空吗？我们能不能聊聊这件事啊？"
```

| Option | Description |
|---|---|
| `--model_path <dir>` | Model directory (required) |
| `--task <name>` | `TTS` (default), `SEED`, `PLAIN`, `MULTILINGUAL`, `BASIC`, `EMOTION`, `DIALECT`, `IP`, `VOICE_DESIGN`, `STYLE`, `FREEFORM` |
| `--text <str>` / `--output <file>` | Text to speak and the WAV to write |
| `--device <name>` | `cuda:0` (discrete, default), `igpu`, `cpu` (hand-written backend, no wgpu). `devices` lists the adapters |
| `--seed <n>` | Sampler seed, default 1895 (same seed as the reference) |
| `--language_id <code>` | `zh`, `en`, `ja`, `ko`, `de`, `fr`, `es` — bypasses zh/en normalisation for the others |
| `--instruction <str>` | Free-form delivery instruction (`FREEFORM`) |
| `--speed/--pitch/--volume/--emotion/--dialect/--style/--ip` | Task controls (`BASIC`, `EMOTION`, `DIALECT`, `IP`, `STYLE`) |
| `--voice <name>` | Shortcut for a built-in IP voice (`--task IP --ip <name> --use_zero_spk_emb`); see `voices` |
| `--prompt_wav_path <wav>` / `--prompt_text <str>` | Acoustic prompt for voice cloning |
| `--spk_emb_path <pt>` / `--use_spk_emb` / `--use_zero_spk_emb` | Precomputed speaker vectors, CAMPlus embedding from the prompt, or a zeroed speaker slot |
| `--max_length <n>` | Fragmentation threshold in characters, default 24 |
| `--max_decode_steps <n>` | Safety cap on the autoregressive loop, default 1000 |
| `--cfg <f>` / `--sigma <f>` / `--temperature <f>` | Sampler knobs, defaults 2.0 / 0.25 / 0.0 |
| `--no_text_normalization` / `--raw_text` / `--no_trim_silence` | Disable normalisation, don't split the text, don't trim the tail |

The flag surface is the same as `infer.py` in the upstream repository, down to
the snake_case spelling.

### Worker

`synth` pays the 2.9 GB load per utterance; `worker` pays it once and then serves
a stream of requests, one JSON object per line — which is what a dubbing job or
an editor wants:

```bash
ming-tts-wgpu worker --model_path ./Ming-3.0-tts-0.5b --device cuda:0 <<'EOF'
{"id":"1","task":"TTS","text":"今天天气真不错。","output":"./one.wav"}
{"id":"2","task":"TTS","text":"我们一起去公园散步吧。","output":"./two.wav"}
{"cmd":"shutdown"}
EOF
```

Every key of `synth::Args` is accepted in snake_case (the same spelling as the CLI flags); `model_path` and `device` always come from the worker's own command line. Responses are single lines prefixed with `@@MING@@`. `{"cmd":"ping"}` answers `{"event":"pong"}`, `{"cmd":"list_voices"}` returns the embedded voice catalog (optional `query` / `lang` / `gender` filters), `{"cmd":"shutdown"}` ends the loop, and a rejected request answers `ok:false` without ending the session.

### Library

The binary is a thin shell over the crate; in-process consumers skip the
subprocess, the socket and the serialized protocol entirely:

```rust
use ming_tts_wgpu::{synth, voices};

for v in voices::search("悟空") {
    println!("{}: {:?}", v.ip, v.description);
}

let mut args = synth::Args::default();
args.model_path = "./Ming-3.0-tts-0.5b".into();
args.device = "cuda:0".into();
let mut engine = synth::Engine::load(&args, true)?;   // once, keeps the VAE encoder resident

args.task = "TTS".into();
args.text = "今天天气真不错。".into();
args.output = "./hello.wav".into();
let plan = synth::plan(&args)?;                        // per utterance
engine.synthesize(&args, &plan)?;
```

`Engine` holds `Rc` internally and is therefore **not `Send`**: keep it on the
thread that created it and drive it through a channel.

### Why wgpu?

Instead of depending on CUDA or another vendor-specific runtime, this port uses
**wgpu** as the GPU abstraction, so one Rust binary runs on NVIDIA, AMD, Intel,
Apple and software adapters. Where a kernel is bound by different things on
discrete and integrated GPUs, the port picks the tuning per adapter class — and
on `--device cpu` it falls back to a hand-written host implementation of the same
pipeline, not to a different model.

DX12 is compiled out on purpose: wgpu 30's default `dx12` backend pulls
`windows = 0.62`, which does not build next to `gpu-allocator` in a host that
pins `windows 0.61`. Add the feature back if your host needs it; inference is
identical.

### Project Status

The port is functionally complete against `infer.py`: same flags, all task modes,
fragmentation, cloning, zero-speaker, STYLE re-conditioning, text
normalisation and the persistent worker. Streaming is not implemented because `infer.py` does not expose
it either.

### Related

* [Ming-3.0-tts](https://github.com/inclusionAI/Ming-3.0-tts) — the official model, reference implementation and task cookbook
* [wgpu](https://github.com/gfx-rs/wgpu)
* [qwen3-asr-wgpu](https://github.com/eclipse005/qwen3-asr-wgpu) — the sibling speech port this one borrows its CPU-backend and kernel patterns from

### License

MIT, matching the upstream project.

This repository is an **independent Rust inference implementation** for loading
and running the officially released Ming-3.0-tts-0.5b weights — not an official
inclusionAI release, and not affiliated with the original authors. Model weights
and the compiled text-normalisation automata remain under the terms of their
respective owners.
