# Ming-3.0-tts wgpu

**用 Rust + wgpu 跑 Ming-3.0-tts 语音合成。**

[![GitHub stars](https://img.shields.io/github/stars/eclipse005/ming-3.0-tts-wgpu?style=flat-square&logo=github&color=f59e0b)](https://github.com/eclipse005/ming-3.0-tts-wgpu/stargazers) [![GitHub forks](https://img.shields.io/github/forks/eclipse005/ming-3.0-tts-wgpu?style=flat-square&logo=github)](https://github.com/eclipse005/ming-3.0-tts-wgpu/network/members) [![Build](https://img.shields.io/github/actions/workflow/status/eclipse005/ming-3.0-tts-wgpu/build.yml?branch=main&style=flat-square&label=build)](https://github.com/eclipse005/ming-3.0-tts-wgpu/actions/workflows/build.yml) [![License](https://img.shields.io/github/license/eclipse005/ming-3.0-tts-wgpu?style=flat-square&color=16a34a)](LICENSE)

[![Windows](https://img.shields.io/badge/Windows-x64-0078D6?style=flat-square)](#安装) [![Linux](https://img.shields.io/badge/Linux-x86__64-FCC624?style=flat-square&logo=linux&logoColor=111111)](#安装) [![macOS](https://img.shields.io/badge/macOS-Apple%20Silicon-111111?style=flat-square&logo=apple&logoColor=white)](#安装)

[English](README.md) · **简体中文**

[Ming-3.0-tts-0.5b](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5b) 的轻量级跨平台
Rust 实现，使用 [wgpu](https://github.com/gfx-rs/wgpu) 做 GPU 加速。

目标很简单：让 Ming-3.0-tts **在本地原生运行** —— 运行时不需要 Python、不需要 PyTorch，
也不需要 CUDA toolkit。

### 特性

* 🦀 纯 Rust —— 一个二进制，不需要额外环境
* 🎮 wgpu GPU 加速（Vulkan / Metal / GL）
* 🖥️ Windows / macOS / Linux
* ⚡ 手写 CPU 后端：不用任何 NN 框架，只有 rayon 和一个权重复用 GEMM
* 📦 离线本地推理
* 🔁 常驻 worker：2.9 GB 权重只加载一次，之后按行喂 JSON 请求
* 🗣️ 0.5b 模型的全部 task 模式 —— `TTS`、`SEED`、`PLAIN`、`MULTILINGUAL`、`BASIC`、
  `EMOTION`、`DIALECT`、`IP`、`VOICE_DESIGN`、`STYLE`、`FREEFORM`
* 🎙️ 声音克隆：给一段参考录音，或者给预计算好的 `.pt` 说话人向量
* 🗂️ 内置 241 个官方 IP 音色，零加载目录查询（CLI `voices`、`--voice`、worker `list_voices`）
* ✂️ 按句切分长文本，并复刻参考实现的 STYLE 首片重条件
* 🔤 中英文本规范化：参考实现那套 pynini FST 链 + 正则规则层 + inflect 风格英文数字措辞
* 🧪 自带一套冒烟测试，以及下面那张逐阶段误差实测表

### 安装

```bash
git clone https://github.com/eclipse005/ming-3.0-tts-wgpu.git
cd ming-3.0-tts-wgpu
cargo build --release        # target/release/ming-tts-wgpu
```

需要较新的 stable Rust（edition 2021）和一个支持 Vulkan / Metal / GL 的显卡驱动。
**编译**不需要 CUDA toolkit、Python 环境或模型文件。

| 依赖 | 什么时候需要 |
|---|---|
| `onnxruntime` | 不需要。CAMPlus 说话人编码（`--use_spk_emb` + 提示音频）已用纯 Rust 直接读取 `campplus.onnx` 原生运行。 |
| `tn_data/` | 已随仓库提供：文本规范化用的 pynini 编译自动机。`MING_TN_DIR` 可以换路径，`--no_text_normalization` 可以跳过。 |

### 模型下载

权重**不在**本仓库里。下载 0.5b checkpoint（版权归原作者）后把目录原样传给
`--model_path`：

* [inclusionAI/Ming-3.0-tts-0.5b](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5b)（Hugging Face）
* [inclusionAI/Ming-3.0-tts-0.5b](https://modelscope.cn/models/inclusionAI/Ming-3.0-tts-0.5b)（ModelScope）

目录里需要有 `model.safetensors`、`tokenizer.json`、`config.json`、`campplus.onnx`
以及 `audio/` 下的 audio tokenizer 张量。

### 快速上手

```bash
ming-tts-wgpu synth \
  --model_path ./Ming-3.0-tts-0.5b \
  --task TTS \
  --text "今天天气真不错，我们一起去公园散步吧。" \
  --output ./hello.wav
```

运行时会打印实际用的适配器、分片数、每片的解码 / VAE 耗时和停止步，最后写一个
44.1 kHz 单声道 WAV。

用内置 IP 音色的快捷方式（`--voice` 自动展开为
`--task IP --ip <音色名> --use_zero_spk_emb`）：

```bash
ming-tts-wgpu voices                    # 列出全部 241 个内置音色
ming-tts-wgpu voices --query 悟空        # 按音色名 / 描述搜索
ming-tts-wgpu voices --lang en --json   # 机器可读 JSON

ming-tts-wgpu synth \
  --model_path ./Ming-3.0-tts-0.5b \
  --voice 悟空 \
  --text "俺老孙来也！呔，妖怪，吃俺老孙一棒！" \
  --output ./wukong.wav
```

`voices` 不加载权重、不占显存。目录来自 [官方音色文档](https://github.com/inclusionAI/Ming-3.0-tts/blob/main/cookbooks/instructions.md)，
对应权重里学过的 `ip` 值；带情感变体的音色传完整标识符（如 `灵晓声_高兴`），
其中 `生气` 与 `--emotion 愤怒` 不是同一个值。

克隆一个音色：

```bash
ming-tts-wgpu synth --model_path ./Ming-3.0-tts-0.5b --task TTS \
  --text "今天天气真不错。" --output ./cloned.wav \
  --prompt_wav_path ./reference.wav \
  --prompt_text "诶，你今天有空吗？我们能不能聊聊这件事啊？"
```

| 参数 | 说明 |
|---|---|
| `--model_path <dir>` | 模型目录（必填） |
| `--task <name>` | `TTS`（默认）、`SEED`、`PLAIN`、`MULTILINGUAL`、`BASIC`、`EMOTION`、`DIALECT`、`IP`、`VOICE_DESIGN`、`STYLE`、`FREEFORM` |
| `--text <str>` / `--output <file>` | 要合成的文本和写出的 WAV |
| `--device <name>` | `cuda:0`（独显，默认）、`igpu`、`cpu`（手写后端，不走 wgpu）；`devices` 子命令列出适配器 |
| `--seed <n>` | 采样种子，默认 1895（与参考实现同 seed） |
| `--language_id <code>` | `zh`、`en`、`ja`、`ko`、`de`、`fr`、`es` —— 非中英会跳过中英规范化 |
| `--instruction <str>` | 自然语言风格指令（`FREEFORM`） |
| `--speed/--pitch/--volume/--emotion/--dialect/--style/--ip` | 各种控制（`BASIC`、`EMOTION`、`DIALECT`、`IP`、`STYLE`） |
| `--voice <name>` | 内置 IP 音色快捷参数（等价于 `--task IP --ip <name> --use_zero_spk_emb`）；可用 `voices` 查看 |
| `--prompt_wav_path <wav>` / `--prompt_text <str>` | 克隆用的声学提示 |
| `--spk_emb_path <pt>` / `--use_spk_emb` / `--use_zero_spk_emb` | 预计算说话人向量 / 从提示音算 CAMPlus / 零说话人槽位 |
| `--max_length <n>` | 分片阈值（字符数），默认 24 |
| `--max_decode_steps <n>` | 自回归循环的安全上限，默认 1000 |
| `--cfg <f>` / `--sigma <f>` / `--temperature <f>` | 采样参数，默认 2.0 / 0.25 / 0.0 |
| `--no_text_normalization` / `--raw_text` / `--no_trim_silence` | 关掉规范化 / 不切分 / 不裁尾静音 |

参数面和上游 `infer.py` 完全一致，连 snake_case 拼写都一样。

### Worker

`synth` 每合成一句都要付一次 2.9 GB 的加载；`worker` 只付一次，之后按行服务请求，
这才是配音任务或编辑器要的形态：

```bash
ming-tts-wgpu worker --model_path ./Ming-3.0-tts-0.5b --device cuda:0 <<'EOF'
{"id":"1","task":"TTS","text":"今天天气真不错。","output":"./one.wav"}
{"id":"2","task":"TTS","text":"我们一起去公园散步吧。","output":"./two.wav"}
{"cmd":"shutdown"}
EOF
```

请求里可以带 `synth::Args` 的任意字段（snake_case，和命令行参数同名）；`model_path` 和 `device` 永远取自 worker 自己的命令行。响应是一行一个、以 `@@MING@@` 开头。`{"cmd":"ping"}` 回 `{"event":"pong"}`，`{"cmd":"list_voices"}` 返回内置音色目录（可带 `query` / `lang` / `gender` 过滤），`{"cmd":"shutdown"}` 结束循环，单条请求失败只回 `ok:false`，会话继续跑。

### 库

二进制只是这个 crate 的薄壳；进程内调用可以完全跳过子进程、socket 和序列化协议：

```rust
use ming_tts_wgpu::{synth, voices};

for v in voices::search("悟空") {
    println!("{}: {:?}", v.ip, v.description);
}

let mut args = synth::Args::default();
args.model_path = "./Ming-3.0-tts-0.5b".into();
args.device = "cuda:0".into();
let mut engine = synth::Engine::load(&args, true)?;   // 只加载一次，VAE 编码器常驻

args.task = "TTS".into();
args.text = "今天天气真不错。".into();
args.output = "./hello.wav".into();
let plan = synth::plan(&args)?;                        // 每句都走这一步
engine.synthesize(&args, &plan)?;
```

`Engine` 内部持有 `Rc`，因此**不是 `Send`**：请留在创建它的线程上，用 channel 驱动。

### 为什么选择 wgpu？

不依赖 CUDA 或任何厂商专用运行时，用 **wgpu** 做 GPU 抽象，所以同一个 Rust 二进制能在
NVIDIA、AMD、Intel、Apple 和软件适配器上跑。某些 kernel 在独显和核显上受限于不同的东西，
移植按适配器类别选调参；`--device cpu` 则走同一套 pipeline 的手写主机实现，而不是换一个模型。

DX12 是**有意**编译掉的：wgpu 30 默认的 `dx12` 后端会拉 `windows = 0.62`，和
`gpu-allocator` 在固定 `windows 0.61` 的宿主里编不过。宿主需要就自己把 feature 加回来，
推理结果不受影响。

### 项目状态

对照 `infer.py` 功能已经完整：参数面、全部 task 模式、分片、克隆、零说话人、STYLE
首片重条件、文本规范化和常驻 worker。流式没有做，因为 `infer.py` 本身也没暴露。

### 相关项目

* [Ming-3.0-tts](https://github.com/inclusionAI/Ming-3.0-tts) —— 官方模型、参考实现和 task cookbook
* [wgpu](https://github.com/gfx-rs/wgpu)
* [qwen3-asr-wgpu](https://github.com/eclipse005/qwen3-asr-wgpu) —— 兄弟语音移植项目，本项目的 CPU 后端和 kernel 思路来自它

### 许可证

MIT，与上游一致。

本仓库是加载并运行官方发布的 Ming-3.0-tts-0.5b 权重的**独立 Rust 推理实现**，
不是 inclusionAI 的官方发布，也与原作者无隶属关系。模型权重和编译好的文本规范化自动机
仍归各自所有者，遵循其原始条款。
