//! Smoke tests for a finished port: just enough to prove the front end and the
//! audio I/O still work, plus one end-to-end synthesis when a model is around.
//!
//! The numeric verification lives outside this repository: it compares against
//! goldens dumped from the Python reference (see README), which is not something
//! a source checkout can carry.

use crate::audio;

/// Resampling + WAV writing + reading back must round-trip the samples.
#[test]
fn wav_roundtrip() {
    let rate = 44100u32;
    let samples: Vec<f32> = (0..rate as usize)
        .map(|i| (i as f32 * 0.01).sin() * 0.5)
        .collect();
    let path = std::env::temp_dir().join("ming_tts_smoke_roundtrip.wav");
    let path = path.to_string_lossy().to_string();

    audio::write_wav(&path, &samples, rate).expect("write wav");
    let (got, got_rate) = audio::read_wav(&path).expect("read wav");
    assert_eq!(got_rate, rate);
    assert_eq!(got.len(), samples.len());
    for (a, b) in samples.iter().zip(&got) {
        assert!((a - b).abs() < 1e-6, "sample differs: {a} vs {b}");
    }
}

/// The text front end the CLI uses: split, then run the reference's
/// normalisation chain over each fragment.
#[test]
fn text_front_end() {
    let fragments = crate::text::cut_text_by_semantic_length(
        &crate::text::add_period(&crate::text::preprosess_text(
            "今天天气真不错，我们一起去公园散步吧。",
        )),
        24,
    );
    assert!(!fragments.is_empty());

    let tn = crate::tn::TalkerTn::load(&crate::tn::default_dir()).expect("load the FST data");
    let normalized = tn
        .normalize_fragment("价格是 350 元，2026 年 11 月 1 日，增长 12.5%。")
        .expect("normalise");
    let kit = crate::text::normalize_text_kit(&normalized);
    // Digits, money and dates must come out as spoken Chinese, not symbols.
    assert!(!kit.contains('3'), "digit left in {kit:?}");
    assert!(!kit.contains('%'), "percent sign left in {kit:?}");
}

/// One short utterance through the whole pipeline.
///
/// Needs the 0.5b checkpoint, which is not shipped: point `MING_MODEL` at the
/// downloaded directory (default `../Ming-3.0-tts-0.5b`).
#[test]
fn synthesize_short_utterance() {
    let model = std::env::var("MING_MODEL")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../Ming-3.0-tts-0.5b")
        });
    if !model.join("model.safetensors").is_file() {
        eprintln!("[skip] no model at {} (set MING_MODEL)", model.display());
        return;
    }

    let out = std::env::temp_dir().join("ming_tts_smoke.wav");
    let args = crate::synth::Args {
        model_path: model.to_string_lossy().to_string(),
        task: "TTS".into(),
        text: "今天天气真不错。".into(),
        output: out.to_string_lossy().to_string(),
        device: std::env::var("MING_DEVICE").unwrap_or_else(|_| "cuda:0".into()),
        seed: 1895,
        language_id: None,
        instruction: None,
        instruction_schema: None,
        speed: None,
        pitch: None,
        volume: None,
        emotion: None,
        dialect: None,
        style: None,
        ip: None,
        voice: None,
        cfg: 2.0,
        sigma: 0.25,
        temperature: 0.0,
        max_length: 24,
        max_decode_steps: 1000,
        prompt_wav_path: vec![],
        prompt_text: None,
        spk_emb_path: vec![],
        use_spk_emb: false,
        use_zero_spk_emb: false,
        no_text_normalization: false,
        raw_text: false,
        no_trim_silence: false,
    };
    crate::synth::run(args).expect("synthesize");
    let (samples, rate) = audio::read_wav(&out.to_string_lossy()).expect("read the output wav");
    assert_eq!(rate, 44100);
    assert!(samples.len() > 44100 / 2, "too short: {} samples", samples.len());
}

/// The acoustic-prompt layout must stay the one the reference builds.
///
/// Numbers measured from `infer.py` @ transformers 4.46.3 with
/// `--no_text_normalization`, text "这是测试。" and the shipped preset
/// (`data/voice_presets/voice_audio/lingguang.wav` + its transcript, 42 prompt
/// patches): 35 token ids without the prompt, 92 with it, and the 42
/// `<audioPatch>` rows last. A regression here silently re-conditions the model
/// on a different acoustic prompt, which is what the reported "prompt path
/// swallows words" looked like (the duration then changes, the ids do not
/// necessarily fail to tokenize).
#[test]
fn prompt_layout_matches_reference() {
    let model = std::env::var("MING_MODEL")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../Ming-3.0-tts-0.5b")
        });
    if !model.join("tokenizer.json").is_file() {
        eprintln!("[skip] no tokenizer at {} (set MING_MODEL)", model.display());
        return;
    }
    let tok = crate::tok::Tok::load(&model).expect("load tokenizer");
    let text = "这是测试。";
    let prompt_text = "诶，你今天有空吗？我们能不能聊聊这件事啊？";

    let plain = crate::tok::build_input_ids(
        &tok,
        crate::tok::DENSE,
        &crate::tok::InputSeqArgs {
            prompt: "",
            text,
            num_speakers: 0,
            instruction: None,
            prompt_text: None,
            prompt_latent_steps: 0,
        },
    )
    .expect("layout without a prompt");
    assert_eq!(plain.input_ids.len(), 35, "reference builds 35 ids");
    assert_eq!(plain.latent_position, -1, "no latent rows without a prompt");

    let prompted = crate::tok::build_input_ids(
        &tok,
        crate::tok::DENSE,
        &crate::tok::InputSeqArgs {
            prompt: "",
            text,
            num_speakers: 0,
            instruction: None,
            prompt_text: Some(prompt_text),
            prompt_latent_steps: 42,
        },
    )
    .expect("layout with a prompt");
    assert_eq!(prompted.input_ids.len(), 92, "reference builds 92 ids");
    assert_eq!(prompted.latent_position, 50, "latent rows start at 50");
    let patch = tok.token_id(crate::tok::AUDIO_PATCH).expect("audioPatch id");
    assert!(
        prompted.input_ids[50..].iter().all(|&id| id == patch),
        "the 42 latent rows must be audioPatch ids"
    );
}

/// 20-case character-for-character parity corpus dumped from upstream
/// `Ming-3.0-tts` (`a39b806`: `frontend/text_processing.py` + `TalkerTN` +
/// `EntityNormalizer`).
#[test]
fn upstream_text_and_tn_parity() {
    type Case<'a> = (&'a str, Option<&'a str>, &'a str, &'a str, &'a [&'a str]);
    let cases: &[Case<'_>] = &[
        (
            "TTS",
            None,
            "价格是 350 元，2026 年 11 月 1 日，增长 12.5%。",
            "价格是 三百五十元,二零二六年 十一月 一日,增长 百分之十二点五。",
            &[
                "价格是 三百五十元,二零二六年 十一月 一日,",
                "增长 百分之十二点五。",
            ],
        ),
        (
            "TTS",
            None,
            "EUR 100 等于 $108.50，预算在 $10-$20 之间。",
            "一百欧元 等于一百零八点五零美元,预算在十美元至二十美元 之间。",
            &[
                "一百欧元 等于一百零八点五零美元,",
                "预算在十美元至二十美元 之间。",
            ],
        ),
        (
            "TTS",
            None,
            "今天气温 36.5°C，面积 120㎡，速度 100km/h，网速 50Mbps。",
            "今天气温 三十六点五摄氏度,面积 一百二十平方米,速度 每小时一百千米,网速 每秒五十兆比特。",
            &[
                "今天气温 三十六点五摄氏度,面积 一百二十平方米,",
                "速度 每小时一百千米,网速 每秒五十兆比特。",
            ],
        ),
        (
            "TTS",
            None,
            "发布时间 2026-11-27T08:30:00+08:00，会议 09:00-11:30。",
            "发布时间 二零二六年十一月二十七日八点三十分协调世界时加八小时,会议 九点至十一点三十分。",
            &[
                "发布时间 二零二六年十一月二十七日八点三十分协调世界时加八小时,",
                "会议 九点至十一点三十分。",
            ],
        ),
        (
            "TTS",
            None,
            "2000年发生了大事，经历了2000年，在2000年后，2000年后，经历了2000年10月的风暴。",
            "二零零零年发生了大事,经历了两千年,在二零零零年后,两千年后,经历了二零零零年十月的风暴。",
            &[
                "二零零零年发生了大事,经历了两千年,在二零零零年后,",
                "两千年后,经历了二零零零年十月的风暴。",
            ],
        ),
        (
            "TTS",
            None,
            "手机号：13800138000，邮编 100080，订单号: 2026001。",
            "手机号:幺三八零零幺三八零零零,邮编一零零零八零,订单号:二零二六零零一。",
            &[
                "手机号:幺三八零零幺三八零零零,邮编一零零零八零,",
                "订单号:二零二六零零一。",
            ],
        ),
        (
            "TTS",
            None,
            "版本 v2.1.3，服务器 192.168.1.1，比例 3‰ 和 5‱。",
            "版本 v二点一点三,服务器 幺九二点幺六八点幺点幺,比例 千分之三和 万分之五。",
            &[
                "版本 v二点一点三,服务器 幺九二点幺六八点幺点幺,",
                "比例 千分之三和 万分之五。",
            ],
        ),
        (
            "TTS",
            None,
            "公式 $a^2 + b^2 = c^2$，计算 3+4=7，范围 10-20，语言 C++ 和 C#。",
            "公式a的二次方加b的二次方等于c的二次方,计算 三加四等于七,范围 十至二十,语言 C加加和 C井号。",
            &[
                "公式a的二次方加b的二次方等于c的二次方,",
                "计算 三加四等于七,范围 十至二十,语言 C加加和 C井号。",
            ],
        ),
        (
            "TTS",
            None,
            "编号 ① 到 ⑤，章节 Ⅳ，科学计数 1.5e-3，型号 T-800 和 GPT-4o。",
            "编号一到五,章节四,科学计数 一点五乘以十的负三次方,型号 T-800 和 GPT-4o。",
            &[
                "编号一到五,章节四,科学计数 一点五乘以十的负三次方,",
                "型号 T-800 和 GPT-4o。",
            ],
        ),
        (
            "TTS",
            None,
            "请访问 https://example.com/a(b).html，联系 test@example.com。",
            "请访问 https://example.com/a(b).html,联系 test@example.com。",
            &["请访问 https://example.com/a(b).html,联系 test@example.com。"],
        ),
        (
            "TTS",
            None,
            "**重点**请看 [文档](https://a.com/x(1)) 以及 [Laughter] (笑声) 和 `code`。",
            "重点请看文档以及[Laughter](笑声)和 code。",
            &["重点请看文档以及[Laughter](笑声)和 code。"],
        ),
        (
            "TTS",
            Some("en"),
            "Price is $3.50 or EUR 100, speed 100km/h, 1st place on 2026-11-27.",
            "Price is three point five zero dollars or one hundred euros, speed one hundred kilometers per hour, first place on November twenty seventh, two thousand twenty six.",
            &[
                "Price is three point five zero dollars or one hundred euros, speed one hundred kilometers per hour, first place on November twenty seventh,",
                "two thousand twenty six.",
            ],
        ),
        (
            "TTS",
            Some("en"),
            "Dr. Smith lives in the U.S.A. and paid $1,234.56 for 1 meter and 2 feet!",
            "doctor Smith lives in the USA and paid one thousand, two hundred thirty four point five six dollars for one meter and two feet!",
            &["doctor Smith lives in the USA and paid one thousand, two hundred thirty four point five six dollars for one meter and two feet!"],
        ),
        (
            "TTS",
            Some("en"),
            "Meeting at 2026-11-27T08:30:00Z, call phone number +1 555-1234, C++ and C#.",
            "Meeting at November twenty seventh, two thousand twenty six at eight hours thirty minutes and zero seconds UTC, call phone number plus one five five five one two three four, C plus plus and C sharp.",
            &[
                "Meeting at November twenty seventh, two thousand twenty six at eight hours thirty minutes and zero seconds UTC,",
                "call phone number plus one five five five one two three four, C plus plus and C sharp.",
            ],
        ),
        (
            "TTS",
            Some("en"),
            "Value is 1.5e-3, 3/4 cup, 2 1/2 miles, 50% off, range 10-20.",
            "Value is one point five times ten to the power of negative three, three quarters cup, two and a half miles, fifty percent off, range ten to twenty.",
            &[
                "Value is one point five times ten to the power of negative three, three quarters cup,two and a half miles,",
                "fifty percent off,range ten to twenty.",
            ],
        ),
        (
            "DIALECT",
            None,
            "今天花了350元，我们去饮茶吧",
            "今天花了350元，我们去饮茶吧",
            &["今天花了350元，我们去饮茶吧"],
        ),
        (
            "MULTILINGUAL",
            Some("ja"),
            "今日は350円でした。",
            "今日は350円でした。",
            &["今日は350円でした。"],
        ),
        (
            "TTS",
            None,
            "价格是350元，[Laughter]今天天气真不错。",
            "价格是三百五十元,[Laughter]今天天气真不错。",
            &["价格是三百五十元,[Laughter]今天天气真不错。"],
        ),
        (
            "TTS",
            None,
            "Hello Mr. Smith! Visit https://foo.bar/baz. Then check 3.14 and U.S.A. today, please.",
            "Hello Mister Smith! Visit https://foo.bar/baz. Then check three point one four and USA today, please.",
            &["Hello Mister Smith! Visit https://foo.bar/baz. Then check three point one four and USA today, please."],
        ),
        (
            "TTS",
            None,
            "人工智能正在深刻改变语音交互体验，端侧推理引擎需要在保持高自然度的同时兼顾跨平台显卡兼容性和低延迟表现，这是我们当前重点优化的方向。",
            "人工智能正在深刻改变语音交互体验,端侧推理引擎需要在保持高自然度的同时兼顾跨平台显卡兼容性和低延迟表现,这是我们当前重点优化的方向。",
            &[
                "人工智能正在深刻改变语音交互体验,",
                "端侧推理引擎需要在保持高自然度的同时兼顾跨平台显卡兼容性和低延迟表现,",
                "这是我们当前重点优化的方向。",
            ],
        ),
    ];

    for (idx, (task, lang, input, want_prep, want_frags)) in cases.iter().enumerate() {
        let got_prep = crate::synth::prepare_text_str(input, task, *lang, false)
            .unwrap_or_else(|e| panic!("case {idx:02} failed: {e:#}"));
        assert_eq!(got_prep, *want_prep, "case {idx:02} prepare_text mismatch");
        let got_frags = crate::synth::split_text_fragments(&got_prep, 24)
            .unwrap_or_else(|e| panic!("case {idx:02} split failed: {e:#}"));
        assert_eq!(
            got_frags.iter().map(String::as_str).collect::<Vec<_>>(),
            *want_frags,
            "case {idx:02} split_text mismatch"
        );
    }
}
