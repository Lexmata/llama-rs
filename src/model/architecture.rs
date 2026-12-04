//! Model architecture types

use serde::{Deserialize, Serialize};

/// Supported model architectures
///
/// `#[non_exhaustive]`: new architectures arrive with new model families,
/// and each addition would otherwise break every downstream exhaustive
/// match. Matches *inside* this crate stay exhaustive; external consumers
/// need a wildcard arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum Architecture {
    // LLaMA family
    Llama,
    Llama2,
    Llama3,
    Llama4,

    // Mistral family
    Mistral,
    Mistral3,
    Mixtral,

    // Qwen family
    Qwen,
    Qwen2,
    Qwen2Moe,
    Qwen2VL,
    Qwen3,
    Qwen35,
    Qwen35Moe,
    Qwen3Moe,
    Qwen3Next,
    Qwen3VL,
    Qwen3VLMoe,
    /// Qwen3.8-Flash-Next — the public preview of the Qwen4 architecture.
    /// A hybrid stack: most layers are Gated DeltaNet, every fourth is Qwen
    /// Sparse Attention (QSA) with a block-level learned indexer and its own
    /// cache; every residual is a `hyper_connection.count`-stream gated
    /// residual (low-rank silu gate, mean collapse — *not* DeepSeek-V4's
    /// Sinkhorn variant); an n-gram PLE table is looked up by row on the
    /// host at the `ple.layers` layers; MoE is 512-expert top-10 plus a
    /// shared expert.
    ///
    /// `uses_mla()` is deliberately false: QSA is sparse full attention, not
    /// MLA, and returning true would route this into the `uses_mla()` config
    /// branch in `loader.rs`. `is_hybrid_linear_attention()` is true (the layer
    /// schedule interleaves GDN and QSA), but it is *not* what gates the load:
    /// the CPU forward path exists, so
    /// `unimplemented_forward_path_reason()` returns `None` and the engine
    /// dispatches to `select_qwen4exp_model`.
    Qwen4Exp,

    // Phi family
    Phi,
    Phi2,
    Phi3,
    PhiMoe,

    // Google
    Gemma,
    Gemma2,
    Gemma3,
    Gemma3N,
    Gemma4,
    GemmaEmbedding,

    // Others
    Falcon,
    FalconH1,
    StarCoder,
    StarCoder2,
    MPT,
    GPTNeoX,
    GPT2,
    GPTJ,
    BLOOM,
    OPT,
    Baichuan,
    InternLM,
    InternLM2,
    Yi,
    DeepSeek,
    DeepSeekV2,
    /// DeepSeek-V3 / DeepSeek-R1 — adds Q-LoRA, sigmoid scoring + noaux_tc routing,
    /// shared-expert gate, routed_scaling_factor.
    DeepSeekV3,
    /// DeepSeek-V4-Flash — hybrid compressed attention (CSA/HCA per-layer
    /// compress schedule + indexer), hyper-connection multi-stream
    /// residuals, sqrtsoftplus MoE scoring, clamped SwiGLU, MXFP4 routed
    /// experts. Forward path: [`crate::model::deepseek_v4`] (CPU).
    DeepSeekV4,
    /// DeepSeek-V4.1-Flash — causal encoder-decoder, CSA2 Full/Reindex/Reuse
    /// per-layer schedule with cross-layer KV/index sharing, hierarchical
    /// sparse indexer, single-pass mHC, engram conditional memory, DSpark
    /// draft. GGUF arch string is `deepseek4` (shared with V4); promotion
    /// from V4 happens in the loader via `detect_v41`. Forward path:
    /// Plan 2 (CPU). Distributed: refused until Plan 3.
    ///
    /// Identity is this enum value (or the loader's `detect_v41`
    /// promotion), never the [`Architecture::as_str`] string: `as_str()`
    /// deliberately returns `"deepseek4"` for both V4 and V4.1 because the
    /// loader namespaces every metadata key under it. `uses_mla()` is
    /// deliberately false for V41 even though it is MoE (`is_moe()` is
    /// true): CSA2 is not MLA, and returning true would route V41 into the
    /// MLA config builders. Plan 2 flips `uses_mla()` deliberately if the
    /// forward path needs it.
    DeepSeekV41,
    /// Moonshot Kimi K2 family (K2 / K2.5 / K2.6) — DeepSeek V3 backbone with
    /// a Kimi-specific tokenizer and (optional) MoonViT vision wrapper.
    KimiK2,
    CodeLlama,
    Orion,
    Olmo,
    Olmo2,
    OlmoE,
    Dbrx,
    Command,
    CommandR,
    Jamba,
    Mamba,
    Mamba2,

    // Additional architectures supported by the loader
    Deci,
    Grok,
    Refact,
    Bert,
    ModernBert,
    NomicBert,
    NomicBertMoe,
    NeoBert,
    JinaBertV2,
    JinaBertV3,
    EuroBert,
    StableLM,
    PLaMo,
    PLaMo2,
    PLaMo3,
    CodeShell,
    MiniCPM,
    MiniCPM3,
    XVerse,
    Cohere2,
    OpenELM,
    Arctic,
    ChatGLM,
    GLM4,
    GLM4Moe,
    /// GLM-5.2 — GLM4Moe backbone + DeepSeek-style sparse attention (DSA)
    /// with MLA (Q/KV LoRA decomposition, split nope/rope head dims).
    GlmMoeDsa,
    /// GLM-5.3-Flash — `Glm5NextForConditionalGeneration`. A hybrid stack:
    /// most layers are KDA linear attention (gated delta rule with a
    /// per-channel decay), the rest are NoPE MLA with a k-pool DSA indexer,
    /// and every layer's residual is an `hc_mult`-stream mHC hyper-connection
    /// rather than a plain sum. MoE is GLM-5.2's, plus a clamped SwiGLU.
    Glm5Next,
    BitNet,
    T5,
    T5Encoder,
    JAIS,
    JAIS2,
    Nemotron,
    NemotronH,
    NemotronHMoe,
    ExaOne,
    ExaOne4,
    ExaOneMoe,
    RWKV6,
    RWKV6Qwen2,
    RWKV7,
    ARWKV7,
    Granite,
    GraniteMoe,
    GraniteHybrid,
    Chameleon,
    WavTokenizerDec,
    PLM,
    BailingMoe,
    BailingMoe2,
    Dots1,
    Arcee,
    AfMoe,
    Ernie45,
    Ernie45Moe,
    HunyuanMoe,
    HunyuanDense,
    /// Tencent Hy3 (Hunyuan 3): 295B/21B-active MoE, no public GGUF yet —
    /// the "hy3" arch string below is provisional pending one existing.
    Hy3,
    SmolLM3,
    OpenAIMoe,
    LFM2,
    LFM2Moe,
    Dream,
    SmallThinker,
    LLaDA,
    LLaDAMoe,
    SeedOss,
    GroveMoe,
    Apertus,
    MinimaxM2,
    CogVLM,
    RND1,
    PanguEmbed,
    PaddleOCR,
    MIMO2,
    Step35,
    LlamaEmbed,
    MainCoder,
    KimiLinear,

    /// Unknown architecture
    Unknown,
}

/// Distributed-mode gate message for V4.1: the engine and the pipeline
/// shards import this so every "not supported in distributed mode" path
/// reports the identical string. Plan 1 canonical home (controller
/// ruling); the Plan 2/3 forward/sharding work revisits it.
///
/// Internal discriminator copy, not public API: the wording is load-bearing
/// only inside this crate (the engine and shard refusal sites must match)
/// and may change without notice. Sibling gate:
/// [`crate::model::deepseek_v4::V4_DISTRIBUTED_UNSUPPORTED`] (V4's message
/// lives next to its forward path; V41's lives here because V41 has no
/// forward module yet — Plan 2 removes this const when the forward path
/// lands, Plan 3 replaces the refusal with real sharding).
pub(crate) const V41_DISTRIBUTED_UNSUPPORTED: &str =
    "DeepSeek-V4.1 distributed lands in Plan 3 (ExpertService); use single-node";

impl Architecture {
    /// Parse architecture from GGUF metadata string
    pub fn from_gguf_str(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "llama" => Self::Llama,
            "llama2" => Self::Llama2,
            "llama3" => Self::Llama3,
            "llama4" => Self::Llama4,
            "mistral" => Self::Mistral,
            "mistral3" => Self::Mistral3,
            "mixtral" => Self::Mixtral,
            "qwen" => Self::Qwen,
            "qwen2" => Self::Qwen2,
            "qwen2moe" => Self::Qwen2Moe,
            "qwen2vl" => Self::Qwen2VL,
            "qwen3" => Self::Qwen3,
            "qwen35" | "qwen3_5" | "qwen3_5_text" | "qwen3.5" => Self::Qwen35,
            "qwen35moe" => Self::Qwen35Moe,
            "qwen3moe" => Self::Qwen3Moe,
            "qwen3next" => Self::Qwen3Next,
            "qwen3vl" => Self::Qwen3VL,
            "qwen3vlmoe" => Self::Qwen3VLMoe,
            "qwen4exp" => Self::Qwen4Exp,
            "phi" => Self::Phi,
            "phi2" => Self::Phi2,
            "phi3" => Self::Phi3,
            "phimoe" => Self::PhiMoe,
            "gemma" => Self::Gemma,
            "gemma2" => Self::Gemma2,
            "gemma3" => Self::Gemma3,
            "gemma3n" => Self::Gemma3N,
            "gemma4" => Self::Gemma4,
            "gemma-embedding" => Self::GemmaEmbedding,
            "falcon" => Self::Falcon,
            "falcon-h1" => Self::FalconH1,
            "starcoder" => Self::StarCoder,
            "starcoder2" => Self::StarCoder2,
            "mpt" => Self::MPT,
            "gptneox" | "gpt-neox" => Self::GPTNeoX,
            "gpt2" => Self::GPT2,
            "gptj" | "gpt-j" => Self::GPTJ,
            "bloom" => Self::BLOOM,
            "opt" => Self::OPT,
            "baichuan" => Self::Baichuan,
            "internlm" => Self::InternLM,
            "internlm2" => Self::InternLM2,
            "yi" => Self::Yi,
            "deepseek" => Self::DeepSeek,
            "deepseek2" | "deepseekv2" | "deepseek_v2" => Self::DeepSeekV2,
            "deepseek3" | "deepseekv3" | "deepseek_v3" => Self::DeepSeekV3,
            // `deepseek41` is the arch string V4.1 GGUFs use; it maps to the
            // same base as V4 here and is promoted to `DeepSeekV41` by
            // `resolve_deepseek4_arch`'s schedule check.
            "deepseek4" | "deepseek41" | "deepseekv4" | "deepseek_v4" | "deepseekv4forcausallm" => {
                Self::DeepSeekV4
            }
            "kimi_k2" | "kimi-k2" | "kimi_k25" | "kimi-k25" | "kimi_k26" | "kimi-k26"
            | "kimi_vl" => Self::KimiK2,
            "codellama" | "code-llama" => Self::CodeLlama,
            "orion" => Self::Orion,
            "olmo" => Self::Olmo,
            "olmo2" => Self::Olmo2,
            "olmoe" => Self::OlmoE,
            "dbrx" => Self::Dbrx,
            "command" => Self::Command,
            "command-r" | "commandr" => Self::CommandR,
            "jamba" => Self::Jamba,
            "mamba" => Self::Mamba,
            "mamba2" => Self::Mamba2,
            "deci" => Self::Deci,
            "grok" => Self::Grok,
            "refact" => Self::Refact,
            "bert" => Self::Bert,
            "modern-bert" => Self::ModernBert,
            "nomic-bert" => Self::NomicBert,
            "nomic-bert-moe" => Self::NomicBertMoe,
            "neo-bert" => Self::NeoBert,
            "jina-bert-v2" => Self::JinaBertV2,
            "jina-bert-v3" => Self::JinaBertV3,
            "eurobert" => Self::EuroBert,
            "stablelm" => Self::StableLM,
            "plamo" => Self::PLaMo,
            "plamo2" => Self::PLaMo2,
            "plamo3" => Self::PLaMo3,
            "codeshell" => Self::CodeShell,
            "minicpm" => Self::MiniCPM,
            "minicpm3" => Self::MiniCPM3,
            "xverse" => Self::XVerse,
            "cohere2" => Self::Cohere2,
            "openelm" => Self::OpenELM,
            "arctic" => Self::Arctic,
            "chatglm" => Self::ChatGLM,
            "glm4" => Self::GLM4,
            "glm4moe" => Self::GLM4Moe,
            "glm-dsa" => Self::GlmMoeDsa,
            "glm_moe_dsa" | "glmmoedsaforcausallm" => Self::GlmMoeDsa,
            "glm5_next" | "glm5_next_text" | "glm5next" => Self::Glm5Next,
            "glm5nextforcausallm" | "glm5nextforconditionalgeneration" => Self::Glm5Next,
            "bitnet" => Self::BitNet,
            "t5" => Self::T5,
            "t5encoder" => Self::T5Encoder,
            "jais" => Self::JAIS,
            "jais2" => Self::JAIS2,
            "nemotron" => Self::Nemotron,
            "nemotron_h" => Self::NemotronH,
            "nemotron_h_moe" => Self::NemotronHMoe,
            "exaone" => Self::ExaOne,
            "exaone4" => Self::ExaOne4,
            "exaone-moe" => Self::ExaOneMoe,
            "rwkv6" => Self::RWKV6,
            "rwkv6qwen2" => Self::RWKV6Qwen2,
            "rwkv7" => Self::RWKV7,
            "arwkv7" => Self::ARWKV7,
            "granite" => Self::Granite,
            "granitemoe" => Self::GraniteMoe,
            "granitehybrid" => Self::GraniteHybrid,
            "chameleon" => Self::Chameleon,
            "wavtokenizer-dec" => Self::WavTokenizerDec,
            "plm" => Self::PLM,
            "bailingmoe" => Self::BailingMoe,
            "bailingmoe2" => Self::BailingMoe2,
            "dots1" => Self::Dots1,
            "arcee" => Self::Arcee,
            "afmoe" => Self::AfMoe,
            "ernie4_5" => Self::Ernie45,
            "ernie4_5-moe" => Self::Ernie45Moe,
            "hunyuan-moe" => Self::HunyuanMoe,
            "hunyuan-dense" => Self::HunyuanDense,
            "hy3" => Self::Hy3,
            "smollm3" => Self::SmolLM3,
            "gpt-oss" => Self::OpenAIMoe,
            "lfm2" => Self::LFM2,
            "lfm2moe" => Self::LFM2Moe,
            "dream" => Self::Dream,
            "smallthinker" => Self::SmallThinker,
            "llada" => Self::LLaDA,
            "llada-moe" => Self::LLaDAMoe,
            "seed_oss" => Self::SeedOss,
            "grovemoe" => Self::GroveMoe,
            "apertus" => Self::Apertus,
            "minimax-m2" => Self::MinimaxM2,
            "cogvlm" => Self::CogVLM,
            "rnd1" => Self::RND1,
            "pangu-embedded" => Self::PanguEmbed,
            "paddleocr" => Self::PaddleOCR,
            "mimo2" => Self::MIMO2,
            "step35" => Self::Step35,
            "llama-embed" => Self::LlamaEmbed,
            "maincoder" => Self::MainCoder,
            "kimi-linear" => Self::KimiLinear,
            _ => Self::Unknown,
        }
    }

    /// Get the architecture name as a string.
    ///
    /// The returned string namespaces GGUF metadata keys, it is not an
    /// identity: [`Self::DeepSeekV41`] deliberately shares `"deepseek4"`
    /// with [`Self::DeepSeekV4`]. Compare `Architecture` values (or the
    /// loader's `detect_v41` promotion) to tell them apart.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Llama => "llama",
            Self::Llama2 => "llama2",
            Self::Llama3 => "llama3",
            Self::Llama4 => "llama4",
            Self::Mistral => "mistral",
            Self::Mistral3 => "mistral3",
            Self::Mixtral => "mixtral",
            Self::Qwen => "qwen",
            Self::Qwen2 => "qwen2",
            Self::Qwen2Moe => "qwen2moe",
            Self::Qwen2VL => "qwen2vl",
            Self::Qwen3 => "qwen3",
            Self::Qwen35 => "qwen35",
            Self::Qwen35Moe => "qwen35moe",
            Self::Qwen3Moe => "qwen3moe",
            Self::Qwen3Next => "qwen3next",
            Self::Qwen3VL => "qwen3vl",
            Self::Qwen3VLMoe => "qwen3vlmoe",
            Self::Qwen4Exp => "qwen4exp",
            Self::Phi => "phi",
            Self::Phi2 => "phi2",
            Self::Phi3 => "phi3",
            Self::PhiMoe => "phimoe",
            Self::Gemma => "gemma",
            Self::Gemma2 => "gemma2",
            Self::Gemma3 => "gemma3",
            Self::Gemma3N => "gemma3n",
            Self::Gemma4 => "gemma4",
            Self::GemmaEmbedding => "gemma-embedding",
            Self::Falcon => "falcon",
            Self::FalconH1 => "falcon-h1",
            Self::StarCoder => "starcoder",
            Self::StarCoder2 => "starcoder2",
            Self::MPT => "mpt",
            Self::GPTNeoX => "gptneox",
            Self::GPT2 => "gpt2",
            Self::GPTJ => "gptj",
            Self::BLOOM => "bloom",
            Self::OPT => "opt",
            Self::Baichuan => "baichuan",
            Self::InternLM => "internlm",
            Self::InternLM2 => "internlm2",
            Self::Yi => "yi",
            Self::DeepSeek => "deepseek",
            Self::DeepSeekV2 => "deepseek2",
            Self::DeepSeekV3 => "deepseek_v3",
            // Must stay "deepseek4": `loader::parse_config` namespaces every
            // metadata key under this string, and the checkpoint's keys are
            // `deepseek4.*`.
            Self::DeepSeekV4 => "deepseek4",
            // Same namespace as V4: V4.1 GGUFs reuse arch `deepseek4`, and
            // `loader::parse_config` namespaces keys under this string.
            Self::DeepSeekV41 => "deepseek4",
            Self::KimiK2 => "kimi_k2",
            Self::CodeLlama => "codellama",
            Self::Orion => "orion",
            Self::Olmo => "olmo",
            Self::Olmo2 => "olmo2",
            Self::OlmoE => "olmoe",
            Self::Dbrx => "dbrx",
            Self::Command => "command",
            Self::CommandR => "command-r",
            Self::Jamba => "jamba",
            Self::Mamba => "mamba",
            Self::Mamba2 => "mamba2",
            Self::Deci => "deci",
            Self::Grok => "grok",
            Self::Refact => "refact",
            Self::Bert => "bert",
            Self::ModernBert => "modern-bert",
            Self::NomicBert => "nomic-bert",
            Self::NomicBertMoe => "nomic-bert-moe",
            Self::NeoBert => "neo-bert",
            Self::JinaBertV2 => "jina-bert-v2",
            Self::JinaBertV3 => "jina-bert-v3",
            Self::EuroBert => "eurobert",
            Self::StableLM => "stablelm",
            Self::PLaMo => "plamo",
            Self::PLaMo2 => "plamo2",
            Self::PLaMo3 => "plamo3",
            Self::CodeShell => "codeshell",
            Self::MiniCPM => "minicpm",
            Self::MiniCPM3 => "minicpm3",
            Self::XVerse => "xverse",
            Self::Cohere2 => "cohere2",
            Self::OpenELM => "openelm",
            Self::Arctic => "arctic",
            Self::ChatGLM => "chatglm",
            Self::GLM4 => "glm4",
            Self::GLM4Moe => "glm4moe",
            Self::GlmMoeDsa => "glm_moe_dsa",
            Self::Glm5Next => "glm5_next",
            Self::BitNet => "bitnet",
            Self::T5 => "t5",
            Self::T5Encoder => "t5encoder",
            Self::JAIS => "jais",
            Self::JAIS2 => "jais2",
            Self::Nemotron => "nemotron",
            Self::NemotronH => "nemotron_h",
            Self::NemotronHMoe => "nemotron_h_moe",
            Self::ExaOne => "exaone",
            Self::ExaOne4 => "exaone4",
            Self::ExaOneMoe => "exaone-moe",
            Self::RWKV6 => "rwkv6",
            Self::RWKV6Qwen2 => "rwkv6qwen2",
            Self::RWKV7 => "rwkv7",
            Self::ARWKV7 => "arwkv7",
            Self::Granite => "granite",
            Self::GraniteMoe => "granitemoe",
            Self::GraniteHybrid => "granitehybrid",
            Self::Chameleon => "chameleon",
            Self::WavTokenizerDec => "wavtokenizer-dec",
            Self::PLM => "plm",
            Self::BailingMoe => "bailingmoe",
            Self::BailingMoe2 => "bailingmoe2",
            Self::Dots1 => "dots1",
            Self::Arcee => "arcee",
            Self::AfMoe => "afmoe",
            Self::Ernie45 => "ernie4_5",
            Self::Ernie45Moe => "ernie4_5-moe",
            Self::HunyuanMoe => "hunyuan-moe",
            Self::HunyuanDense => "hunyuan-dense",
            Self::Hy3 => "hy3",
            Self::SmolLM3 => "smollm3",
            Self::OpenAIMoe => "gpt-oss",
            Self::LFM2 => "lfm2",
            Self::LFM2Moe => "lfm2moe",
            Self::Dream => "dream",
            Self::SmallThinker => "smallthinker",
            Self::LLaDA => "llada",
            Self::LLaDAMoe => "llada-moe",
            Self::SeedOss => "seed_oss",
            Self::GroveMoe => "grovemoe",
            Self::Apertus => "apertus",
            Self::MinimaxM2 => "minimax-m2",
            Self::CogVLM => "cogvlm",
            Self::RND1 => "rnd1",
            Self::PanguEmbed => "pangu-embedded",
            Self::PaddleOCR => "paddleocr",
            Self::MIMO2 => "mimo2",
            Self::Step35 => "step35",
            Self::LlamaEmbed => "llama-embed",
            Self::MainCoder => "maincoder",
            Self::KimiLinear => "kimi-linear",
            Self::Unknown => "unknown",
        }
    }

    /// Check if this architecture is LLaMA-like (uses same basic transformer structure)
    pub fn is_llama_like(&self) -> bool {
        !self.is_encoder_only()
            && !self.is_recurrent()
            && !matches!(self, Self::Unknown | Self::T5 | Self::T5Encoder)
    }

    /// Whether this architecture uses Multi-head Latent Attention (MLA) —
    /// Q/KV LoRA decomposition with split nope/rope head dims.
    ///
    /// [`Self::DeepSeekV41`] is deliberately excluded: CSA2 compressed
    /// attention is not MLA, and returning true here would route V41 into
    /// the MLA config builders (and the MLA forward path in Plan 2).
    /// Pinned by `deepseek_v41_is_moe_but_not_mla`; flip deliberately if
    /// the Plan 2 forward path needs it.
    pub fn uses_mla(&self) -> bool {
        matches!(
            self,
            Self::DeepSeek
                | Self::DeepSeekV2
                | Self::DeepSeekV3
                | Self::DeepSeekV4
                | Self::KimiK2
                | Self::GlmMoeDsa
                | Self::Glm5Next
        )
    }

    /// Whether this architecture interleaves linear-attention layers with
    /// full-attention ones, so a per-layer schedule decides which operator
    /// runs. [`Self::Glm5Next`]'s full-attention layers really are MLA, so
    /// `uses_mla()` stays true for it. [`Self::Qwen4Exp`]'s full-attention
    /// (QSA) layers are deliberately *not* MLA, so `uses_mla()` is false for
    /// it.
    pub fn is_hybrid_linear_attention(&self) -> bool {
        matches!(self, Self::Glm5Next | Self::Qwen4Exp)
    }

    /// Why this architecture's forward path cannot be run yet, or `None`
    /// when it can.
    ///
    /// Stated once here rather than at each dispatch site because the
    /// refusal has to be made in three separate places — the two
    /// coordinator model-build paths and the shard's own loader, which
    /// runs in a different process and cannot rely on the coordinator
    /// having checked. Every one of them must refuse for the same reason
    /// and say so in the same words.
    ///
    /// Deliberately keyed on [`Self::Glm5Next`] alone, not on
    /// `is_hybrid_linear_attention()`: `Qwen4Exp` shares the hybrid schedule
    /// but has a CPU forward, so it must load. Its QSA
    /// layers are sparse *full* attention, not MLA, so `uses_mla()` is false
    /// for it. Lifting the refusal for `Qwen4Exp` follows from its forward
    /// existing;
    /// `Glm5Next` still interleaves KDA linear-attention with MLA full
    /// attention and has no forward path.
    pub fn unimplemented_forward_path_reason(&self) -> Option<String> {
        if matches!(self, Self::Glm5Next) {
            return Some(format!(
                "{} interleaves linear-attention and full-attention layers; \
                 llama-rs can read its configuration but has no forward path \
                 for it yet, so it cannot be loaded",
                self.as_str()
            ));
        }
        None
    }

    /// Check if this architecture uses Mixture of Experts
    pub fn is_moe(&self) -> bool {
        matches!(
            self,
            Self::Mixtral
                | Self::Qwen2Moe
                | Self::Qwen3Moe
                | Self::Qwen3Next
                | Self::DeepSeekV2
                | Self::DeepSeekV3
                | Self::DeepSeekV4
                | Self::DeepSeekV41
                | Self::KimiK2
                | Self::Dbrx
                | Self::PhiMoe
                | Self::Qwen35Moe
                | Self::Qwen3VLMoe
                | Self::OlmoE
                | Self::Arctic
                | Self::GLM4Moe
                | Self::NemotronHMoe
                | Self::ExaOneMoe
                | Self::GraniteMoe
                | Self::NomicBertMoe
                | Self::BailingMoe
                | Self::BailingMoe2
                | Self::AfMoe
                | Self::Ernie45Moe
                | Self::HunyuanMoe
                | Self::OpenAIMoe
                | Self::LFM2Moe
                | Self::LLaDAMoe
                | Self::GroveMoe
                | Self::Qwen4Exp
        )
    }

    /// Check if this architecture supports the standard LLaMA tensor naming scheme
    pub fn uses_llama_tensor_names(&self) -> bool {
        self.is_llama_like()
            || matches!(
                self,
                Self::Qwen
                    | Self::Qwen2
                    | Self::Qwen2Moe
                    | Self::Qwen3
                    | Self::Qwen35
                    | Self::Qwen3Moe
                    | Self::Qwen3Next
                    | Self::InternLM
                    | Self::InternLM2
                    | Self::Baichuan
                    | Self::Mixtral
                    | Self::Deci
                    | Self::Llama4
                    | Self::Cohere2
                    | Self::CommandR
                    | Self::Command
                    | Self::Nemotron
                    | Self::ExaOne
                    | Self::ExaOne4
                    | Self::Granite
                    | Self::GraniteMoe
                    | Self::JAIS
                    | Self::JAIS2
                    | Self::Arcee
                    | Self::SmolLM3
                    | Self::Mistral3
                    | Self::XVerse
                    | Self::MiniCPM
                    | Self::MiniCPM3
                    | Self::StableLM
            )
    }

    /// Check if this architecture uses QK normalization before RoPE
    pub fn uses_qk_norm(&self) -> bool {
        matches!(
            self,
            Self::Qwen3
                | Self::Qwen35
                | Self::Qwen35Moe
                | Self::Qwen3Moe
                | Self::Qwen3Next
                | Self::Gemma2
                | Self::Gemma3
                | Self::Gemma3N
                | Self::Gemma4
                | Self::Cohere2
                | Self::Olmo2
                | Self::HunyuanDense
                | Self::HunyuanMoe
                | Self::Hy3
                | Self::Qwen4Exp
        )
    }

    /// Check if this architecture uses a fused QKV tensor
    pub fn has_combined_qkv(&self) -> bool {
        matches!(
            self,
            Self::Phi2
                | Self::Phi3
                | Self::PhiMoe
                | Self::GPTNeoX
                | Self::GPTJ
                | Self::Falcon
                | Self::FalconH1
                | Self::StableLM
                | Self::Refact
                | Self::CodeShell
                | Self::BLOOM
                | Self::MPT
        )
    }

    /// Check if this architecture has post-FFN normalization
    pub fn has_post_ffn_norm(&self) -> bool {
        matches!(
            self,
            Self::Gemma2
                | Self::Gemma3
                | Self::Gemma3N
                | Self::Gemma4
                | Self::Cohere2
                | Self::Olmo2
        )
    }

    /// Check if this architecture uses logit softcapping
    pub fn has_logit_softcap(&self) -> bool {
        matches!(self, Self::Gemma2 | Self::Gemma4)
    }

    /// Check if this architecture is in the Gemma family (uses weight+1 in RMS norm)
    pub fn is_gemma(&self) -> bool {
        matches!(
            self,
            Self::Gemma
                | Self::Gemma2
                | Self::Gemma3
                | Self::Gemma3N
                | Self::Gemma4
                | Self::GemmaEmbedding
        )
    }

    /// Check if this architecture uses LayerNorm (not RMSNorm)
    pub fn uses_layer_norm(&self) -> bool {
        matches!(
            self,
            Self::GPT2
                | Self::BLOOM
                | Self::GPTJ
                | Self::GPTNeoX
                | Self::Falcon
                | Self::MPT
                | Self::OPT
                | Self::Phi2
                | Self::Bert
                | Self::ModernBert
                | Self::NomicBert
                | Self::JinaBertV2
                | Self::JinaBertV3
                | Self::EuroBert
                | Self::T5
                | Self::T5Encoder
                | Self::StableLM
        )
    }

    /// Check if this architecture uses GELU activation
    pub fn uses_gelu(&self) -> bool {
        matches!(
            self,
            // Phi-3, PhiMoE and StableLM default to `silu` in transformers.
            Self::Phi2
                | Self::GPT2
                | Self::GPTJ
                | Self::GPTNeoX
                | Self::BLOOM
                | Self::OPT
                | Self::Falcon
                | Self::Bert
                | Self::ModernBert
                | Self::StarCoder
                | Self::StarCoder2
                | Self::CodeShell
                | Self::Refact
                // Every Gemma generation's transformers config defaults to
                // `gelu_pytorch_tanh` (checked by instantiating each class).
                | Self::Gemma
                | Self::Gemma2
                | Self::Gemma3
                | Self::Gemma3N
                | Self::GemmaEmbedding
                | Self::Gemma4
        )
    }

    /// Check if this architecture is encoder-only (no causal LM head)
    pub fn is_encoder_only(&self) -> bool {
        matches!(
            self,
            Self::Bert
                | Self::ModernBert
                | Self::NomicBert
                | Self::NomicBertMoe
                | Self::NeoBert
                | Self::JinaBertV2
                | Self::JinaBertV3
                | Self::EuroBert
                | Self::GemmaEmbedding
                | Self::LlamaEmbed
                | Self::PanguEmbed
        )
    }

    /// Check if this architecture is recurrent (SSM/RWKV style)
    pub fn is_recurrent(&self) -> bool {
        matches!(
            self,
            Self::Mamba
                | Self::Mamba2
                | Self::RWKV6
                | Self::RWKV7
                | Self::ARWKV7
                | Self::RWKV6Qwen2
        )
    }

    /// Check if this architecture has 2-projection FFN (no gate)
    pub fn has_no_gate_ffn(&self) -> bool {
        matches!(
            self,
            Self::GPT2
                | Self::GPTJ
                | Self::GPTNeoX
                | Self::BLOOM
                | Self::OPT
                | Self::Falcon
                | Self::Phi
                | Self::Phi2
                | Self::Phi3
                | Self::PhiMoe
                | Self::StableLM
                | Self::CodeShell
                | Self::Bert
                | Self::ModernBert
                | Self::NomicBert
                | Self::T5
                | Self::T5Encoder
        )
    }

    /// Check if this architecture has heterogeneous attention layers
    /// (different head dims, KV heads, RoPE per layer type)
    pub fn has_heterogeneous_attention(&self) -> bool {
        matches!(self, Self::Gemma4)
    }
}

/// `Display` renders [`Architecture::as_str`]: the GGUF key-namespace
/// string, not an identity — V41 displays as `"deepseek4"`.
impl std::fmt::Display for Architecture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_from_gguf_str() {
        assert_eq!(Architecture::from_gguf_str("llama"), Architecture::Llama);
        assert_eq!(Architecture::from_gguf_str("LLAMA"), Architecture::Llama);
        assert_eq!(
            Architecture::from_gguf_str("mistral"),
            Architecture::Mistral
        );
        assert_eq!(Architecture::from_gguf_str("llama4"), Architecture::Llama4);
        assert_eq!(Architecture::from_gguf_str("gptj"), Architecture::GPTJ);
        assert_eq!(Architecture::from_gguf_str("gpt-j"), Architecture::GPTJ);
        assert_eq!(
            Architecture::from_gguf_str("unknown_arch"),
            Architecture::Unknown
        );
    }

    #[test]
    fn test_is_llama_like() {
        assert!(Architecture::Llama.is_llama_like());
        assert!(Architecture::Mistral.is_llama_like());
        assert!(Architecture::Llama4.is_llama_like());
        assert!(Architecture::MiniCPM3.is_llama_like());
        assert!(Architecture::GPT2.is_llama_like());
        assert!(Architecture::Falcon.is_llama_like());
        assert!(Architecture::Phi2.is_llama_like());
        assert!(Architecture::Gemma2.is_llama_like());
        assert!(!Architecture::Bert.is_llama_like());
        assert!(!Architecture::Mamba.is_llama_like());
    }

    #[test]
    fn test_gemma4_architecture() {
        let arch = Architecture::from_gguf_str("gemma4");
        assert_eq!(arch, Architecture::Gemma4);
        assert_eq!(arch.as_str(), "gemma4");
        assert!(arch.is_gemma());
        assert!(arch.uses_qk_norm());
        assert!(arch.has_post_ffn_norm());
        assert!(arch.has_logit_softcap());
        assert!(arch.uses_gelu());
        assert!(arch.has_heterogeneous_attention());
        assert!(arch.is_llama_like());
        assert!(!arch.is_moe());
        assert!(!arch.has_combined_qkv());
        assert!(!arch.has_no_gate_ffn());
    }

    #[test]
    fn hunyuan_variants_use_qk_norm() {
        assert!(Architecture::HunyuanDense.uses_qk_norm());
        assert!(Architecture::HunyuanMoe.uses_qk_norm());
    }

    #[test]
    fn hy3_uses_qk_norm_and_round_trips_gguf_string() {
        assert!(Architecture::Hy3.uses_qk_norm());
        assert_eq!(Architecture::from_gguf_str("hy3"), Architecture::Hy3);
        assert_eq!(Architecture::Hy3.as_str(), "hy3");
    }

    #[test]
    fn qwen4exp_parses_from_gguf_string() {
        assert_eq!(
            Architecture::from_gguf_str("qwen4exp"),
            Architecture::Qwen4Exp
        );
    }

    #[test]
    fn qwen4exp_arch_string_namespaces_metadata_keys() {
        assert_eq!(Architecture::Qwen4Exp.as_str(), "qwen4exp");
    }

    /// QSA is sparse full attention, not MLA: `uses_mla()` must stay false or
    /// the loader routes qwen4exp into the MLA config builders. It is still a
    /// hybrid-linear-attention model (GDN layers interleaved with QSA), which
    /// is what gives it a DeltaNet recurrent state.
    #[test]
    fn qwen4exp_is_moe_hybrid_and_not_mla() {
        assert!(Architecture::Qwen4Exp.is_moe());
        assert!(Architecture::Qwen4Exp.is_hybrid_linear_attention());
        assert!(!Architecture::Qwen4Exp.uses_mla());
        assert!(Architecture::Qwen4Exp.uses_qk_norm());
    }

    /// The refusal is per-arch: `Qwen4Exp` has a CPU forward, so
    /// its reason is `None`, while `Glm5Next` still interleaves KDA
    /// linear-attention with MLA full attention and keeps refusing.
    #[test]
    fn qwen4exp_forward_path_is_available_and_glm5next_still_refused() {
        assert!(
            Architecture::Qwen4Exp
                .unimplemented_forward_path_reason()
                .is_none(),
            "qwen4exp has a CPU forward and must load"
        );
        let reason = Architecture::Glm5Next
            .unimplemented_forward_path_reason()
            .expect("Glm5Next still has no forward path and must be refused");
        assert!(
            reason.contains("glm5_next"),
            "the refusal must name the arch: {reason}"
        );
        assert!(
            reason.contains("linear-attention"),
            "the refusal must say why: {reason}"
        );
    }

    #[test]
    fn deepseek_v4_detected_and_joins_mla_moe_family() {
        assert_eq!(
            Architecture::from_gguf_str("deepseek4"),
            Architecture::DeepSeekV4
        );
        assert_eq!(
            Architecture::from_gguf_str("DeepseekV4ForCausalLM"),
            Architecture::DeepSeekV4
        );
        assert_eq!(Architecture::DeepSeekV4.as_str(), "deepseek4");
        assert!(Architecture::DeepSeekV4.uses_mla());
        assert!(Architecture::DeepSeekV4.is_moe());
        assert!(Architecture::DeepSeekV4.is_llama_like());
        assert!(!Architecture::DeepSeekV4.has_combined_qkv());
        assert!(!Architecture::DeepSeekV4.uses_gelu());
        // The V4 forward path (hyper-connections + hybrid compressed
        // attention + hash/sqrtsoftplus MoE) is implemented: no refusal.
        assert!(
            Architecture::DeepSeekV4
                .unimplemented_forward_path_reason()
                .is_none()
        );
    }

    /// V4.1 GGUFs use the `deepseek41` spelling: it maps to the V4 base here
    /// (the loader's schedule discriminator then promotes it to
    /// `DeepSeekV41`), and matching is case-insensitive like every other
    /// `from_gguf_str` entry.
    #[test]
    fn deepseek41_arch_string_maps_to_v4_base() {
        assert_eq!(
            Architecture::from_gguf_str("deepseek41"),
            Architecture::DeepSeekV4
        );
        assert_eq!(
            Architecture::from_gguf_str("DeepSeek41"),
            Architecture::DeepSeekV4
        );
    }

    /// V41 shares V4's `"deepseek4"` key namespace but is its own
    /// architecture: MoE like V4, yet excluded from `uses_mla()` because
    /// CSA2 is not MLA (controller ruling R2 — Plan 2 flips deliberately).
    #[test]
    fn deepseek_v41_is_moe_but_not_mla() {
        // `as_str()` is the shared GGUF key namespace, not an identity.
        assert_eq!(Architecture::DeepSeekV41.as_str(), "deepseek4");
        assert_eq!(
            Architecture::DeepSeekV41.to_string(),
            "deepseek4",
            "Display renders the namespace string, not an identity"
        );
        assert!(
            Architecture::DeepSeekV41.is_moe(),
            "V41 routes MoE experts, so it joins the MoE family"
        );
        assert!(
            !Architecture::DeepSeekV41.uses_mla(),
            "CSA2 is not MLA; true would route V41 into the MLA builders"
        );
        assert!(Architecture::DeepSeekV41.is_llama_like());
    }

    #[test]
    fn glm_moe_dsa_detected_and_joins_mla_family() {
        assert_eq!(
            Architecture::from_gguf_str("glm_moe_dsa"),
            Architecture::GlmMoeDsa
        );
        assert_eq!(
            Architecture::from_gguf_str("GlmMoeDsaForCausalLM"),
            Architecture::GlmMoeDsa
        );
        assert_eq!(Architecture::GlmMoeDsa.as_str(), "glm_moe_dsa");
        assert!(Architecture::GlmMoeDsa.uses_mla());
    }
}
