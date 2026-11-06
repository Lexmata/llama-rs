//! Bidirectional mapper between HuggingFace and GGUF-style tensor names.

use crate::model::Architecture;
use std::collections::HashMap;

/// True if `internal_name` is one of the batched MoE expert tensors that
/// many HF tensors collapse into. Used to skip the reverse-mapping entry.
fn is_batched_expert_internal(internal_name: &str) -> bool {
    internal_name.ends_with(".ffn_gate_exps.weight")
        || internal_name.ends_with(".ffn_up_exps.weight")
        || internal_name.ends_with(".ffn_down_exps.weight")
}

/// Whether `architecture`'s HF checkpoints use the DeepSeek-shaped
/// `mlp.experts.{E}.{gate,up,down}_proj.weight` / `mlp.gate.weight` /
/// `mlp.shared_expert(s)...` naming that `map_deepseek_expert` parses.
///
/// Scoped deliberately narrow: the MLA family (DeepSeek V2/V3, Kimi K2) plus
/// the specific non-MLA Qwen-MoE variants verified to share this exact HF
/// naming (Qwen2-MoE, Qwen3-MoE, and Qwen3Next, whose hub checkpoints use
/// the same per-expert / `shared_expert` / `shared_expert_gate` names). Do NOT
/// widen this to `architecture.is_moe()` generally — that set also includes Mixtral, Dbrx, GLM4Moe, and others
/// with their own (different) HF naming conventions that were never
/// correctly served by `map_deepseek_expert` and would silently mismatch if
/// routed through it.
fn uses_deepseek_style_expert_naming(architecture: Architecture) -> bool {
    architecture.uses_mla()
        || matches!(
            architecture,
            Architecture::Qwen2Moe | Architecture::Qwen3Moe | Architecture::Qwen3Next
        )
}

/// Whether a Qwen3.5 checkpoint tensor is outside the text backbone and is
/// deliberately not loaded: the multi-token-prediction draft stage (`mtp.*`)
/// and the vision tower (`visual.*`, under any wrapper prefix).
fn is_qwen35_skipped(hf_name: &str) -> bool {
    hf_name.starts_with("mtp.")
        || hf_name.starts_with("visual.")
        || hf_name.contains(".visual.")
        || hf_name.contains(".mtp.")
}

/// Map one HuggingFace tensor name to its internal (GGUF-style) name for
/// `architecture`, or `None` when the tensor is not loaded.
///
/// This is the single-name form of [`TensorNameMapper::from_tensor_names`]
/// (which is built on it), usable for keys that are not in the checkpoint
/// itself, such as the base-model names inside a PEFT adapter. For the
/// per-expert MoE tensors it returns the batched internal name they collapse
/// into; for qwen4exp's two fused sources it returns the primary half.
pub fn hf_to_internal(hf_name: &str, architecture: Architecture) -> Option<String> {
    match architecture {
        // V4.1's `layers.N.*` scheme overlaps nothing else, and its component
        // names (wq_a/wkv/wo_a, compressor.*, indexer.*) would be misread by
        // the generic patterns. Unmapped V4.1 names (vision tower, mtp draft
        // stages, scale companions, batched experts) must not fall through
        // to the generic matcher, which could map them onto an unrelated
        // internal slot.
        Architecture::DeepSeekV41 => return TensorNameMapper::map_v41_tensor(hf_name),
        // Qwen4Exp has its own flat naming; unmapped names (the PLE hash
        // buffers, any vision tower) are likewise not passed on.
        Architecture::Qwen4Exp => return crate::safetensors::qwen4exp::map_hf_to_internal(hf_name),
        Architecture::Qwen35 if is_qwen35_skipped(hf_name) => return None,
        _ => {}
    }

    // Qwen3Next's DeltaNet block and transformers-5 fused experts; the hub's
    // per-expert names fall through to the DeepSeek arm below.
    if architecture == Architecture::Qwen3Next
        && let Some(internal) = crate::safetensors::qwen3next::map_hf_to_internal(hf_name)
    {
        return Some(internal);
    }

    // MLA family (DeepSeek V2/V3 + Kimi K2) plus the specific non-MLA
    // Qwen-MoE variants that share the same HF expert/router/shared-expert
    // naming `map_deepseek_expert` parses (see
    // `uses_deepseek_style_expert_naming`).
    if uses_deepseek_style_expert_naming(architecture)
        && let Some(internal) = TensorNameMapper::map_deepseek_expert(hf_name)
    {
        return Some(internal);
    }
    // Hunyuan-v1-MoE and Hy3 reuse DeepSeek's routed-expert batching shape
    // but have their own router/shared-expert naming.
    if matches!(architecture, Architecture::HunyuanMoe | Architecture::Hy3)
        && let Some(internal) = TensorNameMapper::map_hunyuan_moe_expert(hf_name)
    {
        return Some(internal);
    }
    TensorNameMapper::map_hf_to_internal(
        hf_name,
        architecture.is_gemma(),
        architecture == Architecture::Qwen35,
    )
}

/// Element transform the SafeTensors loader applies to a Qwen3.5 tensor
/// (keyed on the internal name).
///
/// HF Qwen3.5 stores zero-centred RMSNorm gammas for the decoder norms, the
/// final norm and the per-head q/k norms (the forward computes
/// `x_hat * (1 + w)`), while the port's `RMSNorm` computes `x_hat * w`, so
/// those load as `1 + w`. The gated DeltaNet output norm (`ssm_norm`) is a
/// plain gamma and is used as is. `A_log` loads as `-exp(A_log)`, the decay
/// rate the DeltaNet forward expects (the GGUF `ssm_a` convention).
pub(crate) fn qwen35_transform_for(internal: &str) -> crate::safetensors::qwen4exp::Transform {
    use crate::safetensors::qwen4exp::Transform;
    const ADD_ONE: &[&str] = &[
        ".attn_norm.weight",
        ".ffn_norm.weight",
        ".attn_q_norm.weight",
        ".attn_k_norm.weight",
    ];
    if internal == "output_norm.weight" || ADD_ONE.iter().any(|s| internal.ends_with(s)) {
        return Transform::AddOne;
    }
    if internal.ends_with(".ssm_a") {
        return Transform::NegExp;
    }
    Transform::Copy
}

/// Bidirectional mapper between HuggingFace and internal tensor names.
pub struct TensorNameMapper {
    /// HuggingFace name → internal name
    hf_to_internal: HashMap<String, String>,
    /// Internal name → HuggingFace name
    internal_to_hf: HashMap<String, String>,
}

impl TensorNameMapper {
    /// Build the mapper by scanning tensor names from SafeTensors files.
    ///
    /// `hf_names` is the list of all tensor names found in the SafeTensors file(s).
    /// The mapper matches each against known patterns and builds the bidirectional mapping.
    pub fn from_tensor_names(hf_names: &[String], architecture: Architecture) -> Self {
        let mut forward = HashMap::new();
        let mut internal_to_hf = HashMap::new();

        for hf_name in hf_names {
            // Unmapped names (vision towers, MTP draft stages, scale
            // companions, the qwen4exp PLE hash buffers, ...) are skipped
            // here; `hf_to_internal` decides per architecture which names
            // are deliberately left out.
            let Some(internal) = hf_to_internal(hf_name, architecture) else {
                continue;
            };
            forward.insert(hf_name.clone(), internal.clone());
            match architecture {
                Architecture::DeepSeekV41 => {
                    // Register BOTH spellings. The V4.1 builder asks for bare
                    // names (`token_embd`, `blk.2.attn_q_a`) while the mapping
                    // produces the `.weight`-suffixed form, exactly the
                    // mismatch GGUF absorbs in `get_tensor_resolved`
                    // (the files store blk.0.attn_q.weight, the reader asks
                    // for blk.0.attn_q). Without the bare alias every single
                    // lookup misses with "no HuggingFace mapping found".
                    if let Some(bare) = internal.strip_suffix(".weight") {
                        internal_to_hf.insert(bare.to_string(), hf_name.clone());
                    }
                    internal_to_hf.insert(internal, hf_name.clone());
                }
                Architecture::Qwen4Exp => {
                    // The two fused sources register their split companion
                    // against the same HF name, so `to_hf` resolves either
                    // half back to the fused source the loader slices.
                    if let Some(extra) = crate::safetensors::qwen4exp::companion(&internal) {
                        internal_to_hf.insert(extra, hf_name.clone());
                    }
                    internal_to_hf.insert(internal, hf_name.clone());
                }
                Architecture::Qwen3Next
                    if crate::safetensors::qwen3next::map_hf_to_internal(hf_name).is_some() =>
                {
                    // The DeltaNet block and the transformers-5 fused experts
                    // are single HF tensors (never the ambiguous per-expert
                    // collapse below), and each fused source registers its
                    // split companion against the same HF name, so `to_hf`
                    // resolves either half.
                    if let Some(extra) = crate::safetensors::qwen3next::companion(&internal) {
                        internal_to_hf.insert(extra, hf_name.clone());
                    }
                    internal_to_hf.insert(internal, hf_name.clone());
                }
                _ => {
                    // Per-expert tensors all collapse to the same batched
                    // internal name (blk.L.ffn_*_exps.weight), so the reverse
                    // direction is ambiguous and the loader builds those
                    // tensors directly. Every other mapping is 1:1.
                    if !is_batched_expert_internal(&internal) {
                        internal_to_hf.insert(internal, hf_name.clone());
                    }
                }
            }
        }

        Self {
            hf_to_internal: forward,
            internal_to_hf,
        }
    }

    /// Look up internal name from HuggingFace name.
    pub fn to_internal(&self, hf_name: &str) -> Option<&str> {
        self.hf_to_internal.get(hf_name).map(|s| s.as_str())
    }

    /// Look up HuggingFace name from internal name.
    pub fn to_hf(&self, internal_name: &str) -> Option<&str> {
        self.internal_to_hf.get(internal_name).map(|s| s.as_str())
    }

    /// Number of mapped tensors.
    pub fn len(&self) -> usize {
        self.hf_to_internal.len()
    }

    pub fn is_empty(&self) -> bool {
        self.hf_to_internal.is_empty()
    }

    /// Map a DeepSeek-V4.1-Flash SafeTensors name onto the internal
    /// (GGUF-style) name the V4.1 builder requests.
    ///
    /// The release uses a flat `layers.N.*` scheme with its own component
    /// names; the builder asks for `blk.N.*` with the GGUF spellings (see
    /// `build_v41_layer` / `v41_tensor_name_variants`). Both sides are
    /// enumerated here rather than pattern-guessed, because a near-miss maps a
    /// real tensor onto the wrong slot and produces silently wrong numerics
    /// instead of a missing-tensor error.
    ///
    /// Not mapped on purpose:
    /// - `vision.*`, `aligner.*`, `image_*` — the ViT tower and projector.
    ///   Text-only inference ignores them (same posture as Kimi-VL).
    /// - `mtp.*` — the DSpark draft stages. Those load through the dedicated
    ///   DSpark sidecar path (`dspark_decode_named`), which has its own
    ///   MXFP8/FP4 handling; mapping them here would route them into the main
    ///   stack's loader.
    /// - `*.scale` companions — resolved alongside their weight by the FP8
    ///   reader, not addressed independently.
    fn map_v41_tensor(hf_name: &str) -> Option<String> {
        // Top-level tensors.
        match hf_name {
            "embed.weight" => return Some("token_embd.weight".to_string()),
            "head.weight" => return Some("output.weight".to_string()),
            "norm.weight" => return Some("output_norm.weight".to_string()),
            _ => {}
        }

        let rest = hf_name.strip_prefix("layers.")?;
        let (layer, tail) = rest.split_once('.')?;
        layer.parse::<u32>().ok()?;
        let blk = format!("blk.{layer}");

        // Per-layer leaf tensors, longest/most-specific patterns first so
        // `attn.compressor.*` and `attn.indexer.*` are not shadowed by the
        // plain `attn.*` arm below.
        let internal_suffix = match tail {
            // Hyper-connection residual mixers (no `.weight` in either scheme).
            "hc_attn_base" | "hc_attn_fn" | "hc_attn_scale" | "hc_ffn_base" | "hc_ffn_fn"
            | "hc_ffn_scale" => return Some(format!("{blk}.{tail}")),
            // Attention sinks: one scalar per head, no `.weight` suffix.
            "attn.attn_sink" => return Some(format!("{blk}.attn_sinks")),

            // Norms.
            "attn_norm.weight" => "attn_norm.weight",
            "ffn_norm.weight" => "ffn_norm.weight",
            "attn.q_norm.weight" => "attn_q_a_norm.weight",
            "attn.kv_norm.weight" => "attn_kv_a_norm.weight",

            // Main attention projections (query LoRA, shared KV, grouped-O).
            "attn.wq_a.weight" => "attn_q_a.weight",
            "attn.wq_b.weight" => "attn_q_b.weight",
            "attn.wkv.weight" => "attn_kv.weight",
            "attn.wo_a.weight" => "attn_output_a.weight",
            "attn.wo_b.weight" => "attn_output_b.weight",

            // CSA2 compressor (kv_source layers only).
            "attn.compressor.wkv.weight" => "attn_compressor_kv.weight",
            "attn.compressor.wgate.weight" => "attn_compressor_gate.weight",
            "attn.compressor.norm.weight" => "attn_compressor_norm.weight",

            // CSA2 indexer (index_source layers only). The builder asks for
            // the dotted `indexer.*` spellings; `v41_tensor_name_variants`
            // also accepts the `indexer_compressor_*` renames, but the
            // canonical request is what we map to.
            "attn.indexer.wq_b.weight" => "indexer.attn_q_b.weight",
            "attn.indexer.wk.weight" => "indexer.attn_k.weight",
            "attn.indexer.k_norm.weight" => "indexer.k_norm.weight",
            "attn.indexer.weights_proj.weight" => "indexer.proj.weight",

            // MoE router. `gate.bias` is the routing correction bias that
            // SELECTS experts without scaling their weights; `bias_vl` is the
            // image-span variant, stored but unused by text-only inference.
            "ffn.gate.weight" => "ffn_gate_inp.weight",
            "ffn.gate.bias" => "exp_probs_b.bias",
            "ffn.gate.bias_vl" => "exp_probs_b_vl.bias",

            // Always-on shared expert.
            "ffn.shared_experts.w1.weight" => "ffn_gate_shexp.weight",
            "ffn.shared_experts.w3.weight" => "ffn_up_shexp.weight",
            "ffn.shared_experts.w2.weight" => "ffn_down_shexp.weight",

            // Engram conditional memory (engram_layer_ids only). Kept in the
            // release's own spelling: the engram loader addresses these by
            // `layers.N.engram.*` directly (see `attach_engram_tables`), so
            // they are deliberately NOT rewritten to a `blk.N.*` form.
            _ if tail.starts_with("engram.") => return None,

            // Routed experts: `ffn.experts.E.wK.weight`. These collapse to one
            // batched internal tensor per layer, so they are handled by the
            // batched-expert path, not a 1:1 name mapping.
            _ if tail.starts_with("ffn.experts.") => return None,

            _ => return None,
        };
        Some(format!("{blk}.{internal_suffix}"))
    }

    /// `is_qwen35` gates the Gated DeltaNet `linear_attn.*` names, which
    /// are Qwen3.5's spelling only (and carry Qwen3.5's element transforms).
    fn map_hf_to_internal(hf_name: &str, is_gemma: bool, is_qwen35: bool) -> Option<String> {
        // Strip common prefixes to normalize across model types.
        // Gemma 4 multimodal uses "model.language_model." prefix;
        // standard models use "model." prefix.
        let normalized = hf_name
            .strip_prefix("model.language_model.")
            // Kimi-VL / Kimi-K2.5 wrap the text backbone the other way round.
            .or_else(|| hf_name.strip_prefix("language_model.model."))
            .or_else(|| hf_name.strip_prefix("model."))
            .unwrap_or(hf_name);

        // Non-layer tensors
        match normalized {
            "embed_tokens.weight" => return Some("token_embd.weight".into()),
            "norm.weight" => return Some("output_norm.weight".into()),
            // Gemma 4 PLIE shared tensors
            "per_layer_model_projection.weight" | "per_layer_model_proj.weight" => {
                return Some("per_layer_model_proj.weight".into());
            }
            "embed_tokens_per_layer.weight" | "per_layer_token_embd.weight" => {
                return Some("per_layer_token_embd.weight".into());
            }
            "per_layer_projection_norm.weight" | "per_layer_proj_norm.weight" => {
                return Some("per_layer_proj_norm.weight".into());
            }
            _ => {}
        }

        // Top-level lm_head (also under the Kimi language_model wrapper)
        if hf_name == "lm_head.weight" || hf_name == "language_model.lm_head.weight" {
            return Some("output.weight".into());
        }

        // Layer tensors: layers.{i}.suffix
        if let Some(rest) = normalized.strip_prefix("layers.") {
            let dot_pos = rest.find('.')?;
            let layer_num: usize = rest[..dot_pos].parse().ok()?;
            let suffix = &rest[dot_pos + 1..];

            // `linear_attn.*` is Qwen3.5's Gated DeltaNet spelling. Another
            // architecture using that prefix (Qwen3-Next's fused
            // `in_proj_qkvz`, say) must not be read as Qwen3.5 tensors: the
            // loader applies Qwen3.5's `A_log` / norm transforms only there.
            if !is_qwen35 && suffix.starts_with("linear_attn.") {
                return None;
            }

            let internal_suffix = match suffix {
                // Attention projections
                "self_attn.q_proj.weight" => "attn_q.weight",
                "self_attn.k_proj.weight" => "attn_k.weight",
                "self_attn.v_proj.weight" => "attn_v.weight",
                "self_attn.o_proj.weight" => "attn_output.weight",
                "self_attn.q_proj.bias" => "attn_q.bias",
                "self_attn.k_proj.bias" => "attn_k.bias",
                "self_attn.v_proj.bias" => "attn_v.bias",
                "self_attn.o_proj.bias" => "attn_output.bias",

                // Attention normalization
                "self_attn.q_norm.weight" => "attn_q_norm.weight",
                "self_attn.k_norm.weight" => "attn_k_norm.weight",
                // Hunyuan names its per-head QK-norm weights differently
                // from Qwen3's q_norm/k_norm.
                "self_attn.query_layernorm.weight" => "attn_q_norm.weight",
                "self_attn.key_layernorm.weight" => "attn_k_norm.weight",

                // MLP projections
                "mlp.gate_proj.weight" => "ffn_gate.weight",
                "mlp.up_proj.weight" => "ffn_up.weight",
                "mlp.down_proj.weight" => "ffn_down.weight",
                "mlp.gate_proj.bias" => "ffn_gate.bias",
                "mlp.up_proj.bias" => "ffn_up.bias",
                "mlp.down_proj.bias" => "ffn_down.bias",

                // Norm layers — Gemma uses different naming than LLaMA
                "input_layernorm.weight" => "attn_norm.weight",
                "post_attention_layernorm.weight" => {
                    if is_gemma {
                        "post_attention_norm.weight"
                    } else {
                        "ffn_norm.weight"
                    }
                }
                "pre_feedforward_layernorm.weight" => "ffn_norm.weight",
                "post_feedforward_layernorm.weight" => "post_ffw_norm.weight",

                // Gemma 4 PLIE per-layer tensors
                "per_layer_input_gate.weight" => "inp_gate.weight",
                "per_layer_projection.weight" | "per_layer_proj.weight" => "proj.weight",
                "post_per_layer_input_norm.weight" | "per_layer_post_norm.weight" => {
                    "post_norm.weight"
                }
                "layer_scalar" | "layer_output_scale" => "layer_output_scale.weight",

                // Gated DeltaNet linear attention (Qwen3.5 `linear_attn.*`),
                // spelled as the GGUF DeltaNet tensors `load_deltanet_layer`
                // reads.
                "linear_attn.in_proj_qkv.weight" => "attn_qkv.weight",
                "linear_attn.in_proj_z.weight" => "attn_gate.weight",
                "linear_attn.in_proj_b.weight" => "ssm_beta.weight",
                "linear_attn.in_proj_a.weight" => "ssm_alpha.weight",
                "linear_attn.conv1d.weight" => "ssm_conv1d.weight",
                "linear_attn.A_log" => "ssm_a",
                "linear_attn.dt_bias" => "ssm_dt.bias",
                "linear_attn.norm.weight" => "ssm_norm.weight",
                "linear_attn.out_proj.weight" => "ssm_out.weight",

                _ => return None,
            };

            return Some(format!("blk.{}.{}", layer_num, internal_suffix));
        }

        None
    }

    /// Handle DeepSeek V2/V3 expert batching.
    ///
    /// HuggingFace stores each expert as a separate tensor:
    ///   layers.{L}.mlp.experts.{E}.gate_proj.weight
    ///   layers.{L}.mlp.experts.{E}.up_proj.weight
    ///   layers.{L}.mlp.experts.{E}.down_proj.weight
    ///
    /// Internal format batches all experts into a single 3D tensor:
    ///   blk.{L}.ffn_gate_exps.weight  [n_experts, intermediate_size, hidden_size]
    ///   blk.{L}.ffn_up_exps.weight    [n_experts, intermediate_size, hidden_size]
    ///   blk.{L}.ffn_down_exps.weight  [n_experts, hidden_size, intermediate_size]
    ///
    /// The loader will collect all expert tensors for a given layer/projection,
    /// concatenate them along the expert dimension, and store as the batched tensor.
    pub fn map_deepseek_expert(hf_name: &str) -> Option<String> {
        // Strip wrapper prefixes ("model.", Kimi's "language_model.model.").
        let normalized = hf_name
            .strip_prefix("language_model.model.")
            .or_else(|| hf_name.strip_prefix("model."))
            .unwrap_or(hf_name);

        // Pattern: layers.{L}.mlp.experts.{E}.{gate|up|down}_proj.weight
        if let Some(rest) = normalized.strip_prefix("layers.") {
            let dot_pos = rest.find('.')?;
            let layer_num: usize = rest[..dot_pos].parse().ok()?;
            let suffix = &rest[dot_pos + 1..];

            if let Some(expert_suffix) = suffix.strip_prefix("mlp.experts.") {
                let dot_pos = expert_suffix.find('.')?;
                let _expert_num: usize = expert_suffix[..dot_pos].parse().ok()?;
                let proj_name = &expert_suffix[dot_pos + 1..];

                let internal_suffix = match proj_name {
                    "gate_proj.weight" => "ffn_gate_exps.weight",
                    "up_proj.weight" => "ffn_up_exps.weight",
                    "down_proj.weight" => "ffn_down_exps.weight",
                    _ => return None,
                };

                return Some(format!("blk.{}.{}", layer_num, internal_suffix));
            }

            // DeepSeek's shared experts (plural "shared_experts") and
            // Qwen2-MoE's single always-on shared expert (singular
            // "shared_expert") map to the same internal ffn_*_shexp names —
            // the loader doesn't care which HF family produced them.
            // Normalize the prefix once so the plural/singular arms can't
            // drift out of sync with each other.
            if let Some(proj) = suffix
                .strip_prefix("mlp.shared_experts.")
                .or_else(|| suffix.strip_prefix("mlp.shared_expert."))
            {
                let internal_suffix = match proj {
                    "gate_proj.weight" => "ffn_gate_shexp.weight",
                    "up_proj.weight" => "ffn_up_shexp.weight",
                    "down_proj.weight" => "ffn_down_shexp.weight",
                    _ => return None,
                };
                return Some(format!("blk.{}.{}", layer_num, internal_suffix));
            }

            // DeepSeek V2/V3 MLA projections
            match suffix {
                "self_attn.q_a_proj.weight" => {
                    return Some(format!("blk.{}.attn_q_a.weight", layer_num));
                }
                "self_attn.q_a_layernorm.weight" => {
                    return Some(format!("blk.{}.attn_q_a_norm.weight", layer_num));
                }
                "self_attn.q_b_proj.weight" => {
                    return Some(format!("blk.{}.attn_q_b.weight", layer_num));
                }
                "self_attn.kv_a_proj_with_mqa.weight" => {
                    return Some(format!("blk.{}.attn_kv_a_mqa.weight", layer_num));
                }
                "self_attn.kv_a_layernorm.weight" => {
                    return Some(format!("blk.{}.attn_kv_a_norm.weight", layer_num));
                }
                "self_attn.kv_b_proj.weight" => {
                    return Some(format!("blk.{}.attn_kv_b.weight", layer_num));
                }
                "self_attn.o_proj.weight" => {
                    return Some(format!("blk.{}.attn_output.weight", layer_num));
                }

                // GLM-5.2 DSA "lightning indexer" — five per-layer tensors.
                // Real GGUF names these `blk.N.indexer.*`; mirror that
                // internal naming here.
                "self_attn.indexer.wq_b.weight" => {
                    return Some(format!("blk.{}.indexer.attn_q_b.weight", layer_num));
                }
                "self_attn.indexer.wk.weight" => {
                    return Some(format!("blk.{}.indexer.attn_k.weight", layer_num));
                }
                "self_attn.indexer.k_norm.weight" => {
                    return Some(format!("blk.{}.indexer.k_norm.weight", layer_num));
                }
                "self_attn.indexer.k_norm.bias" => {
                    return Some(format!("blk.{}.indexer.k_norm.bias", layer_num));
                }
                "self_attn.indexer.weights_proj.weight" => {
                    return Some(format!("blk.{}.indexer.proj.weight", layer_num));
                }

                // DeepSeek V3 MTP (nextn) head tensors — live at layer index
                // num_layers. GGUF conversions drop these, so the internal
                // names are our own (nextn.-prefixed).
                "eh_proj.weight" => {
                    return Some(format!("blk.{}.nextn.eh_proj.weight", layer_num));
                }
                "enorm.weight" => {
                    return Some(format!("blk.{}.nextn.enorm.weight", layer_num));
                }
                "hnorm.weight" => {
                    return Some(format!("blk.{}.nextn.hnorm.weight", layer_num));
                }
                "embed_tokens.weight" => {
                    return Some(format!("blk.{}.nextn.token_embd.weight", layer_num));
                }
                "shared_head.norm.weight" => {
                    return Some(format!("blk.{}.nextn.shared_head_norm.weight", layer_num));
                }
                "shared_head.head.weight" => {
                    return Some(format!("blk.{}.nextn.shared_head.weight", layer_num));
                }

                // DeepSeek MoE router and shared experts. GGUF calls the
                // router ffn_gate_inp, which also disambiguates it from the
                // dense-layer ffn_gate.
                "mlp.gate.weight" => {
                    return Some(format!("blk.{}.ffn_gate_inp.weight", layer_num));
                }
                // V3 / Kimi K2 noaux_tc routing bias. Qwen2/Qwen3-MoE HF
                // checkpoints don't emit this tensor, but if a future
                // non-MLA MoE variant did, mapping it here is harmless: those
                // architectures leave topk_method at its default Greedy, and
                // the greedy router never reads exp_probs_b — intentional
                // and inert for non-MLA MoE.
                "mlp.gate.e_score_correction_bias" => {
                    return Some(format!("blk.{}.exp_probs_b.bias", layer_num));
                }
                // Qwen2-MoE's dedicated gate that mixes the singular shared
                // expert's output in (the shared_expert(s) projections
                // themselves are handled above, before this match).
                "mlp.shared_expert_gate.weight" => {
                    return Some(format!("blk.{}.ffn_gate_inp_shexp.weight", layer_num));
                }

                _ => {}
            }
        }

        None
    }

    /// Handle Hunyuan-v1-MoE (and Hy3) tensor naming. Routed-expert naming
    /// is identical to DeepSeek's (`mlp.experts.{E}.*`), but the router and
    /// shared-expert names differ, and internal target names follow the
    /// GGUF/generic-MoE convention (`ffn_gate_inp`/`ffn_*_shexp`) rather
    /// than DeepSeek's own differently-named internal convention
    /// (`ffn_gate`/`ffn_shared_*`), so both loaders agree on one scheme.
    pub fn map_hunyuan_moe_expert(hf_name: &str) -> Option<String> {
        let normalized = hf_name
            .strip_prefix("language_model.model.")
            .or_else(|| hf_name.strip_prefix("model."))
            .unwrap_or(hf_name);

        let rest = normalized.strip_prefix("layers.")?;
        let dot_pos = rest.find('.')?;
        let layer_num: usize = rest[..dot_pos].parse().ok()?;
        let suffix = &rest[dot_pos + 1..];

        if let Some(expert_suffix) = suffix.strip_prefix("mlp.experts.") {
            let dot_pos = expert_suffix.find('.')?;
            let _expert_num: usize = expert_suffix[..dot_pos].parse().ok()?;
            let proj_name = &expert_suffix[dot_pos + 1..];
            let internal_suffix = match proj_name {
                "gate_proj.weight" => "ffn_gate_exps.weight",
                "up_proj.weight" => "ffn_up_exps.weight",
                "down_proj.weight" => "ffn_down_exps.weight",
                _ => return None,
            };
            return Some(format!("blk.{}.{}", layer_num, internal_suffix));
        }

        match suffix {
            "mlp.gate.wg.weight" => Some(format!("blk.{}.ffn_gate_inp.weight", layer_num)),
            // Hy3 names its router differently from Hunyuan-v1-MoE, but
            // both map to the same internal ffn_gate_inp.weight convention.
            "mlp.router.gate.weight" => Some(format!("blk.{}.ffn_gate_inp.weight", layer_num)),
            // Hy3-only: aux-loss-free expert-routing bias (NoauxTc).
            "mlp.expert_bias" => Some(format!("blk.{}.ffn_expert_bias", layer_num)),
            "mlp.shared_mlp.gate_proj.weight" => {
                Some(format!("blk.{}.ffn_gate_shexp.weight", layer_num))
            }
            "mlp.shared_mlp.up_proj.weight" => {
                Some(format!("blk.{}.ffn_up_shexp.weight", layer_num))
            }
            "mlp.shared_mlp.down_proj.weight" => {
                Some(format!("blk.{}.ffn_down_shexp.weight", layer_num))
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// CAI-69: the V4.1 mapping, pinned to names taken from the REAL
    /// DeepSeek-V4.1-Flash `model.safetensors.index.json`.
    #[test]
    fn v41_safetensors_names_map_to_the_builder_spellings() {
        let names: Vec<String> = [
            "embed.weight",
            "head.weight",
            "norm.weight",
            "layers.2.attn_norm.weight",
            "layers.2.ffn_norm.weight",
            "layers.2.attn.attn_sink",
            "layers.2.attn.q_norm.weight",
            "layers.2.attn.kv_norm.weight",
            "layers.2.attn.wq_a.weight",
            "layers.2.attn.wq_b.weight",
            "layers.2.attn.wkv.weight",
            "layers.2.attn.wo_a.weight",
            "layers.2.attn.wo_b.weight",
            "layers.2.attn.compressor.wkv.weight",
            "layers.2.attn.compressor.wgate.weight",
            "layers.2.attn.compressor.norm.weight",
            "layers.2.attn.indexer.wq_b.weight",
            "layers.2.attn.indexer.wk.weight",
            "layers.2.attn.indexer.k_norm.weight",
            "layers.2.attn.indexer.weights_proj.weight",
            "layers.2.ffn.gate.weight",
            "layers.2.ffn.gate.bias",
            "layers.2.ffn.gate.bias_vl",
            "layers.2.ffn.shared_experts.w1.weight",
            "layers.2.ffn.shared_experts.w2.weight",
            "layers.2.ffn.shared_experts.w3.weight",
            "layers.2.hc_attn_fn",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();

        let m = TensorNameMapper::from_tensor_names(&names, Architecture::DeepSeekV41);

        assert_eq!(m.to_internal("embed.weight"), Some("token_embd.weight"));
        assert_eq!(m.to_internal("head.weight"), Some("output.weight"));
        assert_eq!(m.to_internal("norm.weight"), Some("output_norm.weight"));
        assert_eq!(
            m.to_internal("layers.2.attn.wq_a.weight"),
            Some("blk.2.attn_q_a.weight")
        );
        assert_eq!(
            m.to_internal("layers.2.attn.wkv.weight"),
            Some("blk.2.attn_kv.weight")
        );
        assert_eq!(
            m.to_internal("layers.2.attn.wo_b.weight"),
            Some("blk.2.attn_output_b.weight")
        );
        // q_norm is the query-LoRA norm, not a per-head QK norm.
        assert_eq!(
            m.to_internal("layers.2.attn.q_norm.weight"),
            Some("blk.2.attn_q_a_norm.weight")
        );
        assert_eq!(
            m.to_internal("layers.2.attn.kv_norm.weight"),
            Some("blk.2.attn_kv_a_norm.weight")
        );
        // Sinks carry no `.weight` in either scheme.
        assert_eq!(
            m.to_internal("layers.2.attn.attn_sink"),
            Some("blk.2.attn_sinks")
        );
        assert_eq!(
            m.to_internal("layers.2.attn.compressor.wgate.weight"),
            Some("blk.2.attn_compressor_gate.weight")
        );
        assert_eq!(
            m.to_internal("layers.2.attn.indexer.wk.weight"),
            Some("blk.2.indexer.attn_k.weight")
        );
        assert_eq!(
            m.to_internal("layers.2.attn.indexer.weights_proj.weight"),
            Some("blk.2.indexer.proj.weight")
        );
        // Router bias selects experts, never scales them.
        assert_eq!(
            m.to_internal("layers.2.ffn.gate.bias"),
            Some("blk.2.exp_probs_b.bias")
        );
        // Shared expert: w1 gate, w3 up, w2 down -- NOT positional.
        assert_eq!(
            m.to_internal("layers.2.ffn.shared_experts.w1.weight"),
            Some("blk.2.ffn_gate_shexp.weight")
        );
        assert_eq!(
            m.to_internal("layers.2.ffn.shared_experts.w3.weight"),
            Some("blk.2.ffn_up_shexp.weight")
        );
        assert_eq!(
            m.to_internal("layers.2.ffn.shared_experts.w2.weight"),
            Some("blk.2.ffn_down_shexp.weight")
        );
        assert_eq!(
            m.to_internal("layers.2.hc_attn_fn"),
            Some("blk.2.hc_attn_fn")
        );
        // Reverse direction for the 1:1 entries the loader resolves.
        assert_eq!(
            m.to_hf("blk.2.attn_compressor_kv.weight"),
            Some("layers.2.attn.compressor.wkv.weight")
        );
    }

    /// Names the V4.1 mapping deliberately leaves alone.
    #[test]
    fn v41_mapping_skips_vision_mtp_and_batched_experts() {
        let names: Vec<String> = [
            "vision.blocks.0.attn.wqkv.weight",
            "aligner.w1.weight",
            "image_start",
            "mtp.0.attn.wq_a.weight",
            "mtp.0.markov_head.head.weight",
            "layers.2.ffn.experts.5.w1.weight",
            "layers.1.engram.embed.weight",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();

        let m = TensorNameMapper::from_tensor_names(&names, Architecture::DeepSeekV41);
        assert!(
            m.is_empty(),
            "vision tower, DSpark mtp stages, batched experts and engram tables \
             must not enter the main stack namespace; got {} entries",
            m.len()
        );
    }

    /// The generic `linear_attn.*` arm belongs to Qwen3.5 alone (Qwen3Next
    /// maps its own DeltaNet names through `qwen3next::map_hf_to_internal`).
    #[test]
    fn linear_attn_names_are_qwen35_only() {
        for arch in [Architecture::Llama, Architecture::Qwen2] {
            for hf in [
                "model.layers.0.linear_attn.in_proj_qkv.weight",
                "model.layers.0.linear_attn.A_log",
                "model.layers.0.linear_attn.out_proj.weight",
            ] {
                assert_eq!(hf_to_internal(hf, arch), None, "{arch:?} {hf}");
            }
            // The ordinary names still map for those architectures.
            assert_eq!(
                hf_to_internal("model.layers.0.self_attn.q_proj.weight", arch).as_deref(),
                Some("blk.0.attn_q.weight"),
                "{arch:?}"
            );
        }
        assert_eq!(
            hf_to_internal("model.layers.0.linear_attn.A_log", Architecture::Qwen35).as_deref(),
            Some("blk.0.ssm_a")
        );
    }

    #[test]
    fn qwen35_linear_attn_and_skips() {
        let a = Architecture::Qwen35;
        for (hf, want) in [
            (
                "model.layers.0.linear_attn.in_proj_qkv.weight",
                "blk.0.attn_qkv.weight",
            ),
            (
                "model.layers.0.linear_attn.in_proj_z.weight",
                "blk.0.attn_gate.weight",
            ),
            (
                "model.layers.0.linear_attn.in_proj_b.weight",
                "blk.0.ssm_beta.weight",
            ),
            (
                "model.layers.0.linear_attn.in_proj_a.weight",
                "blk.0.ssm_alpha.weight",
            ),
            (
                "model.layers.0.linear_attn.conv1d.weight",
                "blk.0.ssm_conv1d.weight",
            ),
            ("model.layers.0.linear_attn.A_log", "blk.0.ssm_a"),
            ("model.layers.0.linear_attn.dt_bias", "blk.0.ssm_dt.bias"),
            (
                "model.layers.0.linear_attn.norm.weight",
                "blk.0.ssm_norm.weight",
            ),
            (
                "model.layers.0.linear_attn.out_proj.weight",
                "blk.0.ssm_out.weight",
            ),
            (
                "model.layers.3.self_attn.q_proj.weight",
                "blk.3.attn_q.weight",
            ),
            (
                "model.language_model.layers.1.mlp.up_proj.weight",
                "blk.1.ffn_up.weight",
            ),
            ("model.norm.weight", "output_norm.weight"),
            ("lm_head.weight", "output.weight"),
        ] {
            assert_eq!(hf_to_internal(hf, a).as_deref(), Some(want), "{hf}");
        }
        for hf in [
            "mtp.layers.0.self_attn.q_proj.weight",
            "mtp.fc.weight",
            "model.visual.blocks.0.attn.qkv.weight",
            "visual.merger.mlp.0.weight",
        ] {
            assert_eq!(hf_to_internal(hf, a), None, "{hf}");
        }
    }

    #[test]
    fn qwen35_transforms() {
        use crate::safetensors::qwen4exp::Transform;
        for n in [
            "blk.0.attn_norm.weight",
            "blk.0.ffn_norm.weight",
            "output_norm.weight",
            "blk.3.attn_q_norm.weight",
            "blk.3.attn_k_norm.weight",
        ] {
            assert_eq!(qwen35_transform_for(n), Transform::AddOne, "{n}");
        }
        assert_eq!(qwen35_transform_for("blk.0.ssm_a"), Transform::NegExp);
        assert_eq!(
            qwen35_transform_for("blk.0.ssm_norm.weight"),
            Transform::Copy
        );
        assert_eq!(
            qwen35_transform_for("blk.0.attn_qkv.weight"),
            Transform::Copy
        );
    }

    fn make_mapper(names: &[&str], arch: Architecture) -> TensorNameMapper {
        let names: Vec<String> = names.iter().map(|s| s.to_string()).collect();
        TensorNameMapper::from_tensor_names(&names, arch)
    }

    /// Hunyuan-Dense names its per-head QK-norm weights
    /// `query_layernorm`/`key_layernorm`, unlike Qwen3's `q_norm`/`k_norm`.
    #[test]
    fn maps_hunyuan_query_key_layernorm_to_attn_qk_norm() {
        let names = vec![
            "model.layers.0.self_attn.query_layernorm.weight",
            "model.layers.0.self_attn.key_layernorm.weight",
        ];
        let m = make_mapper(&names, Architecture::HunyuanDense);
        assert_eq!(
            m.to_internal("model.layers.0.self_attn.query_layernorm.weight"),
            Some("blk.0.attn_q_norm.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.0.self_attn.key_layernorm.weight"),
            Some("blk.0.attn_k_norm.weight")
        );
    }

    #[test]
    fn maps_hunyuan_moe_router_shared_and_routed_experts() {
        let names = vec![
            "model.layers.0.mlp.gate.wg.weight",
            "model.layers.0.mlp.shared_mlp.gate_proj.weight",
            "model.layers.0.mlp.shared_mlp.up_proj.weight",
            "model.layers.0.mlp.shared_mlp.down_proj.weight",
            "model.layers.0.mlp.experts.0.gate_proj.weight",
            "model.layers.0.mlp.experts.0.up_proj.weight",
            "model.layers.0.mlp.experts.0.down_proj.weight",
        ];
        let m = make_mapper(&names, Architecture::HunyuanMoe);
        assert_eq!(
            m.to_internal("model.layers.0.mlp.gate.wg.weight"),
            Some("blk.0.ffn_gate_inp.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.0.mlp.shared_mlp.gate_proj.weight"),
            Some("blk.0.ffn_gate_shexp.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.0.mlp.shared_mlp.up_proj.weight"),
            Some("blk.0.ffn_up_shexp.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.0.mlp.shared_mlp.down_proj.weight"),
            Some("blk.0.ffn_down_shexp.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.0.mlp.experts.0.gate_proj.weight"),
            Some("blk.0.ffn_gate_exps.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.0.mlp.experts.0.up_proj.weight"),
            Some("blk.0.ffn_up_exps.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.0.mlp.experts.0.down_proj.weight"),
            Some("blk.0.ffn_down_exps.weight")
        );
    }

    #[test]
    fn maps_hy3_router_and_expert_bias() {
        let names = vec![
            "model.layers.1.mlp.router.gate.weight",
            "model.layers.1.mlp.expert_bias",
            "model.layers.1.mlp.shared_mlp.gate_proj.weight",
            "model.layers.1.mlp.experts.0.gate_proj.weight",
        ];
        let m = make_mapper(&names, Architecture::Hy3);
        assert_eq!(
            m.to_internal("model.layers.1.mlp.router.gate.weight"),
            Some("blk.1.ffn_gate_inp.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.1.mlp.expert_bias"),
            Some("blk.1.ffn_expert_bias")
        );
        // Shared/routed-expert naming already worked for HunyuanMoe (Phase 2) —
        // confirm it also works when the architecture is Hy3.
        assert_eq!(
            m.to_internal("model.layers.1.mlp.shared_mlp.gate_proj.weight"),
            Some("blk.1.ffn_gate_shexp.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.1.mlp.experts.0.gate_proj.weight"),
            Some("blk.1.ffn_gate_exps.weight")
        );
    }

    /// Kimi-VL / Kimi-K2.5 wrap the DeepSeek backbone under a
    /// "language_model." prefix (note: opposite order from Gemma 4's
    /// "model.language_model."). Vision-tower tensors are simply unmapped.
    #[test]
    fn test_kimi_language_model_prefix() {
        let names = vec![
            "language_model.model.embed_tokens.weight",
            "language_model.model.norm.weight",
            "language_model.lm_head.weight",
            "language_model.model.layers.0.self_attn.kv_a_layernorm.weight",
            "language_model.model.layers.0.mlp.gate.e_score_correction_bias",
            "vision_tower.encoder.blocks.0.mlp.fc0.weight",
        ];
        let m = make_mapper(&names, Architecture::KimiK2);
        assert_eq!(
            m.to_hf("token_embd.weight"),
            Some("language_model.model.embed_tokens.weight")
        );
        assert_eq!(
            m.to_hf("output_norm.weight"),
            Some("language_model.model.norm.weight")
        );
        assert_eq!(
            m.to_hf("output.weight"),
            Some("language_model.lm_head.weight")
        );
        assert_eq!(
            m.to_hf("blk.0.attn_kv_a_norm.weight"),
            Some("language_model.model.layers.0.self_attn.kv_a_layernorm.weight")
        );
        assert_eq!(
            m.to_hf("blk.0.exp_probs_b.bias"),
            Some("language_model.model.layers.0.mlp.gate.e_score_correction_bias")
        );
    }

    /// MTP (nextn) tensors at layer index num_layers (GigaChat3 layout).
    #[test]
    fn test_deepseek_mtp_tensor_mapping() {
        let names = vec![
            "model.layers.26.eh_proj.weight",
            "model.layers.26.enorm.weight",
            "model.layers.26.hnorm.weight",
            "model.layers.26.embed_tokens.weight",
            "model.layers.26.shared_head.norm.weight",
            "model.layers.26.shared_head.head.weight",
        ];
        let m = make_mapper(&names, Architecture::DeepSeekV3);
        assert_eq!(
            m.to_hf("blk.26.nextn.eh_proj.weight"),
            Some("model.layers.26.eh_proj.weight")
        );
        assert_eq!(
            m.to_hf("blk.26.nextn.token_embd.weight"),
            Some("model.layers.26.embed_tokens.weight")
        );
        assert_eq!(
            m.to_hf("blk.26.nextn.shared_head_norm.weight"),
            Some("model.layers.26.shared_head.norm.weight")
        );
        assert_eq!(
            m.to_hf("blk.26.nextn.shared_head.weight"),
            Some("model.layers.26.shared_head.head.weight")
        );
    }

    #[test]
    fn test_deepseek_v3_expert_bias_mapping() {
        let names = vec!["model.layers.1.mlp.gate.e_score_correction_bias"];
        let m = make_mapper(&names, Architecture::DeepSeekV3);
        assert_eq!(
            m.to_hf("blk.1.exp_probs_b.bias"),
            Some("model.layers.1.mlp.gate.e_score_correction_bias")
        );
    }

    #[test]
    fn test_llama_basic_mapping() {
        let names = vec![
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.post_attention_layernorm.weight",
            "model.norm.weight",
            "lm_head.weight",
        ];
        let m = make_mapper(&names, Architecture::Llama3);

        assert_eq!(
            m.to_internal("model.embed_tokens.weight"),
            Some("token_embd.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.0.self_attn.q_proj.weight"),
            Some("blk.0.attn_q.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.0.mlp.gate_proj.weight"),
            Some("blk.0.ffn_gate.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.0.post_attention_layernorm.weight"),
            Some("blk.0.ffn_norm.weight")
        );
        assert_eq!(
            m.to_internal("model.norm.weight"),
            Some("output_norm.weight")
        );
        assert_eq!(m.to_internal("lm_head.weight"), Some("output.weight"));

        // Reverse lookup
        assert_eq!(
            m.to_hf("token_embd.weight"),
            Some("model.embed_tokens.weight")
        );
        assert_eq!(
            m.to_hf("blk.0.attn_q.weight"),
            Some("model.layers.0.self_attn.q_proj.weight")
        );
    }

    #[test]
    fn test_gemma4_actual_safetensors_names() {
        // Actual tensor names from google/gemma-4-E2B-it SafeTensors file
        let names = vec![
            "model.language_model.embed_tokens.weight",
            "model.language_model.norm.weight",
            "model.language_model.layers.0.self_attn.q_proj.weight",
            "model.language_model.layers.0.self_attn.k_proj.weight",
            "model.language_model.layers.0.self_attn.v_proj.weight",
            "model.language_model.layers.0.self_attn.o_proj.weight",
            "model.language_model.layers.0.self_attn.q_norm.weight",
            "model.language_model.layers.0.self_attn.k_norm.weight",
            "model.language_model.layers.0.mlp.gate_proj.weight",
            "model.language_model.layers.0.mlp.up_proj.weight",
            "model.language_model.layers.0.mlp.down_proj.weight",
            "model.language_model.layers.0.input_layernorm.weight",
            "model.language_model.layers.0.post_attention_layernorm.weight",
            "model.language_model.layers.0.pre_feedforward_layernorm.weight",
            "model.language_model.layers.0.post_feedforward_layernorm.weight",
            "model.language_model.layers.0.per_layer_input_gate.weight",
            "model.language_model.layers.0.per_layer_projection.weight",
            "model.language_model.layers.0.post_per_layer_input_norm.weight",
            "model.language_model.layers.0.layer_scalar",
            "model.language_model.embed_tokens_per_layer.weight",
            "model.language_model.per_layer_model_projection.weight",
            "model.language_model.per_layer_projection_norm.weight",
        ];
        let m = make_mapper(&names, Architecture::Gemma4);

        // Embedding and output
        assert_eq!(
            m.to_internal("model.language_model.embed_tokens.weight"),
            Some("token_embd.weight")
        );
        assert_eq!(
            m.to_internal("model.language_model.norm.weight"),
            Some("output_norm.weight")
        );

        // Standard attention
        assert_eq!(
            m.to_internal("model.language_model.layers.0.self_attn.q_proj.weight"),
            Some("blk.0.attn_q.weight")
        );
        assert_eq!(
            m.to_internal("model.language_model.layers.0.self_attn.o_proj.weight"),
            Some("blk.0.attn_output.weight")
        );

        // QK norm
        assert_eq!(
            m.to_internal("model.language_model.layers.0.self_attn.q_norm.weight"),
            Some("blk.0.attn_q_norm.weight")
        );

        // FFN
        assert_eq!(
            m.to_internal("model.language_model.layers.0.mlp.gate_proj.weight"),
            Some("blk.0.ffn_gate.weight")
        );

        // Gemma norms
        assert_eq!(
            m.to_internal("model.language_model.layers.0.input_layernorm.weight"),
            Some("blk.0.attn_norm.weight")
        );
        assert_eq!(
            m.to_internal("model.language_model.layers.0.post_attention_layernorm.weight"),
            Some("blk.0.post_attention_norm.weight")
        );
        assert_eq!(
            m.to_internal("model.language_model.layers.0.pre_feedforward_layernorm.weight"),
            Some("blk.0.ffn_norm.weight")
        );
        assert_eq!(
            m.to_internal("model.language_model.layers.0.post_feedforward_layernorm.weight"),
            Some("blk.0.post_ffw_norm.weight")
        );

        // PLIE per-layer
        assert_eq!(
            m.to_internal("model.language_model.layers.0.per_layer_input_gate.weight"),
            Some("blk.0.inp_gate.weight")
        );
        assert_eq!(
            m.to_internal("model.language_model.layers.0.per_layer_projection.weight"),
            Some("blk.0.proj.weight")
        );
        assert_eq!(
            m.to_internal("model.language_model.layers.0.post_per_layer_input_norm.weight"),
            Some("blk.0.post_norm.weight")
        );
        assert_eq!(
            m.to_internal("model.language_model.layers.0.layer_scalar"),
            Some("blk.0.layer_output_scale.weight")
        );

        // PLIE shared
        assert_eq!(
            m.to_internal("model.language_model.embed_tokens_per_layer.weight"),
            Some("per_layer_token_embd.weight")
        );
        assert_eq!(
            m.to_internal("model.language_model.per_layer_model_projection.weight"),
            Some("per_layer_model_proj.weight")
        );
        assert_eq!(
            m.to_internal("model.language_model.per_layer_projection_norm.weight"),
            Some("per_layer_proj_norm.weight")
        );
    }

    #[test]
    fn test_multi_layer_mapping() {
        let names = vec![
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.15.self_attn.q_proj.weight",
            "model.layers.34.self_attn.q_proj.weight",
        ];
        let m = make_mapper(&names, Architecture::Llama3);

        assert_eq!(
            m.to_internal("model.layers.15.self_attn.q_proj.weight"),
            Some("blk.15.attn_q.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.34.self_attn.q_proj.weight"),
            Some("blk.34.attn_q.weight")
        );
    }

    #[test]
    fn test_unknown_name_returns_none() {
        let names = vec!["some.random.tensor"];
        let m = make_mapper(&names, Architecture::Llama3);
        assert_eq!(m.to_internal("some.random.tensor"), None);
        assert_eq!(m.to_hf("nonexistent"), None);
    }

    #[test]
    fn test_gemma_vs_llama_post_attention_norm() {
        let names = vec!["model.layers.0.post_attention_layernorm.weight"];

        let llama = make_mapper(&names, Architecture::Llama3);
        assert_eq!(
            llama.to_internal("model.layers.0.post_attention_layernorm.weight"),
            Some("blk.0.ffn_norm.weight")
        );

        let gemma = make_mapper(&names, Architecture::Gemma4);
        assert_eq!(
            gemma.to_internal("model.layers.0.post_attention_layernorm.weight"),
            Some("blk.0.post_attention_norm.weight")
        );
    }

    #[test]
    fn test_deepseek_mla_tensor_mapping() {
        let names = vec![
            "model.embed_tokens.weight",
            "model.norm.weight",
            "lm_head.weight",
            // MLA projections (V3/Kimi K2: full Q-LoRA path)
            "model.layers.0.self_attn.q_a_proj.weight",
            "model.layers.0.self_attn.q_a_layernorm.weight",
            "model.layers.0.self_attn.q_b_proj.weight",
            "model.layers.0.self_attn.kv_a_proj_with_mqa.weight",
            "model.layers.0.self_attn.kv_a_layernorm.weight",
            "model.layers.0.self_attn.kv_b_proj.weight",
            "model.layers.0.self_attn.o_proj.weight",
            // Dense FFN on first layer (first_k_dense_replace=1)
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.post_attention_layernorm.weight",
            // MoE FFN on layer 1
            "model.layers.1.mlp.gate.weight",
            "model.layers.1.mlp.experts.0.gate_proj.weight",
            "model.layers.1.mlp.experts.0.up_proj.weight",
            "model.layers.1.mlp.experts.0.down_proj.weight",
            "model.layers.1.mlp.experts.63.gate_proj.weight",
            "model.layers.1.mlp.shared_experts.gate_proj.weight",
            "model.layers.1.mlp.shared_experts.up_proj.weight",
            "model.layers.1.mlp.shared_experts.down_proj.weight",
        ];
        let m = make_mapper(&names, Architecture::DeepSeekV2);

        // MLA projections
        assert_eq!(
            m.to_internal("model.layers.0.self_attn.q_a_proj.weight"),
            Some("blk.0.attn_q_a.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.0.self_attn.q_a_layernorm.weight"),
            Some("blk.0.attn_q_a_norm.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.0.self_attn.q_b_proj.weight"),
            Some("blk.0.attn_q_b.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.0.self_attn.kv_a_proj_with_mqa.weight"),
            Some("blk.0.attn_kv_a_mqa.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.0.self_attn.kv_a_layernorm.weight"),
            Some("blk.0.attn_kv_a_norm.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.0.self_attn.kv_b_proj.weight"),
            Some("blk.0.attn_kv_b.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.0.self_attn.o_proj.weight"),
            Some("blk.0.attn_output.weight")
        );

        // Dense FFN on layer 0
        assert_eq!(
            m.to_internal("model.layers.0.mlp.gate_proj.weight"),
            Some("blk.0.ffn_gate.weight")
        );

        // MoE on layer 1: experts batch into one internal tensor (no reverse mapping)
        assert_eq!(
            m.to_internal("model.layers.1.mlp.experts.0.gate_proj.weight"),
            Some("blk.1.ffn_gate_exps.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.1.mlp.experts.63.gate_proj.weight"),
            Some("blk.1.ffn_gate_exps.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.1.mlp.experts.0.down_proj.weight"),
            Some("blk.1.ffn_down_exps.weight")
        );

        // Router and shared experts
        assert_eq!(
            m.to_internal("model.layers.1.mlp.gate.weight"),
            Some("blk.1.ffn_gate_inp.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.1.mlp.shared_experts.gate_proj.weight"),
            Some("blk.1.ffn_gate_shexp.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.1.mlp.shared_experts.down_proj.weight"),
            Some("blk.1.ffn_down_shexp.weight")
        );

        // Reverse lookups for non-batched MLA tensors should work
        assert_eq!(
            m.to_hf("blk.0.attn_q_a.weight"),
            Some("model.layers.0.self_attn.q_a_proj.weight")
        );
        assert_eq!(
            m.to_hf("blk.0.attn_kv_b.weight"),
            Some("model.layers.0.self_attn.kv_b_proj.weight")
        );
        // Batched expert tensors are loaded by the SafeTensorsLoader, not via to_hf
        assert_eq!(m.to_hf("blk.1.ffn_gate_exps.weight"), None);
    }

    #[test]
    fn test_bias_tensors() {
        let names = vec![
            "model.layers.0.self_attn.q_proj.bias",
            "model.layers.0.mlp.gate_proj.bias",
        ];
        let m = make_mapper(&names, Architecture::Llama3);

        assert_eq!(
            m.to_internal("model.layers.0.self_attn.q_proj.bias"),
            Some("blk.0.attn_q.bias")
        );
        assert_eq!(
            m.to_internal("model.layers.0.mlp.gate_proj.bias"),
            Some("blk.0.ffn_gate.bias")
        );
    }

    /// Non-MLA MoE (Qwen3-MoE): per-expert tensors collapse to the same
    /// batched internal names as DeepSeek's, the router maps to
    /// ffn_gate_inp, and Qwen3's qk-norm tensors still map via the
    /// standard (non-expert) path.
    #[test]
    fn test_qwen3_moe_expert_and_router_mapping() {
        let names = vec![
            "model.layers.0.mlp.experts.1.gate_proj.weight",
            "model.layers.0.mlp.experts.1.up_proj.weight",
            "model.layers.0.mlp.experts.1.down_proj.weight",
            "model.layers.0.mlp.gate.weight",
            "model.layers.0.self_attn.q_norm.weight",
            "model.layers.0.self_attn.k_norm.weight",
        ];
        let m = make_mapper(&names, Architecture::Qwen3Moe);

        assert_eq!(
            m.to_internal("model.layers.0.mlp.experts.1.gate_proj.weight"),
            Some("blk.0.ffn_gate_exps.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.0.mlp.experts.1.up_proj.weight"),
            Some("blk.0.ffn_up_exps.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.0.mlp.experts.1.down_proj.weight"),
            Some("blk.0.ffn_down_exps.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.0.mlp.gate.weight"),
            Some("blk.0.ffn_gate_inp.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.0.self_attn.q_norm.weight"),
            Some("blk.0.attn_q_norm.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.0.self_attn.k_norm.weight"),
            Some("blk.0.attn_k_norm.weight")
        );
    }

    /// Qwen2-MoE's single always-on shared expert uses SINGULAR
    /// "shared_expert" naming (vs. DeepSeek's plural "shared_experts") plus
    /// a dedicated "shared_expert_gate". Without an explicit arm, these
    /// fall through both map_deepseek_expert and map_hf_to_internal and get
    /// silently dropped, even though `is_moe` now routes Qwen2-MoE tensors
    /// through map_deepseek_expert.
    #[test]
    fn test_qwen2_moe_shared_expert_mapping() {
        let names = vec![
            "model.layers.0.mlp.shared_expert.gate_proj.weight",
            "model.layers.0.mlp.shared_expert.up_proj.weight",
            "model.layers.0.mlp.shared_expert.down_proj.weight",
            "model.layers.0.mlp.shared_expert_gate.weight",
        ];
        let m = make_mapper(&names, Architecture::Qwen2Moe);

        assert_eq!(
            m.to_internal("model.layers.0.mlp.shared_expert.gate_proj.weight"),
            Some("blk.0.ffn_gate_shexp.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.0.mlp.shared_expert.up_proj.weight"),
            Some("blk.0.ffn_up_shexp.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.0.mlp.shared_expert.down_proj.weight"),
            Some("blk.0.ffn_down_shexp.weight")
        );
        assert_eq!(
            m.to_internal("model.layers.0.mlp.shared_expert_gate.weight"),
            Some("blk.0.ffn_gate_inp_shexp.weight")
        );

        // Reverse lookup: these are 1:1 (not batched), so to_hf should work
        // consistently with how other non-expert MLA/shared-expert arms
        // round-trip.
        assert_eq!(
            m.to_hf("blk.0.ffn_gate_shexp.weight"),
            Some("model.layers.0.mlp.shared_expert.gate_proj.weight")
        );
        assert_eq!(
            m.to_hf("blk.0.ffn_up_shexp.weight"),
            Some("model.layers.0.mlp.shared_expert.up_proj.weight")
        );
        assert_eq!(
            m.to_hf("blk.0.ffn_down_shexp.weight"),
            Some("model.layers.0.mlp.shared_expert.down_proj.weight")
        );
        assert_eq!(
            m.to_hf("blk.0.ffn_gate_inp_shexp.weight"),
            Some("model.layers.0.mlp.shared_expert_gate.weight")
        );
    }
}
