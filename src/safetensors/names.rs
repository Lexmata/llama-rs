//! Bidirectional mapper between HuggingFace and llama.cpp-style tensor names.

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
/// naming (Qwen2-MoE, Qwen3-MoE). Do NOT widen this to `architecture.is_moe()`
/// generally — that set also includes Mixtral, Dbrx, GLM4Moe, and others
/// with their own (different) HF naming conventions that were never
/// correctly served by `map_deepseek_expert` and would silently mismatch if
/// routed through it.
fn uses_deepseek_style_expert_naming(architecture: Architecture) -> bool {
    architecture.uses_mla()
        || matches!(
            architecture,
            Architecture::Qwen2Moe | Architecture::Qwen3Moe
        )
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
        let mut hf_to_internal = HashMap::new();
        let mut internal_to_hf = HashMap::new();

        let is_gemma = architecture.is_gemma();
        // MLA family (DeepSeek V2/V3 + Kimi K2) plus the specific non-MLA
        // Qwen-MoE variants that share the same HF expert/router/shared-expert
        // naming `map_deepseek_expert` parses. Deliberately NOT `is_moe()`:
        // that set also includes Mixtral, Dbrx, GLM4Moe, and others with
        // their own HF naming conventions that `map_deepseek_expert` was
        // never written for.
        let uses_deepseek_naming = uses_deepseek_style_expert_naming(architecture);
        // Hunyuan-v1-MoE (and Hy3) reuse DeepSeek's routed-expert batching
        // shape but have their own router/shared-expert naming.
        // Hunyuan-v1-MoE and Hy3 both reuse this expert-tensor-naming path
        // (routed/shared-expert naming is identical between them; the
        // router and expert-bias arms inside map_hunyuan_moe_expert
        // disambiguate the rest).
        let is_hunyuan_moe = matches!(architecture, Architecture::HunyuanMoe | Architecture::Hy3);

        for hf_name in hf_names {
            // Try DeepSeek-shaped expert/router patterns first (also covers
            // non-MLA MoE families with the same per-expert tensor layout).
            if uses_deepseek_naming && let Some(internal) = Self::map_deepseek_expert(hf_name) {
                hf_to_internal.insert(hf_name.clone(), internal.clone());
                // Per-expert tensors all collapse to the same batched internal
                // name (blk.L.ffn_*_exps.weight), so the reverse direction is
                // ambiguous and the loader builds those tensors directly. All
                // other DeepSeek mappings (MLA projections, router, shared
                // experts) are 1:1 and need a reverse entry.
                if !is_batched_expert_internal(&internal) {
                    internal_to_hf.insert(internal, hf_name.clone());
                }
                continue;
            }

            if is_hunyuan_moe && let Some(internal) = Self::map_hunyuan_moe_expert(hf_name) {
                hf_to_internal.insert(hf_name.clone(), internal.clone());
                if !is_batched_expert_internal(&internal) {
                    internal_to_hf.insert(internal, hf_name.clone());
                }
                continue;
            }

            // Standard mapping for non-expert tensors
            if let Some(internal) = Self::map_hf_to_internal(hf_name, is_gemma) {
                hf_to_internal.insert(hf_name.clone(), internal.clone());
                internal_to_hf.insert(internal, hf_name.clone());
            }
        }

        Self {
            hf_to_internal,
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

    fn map_hf_to_internal(hf_name: &str, is_gemma: bool) -> Option<String> {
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
