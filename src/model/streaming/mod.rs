//! Opt-in expert weight streaming (design:
//! docs/superpowers/specs/2026-07-13-expert-weight-streaming-design.md).

mod config;
mod spec;
pub(crate) mod store;

pub use config::{
    available_ram_bytes, parse_budget, streaming_config_from_flags, CacheMode, RequantMode,
    StreamingConfig,
};
pub use spec::{ExpertProj, ExpertSpec, TensorSpec};
pub use store::{CachedExpert, ExpertStore, WeightSource};

/// Resolve the three expert tensors for a MoE layer as lazy `TensorSpec`s,
/// slice them per-expert, and register the layer with the `ExpertStore`.
/// Shared by `loader::load_moe_layer` and `deepseek`'s MoE layer
/// construction — both resolve to the same fetch-slice-register-wrap
/// sequence, differing only in how an individual expert's slice is carved
/// out of the fused tensor (`slice`).
///
/// Two resolution paths, tried in order:
/// 1. **Fused** (GGUF-style): `{prefix}.ffn_{gate,up,down}_exps.weight` each
///    resolve as a single lazy spec via `try_tensor_spec`, and `slice` carves
///    out each expert's row from it.
/// 2. **Per-expert fallback** (SafeTensors/HF-style layouts, which store each
///    expert as its own tensor rather than a fused 3D one): if any of the
///    three fused names fails to resolve, falls back to calling
///    `try_per_expert_spec` once per `(expert, projection)` for all
///    `num_experts` experts.
///
/// Error contract: on success returns `ExpertBank::Streamed` wrapping
/// `store`. The fallback is only an error if a per-expert spec is ALSO
/// missing for some `(expert, projection)` — in that case returns a
/// `ModelError::ConfigError` naming `layer_idx`, the expert index, and which
/// projection (gate/up/down) was missing (the first one encountered, not
/// necessarily the only one).
pub(crate) fn register_streamed_layer(
    source: &dyn crate::model::loader::ModelSource,
    store: std::sync::Arc<ExpertStore>,
    layer_idx: usize,
    prefix: &str,
    num_experts: usize,
    use_gelu: bool,
    slice: impl Fn(&TensorSpec, usize) -> Result<TensorSpec, String>,
) -> crate::model::ModelResult<crate::model::moe::ExpertBank> {
    use crate::model::error::ModelError;

    let gate_name = format!("{prefix}.ffn_gate_exps.weight");
    let up_name = format!("{prefix}.ffn_up_exps.weight");
    let down_name = format!("{prefix}.ffn_down_exps.weight");

    let gate_spec = source.try_tensor_spec(&gate_name);
    let up_spec = source.try_tensor_spec(&up_name);
    let down_spec = source.try_tensor_spec(&down_name);

    let specs: Vec<ExpertSpec> = match (gate_spec, up_spec, down_spec) {
        (Some(g), Some(u), Some(d)) => (0..num_experts)
            .map(|e| -> crate::model::ModelResult<ExpertSpec> {
                Ok(ExpertSpec {
                    gate: slice(&g, e).map_err(ModelError::ConfigError)?,
                    up: slice(&u, e).map_err(ModelError::ConfigError)?,
                    down: slice(&d, e).map_err(ModelError::ConfigError)?,
                    use_gelu,
                })
            })
            .collect::<crate::model::ModelResult<_>>()?,
        _ => {
            // Fused triple incomplete (expected for SafeTensors/HF layouts,
            // which store experts as separate tensors) — fall back to the
            // per-expert path for all experts x three projections. Only
            // error, naming the layer and first missing item, if that also
            // fails.
            let per_expert: Result<Vec<ExpertSpec>, String> = (0..num_experts)
                .map(|e| {
                    let get = |proj: ExpertProj, label: &str| {
                        source.try_per_expert_spec(layer_idx, e, proj).ok_or_else(|| {
                            format!(
                                "streaming enabled but no fused or per-expert spec for \
                                 layer {layer_idx} expert {e} ({label})"
                            )
                        })
                    };
                    Ok(ExpertSpec {
                        gate: get(ExpertProj::Gate, "gate")?,
                        up: get(ExpertProj::Up, "up")?,
                        down: get(ExpertProj::Down, "down")?,
                        use_gelu,
                    })
                })
                .collect();
            per_expert.map_err(ModelError::ConfigError)?
        }
    };

    store.register_layer(layer_idx, specs);
    Ok(crate::model::moe::ExpertBank::Streamed {
        store,
        layer_idx,
        num_experts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn register_streamed_layer_falls_back_to_per_expert_specs() {
        let (_dir, gguf, specs) = crate::model::streaming::store::test_fixture_n(2);
        let store = Arc::new(ExpertStore::new(
            Arc::new(WeightSource::Gguf(gguf)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::ViewOnly,
                ..Default::default()
            },
        ));

        struct PerExpertSource {
            cfg: crate::model::ModelConfig,
            specs: Vec<ExpertSpec>,
        }
        impl crate::model::loader::ModelSource for PerExpertSource {
            fn config(&self) -> &crate::model::ModelConfig {
                &self.cfg
            }
            fn config_mut(&mut self) -> &mut crate::model::ModelConfig {
                &mut self.cfg
            }
            fn architecture(&self) -> crate::model::Architecture {
                crate::model::Architecture::Llama
            }
            fn load_tensor(&self, name: &str) -> crate::model::ModelResult<crate::tensor::Tensor> {
                Err(crate::model::ModelError::MissingTensor(name.into()))
            }
            fn try_load_tensor(&self, _name: &str) -> Option<crate::tensor::Tensor> {
                None
            }
            // fused path misses (default try_tensor_spec -> None)
            fn try_per_expert_spec(
                &self,
                _layer: usize,
                e: usize,
                proj: ExpertProj,
            ) -> Option<TensorSpec> {
                let s = self.specs.get(e)?;
                Some(match proj {
                    ExpertProj::Gate => s.gate.clone(),
                    ExpertProj::Up => s.up.clone(),
                    ExpertProj::Down => s.down.clone(),
                })
            }
        }

        let src = PerExpertSource {
            cfg: Default::default(),
            specs: specs.clone(),
        };
        let bank = register_streamed_layer(
            &src,
            Arc::clone(&store),
            0,
            "blk.0",
            2,
            false,
            |s, e| s.expert_slice(e),
        )
        .unwrap();
        assert!(matches!(
            bank,
            crate::model::moe::ExpertBank::Streamed {
                num_experts: 2,
                ..
            }
        ));
        // The store actually serves the registered experts.
        let got = store.get_many(0, &[0, 1]).unwrap();
        assert_eq!(got.len(), 2);
    }
}
