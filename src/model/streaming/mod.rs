//! Opt-in expert weight streaming (design:
//! docs/superpowers/specs/2026-07-13-expert-weight-streaming-design.md).

mod config;
mod prefetch;
mod spec;
pub(crate) mod store;
mod usage;
mod vram_cache;

pub use config::{
    CacheMode, PrefetchMode, RequantMode, StreamingConfig, available_ram_bytes, parse_budget,
    streaming_config_from_flags,
};
pub use prefetch::Priority;
pub(crate) use prefetch::{LoaderPool, PrefetchRequest};
pub use spec::{ExpertProj, ExpertSpec, Nvfp4Spec, TensorSpec};
pub use store::{CachedExpert, ExpertStore, StoreStats, WeightSource};
pub use usage::UsageFile;
pub use vram_cache::VramCacheStats;
// Only consumed by the CUDA backend (`backend::cuda::{deepseek_gpu,
// vram_uploader}`); the underlying items are still exercised directly by
// `vram_cache`'s own `#[cfg(test)]` unit tests (incl. the CPU-testable
// `mark_hot` test) via `super::*`, which does not go through this re-export.
#[cfg_attr(not(feature = "cuda"), allow(unused_imports))]
pub(crate) use vram_cache::{
    DeviceUploader, ProjectionSink, VramExpertCache, upload_projections_transactional,
};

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
/// Which fused-tensor axis convention a caller's `slice` closure assumes.
/// Qwen2/Qwen3-MoE (`loader.rs`) always slices via `TensorSpec::expert_slice`,
/// which strictly reads `shape[2]` as the expert axis (ne-order only) — the
/// same convention `extract_expert_tensor`/`check_fused_expert_count` assume,
/// so the A2 pre-loop validation applies as-is. DeepSeek slices via
/// `TensorSpec::expert_slice_major`, which auto-detects expert-major
/// (`shape[0] == n_experts`) OR ne-order (`shape[2] == n_experts`) — a
/// strict shape[2]-only check would wrongly reject a legitimate
/// expert-major DeepSeek fused tensor, so that path skips the pre-check
/// here (its own per-call axis detection already errors when neither axis
/// matches; A3 covers the analogous gap for DeepSeek's non-streaming
/// `split_experts` path instead).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum FusedLayoutConvention {
    NeOrderOnly,
    EitherAxis,
}

/// Per-expert activation knobs threaded into every registered [`ExpertSpec`].
/// One struct (not two positional params) so future per-expert knobs extend
/// this instead of growing `register_streamed_layer` arity again.
pub(crate) struct ExpertKnobs {
    pub use_gelu: bool,
    pub swiglu_limit: f32,
}

// ponytail: one parameter per piece of per-layer/per-tensor context the
// loader already has in hand; a wrapper struct would just move these fields
// one level out for its call sites. Revisit if the call sites converge on a
// shared builder.
#[allow(clippy::too_many_arguments)]
pub(crate) fn register_streamed_layer(
    source: &dyn crate::model::loader::ModelSource,
    store: std::sync::Arc<ExpertStore>,
    layer_idx: usize,
    prefix: &str,
    num_experts: usize,
    knobs: ExpertKnobs,
    layout: FusedLayoutConvention,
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
        (Some(g), Some(u), Some(d)) => {
            // A2: same fused-count validation as `loader::load_moe_layer`'s
            // non-streaming path, applied here before any per-expert slice
            // is attempted — this fused (GGUF-style) path is the streaming
            // equivalent of that gap. The SafeTensors per-expert fallback
            // below has no fused tensor and needs no such check. Only
            // applies under the strict ne-order convention (see
            // `FusedLayoutConvention`).
            if layout == FusedLayoutConvention::NeOrderOnly
                && let Some(mismatch) =
                    crate::model::moe::check_fused_expert_count(&g.shape, num_experts)
            {
                let mut msg = format!(
                    "layer {layer_idx}: fused expert tensor encodes {} experts, config declares {num_experts}",
                    mismatch.encoded
                );
                if mismatch.legacy_axis_first_hint {
                    msg.push_str(crate::model::moe::LEGACY_AXIS_FIRST_HINT);
                }
                return Err(ModelError::ConfigError(msg));
            }

            (0..num_experts)
                .map(|e| -> crate::model::ModelResult<ExpertSpec> {
                    Ok(ExpertSpec::new(
                        slice(&g, e).map_err(ModelError::ConfigError)?,
                        slice(&u, e).map_err(ModelError::ConfigError)?,
                        slice(&d, e).map_err(ModelError::ConfigError)?,
                        knobs.use_gelu,
                        knobs.swiglu_limit,
                    ))
                })
                .collect::<crate::model::ModelResult<_>>()?
        }
        _ => {
            // Fused triple incomplete (expected for SafeTensors/HF layouts,
            // which store experts as separate tensors) — fall back to the
            // per-expert path for all experts x three projections. Only
            // error, naming the layer and first missing item, if that also
            // fails.
            let per_expert: Result<Vec<ExpertSpec>, String> = (0..num_experts)
                .map(|e| {
                    let get = |proj: ExpertProj, label: &str| {
                        source
                            .try_per_expert_spec(layer_idx, e, proj)
                            .ok_or_else(|| {
                                format!(
                                    "streaming enabled but no fused or per-expert spec for \
                                 layer {layer_idx} expert {e} ({label})"
                                )
                            })
                    };
                    Ok(ExpertSpec::new(
                        get(ExpertProj::Gate, "gate")?,
                        get(ExpertProj::Up, "up")?,
                        get(ExpertProj::Down, "down")?,
                        knobs.use_gelu,
                        knobs.swiglu_limit,
                    ))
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
            fn try_load_tensor(
                &self,
                _name: &str,
            ) -> crate::model::ModelResult<Option<crate::tensor::Tensor>> {
                Ok(None)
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
            ExpertKnobs {
                use_gelu: false,
                swiglu_limit: 0.0, // unclamped
            },
            FusedLayoutConvention::NeOrderOnly,
            |s, e| s.expert_slice(e),
        )
        .unwrap();
        assert!(matches!(
            bank,
            crate::model::moe::ExpertBank::Streamed { num_experts: 2, .. }
        ));
        // The store actually serves the registered experts.
        let got = store.get_many(0, &[0, 1]).unwrap();
        assert_eq!(got.len(), 2);
    }

    /// A2: the streaming FUSED path (GGUF-style) must apply the same
    /// fused-count validation as `loader::load_moe_layer`'s non-streaming
    /// path — a fused tensor whose shape[2] disagrees with the caller's
    /// `num_experts` must error before any per-expert slice is attempted,
    /// not silently register a wrong-count layer.
    #[test]
    fn register_streamed_layer_fused_shape2_mismatch_errors() {
        let (_dir, gguf, _specs) = crate::model::streaming::store::test_fixture_n(2);
        let store = Arc::new(ExpertStore::new(
            Arc::new(WeightSource::Gguf(gguf)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::ViewOnly,
                ..Default::default()
            },
        ));

        struct FusedMismatchSource {
            cfg: crate::model::ModelConfig,
        }
        impl crate::model::loader::ModelSource for FusedMismatchSource {
            fn config(&self) -> &crate::model::ModelConfig {
                &self.cfg
            }
            fn config_mut(&mut self) -> &mut crate::model::ModelConfig {
                &mut self.cfg
            }
            fn architecture(&self) -> crate::model::Architecture {
                crate::model::Architecture::Qwen3Moe
            }
            fn load_tensor(&self, name: &str) -> crate::model::ModelResult<crate::tensor::Tensor> {
                Err(crate::model::ModelError::MissingTensor(name.into()))
            }
            fn try_load_tensor(
                &self,
                _name: &str,
            ) -> crate::model::ModelResult<Option<crate::tensor::Tensor>> {
                Ok(None)
            }
            fn try_tensor_spec(&self, name: &str) -> Option<TensorSpec> {
                // Fused tensor encodes 4 experts; caller below asks for 2.
                Some(TensorSpec {
                    shard: 0,
                    offset: 0,
                    len: 4 * 2 * 4,
                    dtype: crate::tensor::DType::F32,
                    shape: vec![2, 2, 4],
                    name: name.to_string(),
                    nvfp4: None,
                })
            }
        }

        let src = FusedMismatchSource {
            cfg: Default::default(),
        };
        let err = register_streamed_layer(
            &src,
            Arc::clone(&store),
            0,
            "blk.0",
            2,
            ExpertKnobs {
                use_gelu: false,
                swiglu_limit: 0.0, // unclamped
            },
            FusedLayoutConvention::NeOrderOnly,
            |s, e| s.expert_slice(e),
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains('4'), "expected fused count in message: {msg}");
        assert!(msg.contains('2'), "expected config count in message: {msg}");
    }

    /// The `swiglu_limit` argument must reach every registered expert on
    /// BOTH resolution paths (fused and per-expert fallback), and `0.0`
    /// must round-trip as "unclamped" rather than being replaced by a
    /// default. Reads the limit back off the materialized experts: both
    /// `materialize_owned` and `materialize_view` thread
    /// `spec.swiglu_limit` into `MoeExpert`, so `get_many` observes exactly
    /// what `register_layer` retained.
    #[test]
    fn register_streamed_layer_propagates_swiglu_limit() {
        struct FusedSource {
            cfg: crate::model::ModelConfig,
            gguf: Arc<crate::gguf::GgufFile>,
        }
        impl crate::model::loader::ModelSource for FusedSource {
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
            fn try_load_tensor(
                &self,
                _name: &str,
            ) -> crate::model::ModelResult<Option<crate::tensor::Tensor>> {
                Ok(None)
            }
            fn try_tensor_spec(&self, name: &str) -> Option<TensorSpec> {
                self.gguf.tensor_spec(name)
            }
        }

        // Fused (GGUF-style) path: the fixture carries blk.0 fused triples.
        let (_dir, gguf, _specs) = crate::model::streaming::store::test_fixture_n(2);
        for limit in [10.0f32, 0.0] {
            let store = Arc::new(ExpertStore::new(
                Arc::new(WeightSource::Gguf(Arc::clone(&gguf))),
                StreamingConfig {
                    enabled: true,
                    cache: CacheMode::ViewOnly,
                    ..Default::default()
                },
            ));
            let src = FusedSource {
                cfg: Default::default(),
                gguf: Arc::clone(&gguf),
            };
            register_streamed_layer(
                &src,
                Arc::clone(&store),
                0,
                "blk.0",
                2,
                ExpertKnobs {
                    use_gelu: false,
                    swiglu_limit: limit,
                },
                FusedLayoutConvention::NeOrderOnly,
                |s, e| s.expert_slice(e),
            )
            .unwrap();
            let got = store.get_many(0, &[0, 1]).unwrap();
            assert_eq!(got.len(), 2);
            for (i, expert) in got.iter().enumerate() {
                assert_eq!(
                    expert.expert.swiglu_limit, limit,
                    "fused-path expert {i} must carry swiglu_limit={limit}"
                );
            }
        }

        // Per-expert fallback path: fused names miss, per-expert specs hit.
        let (_dir, gguf, specs) = crate::model::streaming::store::test_fixture_n(2);
        let store = Arc::new(ExpertStore::new(
            Arc::new(WeightSource::Gguf(gguf)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::ViewOnly,
                ..Default::default()
            },
        ));
        struct PerExpertLimitSource {
            cfg: crate::model::ModelConfig,
            specs: Vec<ExpertSpec>,
        }
        impl crate::model::loader::ModelSource for PerExpertLimitSource {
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
            fn try_load_tensor(
                &self,
                _name: &str,
            ) -> crate::model::ModelResult<Option<crate::tensor::Tensor>> {
                Ok(None)
            }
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
        let src = PerExpertLimitSource {
            cfg: Default::default(),
            specs,
        };
        register_streamed_layer(
            &src,
            Arc::clone(&store),
            0,
            "blk.0",
            2,
            ExpertKnobs {
                use_gelu: false,
                swiglu_limit: 10.0,
            },
            FusedLayoutConvention::NeOrderOnly,
            |s, e| s.expert_slice(e),
        )
        .unwrap();
        let got = store.get_many(0, &[0, 1]).unwrap();
        assert_eq!(got.len(), 2);
        for (i, expert) in got.iter().enumerate() {
            assert_eq!(
                expert.expert.swiglu_limit, 10.0,
                "per-expert-path expert {i} must carry swiglu_limit=10.0"
            );
        }
    }
}
