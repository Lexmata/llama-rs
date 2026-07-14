//! Opt-in expert weight streaming (design:
//! docs/superpowers/specs/2026-07-13-expert-weight-streaming-design.md).

mod config;
mod spec;
pub(crate) mod store;

pub use config::{
    available_ram_bytes, parse_budget, streaming_config_from_flags, CacheMode, StreamingConfig,
};
pub use spec::{ExpertSpec, TensorSpec};
pub use store::{CachedExpert, ExpertStore, WeightSource};

/// Resolve the three fused expert tensors for a MoE layer (`{prefix}.ffn_{gate,up,down}_exps.weight`)
/// as lazy `TensorSpec`s, slice them per-expert, and register the layer with
/// the `ExpertStore`. Shared by `loader::load_moe_layer` and
/// `deepseek`'s MoE layer construction — both resolve to the same
/// fetch-slice-register-wrap sequence, differing only in how an individual
/// expert's slice is carved out of the fused tensor (`slice`).
///
/// On success returns `ExpertBank::Streamed` wrapping `store`. If any of the
/// three fused tensors cannot be resolved as a lazy spec, returns a
/// `ModelError::ConfigError` naming the first missing tensor.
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

    let (g, u, d) = match (gate_spec, up_spec, down_spec) {
        (Some(g), Some(u), Some(d)) => (g, u, d),
        (gate, up, _) => {
            let missing = if gate.is_none() {
                &gate_name
            } else if up.is_none() {
                &up_name
            } else {
                &down_name
            };
            return Err(ModelError::ConfigError(format!(
                "streaming enabled but fused expert tensor '{missing}' missing for layer {layer_idx}"
            )));
        }
    };

    let specs: Vec<ExpertSpec> = (0..num_experts)
        .map(|e| -> crate::model::ModelResult<ExpertSpec> {
            Ok(ExpertSpec {
                gate: slice(&g, e).map_err(ModelError::ConfigError)?,
                up: slice(&u, e).map_err(ModelError::ConfigError)?,
                down: slice(&d, e).map_err(ModelError::ConfigError)?,
                use_gelu,
            })
        })
        .collect::<crate::model::ModelResult<_>>()?;

    store.register_layer(layer_idx, specs);
    Ok(crate::model::moe::ExpertBank::Streamed {
        store,
        layer_idx,
        num_experts,
    })
}
