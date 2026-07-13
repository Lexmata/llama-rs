//! ExpertStore: budget-accounted expert cache over a retained mmap (spec §1).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::gguf::GgufFile;
use crate::model::moe::MoeExpert;
use crate::tensor::{Tensor, TensorStorage};

use super::config::StreamingConfig;
use super::spec::{ExpertSpec, TensorSpec};

/// Retained, mmap-backed weight file. Lives in an Arc for the model's
/// lifetime — the single lifetime change streaming makes (spec §1).
#[derive(Debug)]
pub enum WeightSource {
    Gguf(Arc<GgufFile>),
    // SafeTensors variant arrives in phase 2.
}

impl WeightSource {
    pub fn bytes(&self, spec: &TensorSpec) -> Result<&[u8], String> {
        match self {
            Self::Gguf(f) => f
                .tensor_slice(spec.shard, spec.offset, spec.len)
                .ok_or_else(|| format!("tensor bytes out of range for {}", spec.name)),
        }
    }
}

/// One routed expert, materialized and ready for `MoeExpert::forward`.
#[derive(Debug)]
pub struct CachedExpert {
    pub expert: MoeExpert,
    /// Accounted byte size (0 in ViewOnly mode — views own nothing).
    pub bytes: usize,
    /// Keeps the mmap alive while View-backed tensors reference it.
    _source: Arc<WeightSource>,
}

#[derive(Debug)]
pub struct ExpertStore {
    source: Arc<WeightSource>,
    #[allow(dead_code)] // read starting in Task 6 (LRU budget accounting)
    config: StreamingConfig,
    /// Per-layer expert specs, registered at load time.
    layers: Mutex<HashMap<usize, Vec<ExpertSpec>>>,
}

impl ExpertStore {
    pub fn new(source: Arc<WeightSource>, config: StreamingConfig) -> Self {
        Self {
            source,
            config,
            layers: Mutex::new(HashMap::new()),
        }
    }

    pub fn register_layer(&self, layer_idx: usize, specs: Vec<ExpertSpec>) {
        self.layers.lock().unwrap().insert(layer_idx, specs);
    }

    /// Fetch the requested experts, in request order (spec §1: the only
    /// API the forward pass uses).
    pub fn get_many(
        &self,
        layer_idx: usize,
        expert_ids: &[usize],
    ) -> Result<Vec<Arc<CachedExpert>>, String> {
        let layers = self.layers.lock().unwrap();
        let specs = layers
            .get(&layer_idx)
            .ok_or_else(|| format!("no experts registered for layer {layer_idx}"))?;
        expert_ids
            .iter()
            .map(|&e| {
                let spec = specs
                    .get(e)
                    .ok_or_else(|| format!("expert {e} out of range in layer {layer_idx}"))?;
                self.materialize_view(spec)
            })
            .collect()
    }

    /// ViewOnly (1a): zero-copy tensors pointing into the mmap.
    fn materialize_view(&self, spec: &ExpertSpec) -> Result<Arc<CachedExpert>, String> {
        let mk = |ts: &TensorSpec| -> Result<Tensor, String> {
            let bytes = self.source.bytes(ts)?;
            // SAFETY: `bytes` points into the mmap held by `self.source`;
            // CachedExpert carries an Arc to that source, so the view cannot
            // outlive the mapping.
            let storage = unsafe { TensorStorage::view(bytes.as_ptr(), bytes.len()) };
            let mut t = unsafe { Tensor::from_storage(storage, ts.shape.clone(), ts.dtype, 0) }
                .map_err(|e| format!("view tensor for {}: {e}", ts.name))?;
            t.set_name(ts.name.clone());
            Ok(t)
        };
        Ok(Arc::new(CachedExpert {
            expert: MoeExpert {
                gate_proj: mk(&spec.gate)?,
                up_proj: mk(&spec.up)?,
                down_proj: mk(&spec.down)?,
                use_gelu: spec.use_gelu,
            },
            bytes: 0,
            _source: Arc::clone(&self.source),
        }))
    }
}

/// Writes a GGUF holding fused gate/up/down expert tensors for ONE layer:
/// 2 experts, hidden=4, ffn=8, F32. Returns (dir, file, per-expert specs).
/// Shared by `store.rs` and `moe.rs` test modules (Task 5).
///
/// Per-expert f32 payload is deterministic: expert `e`'s values are
/// `(e * 1000 + i) as f32` for `i` in `0..hidden*ffn` — recompute inline if a
/// caller needs the raw data rather than specs.
#[cfg(test)]
pub(crate) fn test_fixture() -> (
    tempfile::TempDir,
    Arc<GgufFile>,
    Vec<super::spec::ExpertSpec>,
) {
    use crate::gguf::{GgmlType, GgufBuilder, TensorToWrite};

    let dir = tempfile::TempDir::new().unwrap();
    let hidden = 4usize;
    let ffn = 8usize;
    let n_exp = 2usize;
    // Distinct recognizable values per expert.
    let expert_vals: Vec<Vec<f32>> = (0..n_exp)
        .map(|e| (0..hidden * ffn).map(|i| (e * 1000 + i) as f32).collect())
        .collect();
    let fused: Vec<f32> = expert_vals.concat();
    let fused_bytes: Vec<u8> = fused.iter().flat_map(|f| f.to_le_bytes()).collect();
    let down: Vec<f32> = fused.clone(); // reuse same payload, shape [ffn, hidden, n_exp]
    let down_bytes: Vec<u8> = down.iter().flat_map(|f| f.to_le_bytes()).collect();

    let mut b = GgufBuilder::new().version(3).architecture("llama");
    for name in ["blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight"] {
        b = b.tensor(TensorToWrite::new(
            name,
            vec![hidden as u64, ffn as u64, n_exp as u64],
            GgmlType::F32,
            fused_bytes.clone(),
        ));
    }
    b = b.tensor(TensorToWrite::new(
        "blk.0.ffn_down_exps.weight",
        vec![ffn as u64, hidden as u64, n_exp as u64],
        GgmlType::F32,
        down_bytes,
    ));
    b.write_to_file(dir.path().join("m.gguf")).unwrap();
    let f = Arc::new(GgufFile::open(dir.path().join("m.gguf")).unwrap());

    let gate = f.tensor_spec("blk.0.ffn_gate_exps.weight").unwrap();
    let up = f.tensor_spec("blk.0.ffn_up_exps.weight").unwrap();
    let down = f.tensor_spec("blk.0.ffn_down_exps.weight").unwrap();
    let specs = (0..n_exp)
        .map(|e| super::spec::ExpertSpec {
            gate: gate.expert_slice(e).unwrap(),
            up: up.expert_slice(e).unwrap(),
            down: down.expert_slice(e).unwrap(),
            use_gelu: false,
        })
        .collect();

    (dir, f, specs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::streaming::{CacheMode, StreamingConfig};

    #[test]
    fn view_mode_returns_correct_expert_bytes() {
        let (_dir, f, specs) = test_fixture();
        let hidden = 4usize;
        let ffn = 8usize;
        let expert_vals: Vec<Vec<f32>> = (0..2)
            .map(|e| (0..hidden * ffn).map(|i| (e * 1000 + i) as f32).collect())
            .collect();
        let source = Arc::new(WeightSource::Gguf(f));
        let store = ExpertStore::new(
            source,
            StreamingConfig {
                enabled: true,
                cache: CacheMode::ViewOnly,
                ..Default::default()
            },
        );
        store.register_layer(0, specs);

        let got = store.get_many(0, &[1, 0]).unwrap();
        assert_eq!(got.len(), 2);
        // Order matches request order; bytes match the fixture's per-expert data.
        let e1_gate = got[0].expert.gate_proj.as_f32().unwrap();
        assert_eq!(e1_gate, expert_vals[1].as_slice());
        let e0_gate = got[1].expert.gate_proj.as_f32().unwrap();
        assert_eq!(e0_gate, expert_vals[0].as_slice());
        // Unknown layer / expert id -> Err, not panic.
        assert!(store.get_many(7, &[0]).is_err());
        assert!(store.get_many(0, &[5]).is_err());
    }
}
