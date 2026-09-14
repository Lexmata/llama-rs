//! DeepSeek-V4.1 engram memory (Plan 4).
//!
//! Task 2 commits the precomputed n-gram hash constants
//! ([`engram_consts`](crate::model::engram_consts)); this module builds
//! `NgramHashState` on top of them plus the `EngramBlock` forward pass.
//!
//! Reference (read-only, never committed):
//! `~/.cache/llama-rs-v41ref/inference_engram.py` (`NgramHashState.forward`,
//! lines 159-184) and `~/.cache/llama-rs-v41ref/inference_model.py`
//! (`Engram.forward`, lines 350-365). The math below mirrors both exactly:
//! XOR-rolling products hashed into per-(n-gram, head) prime buckets plus
//! offsets, and the embed -> wkv -> key/value split -> per-(token, hc copy)
//! RMS gate with the `q*k` product -> signed-sqrt-sigmoid -> mask -> add.
//!
//! Single-batch CPU port: the reference batches `[B, L, ...]`; here `B =
//! 1` is folded away (positions are the outer axis). Task 4 adds streaming
//! tables and layer wiring on top of these exact names and signatures.

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::{Arc, Mutex};

use crate::model::engram_consts::{
    ENGRAM_MULTIPLIERS, ENGRAM_OFFSETS, ENGRAM_PAD_COMPRESSED, ENGRAM_PRIMES, ENGRAM_TOKEN_MAP,
};
use crate::safetensors::{SafeTensorsDtype, ShardedSafeTensors};
use crate::tensor::quant::fp8::FP8_E4M3_LUT;
use crate::tensor::quant::ue8m0_scale;

/// Hash columns per position and layer: `(max_ngram_size - 1)` n-gram
/// sizes x 8 heads, pinned to the committed offsets layout.
pub const ENGRAM_N_HASH_COLS: usize = ENGRAM_OFFSETS[0].len();

/// Number of engram layers (committed multiplier rows, one per layer).
pub const ENGRAM_N_LAYERS: usize = ENGRAM_MULTIPLIERS.len();

/// N-gram sizes hashed per position, including the unigram seed of the
/// XOR roll (committed multiplier columns).
pub const ENGRAM_MAX_NGRAM: usize = ENGRAM_MULTIPLIERS[0].len();

/// Floor inside the signed square root of the gate dot product
/// (`Engram.clamp_value` in the reference).
pub const ENGRAM_GATE_CLAMP: f32 = 1e-6;

/// Maps each position to the hash ids of the n-grams ending there.
///
/// Ids go through the compressed token table, then each position is hashed
/// with the `max_ngram_size - 1` tokens before it. Look-back stops at the
/// start of the sequence; the tail past the start is replaced by the pad
/// id. `cache` carries the compressed history across the prefill/decode
/// split, so chunks must be fed contiguously from position 0.
#[derive(Debug, Clone)]
pub struct NgramHashState {
    /// Compressed-token history (`cache[pos]`), carried across calls.
    /// Length is the `max_seq_len` given to [`NgramHashState::new`].
    pub cache: Vec<i64>,
    token_map: Vec<u32>,
    multipliers: Vec<Vec<i64>>,
    primes: Vec<Vec<Vec<i64>>>,
    offsets: Vec<Vec<i64>>,
    pad: i64,
    max_ngram: usize,
    n_heads: usize,
}

impl NgramHashState {
    /// State for sequences up to `max_seq_len` tokens. Copies the committed
    /// hash constants once; the per-call work allocates only the output.
    pub fn new(max_seq_len: usize) -> Self {
        let multipliers: Vec<Vec<i64>> =
            ENGRAM_MULTIPLIERS.iter().map(|row| row.to_vec()).collect();
        let primes: Vec<Vec<Vec<i64>>> = ENGRAM_PRIMES
            .iter()
            .map(|layer| layer.iter().map(|group| group.to_vec()).collect())
            .collect();
        let offsets: Vec<Vec<i64>> = ENGRAM_OFFSETS.iter().map(|row| row.to_vec()).collect();
        let n_heads = primes[0][0].len();
        let max_ngram = multipliers[0].len();
        Self {
            cache: vec![0; max_seq_len],
            token_map: ENGRAM_TOKEN_MAP.to_vec(),
            multipliers,
            primes,
            offsets,
            pad: i64::from(ENGRAM_PAD_COMPRESSED),
            max_ngram,
            n_heads,
        }
    }

    /// Hash one contiguous chunk of raw token ids starting at absolute
    /// position `start_pos`, recording the chunk in [`NgramHashState::cache`].
    /// Returns hash ids shaped `[L][n_layers][N_HASH_COLS]`.
    ///
    /// # Panics
    ///
    /// Panics if a raw id is outside the committed token map or if the chunk
    /// overruns the cache capacity, mirroring the reference (which index
    /// errors on out-of-range ids).
    pub fn hash_positions(&mut self, ids: &[u32], start_pos: usize) -> Vec<Vec<Vec<i64>>> {
        let end = start_pos + ids.len();
        assert!(
            end <= self.cache.len(),
            "engram hash chunk [{start_pos}, {end}) overruns cache len {}",
            self.cache.len()
        );
        for (i, &id) in ids.iter().enumerate() {
            self.cache[start_pos + i] = i64::from(self.token_map[id as usize]);
        }

        let n_layers = self.multipliers.len();
        let mut out: Vec<Vec<Vec<i64>>> = Vec::with_capacity(ids.len());
        for i in 0..ids.len() {
            let pos = start_pos + i;
            // Token window: shift 0..max_ngram; once past the sequence
            // start (or, in the reference, on a DEAD token) the window
            // blocks and the tail takes the pad id.
            let mut tokens = vec![0i64; self.max_ngram];
            let mut blocked = false;
            for (shift, slot) in tokens.iter_mut().enumerate() {
                let source = self.cache[pos.saturating_sub(shift)];
                blocked |= pos < shift;
                *slot = if blocked { self.pad } else { source };
            }
            // XOR the multiplied ids one lookback at a time; the running
            // value after step i is the (i+1)-gram hash, landing in its own
            // prime-sized bucket range plus offsets. All intermediates are
            // non-negative, so wrapping/XOR/truncating-remainder arithmetic
            // matches the reference int64 ops exactly.
            let mut per_layer = Vec::with_capacity(n_layers);
            for layer in 0..n_layers {
                let mut rolling = tokens[0].wrapping_mul(self.multipliers[layer][0]);
                let mut cols = Vec::with_capacity((self.max_ngram - 1) * self.n_heads);
                for (n, &tok) in tokens.iter().enumerate().skip(1) {
                    rolling ^= tok.wrapping_mul(self.multipliers[layer][n]);
                    for head in 0..self.n_heads {
                        let bucket = self.primes[layer][n - 1][head];
                        let offset = self.offsets[layer][(n - 1) * self.n_heads + head];
                        cols.push(rolling % bucket + offset);
                    }
                }
                per_layer.push(cols);
            }
            out.push(per_layer);
        }
        out
    }
}

/// Source of engram embedding rows: one `head_dim`-f32 row per requested
/// hash id. Task 4 provides the streaming safetensors-backed source; tests
/// use [`StubTables`].
pub trait EngramTables {
    /// Rows for `ids` at engram layer `layer`, concatenated row-major
    /// (`ids.len() * head_dim` floats).
    fn rows(&self, layer: usize, ids: &[i64]) -> Vec<f32>;
}

/// Writes an n-gram lookup into the residual streams, gated by how well it
/// matches each stream.
///
/// Per position: the `n_hash_cols` table rows are flattened to
/// `n_hash_cols * head_dim` and mapped by `wkv` (no bias, like the
/// reference `Linear`) to `dim * (hc_mult + 1)` values, split into one
/// `dim` key per hc copy plus a shared `dim` value. The gate is the
/// stream/key dot product weighted by the `q*k` product, RMS-normalized
/// per (token, hc copy) over `dim` (NOT jointly over the copies) and
/// scaled by `dim^-0.5`, passed through `sigmoid(copysign(sqrt(max(|dot|,
/// clamp)), dot))`, zeroed where `mask` is false, then
/// `stream + gate * value`.
pub struct EngramBlock<T: EngramTables> {
    layer: usize,
    dim: usize,
    hc_mult: usize,
    n_hash_cols: usize,
    head_dim: usize,
    eps: f32,
    /// `[dim * (hc_mult + 1)][n_hash_cols * head_dim]`, row-major.
    wkv_weight: Vec<f32>,
    /// `[hc_mult][dim]`, row-major; only ever used as a product with
    /// `k_weight` (the reference keeps both but multiplies them first).
    q_weight: Vec<f32>,
    /// `[hc_mult][dim]`, row-major.
    k_weight: Vec<f32>,
    tables: T,
}

impl<T: EngramTables> EngramBlock<T> {
    /// Synthetic-geometry constructor: real wiring passes 24 hash cols and
    /// head_dim 256; tests pass tiny shapes. Panics on any shape mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        layer: usize,
        dim: usize,
        hc_mult: usize,
        n_hash_cols: usize,
        head_dim: usize,
        eps: f32,
        wkv_weight: Vec<f32>,
        q_weight: Vec<f32>,
        k_weight: Vec<f32>,
        tables: T,
    ) -> Self {
        assert_eq!(
            wkv_weight.len(),
            dim * (hc_mult + 1) * n_hash_cols * head_dim,
            "engram wkv weight shape"
        );
        assert_eq!(q_weight.len(), hc_mult * dim, "engram q weight shape");
        assert_eq!(k_weight.len(), hc_mult * dim, "engram k weight shape");
        Self {
            layer,
            dim,
            hc_mult,
            n_hash_cols,
            head_dim,
            eps,
            wkv_weight,
            q_weight,
            k_weight,
            tables,
        }
    }

    /// `streams`: `L * hc_mult * dim` floats (`[L][hc][dim]` row-major);
    /// `hash_ids`: one `n_hash_cols` id vector per position;
    /// `mask`: `None` (all positions participate) or one flag per position,
    /// where false shuts the gate. Returns the updated streams, same layout.
    ///
    /// # Panics
    ///
    /// Panics on any input shape mismatch or if the tables return a short
    /// row vector.
    pub fn forward(
        &self,
        streams: &[f32],
        hash_ids: &[Vec<i64>],
        mask: Option<&[bool]>,
    ) -> Vec<f32> {
        let seq = hash_ids.len();
        assert_eq!(
            streams.len(),
            seq * self.hc_mult * self.dim,
            "engram streams shape"
        );
        if let Some(m) = mask {
            assert_eq!(m.len(), seq, "engram mask length");
        }
        let embed_dim = self.n_hash_cols * self.head_dim;
        let kv_dim = self.dim * (self.hc_mult + 1);
        let dim_scale = (self.dim as f32).sqrt().recip();

        let mut out = streams.to_vec();
        for (p, ids) in hash_ids.iter().enumerate() {
            assert_eq!(ids.len(), self.n_hash_cols, "engram hash ids length");
            let embed = self.tables.rows(self.layer, ids);
            assert_eq!(embed.len(), embed_dim, "engram table rows length");
            let mut kv = vec![0.0f32; kv_dim];
            for (o, slot) in kv.iter_mut().enumerate() {
                let row = &self.wkv_weight[o * embed_dim..(o + 1) * embed_dim];
                *slot = row.iter().zip(embed.iter()).map(|(w, e)| w * e).sum();
            }
            let (key, value) = kv.split_at(self.hc_mult * self.dim);
            for c in 0..self.hc_mult {
                let h_base = (p * self.hc_mult + c) * self.dim;
                let h = &streams[h_base..h_base + self.dim];
                let k_base = c * self.dim;
                let k = &key[k_base..k_base + self.dim];
                let q = &self.q_weight[k_base..k_base + self.dim];
                let kw = &self.k_weight[k_base..k_base + self.dim];
                let mean_h = h.iter().map(|&x| x * x).sum::<f32>() / self.dim as f32;
                let mean_k = k.iter().map(|&x| x * x).sum::<f32>() / self.dim as f32;
                let rstd = (mean_h + self.eps).sqrt().recip() * (mean_k + self.eps).sqrt().recip();
                let dot: f32 = h
                    .iter()
                    .zip(q.iter())
                    .zip(kw.iter())
                    .zip(k.iter())
                    .map(|(((&hh, &qq), &kk), &key)| hh * qq * kk * key)
                    .sum::<f32>()
                    * rstd
                    * dim_scale;
                // Signed sqrt before the sigmoid, matching the training
                // kernel: magnitude floored at ENGRAM_GATE_CLAMP keeps the
                // sqrt defined, sign follows the dot (copysign, so even a
                // negative-zero dot gates below one half like the reference).
                let mag = dot.abs().max(ENGRAM_GATE_CLAMP).sqrt();
                let mut gate = 1.0 / (1.0 + (-mag.copysign(dot)).exp());
                if mask.is_some_and(|m| !m[p]) {
                    gate = 0.0;
                }
                let o = &mut out[h_base..h_base + self.dim];
                for (slot, &v) in o.iter_mut().zip(value.iter()) {
                    *slot += gate * v;
                }
            }
        }
        out
    }
}

impl<T: EngramTables> std::fmt::Debug for EngramBlock<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngramBlock")
            .field("layer", &self.layer)
            .field("dim", &self.dim)
            .field("hc_mult", &self.hc_mult)
            .field("n_hash_cols", &self.n_hash_cols)
            .field("head_dim", &self.head_dim)
            .finish_non_exhaustive()
    }
}

/// Env var naming the ST sidecar directory the V41 builder attaches
/// engram tables from (`model.safetensors.index.json` + shards, the HF
/// checkpoint the GGUF was converted from). Unset/empty/absent means no
/// tables: engram layers stay stubbed with the usual warnings. Checked
/// once per model build, never per token.
pub const ENGRAM_DIR_ENV: &str = "LLAMA_RS_ENGRAM_DIR";

/// Default LRU row-cache capacity for attached tables (decoded rows,
/// shared across the model's engram layers). One row is `head_dim`
/// f32s (1 KiB at the real 256); 8192 rows hold ~170 tokens of the
/// 48-rows-per-token working set in ~8 MiB.
pub const DEFAULT_ENGRAM_CACHE_ROWS: usize = 8192;

/// Failures resolving or decoding the ST engram sidecar. Every variant
/// names the tensor/dir at fault: a wrong sidecar must fail loudly at
/// attach time, never serve mis-hashed rows.
#[derive(thiserror::Error, Debug)]
pub enum EngramError {
    /// Filesystem/JSON failure opening the sidecar directory.
    #[error("engram sidecar IO: {0}")]
    Io(#[from] std::io::Error),

    /// SafeTensors open failure (missing index/single file, bad header).
    #[error("engram sidecar safetensors: {0}")]
    SafeTensors(#[from] crate::safetensors::SafeTensorsError),

    /// No engram layers to attach tables for.
    #[error("engram attach needs at least one layer id")]
    NoLayers,

    /// A required tensor is under neither the bare nor the `model.`-prefixed
    /// name (the converter strips `model.`; the HF source keeps it).
    #[error("engram tensor missing (tried {candidates:?})")]
    MissingTensor {
        /// The bare `layers.{id}.engram.{suffix}` name.
        name: String,
        /// Every key tried, in order.
        candidates: Vec<String>,
    },

    /// Wrong rank or extents (e.g. a truncated shard or a transposed export).
    #[error("engram tensor {name}: expected shape {expected:?}, got {got:?}")]
    ShapeMismatch {
        name: String,
        expected: Vec<usize>,
        got: Vec<usize>,
    },

    /// Wrong wire dtype (MXFP8 weights must be `F8_E4M3`, scales
    /// `F8_E8M0`, q/k `BF16`).
    #[error("engram tensor {name}: expected dtype {expected}, got {got:?}")]
    DtypeMismatch {
        name: String,
        expected: &'static str,
        got: SafeTensorsDtype,
    },

    /// A UE8M0 NaN scale byte (`0xFF`): an error, never a silent scale.
    #[error("engram tensor {name}: UE8M0 NaN scale at block {block}")]
    InvalidScale { name: String, block: usize },
}

/// One engram layer's embed table: mmap'd ST ranges, decoded on fetch.
///
/// `layer` in [`EngramTables::rows`] is the engram ordinal (position in
/// `engram_layer_ids`: 0 for layer 1, 1 for layer 14), matching the
/// reference `layer_hash_index`, NOT the global layer id.
#[derive(Debug)]
struct LayerTable {
    /// Global layer id (1, 14), for log/error messages.
    global_id: u32,
    weight_name: String,
    scale_name: String,
    /// Table rows (`N`, the committed per-layer count on real tables).
    n_rows: usize,
    /// E4M3 bytes per row (`engram_head_dim`, 256 on real tables).
    row_width: usize,
    /// UE8M0 scales per row (`row_width / 32` on real tables).
    n_scales: usize,
}

/// LRU of decoded embed rows keyed by (engram ordinal, hash id).
/// `capacity == 0` disables caching (every fetch decodes); otherwise the
/// least-recently-fetched row is evicted past capacity.
#[derive(Debug)]
struct RowCache {
    map: HashMap<(usize, i64), Vec<f32>>,
    order: VecDeque<(usize, i64)>,
    capacity: usize,
}

impl RowCache {
    /// Cached row, refreshing its recency.
    fn get(&mut self, layer: usize, id: i64) -> Option<Vec<f32>> {
        let row = self.map.get(&(layer, id)).cloned()?;
        if let Some(pos) = self.order.iter().position(|k| *k == (layer, id)) {
            self.order.remove(pos);
        }
        self.order.push_back((layer, id));
        Some(row)
    }

    /// Store a decoded row, evicting least-recently-fetched rows past
    /// capacity. A row already present only refreshes recency.
    fn insert(&mut self, layer: usize, id: i64, row: Vec<f32>) {
        if self.map.contains_key(&(layer, id)) {
            if let Some(pos) = self.order.iter().position(|k| *k == (layer, id)) {
                self.order.remove(pos);
            }
            self.order.push_back((layer, id));
            return;
        }
        if self.capacity == 0 {
            return;
        }
        while self.map.len() >= self.capacity {
            match self.order.pop_front() {
                Some(victim) => {
                    self.map.remove(&victim);
                }
                // Every insert pushes an order entry, so an empty order
                // with a full map cannot happen; never spin if it does.
                None => return,
            }
        }
        self.order.push_back((layer, id));
        self.map.insert((layer, id), row);
    }
}

/// [`EngramTables`] backed by mmap'd SafeTensors shards: embed rows stay
/// MXFP8 on disk and decode per 32-wide group on fetch, through a
/// capacity-bounded LRU. `wkv`/`q`/`k` are NOT streamed (the whole matrix
/// decodes once at attach; see [`AttachedEngram`]).
///
/// Opened from a directory via `model.safetensors.index.json` (sharded)
/// or `model.safetensors` (single file) — headers only, no torch — using
/// the existing [`ShardedSafeTensors`] reader.
#[derive(Debug)]
pub struct StreamingEngramTables {
    shards: ShardedSafeTensors,
    layers: Vec<LayerTable>,
    cache: Mutex<RowCache>,
}

impl StreamingEngramTables {
    /// Open the embed tables for `layer_ids` (global ids) from the ST
    /// sidecar at `dir`. Validates every tensor's presence, dtype, shape,
    /// and byte length up front so a wrong directory fails here, not on
    /// the first generated token.
    pub fn open(dir: &Path, layer_ids: &[u32], cache_capacity: usize) -> Result<Self, EngramError> {
        if layer_ids.is_empty() {
            return Err(EngramError::NoLayers);
        }
        let shards = ShardedSafeTensors::open(dir)?;
        let mut layers = Vec::with_capacity(layer_ids.len());
        for &id in layer_ids {
            let weight_name = resolve_tensor_name(&shards, id, "embed.weight")?;
            let scale_name = resolve_tensor_name(&shards, id, "embed.scale")?;
            let winfo = shards
                .tensor_info(&weight_name)
                .expect("resolved engram names always exist");
            if winfo.dtype != SafeTensorsDtype::F8E4M3 {
                return Err(EngramError::DtypeMismatch {
                    name: weight_name,
                    expected: "F8_E4M3",
                    got: winfo.dtype,
                });
            }
            let sinfo = shards
                .tensor_info(&scale_name)
                .expect("resolved engram names always exist");
            // Real checkpoints tag scales `F8_E8M0`; accept bare `U8` too —
            // both are opaque single bytes and decode identically.
            if sinfo.dtype != SafeTensorsDtype::F8E8M0 && sinfo.dtype != SafeTensorsDtype::U8 {
                return Err(EngramError::DtypeMismatch {
                    name: scale_name,
                    expected: "F8_E8M0",
                    got: sinfo.dtype,
                });
            }
            if winfo.shape.len() != 2 {
                return Err(EngramError::ShapeMismatch {
                    name: weight_name,
                    expected: vec![0, 0],
                    got: winfo.shape.clone(),
                });
            }
            let (n_rows, row_width) = (winfo.shape[0], winfo.shape[1]);
            let n_scales = if sinfo.shape.len() == 2 && sinfo.shape[0] == n_rows {
                sinfo.shape[1]
            } else {
                return Err(EngramError::ShapeMismatch {
                    name: scale_name.clone(),
                    expected: vec![n_rows, row_width / 32],
                    got: sinfo.shape.clone(),
                });
            };
            if n_rows == 0 || row_width == 0 || n_scales == 0 || !row_width.is_multiple_of(n_scales)
            {
                return Err(EngramError::ShapeMismatch {
                    name: weight_name.clone(),
                    expected: vec![1, n_scales.max(1)],
                    got: vec![n_rows, row_width],
                });
            }
            let wbytes =
                shards
                    .tensor_data(&weight_name)
                    .ok_or_else(|| EngramError::ShapeMismatch {
                        name: weight_name.clone(),
                        expected: vec![n_rows * row_width],
                        got: vec![0],
                    })?;
            if wbytes.len() != n_rows * row_width {
                return Err(EngramError::ShapeMismatch {
                    name: weight_name.clone(),
                    expected: vec![n_rows * row_width],
                    got: vec![wbytes.len()],
                });
            }
            let sbytes =
                shards
                    .tensor_data(&scale_name)
                    .ok_or_else(|| EngramError::ShapeMismatch {
                        name: scale_name.clone(),
                        expected: vec![n_rows * n_scales],
                        got: vec![0],
                    })?;
            if sbytes.len() != n_rows * n_scales {
                return Err(EngramError::ShapeMismatch {
                    name: scale_name.clone(),
                    expected: vec![n_rows * n_scales],
                    got: vec![sbytes.len()],
                });
            }
            layers.push(LayerTable {
                global_id: id,
                weight_name,
                scale_name,
                n_rows,
                row_width,
                n_scales,
            });
        }
        Ok(Self {
            shards,
            layers,
            cache: Mutex::new(RowCache {
                map: HashMap::new(),
                order: VecDeque::new(),
                capacity: cache_capacity,
            }),
        })
    }

    /// Decoded rows currently cached (all layers). Useful for ops; tests
    /// assert eviction through it.
    pub fn cache_len(&self) -> usize {
        self.cache.lock().expect("engram row cache").map.len()
    }

    /// Head dim (row width) of one engram layer, for attach-time geometry
    /// checks against `wkv`.
    pub(crate) fn head_dim(&self, ordinal: usize) -> usize {
        self.layers[ordinal].row_width
    }

    fn decode_row(&self, table: &LayerTable, id: i64) -> Vec<f32> {
        let row = id as usize;
        // Bounds first: a hash id past the table end is a mis-hashed
        // read and must be loud, never wrapped or clamped (wrapping
        // would silently serve the wrong memory).
        if id < 0 || row >= table.n_rows {
            panic!(
                "engram row {id} out of range [0, {}) (layer {})",
                table.n_rows, table.global_id
            );
        }
        let wbytes = self
            .shards
            .tensor_data(&table.weight_name)
            .expect("engram weight validated at open");
        let sbytes = self
            .shards
            .tensor_data(&table.scale_name)
            .expect("engram scale validated at open");
        let wrow = &wbytes[row * table.row_width..(row + 1) * table.row_width];
        let srow = &sbytes[row * table.n_scales..(row + 1) * table.n_scales];
        match decode_embed_row(&table.weight_name, wrow, srow) {
            Ok(row) => row,
            // The trait returns bare rows, so a corrupt scale panics with
            // the tensor/row/block attached — loud, never silent.
            Err(e) => panic!("engram decode of {} row {row}: {e}", table.weight_name),
        }
    }
}

impl EngramTables for StreamingEngramTables {
    fn rows(&self, layer: usize, ids: &[i64]) -> Vec<f32> {
        let width = self.layers[layer].row_width;
        let mut out = Vec::with_capacity(ids.len() * width);
        for &id in ids {
            // Hit refreshes recency under one lock; miss decodes outside
            // the lock (a bad scale panics without poisoning the cache)
            // and inserts under it. Decode is deterministic, so a lost
            // insert race still returns identical bytes.
            let hit = {
                let mut cache = self.cache.lock().expect("engram row cache");
                cache.get(layer, id)
            };
            if let Some(row) = hit {
                out.extend_from_slice(&row);
                continue;
            }
            let decoded = self.decode_row(&self.layers[layer], id);
            {
                let mut cache = self.cache.lock().expect("engram row cache");
                cache.insert(layer, id, decoded.clone());
            }
            out.extend_from_slice(&decoded);
        }
        out
    }
}

impl EngramTables for Arc<StreamingEngramTables> {
    fn rows(&self, layer: usize, ids: &[i64]) -> Vec<f32> {
        (**self).rows(layer, ids)
    }
}

/// Resolve `layers.{id}.engram.{suffix}`, falling back to the
/// `model.`-prefixed HF source name (the converter strips `model.`; the
/// sidecar keeps it). Reports both candidates when neither exists.
fn resolve_tensor_name(
    shards: &ShardedSafeTensors,
    layer_id: u32,
    suffix: &str,
) -> Result<String, EngramError> {
    let bare = format!("layers.{layer_id}.engram.{suffix}");
    if shards.tensor_info(&bare).is_some() {
        return Ok(bare);
    }
    let prefixed = format!("model.{bare}");
    if shards.tensor_info(&prefixed).is_some() {
        return Ok(prefixed);
    }
    Err(EngramError::MissingTensor {
        name: bare.clone(),
        candidates: vec![bare, prefixed],
    })
}

/// Decode one embed row: the row's E4M3 bytes split into one contiguous
/// group per UE8M0 scale (`row_width / n_scales` bytes each, 32 on real
/// tables), each group multiplied by its scale factor. Bit-identical to
/// repeated [`crate::tensor::quant::mxfp8::dequantize_mxfp8_block`] calls
/// on 32-wide groups (same LUT, same scale bits).
fn decode_embed_row(name: &str, weight: &[u8], scales: &[u8]) -> Result<Vec<f32>, EngramError> {
    if scales.is_empty() || !weight.len().is_multiple_of(scales.len()) {
        return Err(EngramError::ShapeMismatch {
            name: name.to_string(),
            expected: vec![scales.len().max(1)],
            got: vec![weight.len()],
        });
    }
    let group = weight.len() / scales.len();
    let mut out = vec![0.0f32; weight.len()];
    for (g, &s) in scales.iter().enumerate() {
        let factor = ue8m0_scale(s).ok_or(EngramError::InvalidScale {
            name: name.to_string(),
            block: g,
        })?;
        for i in 0..group {
            out[g * group + i] = FP8_E4M3_LUT[weight[g * group + i] as usize] * factor;
        }
    }
    Ok(out)
}

/// Decode a 2D MXFP8 matrix (`wkv`): `weight` is `[rows, cols]` E4M3,
/// `scales` is `[scale_rows, scale_cols]` UE8M0, one scale per
/// `(rows / scale_rows) x (cols / scale_cols)` block (32x32 on real
/// tables, matching the converter's `weight_scale_inv` tiling). Same
/// element formula as the row decoder, tiled in two dimensions.
pub(crate) fn decode_mxfp8_2d(
    name: &str,
    weight: &[u8],
    scales: &[u8],
    rows: usize,
    cols: usize,
    scale_rows: usize,
    scale_cols: usize,
) -> Result<Vec<f32>, EngramError> {
    let shape_err = |expected: Vec<usize>, got: Vec<usize>| EngramError::ShapeMismatch {
        name: name.to_string(),
        expected,
        got,
    };
    if rows == 0
        || cols == 0
        || scale_rows == 0
        || scale_cols == 0
        || !rows.is_multiple_of(scale_rows)
        || !cols.is_multiple_of(scale_cols)
    {
        return Err(shape_err(vec![rows, cols], vec![scale_rows, scale_cols]));
    }
    let elems = rows
        .checked_mul(cols)
        .ok_or_else(|| shape_err(vec![rows, cols], Vec::new()))?;
    let scale_elems = scale_rows
        .checked_mul(scale_cols)
        .ok_or_else(|| shape_err(vec![scale_rows, scale_cols], Vec::new()))?;
    if weight.len() != elems || scales.len() != scale_elems {
        return Err(shape_err(
            vec![elems, scale_elems],
            vec![weight.len(), scales.len()],
        ));
    }
    let bh = rows / scale_rows;
    let bw = cols / scale_cols;
    let mut out = vec![0.0f32; elems];
    for r in 0..rows {
        for c in 0..cols {
            let s = scales[(r / bh) * scale_cols + c / bw];
            let factor = ue8m0_scale(s).ok_or(EngramError::InvalidScale {
                name: name.to_string(),
                block: (r / bh) * scale_cols + c / bw,
            })?;
            out[r * cols + c] = FP8_E4M3_LUT[weight[r * cols + c] as usize] * factor;
        }
    }
    Ok(out)
}

/// The model's attached engram state: one [`EngramBlock`] per engram
/// layer sharing a single [`StreamingEngramTables`]. Built once by
/// [`AttachedEngram::attach`]; the per-token forward only calls
/// [`AttachedEngram::transform`].
#[derive(Debug)]
pub struct AttachedEngram {
    /// Global layer ids, in block order (ordinal = position here).
    layer_ids: Vec<u32>,
    tables: Arc<StreamingEngramTables>,
    blocks: Vec<EngramBlock<Arc<StreamingEngramTables>>>,
}

impl AttachedEngram {
    /// Attach engram tables from the ST sidecar at `dir` for `layer_ids`
    /// (global ids, e.g. `[1, 14]`): resolves embed ranges (streamed) and
    /// decodes each layer's `wkv` (2D MXFP8) plus `q`/`k` (BF16) to f32
    /// block weights up front. `dim`/`hc_mult`/`eps` are the model's own
    /// geometry; every ST shape is validated against them.
    pub fn attach(
        dir: &Path,
        layer_ids: &[u32],
        dim: usize,
        hc_mult: usize,
        eps: f32,
        cache_rows: usize,
    ) -> Result<Self, EngramError> {
        if layer_ids.is_empty() {
            return Err(EngramError::NoLayers);
        }
        // Ordinals index the committed hash rows one-to-one; more ids
        // than committed rows could never hash correctly, so refuse at
        // attach rather than panicking on the first token.
        if layer_ids.len() > ENGRAM_N_LAYERS {
            return Err(EngramError::ShapeMismatch {
                name: "engram_layer_ids".to_string(),
                expected: vec![ENGRAM_N_LAYERS],
                got: vec![layer_ids.len()],
            });
        }
        let tables = Arc::new(StreamingEngramTables::open(dir, layer_ids, cache_rows)?);
        let mut blocks = Vec::with_capacity(layer_ids.len());
        for (ord, &gid) in layer_ids.iter().enumerate() {
            let head_dim = tables.head_dim(ord);
            let wkv_name = resolve_tensor_name(&tables.shards, gid, "wkv.weight")?;
            let wkv_scale_name = resolve_tensor_name(&tables.shards, gid, "wkv.scale")?;
            let q_name = resolve_tensor_name(&tables.shards, gid, "q_weight")?;
            let k_name = resolve_tensor_name(&tables.shards, gid, "k_weight")?;
            let wkv_out = dim
                .checked_mul(hc_mult + 1)
                .expect("engram wkv rows overflow");
            let wkv_in = ENGRAM_N_HASH_COLS
                .checked_mul(head_dim)
                .expect("engram wkv cols overflow");
            let wkv_weight = Self::load_wkv(&tables, &wkv_name, &wkv_scale_name, wkv_out, wkv_in)?;
            let q_weight = Self::load_qk(&tables, &q_name, hc_mult, dim)?;
            let k_weight = Self::load_qk(&tables, &k_name, hc_mult, dim)?;
            blocks.push(EngramBlock::new(
                ord,
                dim,
                hc_mult,
                ENGRAM_N_HASH_COLS,
                head_dim,
                eps,
                wkv_weight,
                q_weight,
                k_weight,
                Arc::clone(&tables),
            ));
        }
        Ok(Self {
            layer_ids: layer_ids.to_vec(),
            tables,
            blocks,
        })
    }

    /// How many layer blocks were attached (one per layer id).
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Global layer ids, in block order.
    pub fn layer_ids(&self) -> &[u32] {
        &self.layer_ids
    }

    /// Decoded rows currently cached in the shared tables.
    pub fn cache_len(&self) -> usize {
        self.tables.cache_len()
    }

    /// Run the engram transform for the block at ordinal `ord`:
    /// `layer_hashes` is that token's full per-layer hash slice
    /// (`hashes[0]` from [`NgramHashState::hash_positions`); the block
    /// reads its own `n_hash_cols` ids. `streams` is the layer's incoming
    /// `[hc_mult * dim]` streams; the return value replaces them.
    pub fn transform(&self, ord: usize, streams: Vec<f32>, layer_hashes: &[Vec<i64>]) -> Vec<f32> {
        let block = self.blocks.get(ord).expect("engram ordinal out of range");
        block.forward(&streams, &layer_hashes[ord..ord + 1], None)
    }

    fn load_wkv(
        tables: &StreamingEngramTables,
        weight_name: &str,
        scale_name: &str,
        wkv_out: usize,
        wkv_in: usize,
    ) -> Result<Vec<f32>, EngramError> {
        let winfo = tables
            .shards
            .tensor_info(weight_name)
            .expect("resolved engram names always exist");
        if winfo.dtype != SafeTensorsDtype::F8E4M3 {
            return Err(EngramError::DtypeMismatch {
                name: weight_name.to_string(),
                expected: "F8_E4M3",
                got: winfo.dtype,
            });
        }
        let sinfo = tables
            .shards
            .tensor_info(scale_name)
            .expect("resolved engram names always exist");
        if sinfo.dtype != SafeTensorsDtype::F8E8M0 && sinfo.dtype != SafeTensorsDtype::U8 {
            return Err(EngramError::DtypeMismatch {
                name: scale_name.to_string(),
                expected: "F8_E8M0",
                got: sinfo.dtype,
            });
        }
        if winfo.shape != [wkv_out, wkv_in] {
            return Err(EngramError::ShapeMismatch {
                name: weight_name.to_string(),
                expected: vec![wkv_out, wkv_in],
                got: winfo.shape.clone(),
            });
        }
        if sinfo.shape.len() != 2
            || !wkv_out.is_multiple_of(sinfo.shape[0])
            || !wkv_in.is_multiple_of(sinfo.shape[1])
        {
            return Err(EngramError::ShapeMismatch {
                name: scale_name.to_string(),
                expected: vec![wkv_out / 32, wkv_in / 32],
                got: sinfo.shape.clone(),
            });
        }
        let (srows, scols) = (sinfo.shape[0], sinfo.shape[1]);
        let wbytes =
            tables
                .shards
                .tensor_data(weight_name)
                .ok_or_else(|| EngramError::ShapeMismatch {
                    name: weight_name.to_string(),
                    expected: vec![wkv_out * wkv_in],
                    got: vec![0],
                })?;
        let sbytes =
            tables
                .shards
                .tensor_data(scale_name)
                .ok_or_else(|| EngramError::ShapeMismatch {
                    name: scale_name.to_string(),
                    expected: vec![srows * scols],
                    got: vec![0],
                })?;
        decode_mxfp8_2d(weight_name, wbytes, sbytes, wkv_out, wkv_in, srows, scols)
    }

    fn load_qk(
        tables: &StreamingEngramTables,
        name: &str,
        hc_mult: usize,
        dim: usize,
    ) -> Result<Vec<f32>, EngramError> {
        let info = tables
            .shards
            .tensor_info(name)
            .expect("resolved engram names always exist");
        if info.dtype != SafeTensorsDtype::BF16 {
            return Err(EngramError::DtypeMismatch {
                name: name.to_string(),
                expected: "BF16",
                got: info.dtype,
            });
        }
        if info.shape != [hc_mult, dim] {
            return Err(EngramError::ShapeMismatch {
                name: name.to_string(),
                expected: vec![hc_mult, dim],
                got: info.shape.clone(),
            });
        }
        let bytes = tables
            .shards
            .tensor_data(name)
            .ok_or_else(|| EngramError::ShapeMismatch {
                name: name.to_string(),
                expected: vec![hc_mult * dim * 2],
                got: vec![0],
            })?;
        if bytes.len() != hc_mult * dim * 2 {
            return Err(EngramError::ShapeMismatch {
                name: name.to_string(),
                expected: vec![hc_mult * dim * 2],
                got: vec![bytes.len()],
            });
        }
        Ok(crate::safetensors::reader::bf16_to_f32(bytes))
    }
}

/// Deterministic synthetic [`EngramTables`] for tests: each hash id maps
/// through a caller-supplied function to one `head_dim` row.
#[cfg(test)]
pub struct StubTables {
    head_dim: usize,
    func: Box<dyn Fn(i64) -> Vec<f32>>,
}

#[cfg(test)]
impl StubTables {
    /// `f` must return exactly `head_dim` floats per id (checked in
    /// [`EngramTables::rows`]).
    pub fn from_fn(head_dim: usize, f: impl Fn(i64) -> Vec<f32> + 'static) -> Self {
        Self {
            head_dim,
            func: Box::new(f),
        }
    }
}

#[cfg(test)]
impl EngramTables for StubTables {
    fn rows(&self, _layer: usize, ids: &[i64]) -> Vec<f32> {
        let mut out = Vec::with_capacity(ids.len() * self.head_dim);
        for &id in ids {
            let row = (self.func)(id);
            assert_eq!(row.len(), self.head_dim, "stub table row length");
            out.extend_from_slice(&row);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::{EngramBlock, EngramTables, NgramHashState, StubTables};
    use crate::model::engram_consts::{
        ENGRAM_COMPRESSED_VOCAB_SIZE, ENGRAM_MULTIPLIERS, ENGRAM_NUM_EMBEDDINGS, ENGRAM_OFFSETS,
        ENGRAM_PAD_COMPRESSED, ENGRAM_PRIMES, ENGRAM_TOKEN_MAP,
    };

    /// Load-bearing: the spark1 generation run asserted the compressed id
    /// space is exactly 99092 and aborted otherwise. The committed consts
    /// must span exactly that space. (Name per the brief: the map's *value*
    /// space is 99092 ids; its raw length is the staged tokenizer vocab.)
    #[test]
    fn token_map_len_is_99092() {
        assert_eq!(ENGRAM_TOKEN_MAP.len(), 129_280);
        assert_eq!(ENGRAM_COMPRESSED_VOCAB_SIZE, 99_092);
        let max = ENGRAM_TOKEN_MAP.iter().max().copied().unwrap();
        assert_eq!(max + 1, 99_092);
    }

    /// Hand-picked entries recorded from the spark1 generation run
    /// (see the generation log in the task report): first/last token_map
    /// entries, both multiplier rows, one prime group per layer, pad id,
    /// table shapes.
    #[test]
    fn engram_consts_match_reference_spots() {
        assert_eq!(&ENGRAM_TOKEN_MAP[..8], &[0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(
            &ENGRAM_TOKEN_MAP[129_276..],
            &[99_088, 99_089, 99_090, 99_091]
        );
        assert_eq!(ENGRAM_PAD_COMPRESSED, 2);
        assert_eq!(ENGRAM_TOKEN_MAP[2], ENGRAM_PAD_COMPRESSED);

        assert_eq!(
            ENGRAM_MULTIPLIERS[0],
            [
                76_632_096_046_245,
                4_839_876_093_313,
                35_959_672_319_349,
                73_987_337_458_391
            ]
        );
        assert_eq!(
            ENGRAM_MULTIPLIERS[1],
            [
                67_716_810_739_261,
                51_510_806_800_915,
                30_921_347_202_721,
                82_619_226_485_591
            ]
        );

        assert_eq!(
            ENGRAM_PRIMES[0][0],
            [
                16_000_057, 16_000_079, 16_000_081, 16_000_097, 16_000_121, 16_000_129, 16_000_133,
                16_000_183
            ]
        );
        assert_eq!(
            ENGRAM_PRIMES[1][2],
            [
                16_000_781, 16_000_799, 16_000_813, 16_000_819, 16_000_841, 16_000_877, 16_000_879,
                16_000_889
            ]
        );

        assert_eq!(ENGRAM_MULTIPLIERS.len(), 2);
        assert_eq!(ENGRAM_PRIMES.len(), 2);
        assert_eq!(ENGRAM_OFFSETS.len(), 2);
        assert_eq!(ENGRAM_NUM_EMBEDDINGS, [384_006_168, 384_016_682]);
    }

    /// Table layout: each layer owns 3 n-gram sizes x 8 heads of bucket
    /// moduli whose sum is the layer's table rows, and the offsets are the
    /// cumsum scaffold the reference builds (`offsets = cumsum([0,
    /// *sizes[:-1]])`).
    #[test]
    fn engram_table_layout_matches_config() {
        for layer in 0..2 {
            let flat: Vec<i64> = ENGRAM_PRIMES[layer]
                .iter()
                .flat_map(|g| g.iter())
                .copied()
                .collect();
            assert_eq!(flat.len(), 24);
            let offsets = &ENGRAM_OFFSETS[layer];
            assert_eq!(offsets[0], 0);
            for i in 0..23 {
                assert_eq!(offsets[i + 1] - offsets[i], flat[i]);
            }
            let rows = i64::try_from(ENGRAM_NUM_EMBEDDINGS[layer]).unwrap();
            assert_eq!(flat.iter().sum::<i64>(), rows);
            assert_eq!(rows - offsets[23], flat[23]);
        }

        // Reference keeps every multiplier odd.
        for row in ENGRAM_MULTIPLIERS.iter() {
            for &m in row.iter() {
                assert_eq!(m % 2, 1);
            }
        }
    }

    /// Hand-rolled from reference `NgramHashState.forward`
    /// (`inference_engram.py:169-184`): ids `[0, 1, 2]` map to compressed
    /// `[0, 1, 2]` (identity at the head of the committed token map) and the
    /// pad id is 2. Per-position token windows (look-back stops at position
    /// 0, blocked tail replaced by pad):
    /// `pos 0: [0, 2, 2, 2]`, `pos 1: [1, 0, 2, 2]`, `pos 2: [2, 1, 0, 2]`.
    /// Products are `token * multiplier` (layer rows `[76632096046245, ...]`
    /// / `[67716810739261, ...]`); the rolling XOR starts at the unigram
    /// product and each of the 3 rolling values lands in its 8 prime buckets
    /// plus offsets. Expected vectors come from an independent Python script
    /// (unbounded-int XOR, then `% prime + offset`); every intermediate is
    /// non-negative so torch int64 wrap/truncation semantics coincide exactly.
    #[test]
    fn hash_state_three_tokens_two_layers() {
        let mut st = NgramHashState::new(8);
        let got = st.hash_positions(&[0, 1, 2], 0);
        let want: Vec<Vec<Vec<i64>>> = vec![
            vec![
                vec![
                    5_702_652,
                    24_393_184,
                    39_183_301,
                    61_503_783,
                    78_984_481,
                    90_144_770,
                    103_724_983,
                    121_476_532,
                    131_476_717,
                    152_385_926,
                    164_143_652,
                    191_599_181,
                    198_145_581,
                    217_419_202,
                    238_329_687,
                    247_482_304,
                    257_520_185,
                    283_540_304,
                    288_689_443,
                    315_264_704,
                    322_314_652,
                    348_890_037,
                    367_865_216,
                    380_066_193,
                ],
                vec![
                    14_361_964,
                    29_977_809,
                    32_716_444,
                    61_209_771,
                    67_456_205,
                    84_275_051,
                    108_494_439,
                    120_604_547,
                    132_225_184,
                    150_270_452,
                    174_805_952,
                    178_895_254,
                    193_207_923,
                    211_610_196,
                    226_280_582,
                    252_505_246,
                    261_362_261,
                    279_862_797,
                    301_364_059,
                    312_864_848,
                    328_367_036,
                    349_372_619,
                    363_873_742,
                    372_375_971,
                ],
            ],
            vec![
                vec![
                    15_045_429,
                    21_677_224,
                    44_098_420,
                    63_467_290,
                    76_520_810,
                    86_205_437,
                    99_047_831,
                    115_577_409,
                    128_992_384,
                    154_985_478,
                    169_650_733,
                    187_634_201,
                    195_624_766,
                    223_620_488,
                    233_613_529,
                    244_941_532,
                    261_145_562,
                    285_072_303,
                    289_623_118,
                    315_899_181,
                    328_083_118,
                    338_358_858,
                    366_105_245,
                    382_841_219,
                ],
                vec![
                    7_992_263,
                    29_672_461,
                    42_888_393,
                    57_032_562,
                    72_104_916,
                    81_720_365,
                    105_369_664,
                    125_194_906,
                    128_857_751,
                    144_080_886,
                    166_751_864,
                    181_197_497,
                    207_756_195,
                    216_759_154,
                    237_097_722,
                    249_210_851,
                    270_522_411,
                    279_623_217,
                    297_369_115,
                    316_403_736,
                    332_861_701,
                    351_066_553,
                    362_745_235,
                    373_136_088,
                ],
            ],
            vec![
                vec![
                    1_537_838,
                    25_334_859,
                    37_680_125,
                    56_442_040,
                    76_585_488,
                    93_966_886,
                    102_657_617,
                    123_292_723,
                    128_329_175,
                    159_439_008,
                    168_130_165,
                    187_387_582,
                    207_535_830,
                    217_610_230,
                    232_722_172,
                    255_143_070,
                    259_846_505,
                    280_166_330,
                    288_257_799,
                    316_304_135,
                    329_668_234,
                    341_714_187,
                    364_670_640,
                    370_125_919,
                ],
                vec![
                    7_088_792,
                    28_025_567,
                    37_149_318,
                    53_898_882,
                    78_274_195,
                    80_081_088,
                    107_455_107,
                    113_142_190,
                    132_892_422,
                    153_080_768,
                    171_331_818,
                    179_707_268,
                    193_020_744,
                    214_709_936,
                    229_524_854,
                    250_464_079,
                    266_298_694,
                    280_205_898,
                    299_912_337,
                    315_215_553,
                    323_325_416,
                    351_144_120,
                    356_245_420,
                    381_752_030,
                ],
            ],
        ];
        assert_eq!(got, want);
    }

    /// The cache carries history across the prefill/decode split: hashing
    /// `[0, 1]` then `[2]` at `start_pos = 2` must equal the one-shot hash
    /// of `[0, 1, 2]`. Task 4 streaming relies on this.
    #[test]
    fn hash_state_prefill_then_decode_matches_oneshot() {
        let mut split = NgramHashState::new(8);
        let prefill = split.hash_positions(&[0, 1], 0);
        let decode = split.hash_positions(&[2], 2);
        let mut oneshot = NgramHashState::new(8);
        let all = oneshot.hash_positions(&[0, 1, 2], 0);
        assert_eq!(prefill, all[..2].to_vec());
        assert_eq!(decode[0], all[2]);
    }

    /// Tiny gate fixture: dim 4, hc 2, 2 hash cols, head_dim 3, eps 1e-5.
    /// Table rows are one-hot selectors (`id 3 -> [1,0,0]`, `id 7 ->
    /// [0,1,0]`, anything else zero) so the embed flats are `e0 =
    /// [1,0,0,0,0,0]`, `e1 = [0,1,0,0,0,0]` and the 12x6 wkv matrix maps
    /// them straight onto hand-picked key/value vectors (first two columns
    /// carry the targets, rest zero). `q*k` is a non-trivial product and
    /// position 1 / copy 1 has a negative dot (`-1.34`, gate `0.239 < 0.5`),
    /// pinning the signed-sqrt branch. Expected outputs from an independent
    /// float32 NumPy evaluation of the reference math
    /// (`inference_model.py:350-365`).
    fn tiny_gate_fixture() -> (EngramBlock<StubTables>, Vec<f32>, Vec<Vec<i64>>, Vec<f32>) {
        let tables = StubTables::from_fn(3, |id| match id {
            3 => vec![1.0, 0.0, 0.0],
            7 => vec![0.0, 1.0, 0.0],
            _ => vec![0.0, 0.0, 0.0],
        });
        #[rustfmt::skip]
        let wkv: Vec<f32> = vec![
            1.0, 1.0, 0.0, 0.0, 0.0, 0.0,
            -1.0, 1.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
            2.0, 1.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 2.0, 0.0, 0.0, 0.0, 0.0,
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            1.0, 1.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
            0.0, -1.0, 0.0, 0.0, 0.0, 0.0,
            1.0, 0.5, 0.0, 0.0, 0.0, 0.0,
            -1.0, 0.25, 0.0, 0.0, 0.0, 0.0,
        ];
        let q: Vec<f32> = vec![1.0, 0.5, 2.0, 1.0, 1.0, 1.0, 1.0, 3.0];
        let k: Vec<f32> = vec![2.0, 1.0, 0.5, 1.0, 1.0, 2.0, 1.0, 1.0];
        let block = EngramBlock::new(0, 4, 2, 2, 3, 1e-5, wkv, q, k, tables);
        #[rustfmt::skip]
        let streams: Vec<f32> = vec![
            1.0, 0.0, -1.0, 2.0, 0.5, 0.5, 0.5, 0.5,
            2.0, 2.0, 2.0, 2.0, -1.0, 1.0, -1.0, 1.0,
        ];
        let hash_ids: Vec<Vec<i64>> = vec![vec![3, 5], vec![7, 9]];
        #[rustfmt::skip]
        let want: Vec<f32> = vec![
            1.0, 0.0, -0.195_571, 1.195_571,
            0.5, 0.5, 1.310_989_6, -0.310_989_68,
            2.817_573_8, 1.182_426_2, 2.408_786_8, 2.204_393_4,
            -0.761_021_3, 0.761_021_3, -0.880_510_7, 1.059_744_7,
        ];
        (block, streams, hash_ids, want)
    }

    fn assert_close(got: &[f32], want: &[f32], tol: f32) {
        assert_eq!(got.len(), want.len());
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                (g - w).abs() <= tol,
                "lane {i}: got {g}, want {w} (tol {tol})"
            );
        }
    }

    #[test]
    fn engram_gate_matches_hand_computation() {
        let (block, streams, hash_ids, want) = tiny_gate_fixture();
        let got = block.forward(&streams, &hash_ids, None);
        assert_close(&got, &want, 1e-5);
    }

    /// Reference: `gate.masked_fill(~token_mask, 0)` — a False mask shuts
    /// the gate so the position passes through untouched.
    #[test]
    fn engram_mask_false_shuts_gate() {
        let (block, streams, hash_ids, want) = tiny_gate_fixture();
        let got = block.forward(&streams, &hash_ids, Some(&[true, false]));
        assert_close(&got[..8], &want[..8], 1e-5);
        assert_eq!(got[8..], streams[8..]);
        let all_off = block.forward(&streams, &hash_ids, Some(&[false, false]));
        assert_eq!(all_off, streams);
    }

    // -- Task 4: streaming tables (fabricated tiny ST) ---------------------

    use crate::safetensors::SafeTensorsDtype;

    /// Fabricated engram ST dir: layer 0 embed `[4, 64]` F8_E4M3 + scale
    /// `[4, 2]` F8_E8M0 (two 32-wide MXFP8 blocks per row). Row 2 is the
    /// asserted row: block 0 (`0x38, 0xB8, 0x00, 0x30, 0x7E`, rest zero) at
    /// unit scale decodes to `[1, -1, 0, 0.5, 448, 0, ...]`; block 1 (all
    /// `0x38`) at `e = 128` decodes to all `2.0`. Other rows are zero
    /// bytes at unit scale (decoding to exact `0.0`). `prefix` exercises
    /// the `model.`-prefixed HF source naming the resolver falls back to.
    fn write_tiny_engram_st(dir: &std::path::Path) {
        write_tiny_engram_st_prefixed(dir, "");
    }

    fn write_tiny_engram_st_prefixed(dir: &std::path::Path, prefix: &str) {
        let w = format!("{prefix}layers.0.engram.embed.weight");
        let s = format!("{prefix}layers.0.engram.embed.scale");
        let mut weight = vec![0u8; 4 * 64];
        weight[2 * 64] = 0x38;
        weight[2 * 64 + 1] = 0xB8;
        weight[2 * 64 + 2] = 0x00;
        weight[2 * 64 + 3] = 0x30;
        weight[2 * 64 + 4] = 0x7E;
        for b in &mut weight[2 * 64 + 32..2 * 64 + 64] {
            *b = 0x38;
        }
        let mut scale = vec![127u8; 4 * 2];
        scale[2 * 2 + 1] = 128;
        crate::safetensors::reader::write_test_safetensors(
            dir,
            &[
                (w.as_str(), vec![4, 64], SafeTensorsDtype::F8E4M3, weight),
                (s.as_str(), vec![4, 2], SafeTensorsDtype::F8E8M0, scale),
            ],
        );
    }

    /// The resolver falls back to `model.`-prefixed HF source names and
    /// still decodes identical rows.
    #[test]
    fn streaming_prefixed_names_resolve() {
        let dir = tempfile::TempDir::new().unwrap();
        write_tiny_engram_st_prefixed(dir.path(), "model.");
        let tables = super::StreamingEngramTables::open(dir.path(), &[0], 8).unwrap();
        let got = tables.rows(0, &[2]);
        assert_eq!(got.len(), 64);
        assert_eq!(got[0], 1.0);
        assert_eq!(got[1], -1.0);
        assert_eq!(got[3], 0.5);
        assert_eq!(got[4], 448.0);
        assert!(got[32..64].iter().all(|&v| v == 2.0));
    }

    #[test]
    fn streaming_single_row_fetch_decodes_mxfp8() {
        let dir = tempfile::TempDir::new().unwrap();
        write_tiny_engram_st(dir.path());
        let tables = super::StreamingEngramTables::open(dir.path(), &[0], 8).unwrap();
        assert_eq!(tables.cache_len(), 0);

        let got = tables.rows(0, &[2]);
        let mut want = vec![0.0f32; 64];
        want[0] = 1.0;
        want[1] = -1.0;
        want[2] = 0.0;
        want[3] = 0.5;
        want[4] = 448.0;
        for v in &mut want[32..64] {
            *v = 2.0;
        }
        assert_eq!(got, want);
        assert_eq!(tables.cache_len(), 1);

        // A refetch hits the cache and returns bit-identical rows.
        let again = tables.rows(0, &[2]);
        assert_eq!(again, want);
        assert_eq!(tables.cache_len(), 1);
    }

    #[test]
    fn streaming_lru_evicts_oldest_row() {
        let dir = tempfile::TempDir::new().unwrap();
        write_tiny_engram_st(dir.path());
        let tables = super::StreamingEngramTables::open(dir.path(), &[0], 2).unwrap();

        tables.rows(0, &[0]);
        tables.rows(0, &[1]);
        assert_eq!(tables.cache_len(), 2);

        // Touch row 0 so row 1 is the eviction victim, then fetch row 2.
        tables.rows(0, &[0]);
        tables.rows(0, &[2]);
        assert_eq!(tables.cache_len(), 2);
        let cache = tables.cache.lock().unwrap();
        assert!(cache.map.contains_key(&(0, 0)), "row 0 was refreshed");
        assert!(cache.map.contains_key(&(0, 2)), "row 2 was inserted");
        assert!(!cache.map.contains_key(&(0, 1)), "row 1 was evicted");
    }

    /// An `EngramBlock` wired to streaming tables: with an all-zero wkv
    /// the gate contribution is exactly zero, so streams pass through
    /// untouched — proving fetched rows flow through the block.
    #[test]
    fn streaming_block_runs_on_fetched_rows() {
        let dir = tempfile::TempDir::new().unwrap();
        write_tiny_engram_st(dir.path());
        let tables = super::StreamingEngramTables::open(dir.path(), &[0], 8).unwrap();
        // dim 2, hc 1, 2 hash cols, head_dim 64 (fabricated width).
        let dim = 2;
        let hc = 1;
        let block = super::EngramBlock::new(
            0,
            dim,
            hc,
            2,
            64,
            1e-5,
            vec![0.0; dim * (hc + 1) * 2 * 64],
            vec![1.0; hc * dim],
            vec![1.0; hc * dim],
            tables,
        );
        let streams = vec![1.0f32, -2.0];
        let got = block.forward(&streams, &[vec![2, 0]], None);
        assert_eq!(got, streams);
        let masked = block.forward(&streams, &[vec![2, 0]], Some(&[false]));
        assert_eq!(masked, streams);

        // Row 2 decodes nonzero (1.0 in lane 0); a wkv selecting lane 0
        // into the shared value must move stream 0 and leave stream 1
        // exactly alone (its value lane is zero).
        let dir = tempfile::TempDir::new().unwrap();
        write_tiny_engram_st(dir.path());
        let tables = super::StreamingEngramTables::open(dir.path(), &[0], 8).unwrap();
        let mut wkv = vec![0.0f32; dim * (hc + 1) * 2 * 64];
        wkv[2 * 128] = 1.0; // value lane 0 selects embed lane 0
        let block = super::EngramBlock::new(
            0,
            dim,
            hc,
            2,
            64,
            1e-5,
            wkv,
            vec![1.0; hc * dim],
            vec![1.0; hc * dim],
            tables,
        );
        let got = block.forward(&streams, &[vec![2, 0]], None);
        assert_eq!(got.len(), 2);
        assert!(got[0] > streams[0], "gate*value must lift stream 0");
        assert!(got[0] < streams[0] + 1.0, "gate is a sigmoid fraction");
        assert_eq!(got[1], streams[1]);
        assert!(got.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn streaming_open_rejects_unknown_layer() {
        let dir = tempfile::TempDir::new().unwrap();
        write_tiny_engram_st(dir.path());
        let err = super::StreamingEngramTables::open(dir.path(), &[7], 8).unwrap_err();
        assert!(
            err.to_string().contains("layers.7.engram.embed.weight"),
            "missing tensor must name the key, got: {err}"
        );
    }

    #[test]
    fn streaming_row_out_of_range_is_loud() {
        let dir = tempfile::TempDir::new().unwrap();
        write_tiny_engram_st(dir.path());
        let tables = super::StreamingEngramTables::open(dir.path(), &[0], 8).unwrap();
        let caught =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tables.rows(0, &[4])));
        assert!(caught.is_err(), "row 4 of a 4-row table must panic");
    }
}
