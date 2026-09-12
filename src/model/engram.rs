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

use crate::model::engram_consts::{
    ENGRAM_MULTIPLIERS, ENGRAM_OFFSETS, ENGRAM_PAD_COMPRESSED, ENGRAM_PRIMES, ENGRAM_TOKEN_MAP,
};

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
    use super::{EngramBlock, NgramHashState, StubTables};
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
}
