//! DeepSeek-V4.1 engram memory (Plan 4).
//!
//! Task 2 commits the precomputed n-gram hash constants
//! ([`engram_consts`](crate::model::engram_consts)); Task 3 builds
//! `NgramHashState` on top of them.

#[cfg(test)]
mod tests {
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
}
