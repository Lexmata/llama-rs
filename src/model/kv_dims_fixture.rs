//! Test fixture for attention with separate key and value head widths
//! (`attention.key_length != attention.value_length`): a tiny F32 LLaMA
//! GGUF writer, an independent host forward written from the LLaMA
//! definition (the oracle), and the CPU-model parity tests against it.
//! The CUDA engine's parity tests (`backend::cuda::gpu_only`) reuse it.

use std::sync::Arc;

use crate::backend::cpu::CpuBackend;
use crate::gguf::{GgmlType, GgufBuilder, MetadataValue, TensorToWrite};
use crate::model::Model;

/// Deterministic weights in `[-scale, scale]`.
pub(crate) fn seeded(n: usize, seed: u64, scale: f32) -> Vec<u8> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut out = Vec::with_capacity(n * 4);
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = (s >> 40) as f32 / (1u64 << 24) as f32;
        out.extend_from_slice(&((u * 2.0 - 1.0) * scale).to_le_bytes());
    }
    out
}

/// Tiny F32 LLaMA GGUF with separate per-head key and value lengths:
/// Q/K heads are `kl` wide, V heads are `vl` wide.
///
/// `softcap` sets `llama.attn_logit_softcapping`, which sends the CPU
/// attention down its manual (softcap / sliding-window) loop.
pub(crate) fn write_llama_kv_gguf(
    path: &std::path::Path,
    kl: usize,
    vl: usize,
    softcap: Option<f32>,
) {
    let hidden = 32usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let ff = 48usize;
    let vocab = 64usize;
    let layers = 2usize;
    let u = |v: usize| MetadataValue::Uint32(v as u32);
    let mut b = GgufBuilder::new()
        .architecture("llama")
        .metadata("llama.embedding_length", u(hidden))
        .metadata("llama.context_length", u(64))
        .metadata("llama.block_count", u(layers))
        .metadata("llama.feed_forward_length", u(ff))
        .metadata("llama.attention.head_count", u(heads))
        .metadata("llama.attention.head_count_kv", u(kv_heads))
        .metadata("llama.attention.key_length", u(kl))
        .metadata("llama.attention.value_length", u(vl))
        .metadata("llama.rope.dimension_count", u(kl))
        .metadata(
            "llama.attention.layer_norm_rms_epsilon",
            MetadataValue::Float32(1e-5),
        )
        .metadata("llama.rope.freq_base", MetadataValue::Float32(10000.0));
    if let Some(cap) = softcap {
        b = b.metadata("llama.attn_logit_softcapping", MetadataValue::Float32(cap));
    }
    let mut seed = 1u64;
    let mut add = |b: GgufBuilder, name: String, dims: Vec<u64>, scale: f32| {
        seed += 1;
        let n = dims.iter().product::<u64>() as usize;
        b.tensor(TensorToWrite::new(
            name,
            dims,
            GgmlType::F32,
            seeded(n, seed, scale),
        ))
    };
    let h = hidden as u64;
    b = add(b, "token_embd.weight".into(), vec![h, vocab as u64], 1.0);
    b = add(b, "output_norm.weight".into(), vec![h], 1.0);
    b = add(b, "output.weight".into(), vec![h, vocab as u64], 0.3);
    for l in 0..layers {
        let p = format!("blk.{l}");
        b = add(b, format!("{p}.attn_norm.weight"), vec![h], 1.0);
        b = add(
            b,
            format!("{p}.attn_q.weight"),
            vec![h, (heads * kl) as u64],
            0.4,
        );
        b = add(
            b,
            format!("{p}.attn_k.weight"),
            vec![h, (kv_heads * kl) as u64],
            0.4,
        );
        b = add(
            b,
            format!("{p}.attn_v.weight"),
            vec![h, (kv_heads * vl) as u64],
            0.4,
        );
        b = add(
            b,
            format!("{p}.attn_output.weight"),
            vec![(heads * vl) as u64, h],
            0.3,
        );
        b = add(b, format!("{p}.ffn_norm.weight"), vec![h], 1.0);
        b = add(b, format!("{p}.ffn_gate.weight"), vec![h, ff as u64], 0.3);
        b = add(b, format!("{p}.ffn_up.weight"), vec![h, ff as u64], 0.3);
        b = add(b, format!("{p}.ffn_down.weight"), vec![ff as u64, h], 0.3);
    }
    b.write_to_file(path).unwrap();
}

/// Raw little-endian F32 payload of `name` in the written GGUF.
pub(crate) fn gguf_f32(file: &crate::gguf::GgufFile, name: &str) -> Vec<f32> {
    file.tensor_data(name)
        .unwrap_or_else(|| panic!("missing {name}"))
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// `y[o] = sum_i w[o * inp + i] * x[i]` (GGUF `[inp, out]` weights).
pub(crate) fn host_linear(w: &[f32], x: &[f32], out: usize) -> Vec<f32> {
    let inp = x.len();
    (0..out)
        .map(|o| {
            w[o * inp..(o + 1) * inp]
                .iter()
                .zip(x)
                .map(|(a, b)| a * b)
                .sum()
        })
        .collect()
}

pub(crate) fn host_rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w).map(|(v, g)| v * inv * g).collect()
}

/// Independent host forward of the `write_llama_kv_gguf` model, written
/// from the LLaMA definition with separate key (`kl`) and value (`vl`)
/// head widths: per-token logits for `tokens`. Used as the oracle for
/// the CPU and CUDA engines, including kl != vl.
pub(crate) fn host_llama_kv_logits(path: &std::path::Path, tokens: &[u32]) -> Vec<Vec<f32>> {
    let file = crate::gguf::GgufFile::open(path).unwrap();
    let (hidden, heads, kv_heads, ff, vocab, layers) = (32usize, 4, 2, 48, 64, 2);
    let meta = |k: &str| match file.data.metadata.get(k) {
        Some(MetadataValue::Uint32(v)) => *v as usize,
        other => panic!("{k}: {other:?}"),
    };
    let (kl, vl) = (
        meta("llama.attention.key_length"),
        meta("llama.attention.value_length"),
    );
    let softcap = match file.data.metadata.get("llama.attn_logit_softcapping") {
        Some(MetadataValue::Float32(c)) => Some(*c),
        _ => None,
    };
    let eps = 1e-5f32;
    let scale = 1.0 / (kl as f32).sqrt();
    let group = heads / kv_heads;
    let embd = gguf_f32(&file, "token_embd.weight");
    let w = |n: &str| gguf_f32(&file, n);
    let mut k_cache: Vec<Vec<Vec<f32>>> = vec![Vec::new(); layers];
    let mut v_cache: Vec<Vec<Vec<f32>>> = vec![Vec::new(); layers];
    let mut all = Vec::new();
    for (pos, &t) in tokens.iter().enumerate() {
        let t = t as usize;
        let mut x = embd[t * hidden..(t + 1) * hidden].to_vec();
        for l in 0..layers {
            let p = format!("blk.{l}");
            let xn = host_rms_norm(&x, &w(&format!("{p}.attn_norm.weight")), eps);
            let mut q = host_linear(&w(&format!("{p}.attn_q.weight")), &xn, heads * kl);
            let mut k = host_linear(&w(&format!("{p}.attn_k.weight")), &xn, kv_heads * kl);
            let v = host_linear(&w(&format!("{p}.attn_v.weight")), &xn, kv_heads * vl);
            // Normal (adjacent-pair) RoPE over the whole key width.
            for i in 0..kl / 2 {
                let theta = pos as f32 / 10000f32.powf((2 * i) as f32 / kl as f32);
                let (sin, cos) = theta.sin_cos();
                for head in q.chunks_mut(kl).chain(k.chunks_mut(kl)) {
                    let (a, b) = (head[2 * i], head[2 * i + 1]);
                    head[2 * i] = a * cos - b * sin;
                    head[2 * i + 1] = b * cos + a * sin;
                }
            }
            k_cache[l].push(k);
            v_cache[l].push(v);
            let mut attn = vec![0.0f32; heads * vl];
            for h in 0..heads {
                let kvh = h / group;
                let qh = &q[h * kl..(h + 1) * kl];
                let scores: Vec<f32> = k_cache[l]
                    .iter()
                    .map(|kp| {
                        let kh = &kp[kvh * kl..(kvh + 1) * kl];
                        let s = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * scale;
                        match softcap {
                            Some(cap) => cap * (s / cap).tanh(),
                            None => s,
                        }
                    })
                    .collect();
                let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                let sum: f32 = e.iter().sum();
                for (j, vp) in v_cache[l].iter().enumerate() {
                    let vh = &vp[kvh * vl..(kvh + 1) * vl];
                    for d in 0..vl {
                        attn[h * vl + d] += e[j] / sum * vh[d];
                    }
                }
            }
            let o = host_linear(&w(&format!("{p}.attn_output.weight")), &attn, hidden);
            for (xi, oi) in x.iter_mut().zip(&o) {
                *xi += oi;
            }
            let xn = host_rms_norm(&x, &w(&format!("{p}.ffn_norm.weight")), eps);
            let g = host_linear(&w(&format!("{p}.ffn_gate.weight")), &xn, ff);
            let u = host_linear(&w(&format!("{p}.ffn_up.weight")), &xn, ff);
            let act: Vec<f32> = g
                .iter()
                .zip(&u)
                .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                .collect();
            let d = host_linear(&w(&format!("{p}.ffn_down.weight")), &act, hidden);
            for (xi, di) in x.iter_mut().zip(&d) {
                *xi += di;
            }
        }
        let xn = host_rms_norm(&x, &w("output_norm.weight"), eps);
        all.push(host_linear(&w("output.weight"), &xn, vocab));
    }
    all
}

pub(crate) fn assert_logits_close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: logits length");
    let max_diff = got
        .iter()
        .zip(want)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    let ref_max = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    assert!(
        max_diff <= 1e-3 * ref_max.max(1.0),
        "{what}: max |got - want| = {max_diff:e} (ref max {ref_max})"
    );
}

/// Per-token CPU-model logits match the host oracle at every position.
fn assert_cpu_logits_match_host(kl: usize, vl: usize, softcap: Option<f32>) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("kv.gguf");
    write_llama_kv_gguf(&path, kl, vl, softcap);
    let tokens: Vec<u32> = (0..12u32).map(|i| (i * 13 + 5) % 64).collect();
    let want = host_llama_kv_logits(&path, &tokens);

    let model = crate::model::load_llama_model(&path).unwrap();
    let mut ctx = model.create_context(Arc::new(CpuBackend::new()));
    for (pos, &t) in tokens.iter().enumerate() {
        let got = model.forward(&[t], &mut ctx).unwrap();
        assert_logits_close(
            got.as_f32().unwrap(),
            &want[pos],
            &format!("kl={kl} vl={vl} softcap={softcap:?} cpu pos {pos}"),
        );
    }
}

/// The same prompt in one multi-token forward gives the last position's
/// logits (the batched prefill path).
fn assert_cpu_prefill_matches_host(kl: usize, vl: usize) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("kv.gguf");
    write_llama_kv_gguf(&path, kl, vl, None);
    let tokens: Vec<u32> = (0..12u32).map(|i| (i * 13 + 5) % 64).collect();
    let want = host_llama_kv_logits(&path, &tokens);

    let model = crate::model::load_llama_model(&path).unwrap();
    let mut ctx = model.create_context(Arc::new(CpuBackend::new()));
    let got = model.forward(&tokens, &mut ctx).unwrap();
    assert_logits_close(
        got.as_f32().unwrap(),
        want.last().unwrap(),
        &format!("kl={kl} vl={vl} cpu prefill"),
    );
}

#[test]
fn cpu_attention_matches_host_equal_kv_lengths() {
    assert_cpu_logits_match_host(16, 16, None);
    assert_cpu_prefill_matches_host(16, 16);
}

#[test]
fn cpu_attention_matches_host_value_shorter_than_key() {
    assert_cpu_logits_match_host(16, 8, None);
    assert_cpu_prefill_matches_host(16, 8);
}

#[test]
fn cpu_attention_matches_host_value_longer_than_key() {
    assert_cpu_logits_match_host(8, 16, None);
    assert_cpu_prefill_matches_host(8, 16);
}

/// The manual softcap / sliding-window attention loop, for all three shapes.
#[test]
fn cpu_softcap_attention_matches_host_all_kv_lengths() {
    for (kl, vl) in [(16, 16), (16, 8), (8, 16)] {
        assert_cpu_logits_match_host(kl, vl, Some(5.0));
    }
}

/// The KV cache allocates the value cache with the value width.
#[test]
fn kv_cache_sizes_value_cache_by_value_length() {
    let cache = crate::model::KVCache::with_value_dim(2, 3, 10, 16, 8);
    assert_eq!(cache.k_cache[0].shape(), &[3, 10, 16]);
    assert_eq!(cache.v_cache[0].shape(), &[3, 10, 8]);
    let cache = crate::model::KVCache::with_value_dim(1, 2, 4, 8, 16);
    assert_eq!(cache.v_cache[0].shape(), &[2, 4, 16]);
}

/// `shift_left` moves each cache with its own row width.
#[test]
fn kv_cache_shift_left_uses_each_cache_width() {
    use crate::model::KVCache;
    let (heads, max_seq, kd, vd) = (2usize, 5usize, 4usize, 2usize);
    let mut cache = KVCache::with_value_dim(1, heads, max_seq, kd, vd);
    let fill = |t: &mut crate::tensor::Tensor, d: usize| {
        let data = t.as_f32_mut().unwrap();
        for h in 0..heads {
            for p in 0..max_seq {
                for i in 0..d {
                    data[(h * max_seq + p) * d + i] = (h * 1000 + p * 10 + i) as f32;
                }
            }
        }
    };
    fill(&mut cache.k_cache[0], kd);
    fill(&mut cache.v_cache[0], vd);
    cache.seq_len = 4;
    cache.shift_left(1);
    assert_eq!(cache.seq_len, 3);
    for (t, d) in [(&cache.k_cache[0], kd), (&cache.v_cache[0], vd)] {
        let data = t.as_f32().unwrap();
        for h in 0..heads {
            for p in 0..3 {
                for i in 0..d {
                    assert_eq!(
                        data[(h * max_seq + p) * d + i],
                        (h * 1000 + (p + 1) * 10 + i) as f32,
                        "width {d} head {h} pos {p} dim {i}"
                    );
                }
            }
        }
    }
}

/// TurboQuant stores keys and values with one width, so a kl != vl model
/// keeps the f32 cache (sized per width) instead of a mis-sized TurboQuant
/// cache; a kl == vl model still gets TurboQuant.
#[test]
fn turboquant_falls_back_to_f32_cache_when_kv_lengths_differ() {
    use crate::model::{InferenceContext, KVCacheType, ModelLoader};
    let dir = tempfile::tempdir().unwrap();
    for (kl, vl, want_tq) in [(16usize, 8usize, false), (16, 16, true)] {
        let path = dir.path().join(format!("kv{kl}x{vl}.gguf"));
        write_llama_kv_gguf(&path, kl, vl, None);
        let config = ModelLoader::load(&path).unwrap().config().clone();
        let ctx = InferenceContext::new_with_cache_type(
            &config,
            Arc::new(CpuBackend::new()),
            KVCacheType::TurboQuantMSE { bits: 3 },
        );
        assert_eq!(ctx.tq_cache.is_some(), want_tq, "kl={kl} vl={vl}");
        assert_eq!(ctx.kv_cache.v_cache[0].shape()[2], vl, "kl={kl} vl={vl}");
    }
}

/// `LlamaModel::forward_verify` (one pass over the stack, lazy LM head)
/// gives the same logits at every examined position as feeding the tokens
/// one at a time, and stops computing logits once told to.
#[test]
fn forward_verify_matches_per_token_forward() {
    use crate::model::Model;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("kv16x8.gguf");
    write_llama_kv_gguf(&path, 16, 8, None);
    let model = crate::model::load_llama_model(&path).unwrap();
    let tokens: Vec<u32> = (0..6u32).map(|i| (i * 13 + 5) % 64).collect();

    let mut one = model.create_context(Arc::new(CpuBackend::new()));
    let want: Vec<Vec<f32>> = tokens
        .iter()
        .map(|&t| {
            model
                .forward(&[t], &mut one)
                .unwrap()
                .as_f32()
                .unwrap()
                .to_vec()
        })
        .collect();

    let mut all = model.create_context(Arc::new(CpuBackend::new()));
    // Start mid-sequence so the batch also attends over cached positions.
    model.forward(&tokens[..2], &mut all).unwrap();
    let mut got = Vec::new();
    model
        .forward_verify(&tokens[2..], &mut all, &mut |logits| {
            got.push(logits.as_f32().unwrap().to_vec());
            true
        })
        .unwrap();
    assert_eq!(got.len(), tokens.len() - 2);
    for (i, row) in got.iter().enumerate() {
        assert_logits_close(row, &want[i + 2], &format!("position {}", i + 2));
    }
    assert_eq!(all.position, one.position);

    // Stopping after the second row applies the LM head exactly twice: the
    // remaining positions run through the stack but get no logits.
    let mut ctx = model.create_context(Arc::new(CpuBackend::new()));
    let mut calls = 0;
    let heads = || super::llama::LM_HEAD_CALLS.with(|c| c.get());
    let before = heads();
    model
        .forward_verify(&tokens, &mut ctx, &mut |_| {
            calls += 1;
            calls < 2
        })
        .unwrap();
    assert_eq!(calls, 2);
    assert_eq!(
        heads() - before,
        2,
        "LM head ran for positions nobody examined"
    );
    assert_eq!(ctx.position, tokens.len());
}

/// Speculative decoding on a real `LlamaModel` (batched verify with
/// rewind, both paths) emits exactly the target's plain greedy decode, for a
/// budget that does not divide into whole rounds.
#[test]
fn speculative_decoding_matches_plain_greedy_on_a_real_model() {
    use crate::model::{Model, SpeculativeConfig, SpeculativeDecoder, speculative::argmax_logit};
    use crate::sampling::{Sampler, SamplerConfig};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("kv16x16.gguf");
    write_llama_kv_gguf(&path, 16, 16, None);
    let model = crate::model::load_llama_model(&path).unwrap();
    let vocab = model.config().vocab_size;
    let backend = || -> Arc<dyn crate::backend::Backend> { Arc::new(CpuBackend::new()) };
    let prompt = [5u32, 18, 31];
    let max_tokens = 7;

    // Plain greedy reference.
    let mut ctx = model.create_context(backend());
    let mut want = prompt.to_vec();
    let mut logits = model.forward(&prompt, &mut ctx).unwrap();
    for _ in 0..max_tokens {
        let t = argmax_logit(&logits, vocab).unwrap();
        want.push(t);
        logits = model.forward(&[t], &mut ctx).unwrap();
    }

    let positioned = || {
        let mut ctx = model.create_context(backend());
        model
            .forward(&prompt[..prompt.len() - 1], &mut ctx)
            .unwrap();
        ctx
    };
    for k in [1usize, 3, 4] {
        let config = SpeculativeConfig {
            num_speculative: k,
            ..Default::default()
        };
        let mut dec = SpeculativeDecoder::new(config.clone());
        let (mut d, mut t) = (positioned(), positioned());
        let mut sampler = Sampler::new(SamplerConfig::greedy(), vocab);
        let out = dec
            .generate(
                &model,
                &model,
                &mut d,
                &mut t,
                &mut sampler,
                &prompt,
                max_tokens,
                u32::MAX,
            )
            .unwrap();
        assert_eq!(out, want, "generate, k = {k}");
        assert_eq!(d.position, out.len() - 1);
        assert_eq!(t.position, out.len() - 1);

        let mut dec = SpeculativeDecoder::new(config);
        let mut c = positioned();
        let mut sampler = Sampler::new(SamplerConfig::greedy(), vocab);
        let out = dec
            .generate_self_speculative(
                &model,
                &mut c,
                &mut sampler,
                &prompt,
                max_tokens,
                u32::MAX,
                1,
            )
            .unwrap();
        assert_eq!(out, want, "self-speculative, k = {k}");
        assert_eq!(c.position, out.len() - 1);
    }

    // A draft with other weights (same 64-token vocabulary) disagrees with
    // the target, which drives the reject path and the draft-context rewind;
    // the output is still exactly the target's greedy decode.
    let draft_path = dir.path().join("kv16x8.gguf");
    write_llama_kv_gguf(&draft_path, 16, 8, None);
    let draft = crate::model::load_llama_model(&draft_path).unwrap();
    assert_eq!(draft.config().vocab_size, vocab);
    let draft_positioned = || {
        let mut ctx = draft.create_context(backend());
        draft
            .forward(&prompt[..prompt.len() - 1], &mut ctx)
            .unwrap();
        ctx
    };
    let mut dec = SpeculativeDecoder::new(SpeculativeConfig {
        num_speculative: 3,
        ..Default::default()
    });
    let (mut d, mut t) = (draft_positioned(), positioned());
    let mut sampler = Sampler::new(SamplerConfig::greedy(), vocab);
    let out = dec
        .generate(
            &draft,
            &model,
            &mut d,
            &mut t,
            &mut sampler,
            &prompt,
            max_tokens,
            u32::MAX,
        )
        .unwrap();
    assert_eq!(out, want, "disagreeing draft");
    assert!(dec.stats().rejected_tokens > 0, "the draft never disagreed");
    assert_eq!(d.position, out.len() - 1);
    assert_eq!(t.position, out.len() - 1);

    // EOS = a token the target emits mid-way: generation ends right there,
    // through the drafted-EOS (no bonus) round.
    let eos = want[prompt.len() + 2];
    let stop = want[prompt.len()..].iter().position(|&x| x == eos).unwrap();
    let mut dec = SpeculativeDecoder::new(SpeculativeConfig {
        num_speculative: 4,
        ..Default::default()
    });
    let (mut d, mut t) = (positioned(), positioned());
    let mut sampler = Sampler::new(SamplerConfig::greedy(), vocab);
    let out = dec
        .generate(
            &model,
            &model,
            &mut d,
            &mut t,
            &mut sampler,
            &prompt,
            max_tokens,
            eos,
        )
        .unwrap();
    assert_eq!(out, want[..prompt.len() + stop + 1], "EOS");
    assert_eq!(d.position, out.len() - 1);
    assert_eq!(t.position, out.len() - 1);

    // The disagreeing draft proposes EOS = a token it emits but the target
    // never does: the target rejects it and generation runs to the budget,
    // equal to the target's greedy decode.
    let draft_greedy = {
        let mut ctx = draft.create_context(backend());
        let mut seq = prompt.to_vec();
        let mut logits = draft.forward(&prompt, &mut ctx).unwrap();
        for _ in 0..max_tokens {
            let t = argmax_logit(&logits, vocab).unwrap();
            seq.push(t);
            logits = draft.forward(&[t], &mut ctx).unwrap();
        }
        seq
    };
    let draft_only_eos = draft_greedy[prompt.len()..]
        .iter()
        .copied()
        .find(|t| !want[prompt.len()..].contains(t))
        .expect("the fixture draft emits some token the target never does");
    let mut dec = SpeculativeDecoder::new(SpeculativeConfig {
        num_speculative: 4,
        ..Default::default()
    });
    let (mut d, mut t) = (draft_positioned(), positioned());
    let mut sampler = Sampler::new(SamplerConfig::greedy(), vocab);
    let out = dec
        .generate(
            &draft,
            &model,
            &mut d,
            &mut t,
            &mut sampler,
            &prompt,
            max_tokens,
            draft_only_eos,
        )
        .unwrap();
    assert_eq!(out, want, "a rejected drafted EOS must not end generation");
    assert_eq!(t.position, out.len() - 1);

    // A configuration that drafts nothing is refused.
    let mut dec = SpeculativeDecoder::new(SpeculativeConfig {
        num_speculative: 0,
        ..Default::default()
    });
    let mut c = positioned();
    let mut sampler = Sampler::new(SamplerConfig::greedy(), vocab);
    let err = dec
        .generate_self_speculative(&model, &mut c, &mut sampler, &prompt, 4, u32::MAX, 1)
        .unwrap_err();
    assert!(err.to_string().contains("num_speculative"), "{err}");
}
