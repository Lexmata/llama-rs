// Local oracle instrumentation harness for the tiny qwen4exp fixture.
//
// Companion to a locally-patched llama.cpp (see llama-graph-cb-trace.patch):
// when QWEN4EXP_TRACE is set, llm_graph_context::cb() gives every cb() tensor a
// unique ggml name "<name>[.<il>].<occ>". This harness installs a graph-eval
// callback (llama_context_params.cb_eval) that reads a set of target tensors
// back to the host after they are computed and writes them to a CSV.
//
// All prompt tokens are requested as outputs so llama.cpp skips its
// inp_out_ids row reduction: every captured tensor then covers all n_tokens,
// which is what the Rust `Qwen4ExpTrace` captures (it never reduces).
//
// Usage:
//   qwen4exp_trace <model.gguf> <prompt "1,2,3"> <trace.csv> [logits.out]
//
// The F32 KV cache is pinned to match the Rust port (llama.cpp defaults to F16),
// and flash attention is disabled: `ggml_flash_attn_ext` would cast the pinned
// F32 K/V to F16 (llama-graph.cpp:2661-2667). See ../ref_probe.c.
//
// CSV columns:
//   name,layer,phase,occ,ne0,ne1,ne2,ne3,index,value
//     name   = oracle capture name (hc_norm, hc_gate, hc_mixed, hc_inject,
//              hc_combine, linear_attn_out, attn_output, ffn_out, l_last,
//              result_norm, ...)
//     layer  = layer index, or -1 for head/global tensors
//     phase  = mix_attn|mix_ffn|combine_attn|combine_ffn|mixer|mixer_pre|ffn|
//              head|logits|init|input_embed (matches Qwen4ExpTrace.phase);
//              gdn_inner is oracle-only (no Rust Qwen4ExpTrace counterpart)
//     occ    = occurrence of that (name, layer) in build order (0 or 1)
//     index  = row-major element index (dim 0 fastest) = the Rust `data` index
//     value  = %.9g
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <map>

static const char * kTargets[] = {
    "hc_norm", "hc_gate", "hc_mixed", "hc_inject", "hc_combine",
    "linear_attn_out", "attn_output", "ffn_out", "l_last", "result_norm",
    "result_output", "final_output", "hc_init", "model.input_embed",
    nullptr,
};

// Longest matching target prefix; returns prefix and the ".N[.M]" remainder.
static const char * match_target(const char * n, std::string & rest) {
    const char * best = nullptr;
    size_t best_len = 0;
    for (int i = 0; kTargets[i] != nullptr; ++i) {
        const size_t L = strlen(kTargets[i]);
        if (strncmp(n, kTargets[i], L) == 0 && (n[L] == '.' || n[L] == '\0') && L > best_len) {
            best = kTargets[i];
            best_len = L;
        }
    }
    rest = best != nullptr ? std::string(n + best_len) : std::string();
    return best;
}

static bool is_target(const char * n) {
    if (n == nullptr || n[0] == '\0') {
        return false;
    }
    // ggml derives names like "<cb-name> (reshaped)" for tensors a later op
    // builds from a cb() tensor; keep only the tensors cb() itself named.
    if (strchr(n, ' ') != nullptr || strchr(n, '(') != nullptr) {
        return false;
    }
    std::string rest;
    const char * p = match_target(n, rest);
    if (p == nullptr) {
        return false;
    }
    // rest must be one or two ".<digits>" groups
    int groups = 0;
    for (size_t i = 0; i < rest.size();) {
        if (rest[i] != '.') {
            return false;
        }
        ++i;
        size_t j = i;
        while (j < rest.size() && rest[j] >= '0' && rest[j] <= '9') {
            ++j;
        }
        if (j == i) {
            return false;
        }
        i = j;
        ++groups;
    }
    return groups == 1 || groups == 2;
}

// Split ".<a>" or ".<a>.<b>" into layer (-1 when absent) and occurrence.
static void parse_rest(const std::string & rest, int & layer, int & occ) {
    int a = -1, b = -1;
    const char * s = rest.c_str();
    if (sscanf(s, ".%d.%d", &a, &b) == 2) {
        layer = a; occ = b;
    } else if (sscanf(s, ".%d", &a) == 1) {
        layer = -1; occ = a;
    } else {
        layer = -1; occ = 0;
    }
}

static const char * phase_of(const char * name, int layer, int occ) {
    if (strcmp(name, "hc_norm") == 0 || strcmp(name, "hc_gate") == 0
        || strcmp(name, "hc_mixed") == 0 || strcmp(name, "hc_inject") == 0) {
        if (layer < 0) {
            return "head";
        }
        return occ == 0 ? "mix_attn" : "mix_ffn";
    }
    if (strcmp(name, "hc_combine") == 0) return "combine_attn";
    if (strcmp(name, "l_last") == 0)     return "combine_ffn";
    if (strcmp(name, "linear_attn_out") == 0 || strcmp(name, "attn_output") == 0) return "mixer";
    if (strcmp(name, "final_output") == 0) return "mixer_pre";
    if (strcmp(name, "ffn_out") == 0)    return "ffn";
    if (strcmp(name, "result_norm") == 0)  return "head";
    if (strcmp(name, "result_output") == 0) return "logits";
    if (strcmp(name, "hc_init") == 0)      return "init";
    if (strcmp(name, "model.input_embed") == 0) return "input_embed";
    return "";
}

struct entry {
    std::string name;
    int layer;
    int occ;
    int64_t ne[4];
    std::vector<float> v;
};

static std::map<std::string, entry> g_trace;
static int g_armed = 0;

static bool dump_cb(ggml_tensor * t, bool ask, void *) {
    if (!g_armed) {
        return false;
    }
    if (ask) {
        return is_target(t->name);
    }
    if (!is_target(t->name)) {
        return true;
    }
    if (t->type != GGML_TYPE_F32) {
        fprintf(stderr, "qwen4exp_trace: skipping %s: type %d is not f32\n", t->name, (int) t->type);
        return true;
    }
    if (t->data == nullptr) {
        fprintf(stderr, "qwen4exp_trace: skipping %s: null data\n", t->name);
        return true;
    }
    entry e;
    std::string rest;
    e.name = match_target(t->name, rest);
    parse_rest(rest, e.layer, e.occ);
    e.ne[0] = t->ne[0]; e.ne[1] = t->ne[1]; e.ne[2] = t->ne[2]; e.ne[3] = t->ne[3];
    e.v.resize((size_t) ggml_nelements(t));
    const char * base = (const char *) t->data;
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                    const size_t off = (size_t) i0 * t->nb[0] + (size_t) i1 * t->nb[1]
                                     + (size_t) i2 * t->nb[2] + (size_t) i3 * t->nb[3];
                    float val;
                    memcpy(&val, base + off, sizeof(float));
                    e.v[((i3 * t->ne[2] + i2) * t->ne[1] + i1) * t->ne[0] + i0] = val;
                }
            }
        }
    }
    g_trace[std::string(t->name)] = std::move(e);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 4 || argc > 5) {
        fprintf(stderr, "usage: %s <model.gguf> <prompt 1,2,3> <trace.csv> [logits.out]\n", argv[0]);
        return 2;
    }
    setenv("QWEN4EXP_TRACE", "1", 1);

    llama_backend_init();

    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    struct llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (model == nullptr) { fprintf(stderr, "failed to load model\n"); return 1; }

    struct llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 512;
    cparams.n_batch = 512;
    cparams.type_k = GGML_TYPE_F32;
    cparams.type_v = GGML_TYPE_F32;
    // F32 K/V require flash off (it casts to F16; llama-graph.cpp:2661-2667).
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.cb_eval = dump_cb;
    cparams.cb_eval_user_data = nullptr;
    struct llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) { fprintf(stderr, "failed to create context\n"); return 1; }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_token toks[512];
    int n_tok = 0;
    char * save = nullptr;
    for (char * t = strtok_r(argv[2], ",", &save); t != nullptr && n_tok < 512; t = strtok_r(nullptr, ",", &save)) {
        toks[n_tok++] = (llama_token) atoi(t);
    }
    if (n_tok == 0) { fprintf(stderr, "empty prompt\n"); return 1; }

    // Request every token as an output: this suppresses llama.cpp's
    // inp_out_ids reduction so all captured tensors span n_tok columns.
    struct llama_batch batch = llama_batch_init(n_tok, 0, 1);
    for (int i = 0; i < n_tok; ++i) {
        batch.token[i] = toks[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = 1;
    }
    batch.n_tokens = n_tok;

    g_armed = 1;
    if (llama_decode(ctx, batch) != 0) {
        fprintf(stderr, "decode failed\n");
        return 1;
    }
    g_armed = 0;
    llama_batch_free(batch);

    const float * logits = llama_get_logits_ith(ctx, n_tok - 1);
    int argmax = 0;
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > logits[argmax]) {
            argmax = i;
        }
    }
    if (argc == 5) {
        FILE * lo = fopen(argv[4], "w");
        if (lo == nullptr) { fprintf(stderr, "cannot open logits out\n"); return 1; }
        for (int i = 0; i < n_vocab; ++i) {
            fprintf(lo, "%.9g\n", logits[i]);
        }
        fclose(lo);
    }

    FILE * out = fopen(argv[3], "w");
    if (out == nullptr) { fprintf(stderr, "cannot open trace out\n"); return 1; }
    fprintf(out, "name,layer,phase,occ,ne0,ne1,ne2,ne3,index,value\n");
    for (const auto & kv : g_trace) {
        const entry & e = kv.second;
        const char * ph = phase_of(e.name.c_str(), e.layer, e.occ);
        // On recurrent layers delta-net-base.cpp also cb()s its inner output as
        // "attn_output"; the mixer block output there is "linear_attn_out".
        // Label the inner one distinctly so it cannot be mistaken for it.
        if (strcmp(e.name.c_str(), "attn_output") == 0) {
            std::string lin = "linear_attn_out." + std::to_string(e.layer) + ".0";
            if (g_trace.count(lin) != 0) {
                ph = "gdn_inner";
            }
        }
        for (size_t i = 0; i < e.v.size(); ++i) {
            fprintf(out, "%s,%d,%s,%d,%lld,%lld,%lld,%lld,%zu,%.9g\n",
                    e.name.c_str(), e.layer, ph, e.occ,
                    (long long) e.ne[0], (long long) e.ne[1],
                    (long long) e.ne[2], (long long) e.ne[3],
                    i, e.v[i]);
        }
    }
    fclose(out);

    printf("prompt=%s n_tok=%d n_vocab=%d argmax=%d tensors=%zu\n",
           argv[2], n_tok, n_vocab, argmax, g_trace.size());
    for (const auto & kv : g_trace) {
        const entry & e = kv.second;
        printf("  %-22s layer=%-2d phase=%-13s occ=%d ne=[%lld,%lld,%lld,%lld] n=%zu\n",
               e.name.c_str(), e.layer, phase_of(e.name.c_str(), e.layer, e.occ), e.occ,
               (long long) e.ne[0], (long long) e.ne[1], (long long) e.ne[2], (long long) e.ne[3],
               e.v.size());
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
