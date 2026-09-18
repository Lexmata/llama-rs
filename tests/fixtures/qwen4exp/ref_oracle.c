// Oracle greedy harness for the tiny qwen4exp fixture. Starts from the [1,2,3]
// prompt and emits N greedy tokens (one per line) by feeding each argmax back.
//
// Same provenance and F32 KV pin as `ref_probe.c`; see its header. The greedy
// sequence on this random-weight fixture is a fixed point (token 1 dominates
// every prompt), so it is a weaker signal than the multi-probe logits and is
// kept as a cheap multi-step state-consistency check.
//
// Usage: ref_oracle <model.gguf> <logits.out> <tokens.out> <n_gen>
#include "llama.h"
#include <stdio.h>
#include <stdlib.h>

static int argmax(const float *v, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (v[i] > v[best]) best = i;
    return best;
}

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s <model.gguf> <logits.out> <tokens.out> <n_gen>\n", argv[0]);
        return 2;
    }
    const int n_gen = atoi(argv[4]);
    llama_backend_init();

    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1], mparams);
    if (!model) { fprintf(stderr, "failed to load model\n"); return 1; }

    struct llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 256;
    cparams.n_batch = 256;
    cparams.type_k = GGML_TYPE_F32;
    cparams.type_v = GGML_TYPE_F32;
    // Flash attention casts the pinned F32 K/V to F16 (llama-graph.cpp:2661-2667);
    // it must be off for the logits to match the Rust F32 softmax. See ref_probe.c.
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    struct llama_context *ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "failed to create context\n"); return 1; }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_token toks[3] = {1, 2, 3};
    if (llama_decode(ctx, llama_batch_get_one(toks, 3)) != 0) {
        fprintf(stderr, "decode prompt failed\n"); return 1;
    }

    // Full logits after the 3-token prompt.
    const float *logits = llama_get_logits_ith(ctx, -1);
    FILE *out = fopen(argv[2], "w");
    if (!out) { fprintf(stderr, "cannot open logits out\n"); return 1; }
    for (int i = 0; i < n_vocab; i++) fprintf(out, "%.9g\n", logits[i]);
    fclose(out);
    int first_top = argmax(logits, n_vocab);

    // Greedy sequence.
    FILE *tout = fopen(argv[3], "w");
    if (!tout) { fprintf(stderr, "cannot open tokens out\n"); return 1; }
    fprintf(tout, "%d\n", first_top);
    llama_token next = first_top;
    for (int i = 1; i < n_gen; i++) {
        if (llama_decode(ctx, llama_batch_get_one(&next, 1)) != 0) {
            fprintf(stderr, "decode step %d failed\n", i); return 1;
        }
        const float *l = llama_get_logits_ith(ctx, -1);
        next = argmax(l, n_vocab);
        fprintf(tout, "%d\n", next);
    }
    fclose(tout);

    printf("n_vocab=%d first_argmax=%d\n", n_vocab, first_top);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
