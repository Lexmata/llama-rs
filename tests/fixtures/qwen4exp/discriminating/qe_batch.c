#include "llama.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: %s <model.gguf> <prompts.txt> <out.csv>\n", argv[0]); return 2; }
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512; cp.n_batch = 512;
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    // F32 K/V are only meaningful with flash off: `ggml_flash_attn_ext` casts
    // them to F16 (llama-graph.cpp:2661-2667). See ../ref_probe.c.
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx failed\n"); return 1; }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    FILE *in = fopen(argv[2], "r");
    FILE *out = fopen(argv[3], "w");
    char line[4096];
    while (fgets(line, sizeof line, in)) {
        llama_token toks[512]; int n = 0;
        char *save = NULL;
        for (char *t = strtok_r(line, ",\n", &save); t && n < 512; t = strtok_r(NULL, ",\n", &save)) {
            while (*t == ' ') t++;
            toks[n++] = (llama_token) atoi(t);
        }
        if (n == 0) continue;
        llama_memory_clear(llama_get_memory(ctx), true);
        if (llama_decode(ctx, llama_batch_get_one(toks, n)) != 0) { fprintf(stderr, "decode failed: %s", line); return 1; }
        const float *l = llama_get_logits_ith(ctx, -1);
        for (int i = 0; i < n_vocab; i++) fprintf(out, i ? ",%.9g" : "%.9g", l[i]);
        fputc('\n', out);
    }
    fclose(in); fclose(out);
    printf("n_vocab=%d done\n", n_vocab);
    llama_free(ctx); llama_model_free(model); llama_backend_free();
    return 0;
}
