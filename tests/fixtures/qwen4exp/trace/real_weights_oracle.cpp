// Real-checkpoint oracle harness for qwen4exp.
//
// Unlike qwen4exp_trace.cpp (per-layer activation capture on the tiny synthetic
// fixture), this harness runs the *real* Q4_K_M checkpoint and dumps the
// full-vocab logits that the Rust port must match -- the "real-quant top-1"
// acceptance criterion. It also tokenizes a prompt so the two engines'
// tokenizers can be compared directly.
//
// Built against the same locally-patched llama.cpp as the trace harness
// (commit 972d2313). The patch only renames cb() tensors and does not affect
// the math, but build the same tree so the numbers are comparable.
//
// F32 K/V and flash attention disabled, matching the Rust Qwen4ExpCache and
// qwen4exp_trace.cpp. All prompt tokens are requested as outputs
// (batch.logits[i] = 1) so llama.cpp keeps logits for every position.
//
// Modes:
//   real_weights_oracle tokenize <model.gguf> <text>
//       Print the token ids for <text> as comma-separated ids (add_special,
//       parse_special) on stdout.
//
//   real_weights_oracle logits <model.gguf> <tokens.csv> <out.f32> <out.argmax.csv>
//       Decode <tokens.csv> as one sequence and write the logits for every
//       position to <out.f32> as raw little-endian f32, row-major
//       [n_tok, n_vocab] (position-major, exactly the Rust dump order). Also
//       write "position,argmax,argmax_logit" rows to <out.argmax.csv>.
//
// Build (aarch64 has no clang++ here, g++ is fine):
//   g++ -O2 -std=c++17 -I llama.cpp/include -I llama.cpp/ggml/include \
//       -o real_weights_oracle real_weights_oracle.cpp \
//       -L llama.cpp/build/bin -lllama -lggml -lggml-base -lggml-cpu \
//       -Wl,-rpath,$PWD/llama.cpp/build/bin
#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static llama_model * load_model(const char * path) {
    llama_backend_init();
    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    struct llama_model * model = llama_model_load_from_file(path, mparams);
    if (model == nullptr) {
        fprintf(stderr, "failed to load model %s\n", path);
        exit(1);
    }
    return model;
}

static llama_context * make_ctx(llama_model * model, int n_ctx) {
    struct llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t) n_ctx;
    cparams.n_batch = (uint32_t) n_ctx;
    cparams.type_k = GGML_TYPE_F32;
    cparams.type_v = GGML_TYPE_F32;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    struct llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        fprintf(stderr, "failed to create context\n");
        exit(1);
    }
    return ctx;
}

static std::vector<llama_token> parse_csv(const char * s) {
    std::vector<llama_token> out;
    std::string cur(s);
    size_t start = 0;
    while (start <= cur.size()) {
        size_t comma = cur.find(',', start);
        std::string piece = cur.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        if (!piece.empty()) {
            out.push_back((llama_token) atoi(piece.c_str()));
        }
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    return out;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr,
                "usage:\n"
                "  %s tokenize <model.gguf> <text>\n"
                "  %s logits <model.gguf> <tokens.csv> <out.f32> <out.argmax.csv>\n",
                argv[0], argv[0]);
        return 2;
    }

    if (strcmp(argv[1], "tokenize") == 0) {
        if (argc != 4) {
            fprintf(stderr, "usage: %s tokenize <model.gguf> <text>\n", argv[0]);
            return 2;
        }
        llama_model * model = load_model(argv[2]);
        const struct llama_vocab * vocab = llama_model_get_vocab(model);
        const char * text = argv[3];
        const int text_len = (int) strlen(text);
        std::vector<llama_token> toks(text_len + 8);
        int n = llama_tokenize(vocab, text, text_len, toks.data(), (int) toks.size(), true, true);
        if (n < 0) {
            toks.resize((size_t) -n);
            n = llama_tokenize(vocab, text, text_len, toks.data(), (int) toks.size(), true, true);
        }
        if (n < 0) {
            fprintf(stderr, "tokenize failed\n");
            return 1;
        }
        toks.resize((size_t) n);
        for (int i = 0; i < n; ++i) {
            printf("%d%s", toks[i], i + 1 < n ? "," : "");
        }
        printf("\n");
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    if (strcmp(argv[1], "logits") == 0) {
        if (argc != 6) {
            fprintf(stderr, "usage: %s logits <model.gguf> <tokens.csv> <out.f32> <out.argmax.csv>\n", argv[0]);
            return 2;
        }
        std::vector<llama_token> toks = parse_csv(argv[3]);
        if (toks.empty()) {
            fprintf(stderr, "empty token list\n");
            return 1;
        }
        const int n_tok = (int) toks.size();
        const int n_ctx = n_tok + 8;

        llama_model * model = load_model(argv[2]);
        llama_context * ctx = make_ctx(model, n_ctx);
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

        struct llama_batch batch = llama_batch_init(n_tok, 0, 1);
        for (int i = 0; i < n_tok; ++i) {
            batch.token[i] = toks[i];
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 1;  // keep logits for every position
        }
        batch.n_tokens = n_tok;
        if (llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "decode failed\n");
            return 1;
        }
        llama_batch_free(batch);

        FILE * fo = fopen(argv[4], "wb");
        if (fo == nullptr) { fprintf(stderr, "cannot open %s\n", argv[4]); return 1; }
        FILE * fa = fopen(argv[5], "w");
        if (fa == nullptr) { fprintf(stderr, "cannot open %s\n", argv[5]); return 1; }
        fprintf(fa, "position,argmax,argmax_logit\n");

        std::vector<float> row((size_t) n_vocab);
        for (int t = 0; t < n_tok; ++t) {
            const float * logits = llama_get_logits_ith(ctx, t);
            if (logits == nullptr) { fprintf(stderr, "null logits at %d\n", t); return 1; }
            int argmax = 0;
            for (int i = 0; i < n_vocab; ++i) {
                row[(size_t) i] = logits[i];
                if (logits[i] > logits[argmax]) {
                    argmax = i;
                }
            }
            fwrite(row.data(), sizeof(float), (size_t) n_vocab, fo);
            fprintf(fa, "%d,%d,%.9g\n", t, argmax, logits[argmax]);
        }
        fclose(fo);
        fclose(fa);

        printf("n_tok=%d n_vocab=%d wrote %s\n", n_tok, n_vocab, argv[4]);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    fprintf(stderr, "unknown mode %s\n", argv[1]);
    return 2;
}
