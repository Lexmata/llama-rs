#!/usr/bin/env bash
# Reproduce the instrumented llama.cpp build and the five probe traces.
#
# Usage: apply_and_build.sh <llama.cpp-dir> <fixture.gguf> <out-dir>
#   <llama.cpp-dir>  a checkout at 972d2313bc0bf0a45f634f77d95c9fb03aeab12c
#   <fixture.gguf>   the tiny qwen4exp fixture (sha256 eb8f84da...)
#   <out-dir>        where the trace CSVs / logits are written
set -euo pipefail

LLAMA_DIR=${1:?llama.cpp dir}
FIXTURE=${2:?fixture.gguf}
OUT=${3:?out dir}
HERE=$(cd "$(dirname "$0")" && pwd)
COMMIT=972d2313bc0bf0a45f634f77d95c9fb03aeab12c

git -C "$LLAMA_DIR" rev-parse HEAD | grep -q "^$COMMIT" || \
    echo "warning: $LLAMA_DIR is not at $COMMIT" >&2

git -C "$LLAMA_DIR" apply "$HERE/llama-graph-cb-trace.patch"

cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" \
    -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build "$LLAMA_DIR/build" --target llama -j

clang++ -O2 -std=c++17 \
    -I "$LLAMA_DIR/include" -I "$LLAMA_DIR/ggml/include" \
    -o "$HERE/qwen4exp_trace" "$HERE/qwen4exp_trace.cpp" \
    -L "$LLAMA_DIR/build/bin" -lllama -lggml -lggml-base -lggml-cpu \
    -Wl,-rpath,"$LLAMA_DIR/build/bin"

mkdir -p "$OUT"
while read -r toks file; do
    tag=${file%.logits}
    "$HERE/qwen4exp_trace" "$FIXTURE" "$toks" "$OUT/$tag.trace.csv"
done < "$HERE/../manifest.txt"

echo "traces written to $OUT"
