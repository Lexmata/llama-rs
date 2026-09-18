#!/usr/bin/env bash
# Regenerate the discriminating-probe logits from selected_probes.txt.
#
# Usage: make_discriminating.sh <llama.cpp-dir> <fixture.gguf>
# The logits are produced with the committed `../ref_probe.c` oracle harness
# (single-output / reduced graph), so they are byte-comparable with the
# `../probe_*.logits` references.
set -euo pipefail

LLAMA_DIR=${1:?llama.cpp dir}
FIXTURE=${2:?fixture.gguf}
HERE=$(cd "$(dirname "$0")" && pwd)

gcc -O2 -I "$LLAMA_DIR/include" -I "$LLAMA_DIR/ggml/include" \
    -o "$HERE/ref_probe" "$HERE/../ref_probe.c" \
    -L "$LLAMA_DIR/build/bin" -lllama -lggml -lggml-base -lggml-cpu \
    -Wl,-rpath,"$LLAMA_DIR/build/bin"

: > "$HERE/manifest.txt"
i=0
while IFS= read -r toks; do
    [ -z "$toks" ] && continue
    i=$((i + 1))
    "$HERE/ref_probe" "$FIXTURE" "$toks" "$HERE/disc_$i.logits"
    printf '%s disc_%d.logits\n' "$toks" "$i" >> "$HERE/manifest.txt"
done < "$HERE/selected_probes.txt"

python3 - "$HERE" <<'PY'
import itertools, os, sys
here = sys.argv[1]
names = sorted(f for f in os.listdir(here) if f.startswith("disc_") and f.endswith(".logits"))
logits = [[float(x) for x in open(os.path.join(here, f))] for f in names]
iu = list(itertools.combinations(range(len(names)), 2))
d = [max(abs(a - b) for a, b in zip(logits[i], logits[j])) for i, j in iu]
with open(os.path.join(here, "input_dependence.txt"), "w") as fh:
    fh.write("# Measured pairwise input dependence (max_k |logit_p[k] - logit_q[k]|)\n")
    fh.write(f"max_pairwise_maxabs {max(d):.9g}\n")
    fh.write(f"min_pairwise_maxabs {min(d):.9g}\n")
    fh.write(f"mean_pairwise_maxabs {sum(d)/len(d):.9g}\n")
    fh.write("\n# pairwise matrix (disc_1..disc_5):\n")
    M = [[0.0] * len(names) for _ in names]
    for (i, j), v in zip(iu, d):
        M[i][j] = M[j][i] = v
    for row in M:
        fh.write(",".join(f"{v:.9g}" for v in row) + "\n")
print(open(os.path.join(here, "input_dependence.txt")).read())
PY

echo "discriminating probes written to $HERE"
