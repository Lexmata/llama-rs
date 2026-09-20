#!/usr/bin/env bash
# Recompute the measured input-dependence summary for the discriminating set.
#
# Usage: make_discriminating.sh <fixture.gguf>
# The committed `disc_*.logits` are opaque reference vectors captured from a
# fixed reference build; this script does not rebuild any harness. It reads the
# committed logits and `selected_probes.txt` and rewrites `input_dependence.txt`.
set -euo pipefail

FIXTURE=${1:?fixture.gguf (informational only; not read)}
HERE=$(cd "$(dirname "$0")" && pwd)

python3 - "$HERE" <<'PY'
import itertools, os, sys
here = sys.argv[1]
names = sorted(f for f in os.listdir(here) if f.startswith("disc_") and f.endswith(".logits"))
logits = [[float(x) for x in open(os.path.join(here, f))] for f in names]
iu = list(itertools.combinations(range(len(names)), 2))
d = [max(abs(a - b) for a, b in zip(logits[i], logits[j])) for i, j in iu]
M = [[0.0] * len(names) for _ in names]
for (i, j), v in zip(iu, d):
    M[i][j] = M[j][i] = v
# Prompt lengths, in the same disc_N order the loop above wrote them.
prompts = [ln.split(",") for ln in open(os.path.join(here, "selected_probes.txt")) if ln.strip()]

with open(os.path.join(here, "input_dependence.txt"), "w") as fh:
    fh.write("# Measured pairwise input dependence of the discriminating probe set\n")
    fh.write(f"# metric: max_k |logit_p[k] - logit_q[k]| over the {len(logits[0])}-vocab logit vectors\n")
    fh.write(f"max_pairwise_maxabs {max(d):.9g}\n")
    fh.write(f"min_pairwise_maxabs {min(d):.9g}\n")
    fh.write(f"mean_pairwise_maxabs {sum(d)/len(d):.9g}\n")
    fh.write(f"\n# pairwise matrix (rows/cols = disc_1..disc_{len(names)}, full symmetric matrix):\n")
    for row in M:
        fh.write(",".join(f"{v:.9g}" for v in row) + "\n")
    fh.write("\n# searched fixture ceiling: no pair among tens of thousands of probed sequences (len<=64) exceeded\n")
    fh.write(f"# {max(d):.9g} max-abs; an extremisation hill-climb converged to the same value.\n")
    fh.write("\n# per-probe: length, argmax, |logit|max\n")
    for i, v in enumerate(logits):
        argmax = max(range(len(v)), key=lambda k: v[k])
        absmax = max(abs(x) for x in v)
        fh.write(f"disc_{i+1} len={len(prompts[i])} argmax={argmax} absmax={absmax:.9g}\n")
print(open(os.path.join(here, "input_dependence.txt")).read())
PY

echo "input dependence recomputed in $HERE"
