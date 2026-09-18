#!/usr/bin/env python3
"""Pick a well-separated probe set for the tiny qwen4exp fixture.

Method (see README.md): the fixture's random weights are all-positive, so the
reference logits are nearly context-independent. This script searches the
space of prompts up to the 64-token context, hill-climbs the widest elementwise
spread, then greedily selects five probes that maximize the minimum pairwise
`max_k |logit_p[k] - logit_q[k]|`.

Usage: search_probes.py <qe_batch> <model.gguf> [seed]
It writes ./selected_probes.txt (the chosen token sequences, one per line).
This is the method that produced the committed set; the committed set itself is
frozen in selected_probes.txt and may not be bit-reproduced by a rerun.
"""
import json
import os
import random
import subprocess
import sys

import numpy as np

QE_BATCH = sys.argv[1]
MODEL = sys.argv[2]
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 99
V = 32
random.seed(SEED)


def evaluate(seqs):
    seqs = [tuple(s) for s in seqs]
    with open("_search_prompts.txt", "w") as f:
        for s in seqs:
            f.write(",".join(map(str, s)) + "\n")
    subprocess.run([QE_BATCH, MODEL, "_search_prompts.txt", "_search_out.csv"],
                   check=True, capture_output=True)
    return np.loadtxt("_search_out.csv", delimiter=","), seqs


def mutate(s):
    s = list(s)
    op = random.random()
    if op < 0.35 and len(s) < 64:
        s.insert(random.randrange(len(s) + 1), random.randrange(V))
    elif op < 0.60 and len(s) > 1:
        del s[random.randrange(len(s))]
    elif op < 0.85:
        s[random.randrange(len(s))] = random.randrange(V)
    else:
        s = [random.randrange(V) for _ in range(random.randint(1, 64))]
    return tuple(s)


# 1. pool: every single token and pair, constant runs, and random prompts
seeds = set()
for a in range(V):
    seeds.add((a,))
    for b in range(V):
        seeds.add((a, b))
for k in (0, 1, 2, 15, 16, 31):
    for L in range(1, 65):
        seeds.add((k,) * L)
for L in (3, 4, 5, 6, 8, 10, 12, 16, 24, 32, 48, 64):
    for _ in range(500):
        seeds.add(tuple(random.randrange(V) for _ in range(L)))
X, seqs = evaluate(sorted(seeds))
print("pool", X.shape, flush=True)

# 2. hill-climb the widest elementwise spread
for rnd in range(8):
    rng = X.max(0) - X.min(0)
    seedset = set()
    for e in np.argsort(rng)[::-1][:8]:
        seedset.add(seqs[int(X[:, e].argmax())])
        seedset.add(seqs[int(X[:, e].argmin())])
    seedset = list(seedset)
    offspring = []
    while len(offspring) < 3000:
        base = random.choice(seedset)
        for _ in range(random.randint(1, 3)):
            base = mutate(base)
        offspring.append(base)
    Xn, sn = evaluate(offspring)
    allseqs = seqs + sn
    X = np.vstack([X, Xn])
    seen = {}
    for i, s in enumerate(allseqs):
        seen.setdefault(s, i)
    keep = list(seen.values())
    X = X[keep]
    seqs = [allseqs[i] for i in keep]
    print(f"round {rnd}: pool={len(seqs)} range={float((X.max(0)-X.min(0)).max()):.6g}", flush=True)

# 3. greedy max-min selection, seeded with the global extreme pair
rng = X.max(0) - X.min(0)
e = int(rng.argmax())
sel = [int(X[:, e].argmax()), int(X[:, e].argmin())]
while len(sel) < 5:
    mind = np.full(len(seqs), np.inf)
    for c in sel:
        mind = np.minimum(mind, np.abs(X - X[c]).max(1))
    for c in sel:
        mind[c] = -np.inf
    sel.append(int(mind.argmax()))

M = np.array([[np.abs(X[a] - X[b]).max() for b in sel] for a in sel])
iu = np.triu_indices(len(sel), 1)
print(f"selected: max={M.max():.6g} min={M[iu].min():.6g} mean={M[iu].mean():.6g}")
with open("selected_probes.txt", "w") as f:
    for i in sel:
        line = ",".join(map(str, seqs[i]))
        print(" ", line)
        f.write(line + "\n")
json.dump({"max": float(M.max()), "min": float(M[iu].min())}, open("selected_dependence.json", "w"))
