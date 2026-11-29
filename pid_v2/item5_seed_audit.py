"""
item5_seed_audit.py -- Part 1, fix 4a: verify, by script (not by re-reading code), that
results/v3/scores/ours_{LOBO_BIPIA,LOBO_InjecAgent,LOBO_AgentDojo}_seed{0..4}.npz and
ours_R2_seed{0..4}.npz (produced by run_v3.py, "Item 5") never actually varied the training data
across "seeds" for the LOBO folds, and only partially did for R2.

Method: for every protocol, load every available seed's .npz and compare 'score' and 'group' arrays
pairwise against seed 0 (array-equal => the test-time scores, hence necessarily the fitted model and the
training data that produced it, are identical -- our detector is deterministic given its training data,
so identical scores on a fixed test set is strong evidence of identical training data). No fingerprints
exist in these files (checked and recorded below), so this is the only available way to verify the claim
from the files themselves.

Writes results/v3/ITEM5_SEED_AUDIT.json. Does not modify, move, or delete any ours_*_seed*.npz file.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RESULTS

SCORES = RESULTS / "v3" / "scores"
PROTOCOLS = ["LOBO_BIPIA", "LOBO_InjecAgent", "LOBO_AgentDojo", "R2"]
SEEDS = [0, 1, 2, 3, 4]

audit = {}
for proto in PROTOCOLS:
    audit[proto] = {"seed0_fields": None, "pairwise_vs_seed0": {}}
    files = {}
    for seed in SEEDS:
        p = SCORES / f"ours_{proto}_seed{seed}.npz"
        if p.exists():
            files[seed] = np.load(str(p), allow_pickle=True)
    if 0 not in files:
        audit[proto]["status"] = "seed0 file missing, cannot audit"
        continue
    audit[proto]["seed0_fields"] = sorted(files[0].keys())
    audit[proto]["has_fingerprint_fields"] = any(
        "fingerprint" in k for k in files[0].keys())
    ref_score = files[0]["score"]
    ref_group = files[0]["group"]
    for seed in SEEDS:
        if seed not in files or seed == 0:
            continue
        d = files[seed]
        same_score = bool(np.array_equal(ref_score, d["score"]))
        same_group = bool(np.array_equal(ref_group, d["group"]))
        audit[proto]["pairwise_vs_seed0"][seed] = dict(
            score_array_identical_to_seed0=same_score,
            group_array_identical_to_seed0=same_group,
        )
    all_identical = all(v["score_array_identical_to_seed0"]
                         for v in audit[proto]["pairwise_vs_seed0"].values())
    audit[proto]["all_seeds_1to4_score_identical_to_seed0"] = bool(all_identical)
    audit[proto]["conclusion"] = (
        "INVALID for seed-variance claims: scores never changed across seeds (no fingerprint fields "
        "present either, so this is the only verification possible from the files)."
        if all_identical else
        "Scores DID vary across seeds for this protocol -- re-examine before concluding invalidity."
    )
    print(f"{proto:16s} fields={audit[proto]['seed0_fields']}")
    print(f"{'':16s} has_fingerprint_fields={audit[proto]['has_fingerprint_fields']}  "
          f"all_seeds_identical_to_seed0={all_identical}  -> {audit[proto]['conclusion']}")

OUT = RESULTS / "v3" / "ITEM5_SEED_AUDIT.json"
with open(str(OUT), "w") as f:
    json.dump(audit, f, indent=2)
print(f"\nSaved {OUT}")
