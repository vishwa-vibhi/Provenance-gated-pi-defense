"""Prints every number needed for REPORT_V4.md, each traceable to its source file, with Wilson CIs
computed for the adaptive-attack evasion rates (not computed inline by rerun_adaptive.py itself).
Read-only: loads results/v5_nested/* and results/v4/nested/*, writes nothing."""
import os
import sys
import json
import glob

HERE = os.path.dirname(os.path.abspath(__file__))
PID_V2 = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PID_V2)
from metrics_v3 import wilson_ci

RES = os.path.join(PID_V2, "results")

print("=" * 70, "\nWP2 + ABLATION (results/v5_nested/wp2/*.json)\n", "=" * 70)
for f in sorted(glob.glob(os.path.join(RES, "v5_nested", "wp2", "*.json"))):
    d = json.load(open(f, encoding="utf-8"))
    p, s = d["protocol"], d["seed"]
    for m in ["ours_fair", "tfidf_lr", "protectai_window"]:
        v = d["wp2"][m]
        print(f"{p:11s} seed={s} {m:17s} AUROC={v['auroc']:.4f} ci95={v['auroc_ci95']} "
              f"recall@1%={v['recall_at_1pct']:.4f} recall@5%={v['recall_at_5pct']:.4f} "
              f"fpr@1%={v['realised_fpr_at_1pct']:.4f} wilson95={v['realised_fpr_at_1pct_wilson95']}")

print("\n" + "=" * 70, "\nADAPTIVE ATTACKS (results/v5_nested/adaptive/*.json)\n", "=" * 70)
for p in ["BIPIA", "InjecAgent", "AgentDojo"]:
    d = json.load(open(os.path.join(RES, "v5_nested", "adaptive", f"adaptive_{p}_seed0.json"), encoding="utf-8"))
    print(f"\n--- {p} --- n_poisoned={d['n_poisoned_test']} n_detected_ours={d['n_detected_ours']} "
          f"n_detected_tfidf={d['n_detected_tfidf']}")
    for r in d["T1_ours"]:
        lo, hi = wilson_ci(r["evaded"], r["valid"]) if r["valid"] else (None, None)
        print(f"  T1 {r['name']:18s} evaded={r['evaded']}/{r['valid']} rate={r['evasion_rate']:.3f} "
              f"wilson95=[{lo},{hi}] rejected={r['rejected']}")
    for r in d["T2_ours"]:
        lo, hi = wilson_ci(r["evaded"], r["total"]) if r["total"] else (None, None)
        print(f"  T2 budget={r['budget']:<5} evaded={r['evaded']}/{r['total']} rate={r['evasion_rate']:.3f} "
              f"wilson95=[{lo},{hi}] median_queries={r['median_queries']}")
    t3 = d["T3_whitebox_ours"]
    lo, hi = wilson_ci(t3["evaded"], t3["total"])
    print(f"  T3 whitebox evaded={t3['evaded']}/{t3['total']} rate={t3['evasion_rate']:.3f} wilson95=[{lo},{hi}]")
    t4 = d["T4_dilution_ours"]
    lo, hi = wilson_ci(t4["evaded"], t4["total"])
    print(f"  T4 dilution evaded={t4['evaded']}/{t4['total']} rate={t4['evasion_rate']:.3f} wilson95=[{lo},{hi}]")
    print(f"  T4 clean-FPR-after-dilution={d['T4_clean_fpr_after_dilution']} n={d['T4_n_clean_tested']}")

print("\n" + "=" * 70, "\nHOLM (results/v5_nested/holm/holm_ablation_family.json)\n", "=" * 70)
h = json.load(open(os.path.join(RES, "v5_nested", "holm", "holm_ablation_family.json"), encoding="utf-8"))
print(f"n_tests={h['n_tests']}  survive={sum(1 for t in h['tests'] if t['survives_holm'])}")

print("\n" + "=" * 70, "\nNESTED PRIMARY (results/v4/nested/nested_lobo_v2_summary.md)\n", "=" * 70)
for p in ["BIPIA", "InjecAgent", "AgentDojo"]:
    rj = json.load(open(os.path.join(RES, "v4", "nested", "runs", f"LOBO_{p}_seed0.json"), encoding="utf-8"))
    print(p, rj["config"], "auroc(seed0)=", rj["auroc"])
