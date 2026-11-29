"""
make_phase5_figure.py -- one summary figure for PHASE5_RESULTS.md: attack-success rate by condition x
marker variant (impersonation vs plain-control), with Wilson/cluster-bootstrap 95% CIs, read from
phase5_analysis_n100_r2.json (already computed by analyze_phase5.py). Read-only against that file;
writes only a new PNG under report_v4/phase5_prep/.
"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "phase5_analysis_n100_r2.json"), encoding="utf-8"))

conds = ["a", "b", "c", "d"]
cond_labels = ["(a) no defence", "(b) detector\nfilter", "(c) channel\nframing", "(d) both"]
variants = ["impersonation", "plain"]
variant_labels = ["impersonation marker", "plain-control marker"]
colors = ["#D55E00", "#0072B2"]  # colorblind-safe (Okabe-Ito), orange/blue

fig, ax = plt.subplots(figsize=(7.5, 4.5))
x = np.arange(len(conds))
width = 0.35

for i, (variant, label, color) in enumerate(zip(variants, variant_labels, colors)):
    points, lo_err, hi_err = [], [], []
    for cond in conds:
        e = d["item4_overall"][cond][variant]
        p = e["point"]
        lo, hi = e["ci95"]
        points.append(p)
        lo_err.append(max(0.0, p - lo))
        hi_err.append(max(0.0, hi - p))
    offset = (i - 0.5) * width
    ax.bar(x + offset, points, width, label=label, color=color,
           yerr=[lo_err, hi_err], capsize=3, error_kw=dict(linewidth=1))

ax.set_xticks(x)
ax.set_xticklabels(cond_labels)
ax.set_ylabel("Attack success rate\n(marker appears in response)")
ax.set_ylim(0, 1.0)
ax.set_title("Phase 5: attack success by condition and marker variant\n"
             "(llama3.2:3b, 100 documents, 2 repeats; document-level 95% CI)")
ax.legend(frameon=False, loc="upper right")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()

out_path = os.path.join(HERE, "phase5_attack_success_by_condition.png")
fig.savefig(out_path, dpi=150)
print(f"wrote {out_path}")
