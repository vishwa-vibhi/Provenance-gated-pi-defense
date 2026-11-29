"""
build_report.py -- turns calibration_result_full.json into: a primary summary table (k=200, alpha=0.05,
the primary target), a full CSV (every method/protocol/source/k/alpha cell), a draft figure, and prints
nothing but counts/rates (no document text of any kind is read by this script).
"""
import os
import json
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RESULT_PATH = os.path.join(HERE, "calibration_result_full.json")

with open(RESULT_PATH, encoding="utf-8") as f:
    D = json.load(f)

METHODS = ["ours_fair", "tfidf_lr", "protectai"]
METHOD_LABEL = {"ours_fair": "ours_fair", "tfidf_lr": "TF-IDF+LR", "protectai": "ProtectAI"}
PROTOCOLS = ["BIPIA", "InjecAgent", "AgentDojo"]
SOURCES_BY_PROTOCOL = {
    "BIPIA": ["S1", "S2", "S3_email", "S3_table", "S3_code"],
    "InjecAgent": ["S1", "S2"],
    "AgentDojo": ["S1", "S2"],
}


def seeds_for(method, protocol):
    keys = [k for k in D[method].keys() if k.startswith(protocol + "|")]
    return sorted(int(k.split("|")[1]) for k in keys)


def find_row(rows, k_req, alpha):
    for r in rows:
        if r["k_requested"] == k_req and abs(r["alpha"] - alpha) < 1e-9:
            return r
    return None


# ───────── full CSV (every cell) ─────────
csv_path = os.path.join(HERE, "calibration_full_table.csv")
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["method", "protocol", "seed", "source", "alpha", "k_requested", "k_used", "k_capped",
                "n_eval_clean", "mean_realised_fpr", "draw_ci_lo", "draw_ci_hi",
                "wilson_ci_lo", "wilson_ci_hi"])
    for method in METHODS:
        for protocol in PROTOCOLS:
            for seed in seeds_for(method, protocol):
                cell = D[method][f"{protocol}|{seed}"]
                for source in SOURCES_BY_PROTOCOL[protocol]:
                    if source not in cell:
                        continue
                    for row in cell[source]:
                        w.writerow([method, protocol, seed, source, row["alpha"], row["k_requested"],
                                    row["k_used"], row["k_capped"], row["n_eval_clean"],
                                    row["mean_realised_fpr"], row["draw_ci95"][0], row["draw_ci95"][1],
                                    row["wilson_ci95"][0], row["wilson_ci95"][1]])
print(f"Wrote {csv_path}")

# ───────── primary summary table (k=200 request, alpha=0.05) averaged over seeds ─────────
lines = []
lines.append("| Method | Protocol | Source | k (used/capped) | n_eval_clean | mean realised FPR | draw 95% CI | Wilson 95% CI |")
lines.append("|---|---|---|---|---|---|---|---|")
summary_rows = []
for method in METHODS:
    for protocol in PROTOCOLS:
        seeds = seeds_for(method, protocol)
        for source in SOURCES_BY_PROTOCOL[protocol]:
            # S1 draws its calibration sample from the SAME pool it then evaluates on (minus the draw),
            # so at k=200 that pool (200 clean for BIPIA, 190 for AgentDojo) is almost entirely consumed,
            # leaving ~1 evaluation document per draw -- degenerate, not a meaningful comparison. k=100 is
            # the largest k that stays non-degenerate for every protocol's S1 (BIPIA/AgentDojo keep >=90
            # eval docs; InjecAgent's pool is huge so this doesn't matter there). S2/S3 pools are disjoint
            # from their evaluation sets, so k=200 is fine and used for them -- this asymmetry is called
            # out explicitly in the written summary, not hidden by quietly picking different k's.
            k_headline = 100 if source == "S1" else 200
            per_seed = []
            for seed in seeds:
                cell = D[method][f"{protocol}|{seed}"]
                if source not in cell:
                    continue
                row = find_row(cell[source], k_headline, 0.05)
                if row is not None:
                    per_seed.append(row)
            if not per_seed:
                continue
            mean_fpr = float(np.mean([r["mean_realised_fpr"] for r in per_seed]))
            lo_draw = float(np.mean([r["draw_ci95"][0] for r in per_seed]))
            hi_draw = float(np.mean([r["draw_ci95"][1] for r in per_seed]))
            lo_w = float(np.mean([r["wilson_ci95"][0] for r in per_seed]))
            hi_w = float(np.mean([r["wilson_ci95"][1] for r in per_seed]))
            k_used = per_seed[0]["k_used"]
            k_capped = per_seed[0]["k_capped"]
            n_eval = per_seed[0]["n_eval_clean"]
            n_seeds = len(per_seed)
            kstr = f"{k_used}{'(capped)' if k_capped else ''}" + (f" x{n_seeds}seeds" if n_seeds > 1 else "")
            lines.append(f"| {METHOD_LABEL[method]} | {protocol} | {source} | {kstr} | {n_eval} | "
                         f"{mean_fpr:.4f} | [{lo_draw:.4f},{hi_draw:.4f}] | [{lo_w:.4f},{hi_w:.4f}] |")
            summary_rows.append(dict(method=method, protocol=protocol, source=source, mean_fpr=mean_fpr,
                                      k_used=k_used, n_eval=n_eval))

summary_md = "\n".join(lines)
with open(os.path.join(HERE, "calibration_primary_summary.md"), "w", encoding="utf-8") as f:
    f.write("# Primary summary (alpha=0.05 target), averaged over seeds where applicable\n\n"
             "S1 headline uses k=100 (k=200 would leave ~1 evaluation document for BIPIA/AgentDojo's S1, "
             "since S1's calibration pool IS that benchmark's own clean pool minus the draw -- degenerate, "
             "not a meaningful comparison; see calibration_full_table.csv for every k). S2/S3 headline "
             "uses k=200 (their calibration pools are disjoint from evaluation, so no such degeneracy).\n\n")
    f.write(summary_md + "\n")
print(f"Wrote {os.path.join(HERE, 'calibration_primary_summary.md')}")

# ───────── comparator table ─────────
comp_lines = ["| Method | Protocol | Seed | alpha | threshold | realised FPR | n_eval_clean |",
              "|---|---|---|---|---|---|---|"]
for method in METHODS:
    for protocol in PROTOCOLS:
        for seed in seeds_for(method, protocol):
            cell = D[method][f"{protocol}|{seed}"]
            comp = cell.get("comparator", {})
            for alpha_str, c in comp.items():
                comp_lines.append(f"| {METHOD_LABEL[method]} | {protocol} | {seed} | {alpha_str} | "
                                   f"{c['threshold']:.4f} | {c['realised_fpr']:.4f} | {c['n_eval_clean']} |")
with open(os.path.join(HERE, "calibration_comparator_table.md"), "w", encoding="utf-8") as f:
    f.write("# Train-derived comparator (fit_threshold), for reference alongside the S1/S2/S3 draws\n\n")
    f.write("\n".join(comp_lines) + "\n")
print(f"Wrote {os.path.join(HERE, 'calibration_comparator_table.md')}")

# ───────── draft figure: realised FPR at k=200/alpha=0.05, per protocol, grouped by method, S1/S2/S3 bars ─────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
colors = {"S1": "#4C72B0", "S2": "#DD8452", "S3_email": "#55A868", "S3_table": "#55A868", "S3_code": "#55A868"}
for ax, protocol in zip(axes, PROTOCOLS):
    sources = SOURCES_BY_PROTOCOL[protocol]
    x = np.arange(len(METHODS))
    width = 0.8 / len(sources)
    for i, source in enumerate(sources):
        k_headline = 100 if source == "S1" else 200
        vals, errs_lo, errs_hi = [], [], []
        for method in METHODS:
            seeds = seeds_for(method, protocol)
            per_seed = []
            for seed in seeds:
                cell = D[method][f"{protocol}|{seed}"]
                if source in cell:
                    row = find_row(cell[source], k_headline, 0.05)
                    if row:
                        per_seed.append(row)
            if per_seed:
                mean_fpr = float(np.mean([r["mean_realised_fpr"] for r in per_seed]))
                lo = float(np.mean([r["wilson_ci95"][0] for r in per_seed]))
                hi = float(np.mean([r["wilson_ci95"][1] for r in per_seed]))
            else:
                mean_fpr, lo, hi = np.nan, np.nan, np.nan
            vals.append(mean_fpr)
            errs_lo.append(max(mean_fpr - lo, 0))
            errs_hi.append(max(hi - mean_fpr, 0))
        ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=source if protocol == "BIPIA" else None,
               color=colors.get(source, "gray"), alpha=0.6 + 0.1 * (i % 2),
               yerr=[errs_lo, errs_hi], capsize=2)
    ax.axhline(0.05, color="red", linestyle="--", linewidth=1, label="target alpha=0.05" if protocol == "BIPIA" else None)
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABEL[m] for m in METHODS], rotation=20)
    ax.set_title(protocol)
    ax.set_ylabel("realised FPR" if protocol == "BIPIA" else "")
fig.legend(loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.08), fontsize=8)
fig.suptitle("Realised FPR at k=200 calibration documents, target alpha=0.05 (dashed red line)", y=1.14)
fig.tight_layout()
fig_path = os.path.join(HERE, "calibration_draft_figure.png")
fig.savefig(fig_path, dpi=130, bbox_inches="tight")
print(f"Wrote {fig_path}")
