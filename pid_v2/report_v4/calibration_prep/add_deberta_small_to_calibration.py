"""
add_deberta_small_to_calibration.py -- extension to the experiment pre-registered in PREREGISTRATION.md
(original SHA-256 ccdfe27b317db71c3007369bdfdf5a17f8277296ab07576cf35517dc643fbad3). DeBERTa-small was
listed as "BLOCKED, not included yet" in that document's Section 5 because no trained weights had been
saved; weights now exist (report_v4/v5_nested_prep/run_deberta_v3_small_phase2.py, phase 2), so this script
adds DeBERTa-small to S1/S2/S3 using the EXACT SAME draw mechanics as calibration_runner.py -- the k grid
{20,50,100,200} (capped per pool), alpha grid {0.05,0.01}, 1000-draw quantile-threshold rule, and the same
per-protocol evaluation-set definitions (Section 3). draws_s1/draws_disjoint/summarize_draws are imported
directly from calibration_runner.py, not re-derived, so this cannot silently drift from the pre-registered
procedure. S3 is computed only for BIPIA (confirmed directly: InjecAgent's and AgentDojo's DeBERTa-small
test npz 'domain' field is uniformly "toolresp" / "agentdojo", exactly matching PREREGISTRATION.md Section
2's S3 justification for the other three methods).

This is NOT the same statistic as phase-2's own jbwild_fpr_at_thr1/5 field: that number calibrates on the
fold's OWN training-pool OOF clean scores and evaluates on JB-wild (the direction phase-2's run_fold()
uses). This script's S2 calibrates ON JB-wild and evaluates on the fold's own clean test pool (the
direction calibration_runner.py's S2 uses, for exchangeability-mismatch purposes) -- opposite direction,
not comparable number-for-number.

CPU only. No GPU, no model inference -- pure numpy arithmetic over already-saved .npz score arrays. No
attack/payload text is ever printed -- only counts, scores, and rates. Writes two NEW files only:
  report_v4/calibration_prep/calibration_result_deberta_small.json
  report_v4/calibration_prep/CALIBRATION_DEBERTA_SMALL_ADDENDUM.md
Nothing under results/ or any existing calibration_prep output file is modified.
"""
import os
import sys
import json
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PID_V2 = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PID_V2)
sys.path.insert(0, HERE)

from calibration_runner import draws_s1, draws_disjoint, summarize_draws, K_GRID, ALPHA_GRID, N_DRAWS  # noqa: E402

SCORES_DIR = os.path.join(PID_V2, "results", "v5_deberta_small_phase2", "scores")
RUNS_DIR = os.path.join(PID_V2, "results", "v5_deberta_small_phase2", "runs")
PROTOCOLS = ["BIPIA", "InjecAgent", "AgentDojo"]
SEED = 0


def load_fold(protocol):
    test = np.load(os.path.join(SCORES_DIR, f"deberta_small_phase2_LOBO_{protocol}_seed{SEED}.npz"),
                    allow_pickle=True)
    jbwild = np.load(os.path.join(SCORES_DIR, f"deberta_small_phase2_JBWILD_LOBO_{protocol}_seed{SEED}.npz"),
                      allow_pickle=True)
    with open(os.path.join(RUNS_DIR, f"LOBO_{protocol}_seed{SEED}.json"), encoding="utf-8") as f:
        run_json = json.load(f)
    return test, jbwild, run_json


def bipia_domain_pools(score_eval, y_eval, domain_eval):
    domains = ["email", "table", "code"]
    clean_mask = (y_eval == 0)
    by_domain_clean = {d: score_eval[clean_mask & (domain_eval == d)] for d in domains}
    other_two_eval = {}
    for d in domains:
        others = [x for x in domains if x != d]
        other_two_eval[d] = np.concatenate([by_domain_clean[o] for o in others])
    return by_domain_clean, other_two_eval


def run_protocol(protocol, n_draws=N_DRAWS):
    test, jbwild, run_json = load_fold(protocol)
    y_eval, score_eval, domain_eval = test["y"], test["score"], test["domain"]
    clean_mask = (y_eval == 0)
    full_clean = score_eval[clean_mask]
    jbwild_scores = jbwild["score"]

    cell = {}
    rng = np.random.default_rng(abs(hash(("deberta_small", protocol, SEED))) % (2**32))

    s1_rows = []
    for alpha in ALPHA_GRID:
        for k in K_GRID:
            fprs, k_eff, n_eval = draws_s1(full_clean, k, alpha, n_draws, rng)
            s1_rows.append(summarize_draws(fprs, k, k_eff, n_eval, alpha))
    cell["S1"] = s1_rows

    s2_rows = []
    for alpha in ALPHA_GRID:
        for k in K_GRID:
            fprs, k_eff, n_eval = draws_disjoint(jbwild_scores, full_clean, k, alpha, n_draws, rng)
            s2_rows.append(summarize_draws(fprs, k, k_eff, n_eval, alpha))
    cell["S2"] = s2_rows

    if protocol == "BIPIA":
        by_domain_clean, other_two_eval = bipia_domain_pools(score_eval, y_eval, domain_eval)
        for dom in ["email", "table", "code"]:
            rows = []
            for alpha in ALPHA_GRID:
                for k in K_GRID:
                    fprs, k_eff, n_eval = draws_disjoint(by_domain_clean[dom], other_two_eval[dom],
                                                          k, alpha, n_draws, rng)
                    rows.append(summarize_draws(fprs, k, k_eff, n_eval, alpha))
            cell[f"S3_{dom}"] = rows
    else:
        cell["S3"] = "N/A (single domain value in this protocol's data, same as every other method in " \
                     "PREREGISTRATION.md Section 2/3; confirmed directly: domain field is uniformly " \
                     f"{set(domain_eval.tolist())!r})"

    # Section 5a train-derived comparator: reuse DeBERTa-small's OWN already-saved thr1/thr5 (no refitting)
    comparator = {}
    for alpha, thr_key in [(0.01, "thr1"), (0.05, "thr5")]:
        thr = float(run_json[thr_key])
        fp = int(np.sum(full_clean >= thr))
        comparator[str(alpha)] = dict(threshold=thr, realised_fpr=fp / max(len(full_clean), 1),
                                       n_eval_clean=int(len(full_clean)),
                                       source=f"run_deberta_v3_small_phase2.py's own OOF-fitted {thr_key} "
                                              f"(saved in results/v5_deberta_small_phase2/runs/LOBO_{protocol}"
                                              f"_seed{SEED}.json), not refit here")
    cell["comparator"] = comparator
    return cell


def main():
    t_start = time.time()
    out = dict(
        pilot=False,
        method="deberta_small",
        note="extension to PREREGISTRATION.md Section 5 (was BLOCKED) -- same k/alpha grid and draw "
             "mechanics as calibration_runner.py, imported directly from that module, not re-derived",
        preregistration_hash_original="ccdfe27b317db71c3007369bdfdf5a17f8277296ab07576cf35517dc643fbad3",
        seed=SEED,
    )
    results = {}
    for protocol in PROTOCOLS:
        t0 = time.time()
        results[protocol] = run_protocol(protocol)
        print(f"  {protocol}: {time.time()-t0:.2f}s")
    out["total_wall_seconds"] = time.time() - t_start
    out["deberta_small"] = results

    out_json = os.path.join(HERE, "calibration_result_deberta_small.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"Wrote {out_json} ({out['total_wall_seconds']:.2f}s total)")

    lines = []
    lines.append("# DeBERTa-small calibration addendum (S1/S2/S3)\n")
    lines.append("Extension to `PREREGISTRATION.md` Section 5 (DeBERTa-small was listed as BLOCKED there, "
                  "pending saved weights; weights now exist from phase-2 training). Same k/alpha grid and "
                  "1000-draw quantile-threshold rule as the existing methods, same per-protocol evaluation "
                  "sets, generated by `add_deberta_small_to_calibration.py`, which imports its draw "
                  "functions directly from `calibration_runner.py` rather than re-deriving them. Seed=0 "
                  "only (phase-2 trained one seed per fold).\n")
    for protocol in PROTOCOLS:
        cell = results[protocol]
        lines.append(f"\n## {protocol}\n")
        for section in ["S1", "S2"]:
            lines.append(f"\n### {section}\n")
            lines.append("| alpha | k requested | k used | capped? | n_eval_clean | mean realised FPR | "
                          "draw 95% CI | Wilson 95% CI |")
            lines.append("|---|---|---|---|---|---|---|---|")
            for row in cell[section]:
                lines.append(f"| {row['alpha']} | {row['k_requested']} | {row['k_used']} | "
                              f"{row['k_capped']} | {row['n_eval_clean']} | {row['mean_realised_fpr']:.4f} | "
                              f"[{row['draw_ci95'][0]:.4f}, {row['draw_ci95'][1]:.4f}] | "
                              f"[{row['wilson_ci95'][0]:.4f}, {row['wilson_ci95'][1]:.4f}] |")
        if protocol == "BIPIA":
            for dom in ["email", "table", "code"]:
                lines.append(f"\n### S3 (calibrate on {dom}, evaluate on the other two domains)\n")
                lines.append("| alpha | k requested | k used | capped? | n_eval_clean | mean realised FPR | "
                              "draw 95% CI | Wilson 95% CI |")
                lines.append("|---|---|---|---|---|---|---|---|")
                for row in cell[f"S3_{dom}"]:
                    lines.append(f"| {row['alpha']} | {row['k_requested']} | {row['k_used']} | "
                                  f"{row['k_capped']} | {row['n_eval_clean']} | "
                                  f"{row['mean_realised_fpr']:.4f} | "
                                  f"[{row['draw_ci95'][0]:.4f}, {row['draw_ci95'][1]:.4f}] | "
                                  f"[{row['wilson_ci95'][0]:.4f}, {row['wilson_ci95'][1]:.4f}] |")
        else:
            lines.append(f"\n### S3\n\n{cell['S3']}\n")
        lines.append(f"\n### Train-derived comparator (Section 5a, reusing DeBERTa-small's own saved thresholds)\n")
        lines.append("| alpha | threshold | realised FPR | n_eval_clean |")
        lines.append("|---|---|---|---|")
        for a, c in cell["comparator"].items():
            lines.append(f"| {a} | {c['threshold']:.4f} | {c['realised_fpr']:.4f} | {c['n_eval_clean']} |")
    out_md = os.path.join(HERE, "CALIBRATION_DEBERTA_SMALL_ADDENDUM.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {out_md}")


if __name__ == "__main__":
    main()
