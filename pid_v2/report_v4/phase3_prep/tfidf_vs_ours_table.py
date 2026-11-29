"""
tfidf_vs_ours_table.py -- side-by-side comparison table requested alongside Phase 3 Step 1's report:
for each of the 3 held-out protocols the TF-IDF sweep covers (BIPIA, InjecAgent, AgentDojo), shows
  (a) the config FIXED IN ADVANCE (word_char_aug400) AUROC + its 95% CI,
  (b) the best-of-8 AUROC + CI, explicitly labeled "selected on test, upper bound" since picking the
      max over 8 configs by test-fold score is exactly the leakage Phase 3's instructions warned
      against -- this number is reported for context only, never as a fair baseline result,
  (c) our own detector's ours_fair mean AUROC (by_seed protocol, genuinely 3 different seeds) with its
      sd across seeds and an "envelope" 95% CI (min lower bound, max upper bound across the 3 seeds'
      own paired-bootstrap CIs) -- NOT a formally re-pooled CI (the raw bootstrap draws were never
      saved; see CHANGELOG_v4.md's earlier note on this limitation), just a transparent summary of the
      three per-seed CIs' span.

Reads existing files only (results/v4/tfidf_lr_tuned_sweep.json, results/v3/ours_fair_baselines.json);
writes a NEW file (report_v4/phase3_prep/tfidf_vs_ours_table.{md,json}); never touches results/v3 or
results/v4 inputs.

IMPORTANT CAVEAT (stated in the output too): the TF-IDF sweep uses eval_lobo2.fold_data(), which is
NOT by_seed (same data-construction config regardless of seed -- see tfidf_lr_tuned_sweep.py's own
docstring), so its 3 "seeds" are identical draws (sd=0.000, already observed). ours_fair uses the
by_seed protocol (genuinely varies training data per seed). The two are not apples-to-apples on seed
variance, only on the held-out TEST documents being the same fingerprinted split -- that part IS
comparable, and is what this table reports.
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
PID_V2 = os.path.dirname(os.path.dirname(HERE))

sweep = json.load(open(os.path.join(PID_V2, "results", "v4", "tfidf_lr_tuned_sweep.json")))
ours = json.load(open(os.path.join(PID_V2, "results", "v3", "ours_fair_baselines.json")))

PROTOCOLS = ["BIPIA", "InjecAgent", "AgentDojo"]
FIXED = sweep["config_fixed_in_advance"]
CONFIGS = list(sweep["results"].keys())

rows = []
for p in PROTOCOLS:
    # fixed-in-advance config (seeds are identical under fold_data(); use seed 0 as representative)
    fx = sweep["results"][FIXED][p]["0"]
    fixed_auroc, fixed_ci = fx["auroc"], fx["auroc_ci"]

    # best-of-8 by test-fold AUROC -- selection-on-test, reported for context only
    best_name, best_auroc, best_ci = None, -1.0, None
    for c in CONFIGS:
        a = sweep["results"][c][p]["0"]["auroc"]
        if a > best_auroc:
            best_name, best_auroc, best_ci = c, a, sweep["results"][c][p]["0"]["auroc_ci"]

    # ours_fair: genuinely by_seed, 3 seeds
    lobo_key = "R2" if p == "R2" else f"LOBO_{p}"
    seed_entries = [ours[lobo_key][str(s)] for s in (0, 1, 2)]
    seed_aurocs = [e["auroc"] for e in seed_entries]
    mean_auroc = sum(seed_aurocs) / 3
    sd_auroc = (sum((a - mean_auroc) ** 2 for a in seed_aurocs) / 3) ** 0.5
    lo = min(e["auroc_ci"][0] for e in seed_entries)
    hi = max(e["auroc_ci"][1] for e in seed_entries)

    rows.append(dict(
        protocol=p,
        fixed_config=FIXED, fixed_auroc=fixed_auroc, fixed_auroc_ci95=fixed_ci,
        best_of_8_config=best_name, best_of_8_auroc=best_auroc, best_of_8_auroc_ci95=best_ci,
        best_of_8_note="selected on test, upper bound -- not a fair baseline number",
        ours_fair_mean_auroc=mean_auroc, ours_fair_sd_across_seeds=sd_auroc,
        ours_fair_envelope_ci95=[lo, hi], ours_fair_per_seed_auroc=seed_aurocs,
    ))

out = dict(
    caveat="TF-IDF sweep uses fold_data() (NOT by_seed -- identical data across its 3 'seeds', sd=0.000"
           " already observed). ours_fair uses the by_seed protocol (genuinely varies seeds). Not"
           " apples-to-apples on seed variance; comparable only via the same fingerprinted TEST split.",
    rows=rows,
)
out_dir = os.path.join(HERE)
with open(os.path.join(out_dir, "tfidf_vs_ours_table.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, default=float)

lines = ["| Protocol | Fixed-in-advance (word_char_aug400) AUROC [95% CI] | Best-of-8 AUROC [95% CI] "
         "(selected on test, upper bound) | ours_fair mean AUROC +/- sd (3 by_seed seeds) [envelope 95% CI] |",
         "|---|---|---|---|"]
for r in rows:
    lines.append(
        f"| {r['protocol']} | {r['fixed_auroc']:.3f} [{r['fixed_auroc_ci95'][0]:.3f}, "
        f"{r['fixed_auroc_ci95'][1]:.3f}] | {r['best_of_8_auroc']:.3f} "
        f"[{r['best_of_8_auroc_ci95'][0]:.3f}, {r['best_of_8_auroc_ci95'][1]:.3f}] "
        f"({r['best_of_8_config']}) | {r['ours_fair_mean_auroc']:.3f} +/- {r['ours_fair_sd_across_seeds']:.3f} "
        f"[{r['ours_fair_envelope_ci95'][0]:.3f}, {r['ours_fair_envelope_ci95'][1]:.3f}] |")
md = "\n".join(lines) + "\n\n" + out["caveat"] + "\n"
with open(os.path.join(out_dir, "tfidf_vs_ours_table.md"), "w", encoding="utf-8") as f:
    f.write(md)
print(md)
