"""
deberta_base_vs_ours.py -- now that the full deberta-v3-base run (3 seeds x 4 protocols = 12 folds) is
complete, this script:

  1. Verifies all 12 result files in results/v3_deberta_base/runs/ before trusting any of them: the
     stored 'model' field must equal EXPECTED_MODEL_NAME (not just the filename), and the stored
     train/test fingerprints must match the canonical per-protocol/seed fingerprints already recorded in
     results/v3/compare/fingerprint_check.json (the same reference used by run_protectai_zeroshot.py's
     own _verify_npz()).
  2. Builds the 5-way table (TF-IDF fixed-config, ProtectAI window+doc, DeBERTa-v3-small,
     DeBERTa-v3-base, ours_fair), mean +/- sd over 3 seeds, for AUROC, deployable recall@thr1, and
     realised FPR@thr1 -- directly from each method's own raw result file, nothing re-typed by hand.
  3. Runs the SAME paired-grouped-bootstrap procedure as compare_v3.py's Item D (pooling scores across
     seeds by averaging each row's score, 1000 resamples, grouped by document id), but for
     deberta-v3-base minus ours_fair instead of deberta-v3-small minus ours_fair, for both AUROC and
     oracle recall@5%-FPR, per protocol. Then applies the SAME Holm-Bonferroni correction as
     make_phase1_tables.py (approximating each p-value from its bootstrap CI width via a normal
     approximation -- same stated limitation: raw bootstrap draws are not saved, so this is not an exact
     re-derivation) across all 8 tests (4 protocols x 2 metrics).

Reads only existing files under results/. Writes only to report_v4/phase3_prep/ and results/v4/.
"""
import os, sys, json
import numpy as np
from scipy import stats as _stats
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
PID_V2 = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PID_V2)
from metrics_v3 import oracle_tpr_at_fpr

RESULTS = os.path.join(PID_V2, "results")
V3 = os.path.join(RESULTS, "v3")
V3B = os.path.join(RESULTS, "v3_deberta_base")
V4 = os.path.join(RESULTS, "v4")
os.makedirs(V4, exist_ok=True)

PROTOCOLS = ["BIPIA", "InjecAgent", "AgentDojo", "R2"]
LOBO_KEY = {"BIPIA": "LOBO_BIPIA", "InjecAgent": "LOBO_InjecAgent", "AgentDojo": "LOBO_AgentDojo", "R2": "R2"}
SEEDS = [0, 1, 2]
EXPECTED_MODEL_NAME = "microsoft/deberta-v3-base"
N_BOOT = 1000


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 -- verify all 12 base-model result files before trusting any number
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 78); print("STEP 1: verifying results/v3_deberta_base/runs/*.json"); print("=" * 78)
fp_check = jload(os.path.join(V3, "compare", "fingerprint_check.json"))

verify_rows = []
all_ok = True
for proto in PROTOCOLS:
    lobo_key = LOBO_KEY[proto]
    for seed in SEEDS:
        path = os.path.join(V3B, "runs", f"{lobo_key}_seed{seed}.json")
        row = {"protocol": proto, "seed": seed, "path_exists": os.path.exists(path)}
        if not row["path_exists"]:
            row["status"] = "MISSING_FILE"
            all_ok = False
            verify_rows.append(row); print(f"  {proto:11s} seed={seed}: MISSING FILE"); continue
        d = jload(path)
        row["model_field"] = d.get("model")
        row["model_ok"] = (d.get("model") == EXPECTED_MODEL_NAME)
        canon = fp_check.get(lobo_key, {}).get(str(seed))
        if canon is None:
            row["fingerprint_check_available"] = False
            row["train_fp_ok"] = row["test_fp_ok"] = None
        else:
            row["fingerprint_check_available"] = True
            row["train_fp_ok"] = (d.get("train_fingerprint") == canon["deberta_train_fp"] == canon["ours_train_fp"])
            row["test_fp_ok"] = (d.get("test_fingerprint") == canon["deberta_test_fp"] == canon["ours_test_fp"])
        row["n"] = d.get("n")
        ok = row["model_ok"] and (row["train_fp_ok"] is not False) and (row["test_fp_ok"] is not False)
        row["status"] = "OK" if ok else "FAILED_CHECK"
        if not ok:
            all_ok = False
        print(f"  {proto:11s} seed={seed}: model={row['model_field']!r} ok={row['model_ok']}  "
              f"train_fp_ok={row['train_fp_ok']}  test_fp_ok={row['test_fp_ok']}  n={row['n']}  -> {row['status']}")
        verify_rows.append(row)

n_ok = sum(1 for r in verify_rows if r["status"] == "OK")
print(f"\n{n_ok}/12 folds verified OK (model field correct AND fingerprints match the canonical "
      f"deberta-v3-small/ours_fair reference for the same protocol+seed).")
if not all_ok:
    print("*** NOT ALL FOLDS VERIFIED -- stopping before building any table. ***")
    with open(os.path.join(HERE, "deberta_base_verification.json"), "w", encoding="utf-8") as f:
        json.dump({"all_ok": False, "rows": verify_rows}, f, indent=2, default=float)
    sys.exit(1)

with open(os.path.join(HERE, "deberta_base_verification.json"), "w", encoding="utf-8") as f:
    json.dump({"all_ok": True, "rows": verify_rows}, f, indent=2, default=float)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 -- 5-way table: AUROC, deployable recall@thr1, realised FPR@thr1 (mean +/- sd over 3 seeds)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 78); print("STEP 2: 5-way table (mean +/- sd over 3 seeds)"); print("=" * 78)

tfidf = jload(os.path.join(V4, "tfidf_lr_tuned_sweep.json"))
protectai = jload(os.path.join(V3, "..", "v3_protectai_zeroshot", "item1_protectai.json"))
small = jload(os.path.join(V3, "item3_baselines.json"))
ours = jload(os.path.join(V3, "ours_fair_baselines.json"))
FIXED = tfidf["config_fixed_in_advance"]


def mean_sd(vals):
    a = np.array(vals, dtype=float)
    return float(a.mean()), float(a.std())


def base_fold(proto, seed):
    return jload(os.path.join(V3B, "runs", f"{LOBO_KEY[proto]}_seed{seed}.json"))


rows = []
for proto in PROTOCOLS:
    lobo_key = LOBO_KEY[proto]
    row = {"protocol": proto}

    if proto in tfidf["results"][FIXED]:
        au = [tfidf["results"][FIXED][proto][str(s)]["auroc"] for s in SEEDS]
        rc = [tfidf["results"][FIXED][proto][str(s)]["recall_at_thr1"] for s in SEEDS]
        fp = [tfidf["results"][FIXED][proto][str(s)]["realised_fpr_at_thr1"] for s in SEEDS]
        row["tfidf_fixed"] = dict(auroc=mean_sd(au), recall_thr1=mean_sd(rc), fpr_thr1=mean_sd(fp))
    else:
        row["tfidf_fixed"] = None  # TF-IDF sweep has no R2 entry (HELD_OUTS doesn't cover it)

    pa = protectai["results"][lobo_key]
    for mode in ("window", "doc"):
        au = [pa[str(s)]["modes"][mode]["auroc"] for s in SEEDS]
        rc = [pa[str(s)]["modes"][mode]["recall_at_thr1"] for s in SEEDS]
        fp = [pa[str(s)]["modes"][mode]["realised_fpr_at_thr1"] for s in SEEDS]
        row[f"protectai_{mode}"] = dict(auroc=mean_sd(au), recall_thr1=mean_sd(rc), fpr_thr1=mean_sd(fp))

    sm = small[lobo_key]
    au = [sm[str(s)]["auroc"] for s in SEEDS]
    rc = [sm[str(s)]["at_thr1"]["recall"] for s in SEEDS]
    fp = [sm[str(s)]["at_thr1"]["realised_fpr"] for s in SEEDS]
    row["deberta_small"] = dict(auroc=mean_sd(au), recall_thr1=mean_sd(rc), fpr_thr1=mean_sd(fp))

    bf = [base_fold(proto, s) for s in SEEDS]
    au = [f["auroc"] for f in bf]
    rc = [f["at_thr1"]["recall"] for f in bf]
    fp = [f["at_thr1"]["realised_fpr"] for f in bf]
    row["deberta_base"] = dict(auroc=mean_sd(au), recall_thr1=mean_sd(rc), fpr_thr1=mean_sd(fp))

    ou = ours[lobo_key]
    au = [ou[str(s)]["auroc"] for s in SEEDS]
    rc = [ou[str(s)]["at_thr1"]["recall"] for s in SEEDS]
    fp = [ou[str(s)]["at_thr1"]["realised_fpr"] for s in SEEDS]
    row["ours_fair"] = dict(auroc=mean_sd(au), recall_thr1=mean_sd(rc), fpr_thr1=mean_sd(fp))

    rows.append(row)
    for name in ("tfidf_fixed", "protectai_window", "protectai_doc", "deberta_small", "deberta_base", "ours_fair"):
        v = row[name]
        if v is None:
            print(f"  {proto:11s} {name:17s} n/a")
        else:
            print(f"  {proto:11s} {name:17s} AUROC={v['auroc'][0]:.3f}+/-{v['auroc'][1]:.3f}  "
                  f"recall@thr1={v['recall_thr1'][0]:.3f}+/-{v['recall_thr1'][1]:.3f}  "
                  f"FPR@thr1={v['fpr_thr1'][0]:.3f}+/-{v['fpr_thr1'][1]:.3f}")

with open(os.path.join(HERE, "deberta_base_vs_ours.json"), "w", encoding="utf-8") as f:
    json.dump({"rows": rows}, f, indent=2, default=float)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 -- paired grouped bootstrap, deberta-v3-base minus ours_fair (same method as compare_v3.py Item D)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 78); print("STEP 3: paired grouped bootstrap, deberta-v3-base minus ours_fair"); print("=" * 78)

rng = np.random.default_rng(0)
item_d = {}
for proto in PROTOCOLS:
    lobo_key = LOBO_KEY[proto]
    scores_base, scores_ours = [], []
    ref_group, ref_y = None, None
    ok = True
    for method, prefix, scoredir in (("base", "deberta_base", V3B), ("ours", "ours_fair", V3)):
        by_seed = []
        for seed in SEEDS:
            npz_path = os.path.join(scoredir, "scores", f"{prefix}_{lobo_key}_seed{seed}.npz")
            d = np.load(npz_path, allow_pickle=True)
            g, y, s = d["group"], d["y"].astype(int), d["score"].astype(float)
            if ref_group is None:
                ref_group, ref_y = g, y
            elif not (np.array_equal(g, ref_group) and np.array_equal(y, ref_y)):
                ok = False
            by_seed.append(s)
        if method == "base":
            scores_base = by_seed
        else:
            scores_ours = by_seed
    if not ok:
        item_d[proto] = {"status": "ROW_ORDER_OR_LABEL_MISMATCH_ACROSS_SEEDS_OR_METHODS"}
        print(f"  {proto}: row order/label mismatch -- skipping")
        continue

    groups, y = ref_group, ref_y
    s_b = np.mean(np.vstack(scores_base), axis=0)
    s_o = np.mean(np.vstack(scores_ours), axis=0)
    ug = np.unique(groups)
    idx_by_group = {g: np.where(groups == g)[0] for g in ug}

    auroc_b_point = roc_auc_score(y, s_b); auroc_o_point = roc_auc_score(y, s_o)
    rec5_b_point = oracle_tpr_at_fpr(y, s_b, 0.05); rec5_o_point = oracle_tpr_at_fpr(y, s_o, 0.05)

    diffs_auroc, diffs_rec5 = [], []
    for _ in range(N_BOOT):
        sampled_groups = rng.choice(ug, len(ug), replace=True)
        sel = np.concatenate([idx_by_group[g] for g in sampled_groups])
        yb = y[sel]
        if len(np.unique(yb)) < 2:
            continue
        sbb, sob = s_b[sel], s_o[sel]
        diffs_auroc.append(roc_auc_score(yb, sbb) - roc_auc_score(yb, sob))
        diffs_rec5.append(oracle_tpr_at_fpr(yb, sbb, 0.05) - oracle_tpr_at_fpr(yb, sob, 0.05))

    ci_auroc = [float(np.percentile(diffs_auroc, 2.5)), float(np.percentile(diffs_auroc, 97.5))]
    ci_rec5 = [float(np.percentile(diffs_rec5, 2.5)), float(np.percentile(diffs_rec5, 97.5))]
    excl_auroc = ci_auroc[0] > 0 or ci_auroc[1] < 0
    excl_rec5 = ci_rec5[0] > 0 or ci_rec5[1] < 0

    item_d[proto] = dict(
        n_docs_pooled=int(len(ug)), n_boot=N_BOOT,
        auroc_base_minus_ours_point=float(auroc_b_point - auroc_o_point),
        auroc_base_minus_ours_ci95=ci_auroc, auroc_ci_excludes_zero=bool(excl_auroc),
        recall_oracle_fpr5_base_minus_ours_point=float(rec5_b_point - rec5_o_point),
        recall_oracle_fpr5_base_minus_ours_ci95=ci_rec5, recall_ci_excludes_zero=bool(excl_rec5),
        auroc_base_point=float(auroc_b_point), auroc_ours_point=float(auroc_o_point),
    )
    v_auroc = "no clear difference" if not excl_auroc else ("DeBERTa-base higher" if ci_auroc[0] > 0 else "ours higher")
    print(f"  {proto:11s} AUROC diff (base-ours)={auroc_b_point-auroc_o_point:+.4f} "
          f"95%CI=[{ci_auroc[0]:+.4f},{ci_auroc[1]:+.4f}] -> {v_auroc}")

with open(os.path.join(HERE, "deberta_base_vs_ours_bootstrap.json"), "w", encoding="utf-8") as f:
    json.dump(item_d, f, indent=2, default=float)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 -- Holm correction across the 8 tests (same approximation as make_phase1_tables.py)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 78); print("STEP 4: Holm-corrected reading"); print("=" * 78)


def p_from_ci(point, lo, hi):
    se = (hi - lo) / (2 * 1.96)
    if se == 0:
        return 0.0
    return float(2 * (1 - _stats.norm.cdf(abs(point) / se)))


tests = []
for proto, v in item_d.items():
    if "status" in v:
        continue
    tests.append((f"{proto}_auroc_diff", v["auroc_base_minus_ours_point"],
                  v["auroc_base_minus_ours_ci95"][0], v["auroc_base_minus_ours_ci95"][1]))
    tests.append((f"{proto}_recall_fpr5_diff", v["recall_oracle_fpr5_base_minus_ours_point"],
                  v["recall_oracle_fpr5_base_minus_ours_ci95"][0], v["recall_oracle_fpr5_base_minus_ours_ci95"][1]))

pvals = [(name, point, p_from_ci(point, lo, hi)) for name, point, lo, hi in tests]
pvals_sorted = sorted(pvals, key=lambda t: t[2])
m = len(pvals_sorted)
holm_rows = []
for rank, (name, point, p) in enumerate(pvals_sorted, 1):
    holm_alpha = 0.05 / (m - rank + 1)
    sig_unc = p < 0.05
    sig_holm = p < holm_alpha
    holm_rows.append(dict(comparison=name, point_estimate=round(point, 4), approx_p=round(p, 5),
                           rank=rank, holm_alpha_at_rank=round(holm_alpha, 5),
                           significant_uncorrected=sig_unc, significant_holm=sig_holm))
    print(f"  rank {rank}/{m}  {name:30s} point={point:+.4f}  p~{p:.5f}  holm_alpha={holm_alpha:.5f}  "
          f"uncorrected_sig={sig_unc}  holm_sig={sig_holm}")

with open(os.path.join(V4, "holm_corrected_deberta_base_vs_ours.json"), "w", encoding="utf-8") as f:
    json.dump(holm_rows, f, indent=2, default=float)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 -- per-protocol AUROC verdict + realised-FPR-at-1%-threshold check (AgentDojo, BIPIA)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 78); print("STEP 5: verdicts"); print("=" * 78)
holm_by_name = {r["comparison"]: r for r in holm_rows}
verdicts = []
for proto in PROTOCOLS:
    name = f"{proto}_auroc_diff"
    if name not in holm_by_name:
        continue
    r = holm_by_name[name]
    uncorrected = "DeBERTa-base higher" if (r["significant_uncorrected"] and r["point_estimate"] > 0) else (
        "ours higher" if (r["significant_uncorrected"] and r["point_estimate"] < 0) else "no clear difference")
    holm = "DeBERTa-base higher" if (r["significant_holm"] and r["point_estimate"] > 0) else (
        "ours higher" if (r["significant_holm"] and r["point_estimate"] < 0) else "no clear difference (Holm)")
    verdicts.append(dict(protocol=proto, auroc_diff_base_minus_ours=r["point_estimate"],
                          uncorrected_verdict=uncorrected, holm_verdict=holm))
    print(f"  {proto:11s} AUROC diff (base-ours)={r['point_estimate']:+.4f}  "
          f"uncorrected: {uncorrected}  |  Holm-corrected: {holm}")

print()
for proto in ("AgentDojo", "BIPIA"):
    bf = [base_fold(proto, s) for s in SEEDS]
    fprs = [f["at_thr1"]["realised_fpr"] for f in bf]
    m_, sd_ = mean_sd(fprs)
    print(f"  {proto:11s} deberta-v3-base realised FPR @ 1%-target threshold: {m_:.3f}+/-{sd_:.3f} "
          f"(target=0.010) -- {'FAR ABOVE target' if m_ > 0.03 else ('above target' if m_ > 0.015 else 'near target')}")

with open(os.path.join(HERE, "deberta_base_vs_ours_verdicts.json"), "w", encoding="utf-8") as f:
    json.dump(verdicts, f, indent=2, default=float)

print("\nDone. Wrote report_v4/phase3_prep/deberta_base_verification.json, deberta_base_vs_ours.json, "
      "deberta_base_vs_ours_bootstrap.json, deberta_base_vs_ours_verdicts.json, and "
      "results/v4/holm_corrected_deberta_base_vs_ours.json.")
