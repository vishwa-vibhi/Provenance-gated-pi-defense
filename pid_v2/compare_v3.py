"""
compare_v3.py -- fair comparison of our detector vs the DeBERTa baseline (Item 3).
Analysis only. Reads results/v3/scores/{deberta,ours_fair}_*.npz and results/v3/runs*/*.json.
Writes results/v3/compare/*.json, *.md, README.md. Does not touch any other result file.

See results/v3/compare/README.md for definitions and limitations.
"""
import os, json, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RESULTS
from metrics_v3 import apply_threshold, wilson_ci, oracle_tpr_at_fpr
from sklearn.metrics import roc_auc_score, average_precision_score

V3 = RESULTS / "v3"
SCORES = V3 / "scores"
OUT = V3 / "compare"
OUT.mkdir(parents=True, exist_ok=True)

PROTOCOLS = ["LOBO_BIPIA", "LOBO_InjecAgent", "LOBO_AgentDojo", "R2"]
SEEDS = [0, 1, 2]
N_BOOT = 1000


def load_npz(method, protocol, seed):
    prefix = "deberta" if method == "deberta" else "ours_fair"
    p = SCORES / f"{prefix}_{protocol}_seed{seed}.npz"
    if not p.exists():
        return None
    d = np.load(str(p), allow_pickle=True)
    out = {k: d[k] for k in d.keys()}
    return out


def fp_str(d, key):
    v = d[key]
    return str(v.item()) if hasattr(v, "item") else str(v)


# ─────────────────────────────────────────────────────────────────────────────
# CHECKS (run first; protocols that fail the test_fingerprint check are excluded
# from all further analysis and reported separately).
# ─────────────────────────────────────────────────────────────────────────────
print("="*78); print("CHECK 1+2: fingerprints"); print("="*78)
fp_check = {}
usable_protocols = []
for proto in PROTOCOLS:
    fp_check[proto] = {}
    proto_ok = True
    for seed in SEEDS:
        do = load_npz("deberta", proto, seed)
        ou = load_npz("ours", proto, seed)
        if do is None or ou is None:
            fp_check[proto][seed] = {"status": "MISSING_FILE",
                                      "deberta_present": do is not None,
                                      "ours_present": ou is not None}
            proto_ok = False
            continue
        te_match = fp_str(do, "test_fingerprint") == fp_str(ou, "test_fingerprint")
        tr_match = fp_str(do, "train_fingerprint") == fp_str(ou, "train_fingerprint")
        fp_check[proto][seed] = {
            "deberta_test_fp": fp_str(do, "test_fingerprint"),
            "ours_test_fp": fp_str(ou, "test_fingerprint"),
            "test_fingerprint_match": bool(te_match),
            "deberta_train_fp": fp_str(do, "train_fingerprint"),
            "ours_train_fp": fp_str(ou, "train_fingerprint"),
            "train_fingerprint_match": bool(tr_match),
        }
        print(f"  {proto} seed={seed}: test_fp_match={te_match} "
              f"({fp_str(do,'test_fingerprint')} vs {fp_str(ou,'test_fingerprint')})  "
              f"train_fp_match={tr_match} ({fp_str(do,'train_fingerprint')} vs {fp_str(ou,'train_fingerprint')})")
        if not te_match:
            proto_ok = False
    if proto_ok:
        usable_protocols.append(proto)
    else:
        print(f"  *** {proto}: STOPPING comparison on this protocol (fingerprint mismatch or missing file) ***")

with open(str(OUT / "fingerprint_check.json"), "w") as f:
    json.dump(fp_check, f, indent=2)
print(f"\nUsable protocols (test_fingerprint matched, all seeds present): {usable_protocols}\n")


# ─────────────────────────────────────────────────────────────────────────────
# ITEM A -- per-seed table
# ─────────────────────────────────────────────────────────────────────────────
print("="*78); print("ITEM A: per-seed table"); print("="*78)
item_a = {}
for proto in usable_protocols:
    item_a[proto] = {}
    for method in ("deberta", "ours"):
        item_a[proto][method] = {}
        for seed in SEEDS:
            d = load_npz(method, proto, seed)
            y, s = d["y"].astype(int), d["score"].astype(float)
            thr1, thr5 = float(d["thr1"]), float(d["thr5"])
            auroc = float(roc_auc_score(y, s))
            auprc = float(np.nan) if len(np.unique(y)) < 2 else float(average_precision_score(y, s))
            r1 = apply_threshold(s, y, thr1)
            r5 = apply_threshold(s, y, thr5)
            clean_scores = np.sort(s[y == 0])
            # percentile rank of thr1 within the TEST clean-score distribution (diagnostic only)
            pct_rank_thr1 = float(np.searchsorted(clean_scores, thr1) / max(len(clean_scores), 1)) if len(clean_scores) else float("nan")
            item_a[proto][method][seed] = dict(
                auroc=auroc, auprc=auprc,
                thr1=thr1, thr5=thr5,
                recall_at_thr1=r1["recall"], realised_fpr_at_thr1=r1["realised_fpr"],
                fpr_wilson_ci_at_thr1=list(wilson_ci(r1["fp"], r1["n_clean"])),
                recall_at_thr5=r5["recall"], realised_fpr_at_thr5=r5["realised_fpr"],
                fpr_wilson_ci_at_thr5=list(wilson_ci(r5["fp"], r5["n_clean"])),
                n=int(len(y)), n_pos=int(y.sum()), n_clean=int((y == 0).sum()),
                thr1_percentile_in_test_clean_scores=pct_rank_thr1,
            )
            print(f"  {proto:16s} {method:7s} seed={seed} AUROC={auroc:.3f} "
                  f"recall@thr1={r1['recall']:.3f} realised_fpr@thr1={r1['realised_fpr']:.3f} "
                  f"[{wilson_ci(r1['fp'],r1['n_clean'])[0]:.3f},{wilson_ci(r1['fp'],r1['n_clean'])[1]:.3f}] "
                  f"thr1_pct_in_test_clean={pct_rank_thr1:.3f}")

with open(str(OUT / "item_A_per_seed.json"), "w") as f:
    json.dump(item_a, f, indent=2, default=float)

# InjecAgent seed-variance explanation (DeBERTa recall@thr1 swings)
injec_note = []
if "LOBO_InjecAgent" in item_a:
    injec_note.append("DeBERTa recall@thr1 on LOBO_InjecAgent by seed (DEPLOYABLE; thr1 is train-derived, varies by seed "
                        "because DATA_SEED_MODE='by_seed' changes the augmented training documents):")
    for seed in SEEDS:
        v = item_a["LOBO_InjecAgent"]["deberta"][seed]
        injec_note.append(f"  seed={seed}: thr1={v['thr1']:.3f}  recall={v['recall_at_thr1']:.3f}  "
                           f"realised_fpr={v['realised_fpr_at_thr1']:.3f}  "
                           f"thr1 sits at the {v['thr1_percentile_in_test_clean_scores']:.1%} percentile of test clean scores "
                           f"(0.0%=lowest clean score, close to 100%=only the highest clean scores exceed it)")
    injec_note.append("Interpretation: thr1 is fit on each seed's own OOF training scores, not on test data. "
                       "When a seed's training distribction happens to produce a slightly higher/lower OOF clean-score "
                       "quantile, the resulting thr1, applied to the FIXED InjecAgent test set, can land in a very "
                       "different part of the test score distribution -- from catching almost nothing (recall near 0) "
                       "to catching most positives -- because DeBERTa's test score distribution for this protocol is "
                       "not smooth/well-separated at the 1%-FPR operating point. This is a property of the deployable "
                       "(train-derived threshold) evaluation, not a bug: it is exactly the risk that oracle-threshold "
                       "reporting hides.")
with open(str(OUT / "injecagent_seed_variance_note.txt"), "w") as f:
    f.write("\n".join(injec_note))
print("\n".join(injec_note))


# ─────────────────────────────────────────────────────────────────────────────
# ITEM B -- Matched-FPR ORACLE comparison
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*78); print("ITEM B: matched-FPR ORACLE comparison"); print("="*78)
item_b = {}
for proto in usable_protocols:
    item_b[proto] = {}
    for method in ("deberta", "ours"):
        r1s, r5s = [], []
        for seed in SEEDS:
            d = load_npz(method, proto, seed)
            y, s = d["y"].astype(int), d["score"].astype(float)
            r1s.append(oracle_tpr_at_fpr(y, s, 0.01))
            r5s.append(oracle_tpr_at_fpr(y, s, 0.05))
        item_b[proto][method] = dict(
            recall_oracle_fpr1_mean=float(np.mean(r1s)), recall_oracle_fpr1_sd=float(np.std(r1s)),
            recall_oracle_fpr1_per_seed=[float(x) for x in r1s],
            recall_oracle_fpr5_mean=float(np.mean(r5s)), recall_oracle_fpr5_sd=float(np.std(r5s)),
            recall_oracle_fpr5_per_seed=[float(x) for x in r5s],
        )
    print(f"  {proto:16s} ORACLE recall@1%FPR: deberta={item_b[proto]['deberta']['recall_oracle_fpr1_mean']:.3f}"
          f"±{item_b[proto]['deberta']['recall_oracle_fpr1_sd']:.3f}  "
          f"ours={item_b[proto]['ours']['recall_oracle_fpr1_mean']:.3f}"
          f"±{item_b[proto]['ours']['recall_oracle_fpr1_sd']:.3f}  |  "
          f"@5%FPR: deberta={item_b[proto]['deberta']['recall_oracle_fpr5_mean']:.3f}"
          f"±{item_b[proto]['deberta']['recall_oracle_fpr5_sd']:.3f}  "
          f"ours={item_b[proto]['ours']['recall_oracle_fpr5_mean']:.3f}"
          f"±{item_b[proto]['ours']['recall_oracle_fpr5_sd']:.3f}")
with open(str(OUT / "item_B_oracle_matched_fpr.json"), "w") as f:
    json.dump(item_b, f, indent=2, default=float)


# ─────────────────────────────────────────────────────────────────────────────
# ITEM C -- DEPLOYABLE comparison (train-derived threshold)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*78); print("ITEM C: DEPLOYABLE comparison (train-derived threshold)"); print("="*78)
item_c = {}
for proto in usable_protocols:
    item_c[proto] = {}
    for method in ("deberta", "ours"):
        recalls1, fprs1, recalls5, fprs5 = [], [], [], []
        for seed in SEEDS:
            v = item_a[proto][method][seed]
            recalls1.append(v["recall_at_thr1"]); fprs1.append(v["realised_fpr_at_thr1"])
            recalls5.append(v["recall_at_thr5"]); fprs5.append(v["realised_fpr_at_thr5"])
        item_c[proto][method] = dict(
            target_fpr_1=0.01, recall_mean_at_thr1=float(np.mean(recalls1)), recall_sd_at_thr1=float(np.std(recalls1)),
            realised_fpr_mean_at_thr1=float(np.mean(fprs1)), realised_fpr_sd_at_thr1=float(np.std(fprs1)),
            target_fpr_5=0.05, recall_mean_at_thr5=float(np.mean(recalls5)), recall_sd_at_thr5=float(np.std(recalls5)),
            realised_fpr_mean_at_thr5=float(np.mean(fprs5)), realised_fpr_sd_at_thr5=float(np.std(fprs5)),
        )
    print(f"  {proto:16s} target_fpr=1%: deberta recall={item_c[proto]['deberta']['recall_mean_at_thr1']:.3f}"
          f"±{item_c[proto]['deberta']['recall_sd_at_thr1']:.3f} realised_fpr={item_c[proto]['deberta']['realised_fpr_mean_at_thr1']:.3f}"
          f"±{item_c[proto]['deberta']['realised_fpr_sd_at_thr1']:.3f}  |  "
          f"ours recall={item_c[proto]['ours']['recall_mean_at_thr1']:.3f}±{item_c[proto]['ours']['recall_sd_at_thr1']:.3f} "
          f"realised_fpr={item_c[proto]['ours']['realised_fpr_mean_at_thr1']:.3f}±{item_c[proto]['ours']['realised_fpr_sd_at_thr1']:.3f}")
with open(str(OUT / "item_C_deployable.json"), "w") as f:
    json.dump(item_c, f, indent=2, default=float)


# ─────────────────────────────────────────────────────────────────────────────
# ITEM D -- paired grouped bootstrap (pooled over seeds by averaging per-document score)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*78); print("ITEM D: paired grouped bootstrap (1000 resamples)"); print("="*78)
item_d = {}
rng = np.random.default_rng(0)
for proto in usable_protocols:
    # Test rows are the SAME test documents in the SAME order for every seed (test construction does
    # not depend on seed; verified: group and y arrays are identical across seeds for both methods).
    # "Pooled over seeds" = average each row's score across the 3 seeds, row-for-row (NOT collapsed by
    # group id: a group can contain both a clean row and one-or-more poisoned rows of the SAME source
    # document, e.g. LOBO_BIPIA has 800 rows over only 200 groups, so group id alone is not a unique
    # per-example key and must not be used to deduplicate rows).
    pooled = {}
    ref_group, ref_y = None, None
    ok = True
    for method in ("deberta", "ours"):
        scores_by_seed = []
        for seed in SEEDS:
            d = load_npz(method, proto, seed)
            g = d["group"]; y = d["y"].astype(int); s = d["score"].astype(float)
            if ref_group is None:
                ref_group, ref_y = g, y
            elif not (np.array_equal(g, ref_group) and np.array_equal(y, ref_y)):
                ok = False
            scores_by_seed.append(s)
        pooled[method] = np.mean(np.vstack(scores_by_seed), axis=0)
    if not ok:
        item_d[proto] = {"status": "ROW_ORDER_OR_LABEL_MISMATCH_ACROSS_SEEDS_OR_METHODS"}
        print(f"  {proto}: row order/label mismatch across seeds/methods -- skipping bootstrap for this protocol")
        continue

    groups = ref_group; y = ref_y
    s_d = pooled["deberta"]; s_o = pooled["ours"]
    ug = np.unique(groups)
    idx_by_group = {g: np.where(groups == g)[0] for g in ug}

    auroc_d_point = roc_auc_score(y, s_d); auroc_o_point = roc_auc_score(y, s_o)
    rec5_d_point = oracle_tpr_at_fpr(y, s_d, 0.05); rec5_o_point = oracle_tpr_at_fpr(y, s_o, 0.05)

    diffs_auroc, diffs_rec5 = [], []
    for _ in range(N_BOOT):
        sampled_groups = rng.choice(ug, len(ug), replace=True)
        sel = np.concatenate([idx_by_group[g] for g in sampled_groups])
        yb = y[sel]
        if len(np.unique(yb)) < 2:
            continue
        sdb = s_d[sel]; sob = s_o[sel]
        diffs_auroc.append(roc_auc_score(yb, sdb) - roc_auc_score(yb, sob))
        diffs_rec5.append(oracle_tpr_at_fpr(yb, sdb, 0.05) - oracle_tpr_at_fpr(yb, sob, 0.05))

    ci_auroc = [float(np.percentile(diffs_auroc, 2.5)), float(np.percentile(diffs_auroc, 97.5))]
    ci_rec5 = [float(np.percentile(diffs_rec5, 2.5)), float(np.percentile(diffs_rec5, 97.5))]
    excludes_zero_auroc = ci_auroc[0] > 0 or ci_auroc[1] < 0
    excludes_zero_rec5 = ci_rec5[0] > 0 or ci_rec5[1] < 0

    item_d[proto] = dict(
        n_docs_pooled=int(len(ug)), n_boot=N_BOOT,
        auroc_deberta_minus_ours_point=float(auroc_d_point - auroc_o_point),
        auroc_deberta_minus_ours_ci95=ci_auroc,
        auroc_ci_excludes_zero=bool(excludes_zero_auroc),
        recall_oracle_fpr5_deberta_minus_ours_point=float(rec5_d_point - rec5_o_point),
        recall_oracle_fpr5_deberta_minus_ours_ci95=ci_rec5,
        recall_ci_excludes_zero=bool(excludes_zero_rec5),
        auroc_deberta_point=float(auroc_d_point), auroc_ours_point=float(auroc_o_point),
        recall_oracle_fpr5_deberta_point=float(rec5_d_point), recall_oracle_fpr5_ours_point=float(rec5_o_point),
    )
    verdict_auroc = "no clear difference" if not excludes_zero_auroc else (
        "DeBERTa higher" if ci_auroc[0] > 0 else "ours higher")
    verdict_rec5 = "no clear difference" if not excludes_zero_rec5 else (
        "DeBERTa higher" if ci_rec5[0] > 0 else "ours higher")
    print(f"  {proto:16s} AUROC diff (deberta-ours)={auroc_d_point-auroc_o_point:+.4f} "
          f"95%CI=[{ci_auroc[0]:+.4f},{ci_auroc[1]:+.4f}] -> {verdict_auroc}")
    print(f"  {'':16s} oracle recall@5%FPR diff (deberta-ours)={rec5_d_point-rec5_o_point:+.4f} "
          f"95%CI=[{ci_rec5[0]:+.4f},{ci_rec5[1]:+.4f}] -> {verdict_rec5}")

with open(str(OUT / "item_D_paired_bootstrap.json"), "w") as f:
    json.dump(item_d, f, indent=2, default=float)


# ─────────────────────────────────────────────────────────────────────────────
# ITEM E -- latency
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*78); print("ITEM E: latency"); print("="*78)
item_e = {"notes": []}
wp2_lat_path = RESULTS / "wp2" / "latency.json"
old_wp2 = {}
if wp2_lat_path.exists():
    old_wp2 = json.load(open(str(wp2_lat_path)))
item_e["wp2_latency_json_raw"] = old_wp2
item_e["notes"].append(
    "results/wp2/latency.json has NO machine/thread-count/measurement-protocol metadata recorded alongside the "
    "numbers (checked: the file contains only method->protocol->ms values). It cannot be confirmed comparable to "
    "the DeBERTa notebook's cpu_single_thread_ms_per_doc (which explicitly pins torch.set_num_threads(1) and times "
    "one document at a time on CPU). Treat wp2/latency.json's 'A_v2_ours' numbers as NOT VERIFIED COMPARABLE.")
item_e["notes"].append(
    "For a directly comparable number, this comparison re-measured our detector's single-thread CPU latency with "
    "the same protocol as the notebook (OMP/MKL/OPENBLAS_NUM_THREADS=1, time.perf_counter() around one-document-"
    "at-a-time scoring, n=30 test documents, seed 0 only) in build_ours_v3fair.py, on the same physical machine "
    "(same user profile / OneDrive path) as the DeBERTa notebook was run on, though in a different Python "
    "environment (system Python 3.11 here vs. the conda CUDA env for the notebook).")

our_runs_dir = V3 / "runs_ours_fair"
db_runs_dir = V3 / "runs"
latency_table = {}
for proto in usable_protocols:
    row = {}
    db_run = db_runs_dir / f"{proto}_seed0.json"
    ou_run = our_runs_dir / f"{proto}_seed0.json"
    if db_run.exists():
        dj = json.load(open(str(db_run)))
        row["deberta_cpu_single_thread_ms_per_doc"] = dj.get("cpu_single_thread_ms_per_doc")
        row["deberta_gpu_batched_ms_per_doc"] = dj.get("gpu_batched_ms_per_doc")
    if ou_run.exists():
        oj = json.load(open(str(ou_run)))
        row["ours_cpu_single_thread_ms_per_doc"] = oj.get("cpu_single_thread_ms_per_doc")
        row["ours_cpu_batched_ms_per_doc"] = oj.get("cpu_batched_ms_per_doc")
    row["ours_wp2_latency_json_ms_per_doc_NOT_VERIFIED_COMPARABLE"] = old_wp2.get("A_v2_ours", {}).get(
        {"LOBO_BIPIA": "BIPIA", "LOBO_InjecAgent": "InjecAgent", "LOBO_AgentDojo": "AgentDojo", "R2": "R2_BIPIA_test"}.get(proto))
    latency_table[proto] = row
    print(f"  {proto:16s} " + "  ".join(f"{k}={v}" for k, v in row.items()))
item_e["per_protocol"] = latency_table
with open(str(OUT / "item_E_latency.json"), "w") as f:
    json.dump(item_e, f, indent=2, default=float)

print("\nDone. All item_*.json and fingerprint_check.json written to results/v3/compare/.")
