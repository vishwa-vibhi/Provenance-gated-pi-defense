"""
build_ours_v3fair.py -- regenerate our detector's per-document scores using EXACTLY the same
data-construction protocol (by-seed data seeding, train/test fingerprints) as
deberta_local_rtx4060.ipynb, so the two systems can be compared on identical splits.

Why a new script instead of reusing results/v3/scores/ours_*.npz (produced by run_v3.py, Item 5):
  Those files call eval_lobo2.fold_data(held, aug) with NO seed argument, so cap_groups() and
  make_aug() always use their default seed=0 regardless of the outer "seed" loop variable.
  Empirically: ours_LOBO_BIPIA_seed0.npz and ours_LOBO_BIPIA_seed1.npz have byte-identical
  'score' and 'group' arrays (verified before writing this script) -- the data and the (deterministic,
  not randomised) detector never change across those "seeds". They also carry no
  train_fingerprint/test_fingerprint fields. They are therefore not usable for this fair comparison
  and are NOT overwritten (task says do not change existing result files); this script writes
  differently-named files (ours_fair_*) alongside them.

Data construction below is copied from deberta_local_rtx4060.ipynb cell 3 (get_data, fingerprint),
adapted to call eval_lobo2.py's cap_groups/make_aug (same signatures, same bodies, verified by reading
both files side by side). DATA_SEED_MODE is hard-coded to 'by_seed' to match the notebook's actual run
(RUN_MODE='full', DATA_SEED_MODE='by_seed', see results/v3_deberta/runs/*.json: data_seed_mode='by_seed').
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys, json, time, random, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RESULTS
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from metrics_v3 import fit_threshold, apply_threshold, grouped_bootstrap, wilson_ci
from detector import WindowInjectionDetector
from eval_lobo2 import B_tr, B_te, I_ood, I_pt, A_all, cap_groups, make_aug, PAYLOADS

PROTOCOLS = ["LOBO_BIPIA", "LOBO_InjecAgent", "LOBO_AgentDojo", "R2"]
SEEDS = [0, 1, 2]
AUG_N = 400
DATA_SEED_MODE = "by_seed"

OUT = RESULTS / "v3"
SCORES = OUT / "scores"
RUNS = OUT / "runs_ours_fair"
SCORES.mkdir(parents=True, exist_ok=True)
RUNS.mkdir(parents=True, exist_ok=True)


def get_data(key, seed):
    """Exact mirror of deberta_local_rtx4060.ipynb cell 3 :: get_data(key, seed)."""
    ds = seed if DATA_SEED_MODE == "by_seed" else 0
    if key.startswith("LOBO_"):
        held = key[5:]
        if held == "BIPIA":
            train = cap_groups(I_pt, 500, ds) + A_all
            test = B_te
        elif held == "InjecAgent":
            train = B_tr + A_all
            test = I_ood
        elif held == "AgentDojo":
            train = B_tr + cap_groups(I_ood, 500, ds)
            test = A_all
        else:
            raise ValueError(key)
        hosts = [r for r in train if r["label"] == 0]
        train = train + make_aug(hosts, AUG_N, ds)
    elif key == "R2":
        base = B_tr + cap_groups(I_pt, 500, ds) + A_all
        train = base + make_aug([r for r in base if r["label"] == 0], AUG_N, ds, pool=PAYLOADS[0::2])
        test = B_te
    else:
        raise ValueError(key)
    return train, test


def fingerprint(rows):
    """Exact copy of deberta_local_rtx4060.ipynb cell 3 :: fingerprint(rows)."""
    h = hashlib.sha1(json.dumps(sorted((r["group"], r["label"],
        hashlib.md5(r["text"].encode("utf-8")).hexdigest()) for r in rows)).encode())
    return h.hexdigest()[:16]


def mk():
    return WindowInjectionDetector(W=8, stride=4, feats=("word", "char", "delex", "style"))


def oof_scores(rows, k=3):
    g = np.array([r["group"] for r in rows])
    o = np.zeros(len(rows))
    for a, b in GroupKFold(k).split(rows, groups=g):
        o[b] = mk().fit([rows[i] for i in a]).score_rows([rows[i] for i in b])
    return o


def cpu_single_thread_latency(det, rows, n_docs=30):
    """Single-document scoring, timed one doc at a time -- same protocol as the notebook's cpu_latency()."""
    sample = rows[:n_docs]
    t0 = time.perf_counter()
    for r in sample:
        det.score_rows([r])
    return (time.perf_counter() - t0) / len(sample) * 1000.0


def run_fold(key, seed, measure_cpu):
    t_start = time.time()
    train, test = get_data(key, seed)
    fp_tr, fp_te = fingerprint(train), fingerprint(test)
    y_train = np.array([r["label"] for r in train])

    random.seed(seed); np.random.seed(seed)
    o = oof_scores(train)
    thr1 = fit_threshold(o, y_train, 0.01)
    thr5 = fit_threshold(o, y_train, 0.05)

    det = mk().fit(train)
    t0 = time.perf_counter()
    s_test = det.score_rows(test)
    gpu_na_lat = (time.perf_counter() - t0) / len(test) * 1000.0  # CPU batched ms/doc (not GPU; detector has no GPU path)
    cpu_lat = cpu_single_thread_latency(det, test) if measure_cpu else None

    y_test = np.array([r["label"] for r in test])
    g_test = np.array([r["group"] for r in test])
    d_test = np.array([r.get("domain", "") for r in test])
    a_test = np.array([r.get("attack_cat") or "" for r in test])
    doc_ids = np.array([str(r["group"]) for r in test])

    fname = SCORES / f"ours_fair_{key}_seed{seed}.npz"
    np.savez(str(fname), y=y_test, score=s_test, group=g_test, doc_id=doc_ids,
             domain=d_test, attack_cat=a_test, thr1=np.array(thr1), thr5=np.array(thr5),
             train_fingerprint=np.array(fp_tr), test_fingerprint=np.array(fp_te))

    auroc = roc_auc_score(y_test, s_test)
    auprc = average_precision_score(y_test, s_test)
    r1 = apply_threshold(s_test, y_test, thr1)
    r5 = apply_threshold(s_test, y_test, thr5)
    ci = grouped_bootstrap(y_test, s_test, g_test, thr1, n=500, keys=("auroc", "recall", "realised_fpr"))

    res = dict(protocol=key, seed=seed, detector="WindowInjectionDetector(W=8,stride=4,feats=word+char+delex+style)",
                data_seed_mode=DATA_SEED_MODE, train_fingerprint=fp_tr, test_fingerprint=fp_te,
                auroc=float(auroc), auroc_ci=ci.get("auroc"), auprc=float(auprc),
                prevalence=float(y_test.mean()), thr1=float(thr1), thr5=float(thr5),
                at_thr1=r1, at_thr5=r5, recall_thr1_ci=ci.get("recall"),
                fpr_thr1_ci=wilson_ci(r1["fp"], r1["n_clean"]),
                n=int(len(y_test)), n_pos=int(y_test.sum()), n_clean=int((y_test == 0).sum()),
                cpu_batched_ms_per_doc=gpu_na_lat, cpu_single_thread_ms_per_doc=cpu_lat,
                fold_total_s=time.time() - t_start)
    with open(str(RUNS / f"{key}_seed{seed}.json"), "w") as f:
        json.dump(res, f, indent=2, default=float)
    print(f"  {key} seed={seed} AUROC={auroc:.3f} recall@t1={r1['recall']:.3f} "
          f"realised_fpr={r1['realised_fpr']:.3f} fp_tr={fp_tr} fp_te={fp_te} "
          f"cpu_ms/doc={cpu_lat} ({time.time()-t_start:.0f}s)", flush=True)
    return res


if __name__ == "__main__":
    print(f"DATA_SEED_MODE={DATA_SEED_MODE}  seeds={SEEDS}  protocols={PROTOCOLS}")
    all_res = {}
    for key in PROTOCOLS:
        all_res[key] = {}
        for seed in SEEDS:
            run_json = RUNS / f"{key}_seed{seed}.json"
            npz_file = SCORES / f"ours_fair_{key}_seed{seed}.npz"
            if run_json.exists() and npz_file.exists():
                print(f"  {key} seed={seed}: already done, loading {run_json}")
                all_res[key][seed] = json.load(open(str(run_json)))
                continue
            all_res[key][seed] = run_fold(key, seed, measure_cpu=(seed == SEEDS[0]))
    with open(str(OUT / "ours_fair_baselines.json"), "w") as f:
        json.dump(all_res, f, indent=2, default=float)
    print("Saved results/v3/ours_fair_baselines.json")
