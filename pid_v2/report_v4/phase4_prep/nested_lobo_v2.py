"""
nested_lobo_v2.py -- Phase 4, corrected design (supersedes nested_lobo.py, which the user explicitly
said NOT to run: its inner-GroupKFold-within-one-protocol's-own-training-data selection was rejected in
favour of inner leave-one-benchmark-out, specified as follows):

For each outer held-out benchmark H in {BIPIA, InjecAgent, AgentDojo}, with the other two benchmarks A, B:
  1. Grid: window in {8, 12, 16} (stride = window/2), augmentation count in {0, 400, 1200}; feats fixed at
     ("word","char","delex","style") -- the same 4 features eval_lobo2.py's main W/aug sweep used (the
     grid the user specified has exactly 2 free dimensions: window and aug count; feats is not one of
     them, so it is held fixed rather than invented as a 3rd dimension). 3 windows x 3 aug = 9 configs.
     All 9 use only (W, stride, feats, aug) values/mechanisms the existing code already supports
     (`detector.WindowInjectionDetector(W=.., stride=.., feats=..)`, `eval_lobo2.make_aug(hosts, aug, seed)`).
  2. For each config: fit on A, score on B (AUROC_AB); fit on B, score on A (AUROC_BA). Config's inner
     score = mean(AUROC_AB, AUROC_BA). H is never touched by this step (no selection, threshold, or
     feature fitting ever sees H's data) -- see TRAIN_CHUNK/SCORE_CHUNK below for exactly what "A"/"B"
     mean in terms of this project's existing per-benchmark data chunks.
  3. Winner = config with the best inner score. Tie-break (stated BEFORE running, per the user's
     instruction): smaller window first, then fewer augmentations.
  4. Train on A+B (using THIS project's existing fold_data-equivalent by_seed construction, i.e. exactly
     `build_ours_v3fair.get_data`'s own train-set recipe, parameterised by the winning config instead of
     the hard-coded W8/aug400) with the winning config, evaluate ONCE on H, repeated for 3 seeds (seed
     only affects which augmented documents and which capped InjecAgent-pool rows are sampled into
     training -- H's own test set is always the same fixed rows, as in every other part of this project).
     Same train/test-fingerprint bookkeeping as `build_ours_v3fair.py`.
  5. Reports per outer fold: chosen config, nested AUROC/recall@thr1/realised-FPR@thr1 (mean+-sd over 3
     seeds), the ALREADY-EXISTING leaky "W8+aug400" numbers for that same protocol (read directly from
     `results/v3/ours_fair_baselines.json`, never re-run), the optimism gap with a grouped-bootstrap CI
     (same method as `compare_v3.py` Item D: pool each row's score across the 3 seeds by averaging,
     1000 group-resamples), and how often (0/1/2/3 of the 3 outer folds) the inner selection happened to
     land on W8+aug400 anyway.

Precise definition of "A"/"B" (per-benchmark standalone data, reusing only chunks eval_lobo2.py already
loads at import time -- no new data file is read):
  TRAIN role: BIPIA -> B_tr (1400 rows, full, unseeded);
              InjecAgent -> cap_groups(I_pt, 500, seed) (1000 rows; same 500-GROUP cap eval_lobo2.fold_data
                already applies whenever InjecAgent is used as training filler, kept here for the same
                runtime reason, not invented new);
              AgentDojo -> A_all (310 rows, full).
  SCORE role: BIPIA -> B_te (800 rows, the project's existing BIPIA test set);
              InjecAgent -> I_ood (4216 rows, the project's existing InjecAgent OOD test set);
              AgentDojo -> A_all (310 rows -- same chunk as the train role, but never fit-and-scored by
                the SAME model: in one direction AgentDojo's A_all is the train chunk for a model scored
                on the OTHER protocol, in the other direction a DIFFERENT model (fit on the other
                protocol) is scored on A_all -- no model ever sees A_all on both sides, so there is no
                leakage).
  Inner-selection seeding: done ONCE, seed=0 (deterministic), matching `lobo2_main.json`'s own
  single-seed design (eval_lobo2.fold_data has no seed parameter at all). Repeating inner selection for
  each of 3 seeds was considered and rejected: it would re-run all 54 selection fits 3x (+108 fits) to
  decide a question (which config generalises best across benchmarks) that is a methodological/
  architecture choice, not a statistic expected to vary meaningfully by the training-augmentation RNG
  seed -- only the FINAL per-H evaluation (step 4) is repeated across 3 seeds, which is where this
  project's by_seed convention already lives (see build_ours_v3fair.py).

Writes to results/v4/nested/ (new directory, new filenames only). Checkpointed (results/v4/nested/
nested_lobo_v2_checkpoint.json) so a partial run resumes. Reads only existing files.
"""
import os, sys, json, time, argparse, hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PID_V2 = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PID_V2)
from eval_lobo2 import B_tr, B_te, I_ood, I_pt, A_all, cap_groups, make_aug
from detector import WindowInjectionDetector
from metrics_v3 import fit_threshold, apply_threshold, grouped_bootstrap, wilson_ci
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

RESULTS = os.path.join(PID_V2, "results")
OUT = os.path.join(RESULTS, "v4", "nested")
SCORES_DIR = os.path.join(OUT, "scores")
RUNS_DIR = os.path.join(OUT, "runs")
os.makedirs(SCORES_DIR, exist_ok=True)
os.makedirs(RUNS_DIR, exist_ok=True)
CKPT_PATH = os.path.join(OUT, "nested_lobo_v2_checkpoint.json")

FEATS = ("word", "char", "delex", "style")
WINDOWS = [8, 12, 16]
AUGS = [0, 400, 1200]
GRID = [(W, W // 2, a) for W in WINDOWS for a in AUGS]  # 9 configs: (window, stride, aug)
BENCHMARKS = ["BIPIA", "InjecAgent", "AgentDojo"]

TRAIN_CHUNK = {"BIPIA": lambda seed: list(B_tr),
               "InjecAgent": lambda seed: cap_groups(I_pt, 500, seed),
               "AgentDojo": lambda seed: list(A_all)}
SCORE_CHUNK = {"BIPIA": B_te, "InjecAgent": I_ood, "AgentDojo": A_all}


def mk(W, stride):
    return WindowInjectionDetector(W=W, stride=stride, feats=FEATS)


def atomic_write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=float)
    for attempt in range(3):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 2:
                raise
            time.sleep(0.2)


def load_checkpoint():
    if os.path.exists(CKPT_PATH):
        with open(CKPT_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


def fingerprint(rows):
    """Exact copy of build_ours_v3fair.py::fingerprint."""
    h = hashlib.sha1(json.dumps(sorted((r["group"], r["label"],
        hashlib.md5(r["text"].encode("utf-8")).hexdigest()) for r in rows)).encode())
    return h.hexdigest()[:16]


def fit_score_auroc(train_rows, test_rows, W, stride):
    m = mk(W, stride).fit(train_rows)
    s = m.score_rows(test_rows)
    y = np.array([r["label"] for r in test_rows])
    return float(roc_auc_score(y, s))


def inner_select(outer, verbose=True):
    others = [b for b in BENCHMARKS if b != outer]
    A, B = others
    inner_score = {}
    for (W, stride, aug) in GRID:
        t0 = time.time()
        train_A = TRAIN_CHUNK[A](0)
        if aug:
            train_A = train_A + make_aug([r for r in train_A if r["label"] == 0], aug, 0)
        auroc_AB = fit_score_auroc(train_A, SCORE_CHUNK[B], W, stride)

        train_B = TRAIN_CHUNK[B](0)
        if aug:
            train_B = train_B + make_aug([r for r in train_B if r["label"] == 0], aug, 0)
        auroc_BA = fit_score_auroc(train_B, SCORE_CHUNK[A], W, stride)

        inner_score[(W, stride, aug)] = (auroc_AB + auroc_BA) / 2.0
        if verbose:
            print(f"    [{outer}] W={W:2d} stride={stride:2d} aug={aug:4d}  "
                  f"train({A})->score({B})={auroc_AB:.4f}  train({B})->score({A})={auroc_BA:.4f}  "
                  f"inner_mean={inner_score[(W,stride,aug)]:.4f}  ({time.time()-t0:.0f}s)", flush=True)
    # tie-break: smaller window, then fewer augmentations (stated before seeing results)
    best = max(inner_score, key=lambda c: (round(inner_score[c], 10), -c[0], -c[2]))
    return best, inner_score


def get_data_for_config(held, seed, aug):
    """Same recipe as build_ours_v3fair.get_data, aug parameterised instead of hard-coded 400."""
    ds = seed
    if held == "BIPIA":
        train = cap_groups(I_pt, 500, ds) + list(A_all)
        test = B_te
    elif held == "InjecAgent":
        train = list(B_tr) + list(A_all)
        test = I_ood
    elif held == "AgentDojo":
        train = list(B_tr) + cap_groups(I_ood, 500, ds)
        test = A_all
    else:
        raise ValueError(held)
    hosts = [r for r in train if r["label"] == 0]
    train = train + make_aug(hosts, aug, ds)
    return train, test


def final_eval(outer, W, stride, aug, seed):
    t0 = time.time()
    train, test = get_data_for_config(outer, seed, aug)
    fp_tr, fp_te = fingerprint(train), fingerprint(test)
    y_train = np.array([r["label"] for r in train])

    g = np.array([r["group"] for r in train])
    o = np.zeros(len(train))
    for a_idx, b_idx in GroupKFold(3).split(train, groups=g):
        o[b_idx] = mk(W, stride).fit([train[i] for i in a_idx]).score_rows([train[i] for i in b_idx])
    thr1 = fit_threshold(o, y_train, 0.01)

    det = mk(W, stride).fit(train)
    s_test = det.score_rows(test)
    y_test = np.array([r["label"] for r in test])
    g_test = np.array([r["group"] for r in test])

    auroc = float(roc_auc_score(y_test, s_test))
    r1 = apply_threshold(s_test, y_test, thr1)
    ci = grouped_bootstrap(y_test, s_test, g_test, thr1, n=500, keys=("auroc", "recall", "realised_fpr"))

    fname = os.path.join(SCORES_DIR, f"nested_LOBO_{outer}_seed{seed}.npz")
    np.savez(fname, y=y_test, score=s_test, group=g_test, thr1=np.array(thr1),
             train_fingerprint=np.array(fp_tr), test_fingerprint=np.array(fp_te))

    res = dict(protocol=outer, seed=seed, config=dict(W=W, stride=stride, aug=aug, feats=list(FEATS)),
               train_fingerprint=fp_tr, test_fingerprint=fp_te,
               auroc=auroc, auroc_ci=ci.get("auroc"),
               at_thr1=r1, recall_thr1_ci=ci.get("recall"),
               fpr_thr1_ci=wilson_ci(r1["fp"], r1["n_clean"]),
               n=int(len(y_test)), n_pos=int(y_test.sum()), n_clean=int((y_test == 0).sum()),
               fold_total_s=time.time() - t0)
    print(f"  [{outer}] seed={seed} FINAL auroc={auroc:.4f} recall@thr1={r1['recall']:.4f} "
          f"realised_fpr={r1['realised_fpr']:.4f} ({res['fold_total_s']:.0f}s)", flush=True)
    return res


def main():
    global GRID
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="1 outer protocol x first 2 grid configs, inner step only")
    ap.add_argument("--outer", nargs="+", default=BENCHMARKS, choices=BENCHMARKS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = ap.parse_args()
    ckpt = load_checkpoint()

    t_run0 = time.time()
    outers = args.outer
    if args.smoke:
        outers = outers[:1]
        print(f"SMOKE: outer={outers[0]!r}, first 2 of {len(GRID)} grid configs only (timing/correctness check)")
        GRID = GRID[:2]

    for outer in outers:
        key = f"inner__{outer}" if not args.smoke else f"inner__{outer}__smoke"
        if key in ckpt:
            print(f"[{outer}] inner selection already done (checkpoint) -- skipping")
            best, inner_score = tuple(ckpt[key]["best"]), {tuple(map(int, k.split(","))): v for k, v in ckpt[key]["inner_score"].items()}
        else:
            print(f"=== INNER SELECTION: outer={outer} ===", flush=True)
            best, inner_score = inner_select(outer)
            ckpt[key] = dict(best=list(best),
                              inner_score={",".join(map(str, k)): v for k, v in inner_score.items()})
            atomic_write_json(CKPT_PATH, ckpt)
        print(f"[{outer}] selected config: W={best[0]} stride={best[1]} aug={best[2]}", flush=True)

        if args.smoke:
            continue

        W, stride, aug = best
        for seed in args.seeds:
            fkey = f"final__{outer}__seed{seed}"
            if fkey in ckpt:
                print(f"[{outer}] seed={seed} final already done (checkpoint) -- skipping")
                continue
            r = final_eval(outer, W, stride, aug, seed)
            ckpt[fkey] = r
            atomic_write_json(CKPT_PATH, ckpt)
            with open(os.path.join(RUNS_DIR, f"LOBO_{outer}_seed{seed}.json"), "w", encoding="utf-8") as f:
                json.dump(r, f, indent=2, default=float)

    print(f"\nTotal elapsed: {time.time()-t_run0:.0f}s")
    if args.smoke:
        return

    # ─── build summary report (only for outer protocols with all 3 seeds done) ───
    ours_fair = json.load(open(os.path.join(RESULTS, "v3", "ours_fair_baselines.json"), encoding="utf-8"))
    rng = np.random.default_rng(0)
    rows = []
    for outer in BENCHMARKS:
        seed_results = [ckpt.get(f"final__{outer}__seed{s}") for s in (0, 1, 2)]
        if any(r is None for r in seed_results):
            continue
        best = tuple(ckpt[f"inner__{outer}"]["best"])
        aurocs = [r["auroc"] for r in seed_results]
        recalls = [r["at_thr1"]["recall"] for r in seed_results]
        fprs = [r["at_thr1"]["realised_fpr"] for r in seed_results]

        leaky = ours_fair[f"LOBO_{outer}"]
        leaky_aurocs = [leaky[str(s)]["auroc"] for s in (0, 1, 2)]
        leaky_recalls = [leaky[str(s)]["at_thr1"]["recall"] for s in (0, 1, 2)]
        leaky_fprs = [leaky[str(s)]["at_thr1"]["realised_fpr"] for s in (0, 1, 2)]

        # paired grouped bootstrap: nested vs leaky (ours_fair), pooled across seeds by averaging score
        scores_nested, scores_leaky = [], []
        ref_g, ref_y, ok = None, None, True
        for s in (0, 1, 2):
            dn = np.load(os.path.join(SCORES_DIR, f"nested_LOBO_{outer}_seed{s}.npz"), allow_pickle=True)
            dl = np.load(os.path.join(RESULTS, "v3", "scores", f"ours_fair_LOBO_{outer}_seed{s}.npz"), allow_pickle=True)
            if ref_g is None:
                ref_g, ref_y = dn["group"], dn["y"].astype(int)
            if not (np.array_equal(dn["group"], ref_g) and np.array_equal(dn["y"].astype(int), ref_y)
                    and np.array_equal(dl["group"], ref_g) and np.array_equal(dl["y"].astype(int), ref_y)):
                ok = False
            scores_nested.append(dn["score"].astype(float))
            scores_leaky.append(dl["score"].astype(float))
        gap_ci = None
        if ok:
            s_n = np.mean(np.vstack(scores_nested), axis=0)
            s_l = np.mean(np.vstack(scores_leaky), axis=0)
            ug = np.unique(ref_g)
            idx_by = {g: np.where(ref_g == g)[0] for g in ug}
            diffs = []
            for _ in range(1000):
                sg = rng.choice(ug, len(ug), replace=True)
                sel = np.concatenate([idx_by[g] for g in sg])
                yb = ref_y[sel]
                if len(np.unique(yb)) < 2:
                    continue
                diffs.append(roc_auc_score(yb, s_l[sel]) - roc_auc_score(yb, s_n[sel]))  # leaky - nested, matches optimism_gap_auroc's sign convention
            gap_ci = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]

        rows.append(dict(
            protocol=outer, selected_config=dict(W=best[0], stride=best[1], aug=best[2]),
            is_w8_aug400=(best[0] == 8 and best[2] == 400),
            nested_auroc_mean=float(np.mean(aurocs)), nested_auroc_sd=float(np.std(aurocs)),
            nested_recall_thr1_mean=float(np.mean(recalls)), nested_recall_thr1_sd=float(np.std(recalls)),
            nested_fpr_thr1_mean=float(np.mean(fprs)), nested_fpr_thr1_sd=float(np.std(fprs)),
            leaky_config="W8+aug400", leaky_auroc_mean=float(np.mean(leaky_aurocs)), leaky_auroc_sd=float(np.std(leaky_aurocs)),
            leaky_recall_thr1_mean=float(np.mean(leaky_recalls)), leaky_fpr_thr1_mean=float(np.mean(leaky_fprs)),
            optimism_gap_auroc=float(np.mean(leaky_aurocs) - np.mean(aurocs)),
            optimism_gap_auroc_ci95_pooled=gap_ci,
            row_match_ok_for_bootstrap=ok,
        ))

    n_w8aug400 = sum(1 for r in rows if r["is_w8_aug400"])
    out = dict(rows=rows, n_outer_folds_selected_w8_aug400=n_w8aug400, n_outer_folds_total=len(rows))
    atomic_write_json(os.path.join(OUT, "nested_lobo_v2_summary.json"), out)

    lines = ["| Protocol | Selected config | Nested AUROC (mean+-sd) | Leaky W8+aug400 AUROC (mean+-sd) | "
             "Optimism gap (leaky-nested) | Pooled 95% CI of gap |", "|---|---|---|---|---|---|"]
    for r in rows:
        c = r["selected_config"]
        ci_s = f"[{r['optimism_gap_auroc_ci95_pooled'][0]:+.4f},{r['optimism_gap_auroc_ci95_pooled'][1]:+.4f}]" if r["optimism_gap_auroc_ci95_pooled"] else "n/a"
        lines.append(f"| {r['protocol']} | W={c['W']},aug={c['aug']} | {r['nested_auroc_mean']:.4f}+-{r['nested_auroc_sd']:.4f} | "
                     f"{r['leaky_auroc_mean']:.4f}+-{r['leaky_auroc_sd']:.4f} | {r['optimism_gap_auroc']:+.4f} | {ci_s} |")
    lines.append(f"\nInner selection landed on W8+aug400 in {n_w8aug400}/{len(rows)} outer folds.")
    md = "\n".join(lines) + "\n"
    with open(os.path.join(OUT, "nested_lobo_v2_summary.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print("\n" + md)
    print(f"Wrote results/v4/nested/nested_lobo_v2_summary.{{json,md}}.")


if __name__ == "__main__":
    main()
