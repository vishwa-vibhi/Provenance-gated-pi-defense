"""
nested_lobo.py -- Phase 4: quantify the config-selection optimism flagged in
audit_v4/AUDIT_PUBLISHABILITY.md Section 5 / Section G item 7 ("Nested LOBO-within-LOBO config search to
quantify the config-selection optimism ... requires restructuring the LOBO loop to hold out a validation
fold from the final test fold"). No fuller written specification of this phase was found anywhere in the
repo (checked: CHANGELOG_v4.md, report_v3/, report_v4/, audit_v4/) -- this script is this assistant's own
construction of that one-paragraph description, stated explicitly so it can be checked/corrected.

THE PROBLEM THIS QUANTIFIES: `eval_lobo2.py`'s original sweep (`results/lobo2_main.json`) tried 8
(window size, augmentation count) configurations and reported LOBO AUROC on all 3 held-out protocols
(BIPIA, InjecAgent, AgentDojo) for each. "W8 + payload-aug 400" was then picked as the final config
*because* it looked good across exactly those 3 held-out AUROCs (`SUMMARY.md`'s own words: "selected
after seeing these leave-one-out results, so they are slightly optimistic"). That is model selection on
the test protocol being reported -- the held-out protocol's own test AUROC was part of what decided the
winning config.

THE FIX THIS SCRIPT IMPLEMENTS (nested LOBO): for each held-out protocol O in turn, select a config
WITHOUT ever looking at O's test set -- using only a further split of O's own TRAINING data (an inner
3-fold GroupKFold, exactly reusing `eval_lobo2.oof()`, which already computes out-of-fold scores
strictly within the training rows). Whichever config has the best inner-CV AUROC (computed from O's
training *labels*, not O's test set) is then refit on the FULL training set and scored, for the first
and only time, on O's real test set. This is the "nested, honest" AUROC for O. Comparing it to the
original, leaky "W8 + payload-aug 400" AUROC on O (read directly from the existing `lobo2_main.json`,
not re-run) quantifies exactly the optimism the audit flagged.

Candidate grid: the exact same 8 (non-ablation) configs that produced `lobo2_main.json`, copied verbatim
from `eval_lobo2.py`'s own `__main__` block (diffed against that file; not a different/narrower grid).
Everything else (fold_data, oof, make_aug, cap_groups, summarize, grouped_bootstrap) is imported from the
existing `eval_lobo2.py`/`metrics.py` directly, not reimplemented, so the inner CV uses the identical
leak-free-filler-pool data construction as the original sweep.

Single-seed (matches `lobo2_main.json`'s own setup, which was also a single deterministic run, not the
3-seed `ours_fair` design) -- this script re-examines the optimism in THAT existing published number, it
does not redo the whole evaluation as a new 3-seed fair benchmark.

Writes report_v4/phase4_prep/nested_lobo.{json,md} and a per-protocol checkpoint file so a partial run
can resume. Reads only existing files (results/lobo2_main.json, data/*). Never touches results/lobo2_main.json
or any other existing result file.
"""
import os, sys, json, time, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PID_V2 = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PID_V2)
from eval_lobo2 import fold_data, oof
from detector import WindowInjectionDetector
from metrics import summarize, grouped_bootstrap
from sklearn.metrics import roc_auc_score

RESULTS = os.path.join(PID_V2, "results")
OUT_DIR = HERE
CKPT_PATH = os.path.join(OUT_DIR, "nested_lobo_checkpoint.json")

# ─── the exact same 8-config grid that produced results/lobo2_main.json (copied from eval_lobo2.py's
#     __main__ block; NOT the ablation configs, which are a separate analysis) ───
F = ("word", "char", "delex", "style")
F8 = dict(W=8, stride=4, feats=F)
F6 = dict(W=6, stride=3, feats=F)
CFG = {
    "W16 (no aug)": (lambda: WindowInjectionDetector(feats=F), 0),
    "W16 + payload-aug 1200": (lambda: WindowInjectionDetector(feats=F), 1200),
    "W8 (no aug)": (lambda: WindowInjectionDetector(**F8), 0),
    "W8 + payload-aug 400": (lambda: WindowInjectionDetector(**F8), 400),
    "W8 + payload-aug 1200": (lambda: WindowInjectionDetector(**F8), 1200),
    "W6 + payload-aug 1200": (lambda: WindowInjectionDetector(**F6), 1200),
    "lexical-only + payload-aug 1200": (lambda: WindowInjectionDetector(feats=("word", "char", "style")), 1200),
    "delex+style + payload-aug 1200": (lambda: WindowInjectionDetector(feats=("delex", "style")), 1200),
}
LEAKY_WINNER = "W8 + payload-aug 400"
PROTOCOLS = ["BIPIA", "InjecAgent", "AgentDojo"]  # same 3 the original sweep used (R2 was never part of it)


def load_checkpoint():
    if os.path.exists(CKPT_PATH):
        with open(CKPT_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_checkpoint(ckpt):
    tmp = CKPT_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(ckpt, f, indent=2, default=float)
    for attempt in range(3):
        try:
            os.replace(tmp, CKPT_PATH)
            return
        except PermissionError:
            if attempt == 2:
                raise
            time.sleep(0.2)


def run_protocol(outer, cfg_subset, verbose=True):
    t_proto0 = time.time()
    inner_auroc = {}
    for cfg_name in cfg_subset:
        make, aug = CFG[cfg_name]
        t0 = time.time()
        train, _test = fold_data(outer, aug)
        o = oof(make, train)  # strictly in-training-data OOF scores, never touches the real test set
        y_train = np.array([r["label"] for r in train])
        auroc = float(roc_auc_score(y_train, o))
        inner_auroc[cfg_name] = auroc
        if verbose:
            print(f"    [{outer}] inner-CV {cfg_name:38s} auroc={auroc:.4f}  ({time.time()-t0:.0f}s)", flush=True)

    if len(cfg_subset) < len(CFG):
        return dict(partial=True, inner_auroc=inner_auroc)

    selected = max(inner_auroc, key=inner_auroc.get)
    make_sel, aug_sel = CFG[selected]
    train_sel, test_sel = fold_data(outer, aug_sel)
    m = make_sel().fit(train_sel)
    s = m.score_rows(test_sel)
    y = np.array([r["label"] for r in test_sel])
    g = [r["group"] for r in test_sel]
    final = summarize(y, s)
    ci = grouped_bootstrap(y, s, g, n=300, keys=("auroc",))
    result = dict(
        partial=False,
        inner_auroc=inner_auroc,
        nested_selected_config=selected,
        nested_selected_inner_auroc=inner_auroc[selected],
        nested_final_auroc=final["auroc"],
        nested_final_auroc_ci=list(ci.get("auroc", (float("nan"), float("nan")))),
        protocol_time_s=time.time() - t_proto0,
    )
    if verbose:
        print(f"  [{outer}] nested-selected config = {selected!r}  final test AUROC={final['auroc']:.4f} "
              f"[{result['nested_final_auroc_ci'][0]:.4f},{result['nested_final_auroc_ci'][1]:.4f}]  "
              f"({result['protocol_time_s']:.0f}s total)", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="1 protocol x 2 configs only, to validate correctness/timing")
    ap.add_argument("--protocols", nargs="+", default=PROTOCOLS, choices=PROTOCOLS)
    args = ap.parse_args()

    lobo_main = json.load(open(os.path.join(RESULTS, "lobo2_main.json"), encoding="utf-8"))
    ckpt = load_checkpoint()

    cfg_names = list(CFG)
    protocols = args.protocols
    if args.smoke:
        protocols = protocols[:1]
        cfg_names = cfg_names[:2]
        print(f"SMOKE: protocol={protocols[0]!r}, configs={cfg_names} (correctness/timing check only, "
              f"result is NOT a valid nested-selection outcome since not all 8 configs are compared)")

    t_run0 = time.time()
    for outer in protocols:
        key = outer if not args.smoke else f"{outer}__smoke"
        if key in ckpt and not ckpt[key].get("partial", True):
            print(f"[{outer}] already done (checkpoint) -- skipping")
            continue
        print(f"=== {outer} ===", flush=True)
        result = run_protocol(outer, cfg_names)
        ckpt[key] = result
        save_checkpoint(ckpt)

    if args.smoke:
        print(f"\nSMOKE done in {time.time()-t_run0:.0f}s. Per-config time above scales linearly with "
              f"#configs (x{len(CFG)}) and the full run covers {len(PROTOCOLS)} protocols.")
        return

    # Build final report only when all 3 protocols are fully done (not --smoke, not partial)
    rows = []
    for outer in PROTOCOLS:
        r = ckpt.get(outer)
        if r is None or r.get("partial", True):
            print(f"{outer}: not complete yet, skipping final report")
            continue
        leaky_entry = lobo_main[LEAKY_WINNER][outer]
        rows.append(dict(
            protocol=outer,
            leaky_config=LEAKY_WINNER, leaky_auroc=leaky_entry["auroc"], leaky_auroc_ci=leaky_entry["ci"],
            nested_selected_config=r["nested_selected_config"],
            nested_final_auroc=r["nested_final_auroc"], nested_final_auroc_ci=r["nested_final_auroc_ci"],
            optimism_gap=leaky_entry["auroc"] - r["nested_final_auroc"],
            inner_auroc_all_configs=r["inner_auroc"],
        ))

    with open(os.path.join(OUT_DIR, "nested_lobo.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, default=float)

    lines = ["| Protocol | Leaky-selection config | Leaky AUROC (95% CI) | Nested-selected config | "
             "Nested (honest) AUROC (95% CI) | Optimism gap |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['protocol']} | {r['leaky_config']} | {r['leaky_auroc']:.3f} "
                     f"[{r['leaky_auroc_ci'][0]:.3f},{r['leaky_auroc_ci'][1]:.3f}] | {r['nested_selected_config']} | "
                     f"{r['nested_final_auroc']:.3f} [{r['nested_final_auroc_ci'][0]:.3f},{r['nested_final_auroc_ci'][1]:.3f}] | "
                     f"{r['optimism_gap']:+.3f} |")
    md = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_DIR, "nested_lobo.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print("\n" + md)
    print(f"Total run time: {time.time()-t_run0:.0f}s. Wrote nested_lobo.{{json,md}}.")


if __name__ == "__main__":
    main()
