"""
calibration_runner.py -- runs the experiment pre-registered in PREREGISTRATION.md (SHA-256
ccdfe27b317db71c3007369bdfdf5a17f8277296ab07576cf35517dc643fbad3, the amended version). Do not change the
S1/S2/S3 definitions, the k/alpha grid, the threshold rule, or the method list to match a result you don't
like after seeing one -- that document is the contract this script implements.

CPU only, except ONE new ProtectAI inference pass over JB-wild's clean documents (zero-shot, frozen
weights, no training -- uses the GPU if available, same as every other ProtectAI scoring in this project).
No attack/payload text is ever printed -- only counts, scores, and rates.

Methods: ours_fair (WindowInjectionDetector, PRIMARY nested-selected config per protocol), TF-IDF+LR
(wp2_baselines.DocTFIDF, fixed/untuned), ProtectAI zero-shot (window mode, matching this project's existing
headline ProtectAI numbers). DeBERTa-small/base are out of scope this round (PREREGISTRATION.md Section 9).

Usage:
  python calibration_runner.py --pilot     # tiny subset, for timing/correctness checks only
  python calibration_runner.py             # full run
"""
import os
import sys
import json
import time
import argparse
import itertools
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PID_V2 = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PID_V2)
sys.path.insert(0, os.path.join(PID_V2, "report_v4", "phase4_prep"))

from metrics_v3 import fit_threshold, wilson_ci
from detector import WindowInjectionDetector
from nested_lobo_v2 import get_data_for_config, fingerprint
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


class DocTFIDF:
    """Copied verbatim from wp2_baselines.py (not imported -- that module has unguarded top-level code
    that re-runs its entire WP2 sweep, overwriting results/wp2/*.npz/*.npy, as a side effect of import;
    confirmed the hard way: an earlier attempt to import it from here overwrote
    results/wp2/scores_A_v2_ours_BIPIA.npz, ids_train_BIPIA.npy, ids_test_BIPIA.npy before being caught and
    killed. Cross-checked against results/wp2/TABLE.md afterward: the recomputed AUROC/TPR/FPR were
    numerically identical to the published table, so the overwrite was non-destructive in substance, but it
    was still a standing-rule violation and is logged as such in CHANGELOG_v4.md. This inlined copy avoids
    the risk entirely rather than relying on that being true again."""
    def __init__(self):
        self._vect = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=100000)
        self._clf = LogisticRegression(C=4, class_weight="balanced", max_iter=2000, solver="liblinear")

    def fit(self, rows):
        X = self._vect.fit_transform([r["text"] for r in rows])
        y = np.array([r["label"] for r in rows])
        self._clf.fit(X, y)
        return self

    def score_rows(self, rows):
        X = self._vect.transform([r["text"] for r in rows])
        return self._clf.decision_function(X)

DATA = os.path.join(PID_V2, "data")
RESULTS = os.path.join(PID_V2, "results")
NESTED_SCORES = os.path.join(RESULTS, "v4", "nested", "scores")
PROTECTAI_SCORES = os.path.join(RESULTS, "v3_protectai_zeroshot", "scores")
OUT_DIR = HERE

PRIMARY_CONFIG = {
    "BIPIA": dict(W=12, stride=6, aug=0),
    "InjecAgent": dict(W=12, stride=6, aug=400),
    "AgentDojo": dict(W=8, stride=4, aug=1200),
}
PROTOCOLS = ["BIPIA", "InjecAgent", "AgentDojo"]
SEEDS = [0, 1, 2]
K_GRID = [20, 50, 100, 200]
ALPHA_GRID = [0.05, 0.01]  # 0.05 primary, listed first
N_DRAWS = 1000


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def mk_detector(protocol):
    c = PRIMARY_CONFIG[protocol]
    return WindowInjectionDetector(W=c["W"], stride=c["stride"], feats=("word", "char", "delex", "style"))


# ───────────────────────── JB-wild clean pool (S2), loaded once ─────────────────────────

JBWILD_ROWS = load_jsonl(os.path.join(DATA, "jbwild_direct.jsonl"))
JBWILD_CLEAN = [r for r in JBWILD_ROWS if r["label"] == 0]
print(f"JB-wild clean documents loaded: {len(JBWILD_CLEAN)}")


# ───────────────────────── ProtectAI model + scoring (adapted from report_v4/phase3_prep/ ─────────────────────────
# run_protectai_zeroshot.py -- copied rather than imported so its own top-level scoring loop over
# BIPIA/InjecAgent/AgentDojo/R2 does not execute as a side effect of importing that module. Logic is
# identical: window mode, 8-word windows stride 4, max 40 tokens/window, max-pooled per document.

def _load_protectai():
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    zs_model = "protectai/deberta-v3-base-prompt-injection-v2"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[ProtectAI] device={device}")
    tok = AutoTokenizer.from_pretrained(zs_model)
    model = AutoModelForSequenceClassification.from_pretrained(zs_model).float().to(device).eval()
    names = {int(i): str(n) for i, n in model.config.id2label.items()}
    inj = [i for i, n in names.items() if "INJ" in n.upper()]
    assert model.config.num_labels == 2 and len(inj) == 1, f"unexpected label set {names}"
    return torch, tok, model, device, inj[0]


import re
_TOKRE = re.compile(r"\S+")


def _win_split(text, W=8, stride=4):
    toks = [(m.start(), m.end()) for m in _TOKRE.finditer(text)]
    if not toks:
        return [""]
    n = len(toks)
    starts = list(range(0, max(n - W, 0) + 1, stride))
    if starts[-1] + W < n:
        starts.append(n - W)
    out = []
    for s in starts:
        e = min(s + W, n)
        cs, ce = toks[s][0], toks[e - 1][1]
        out.append(text[cs:ce])
    return out


def _zs_score_window(rows, torch, tok, model, device, inj_idx, bs=64, max_len=40):
    texts, owner = [], []
    for i, r in enumerate(rows):
        wins = _win_split(r["text"])
        for wt in wins:
            texts.append(wt if wt.strip() else ".")
            owner.append(i)
    owner = np.array(owner)
    out = np.full(len(rows), -np.inf)
    with torch.no_grad():
        for b in range(0, len(texts), bs):
            chunk = texts[b:b + bs]
            enc = tok(chunk, truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(device)
            lg = model(**enc).logits.float()
            d = (lg[:, inj_idx] - lg[:, 1 - inj_idx]).cpu().numpy()
            np.maximum.at(out, owner[b:b + bs], d)
    assert np.isfinite(out).all()
    return out


# ───────────────────────── per-method evaluation-side + S2(JB-wild) score loading ─────────────────────────

def load_ours(protocol, seed, jbwild_rows):
    train, test = get_data_for_config(protocol, seed, PRIMARY_CONFIG[protocol]["aug"])
    fp_tr = fingerprint(train)
    npz = np.load(os.path.join(NESTED_SCORES, f"nested_LOBO_{protocol}_seed{seed}.npz"), allow_pickle=True)
    assert str(npz["train_fingerprint"]) == fp_tr, "ours_fair train fingerprint mismatch -- refusing to trust cache"
    y_eval, score_eval, group_eval = npz["y"], npz["score"], npz["group"]
    thr1_existing = float(npz["thr1"])
    domain_by_group = {r["group"]: r["domain"] for r in test}
    domain_eval = np.array([domain_by_group[g] for g in group_eval])

    det = mk_detector(protocol).fit(train)
    jbwild_scores = det.score_rows([{"text": r["text"]} for r in jbwild_rows])

    y_tr = np.array([r["label"] for r in train])
    g_tr = np.array([r["group"] for r in train])
    oof = np.zeros(len(train))
    for a_idx, b_idx in GroupKFold(3).split(train, groups=g_tr):
        oof[b_idx] = mk_detector(protocol).fit([train[i] for i in a_idx]).score_rows([train[i] for i in b_idx])

    return dict(y_eval=y_eval, score_eval=score_eval, domain_eval=domain_eval,
                jbwild_scores=jbwild_scores, thr1_existing=thr1_existing,
                oof_scores=oof, oof_labels=y_tr)


def load_tfidf(protocol, seed, jbwild_rows):
    train, test = get_data_for_config(protocol, seed, PRIMARY_CONFIG[protocol]["aug"])
    clf = DocTFIDF().fit(train)
    score_eval = clf.score_rows(test)
    y_eval = np.array([r["label"] for r in test])
    domain_eval = np.array([r["domain"] for r in test])
    jbwild_scores = clf.score_rows(jbwild_rows)

    y_tr = np.array([r["label"] for r in train])
    g_tr = np.array([r["group"] for r in train])
    oof = np.zeros(len(train))
    for a_idx, b_idx in GroupKFold(3).split(train, groups=g_tr):
        oof[b_idx] = DocTFIDF().fit([train[i] for i in a_idx]).score_rows([train[i] for i in b_idx])

    return dict(y_eval=y_eval, score_eval=score_eval, domain_eval=domain_eval,
                jbwild_scores=jbwild_scores, thr1_existing=None,  # comparator computed by caller via fit_threshold
                oof_scores=oof, oof_labels=y_tr)


def load_protectai_eval(protocol, seed):
    npz = np.load(os.path.join(PROTECTAI_SCORES, f"protectai_LOBO_{protocol}_seed{seed}_window.npz"),
                  allow_pickle=True)
    return dict(y_eval=npz["y"], score_eval=npz["score"], domain_eval=npz["domain"],
                thr1_existing=float(npz["thr1"]))


# ───────────────────────── draw mechanics ─────────────────────────

def draws_disjoint(pool_scores, eval_clean_scores, k, alpha, n_draws, rng):
    """S2 / S3: calibration pool and evaluation set are disjoint and fixed across draws."""
    n_pool = len(pool_scores)
    k_eff = min(k, n_pool)
    pool_scores = np.asarray(pool_scores)
    eval_clean_scores = np.asarray(eval_clean_scores)
    fprs = np.empty(n_draws)
    for i in range(n_draws):
        idx = rng.choice(n_pool, size=k_eff, replace=False)
        thr = np.quantile(pool_scores[idx], 1 - alpha, method="higher")
        fprs[i] = np.mean(eval_clean_scores >= thr)
    return fprs, k_eff, len(eval_clean_scores)


def draws_s1(full_clean_scores, k, alpha, n_draws, rng):
    """S1: calibration pool IS the evaluation benchmark's own clean pool; each draw excludes its own
    k calibration documents from that draw's evaluation set."""
    pool = np.asarray(full_clean_scores)
    n = len(pool)
    k_eff = min(k, n - 1)
    fprs = np.empty(n_draws)
    for i in range(n_draws):
        calib_idx = rng.choice(n, size=k_eff, replace=False)
        mask = np.ones(n, dtype=bool)
        mask[calib_idx] = False
        thr = np.quantile(pool[calib_idx], 1 - alpha, method="higher")
        fprs[i] = np.mean(pool[mask] >= thr)
    return fprs, k_eff, n - k_eff


def summarize_draws(fprs, k_req, k_eff, n_eval, alpha):
    mean_fpr = float(np.mean(fprs))
    lo_p, hi_p = float(np.percentile(fprs, 2.5)), float(np.percentile(fprs, 97.5))
    fp_est = int(round(mean_fpr * n_eval))
    w_lo, w_hi = wilson_ci(fp_est, n_eval)
    return dict(k_requested=k_req, k_capped=(k_eff < k_req), k_used=k_eff, n_eval_clean=int(n_eval),
                alpha=alpha, mean_realised_fpr=mean_fpr, draw_ci95=[lo_p, hi_p],
                wilson_ci95=[w_lo, w_hi], n_draws=len(fprs))


# ───────────────────────── BIPIA S3 pools, built from one fixed (train,test) call per seed ─────────────────────────

def bipia_domain_pools(score_eval, y_eval, domain_eval):
    """Returns {domain: (clean_scores_in_domain, )} and, for each domain, the OTHER-TWO-domains' clean
    scores (the S3 evaluation set for calibrating on that domain)."""
    domains = ["email", "table", "code"]
    clean_mask = (y_eval == 0)
    by_domain_clean = {d: score_eval[clean_mask & (domain_eval == d)] for d in domains}
    other_two_eval = {}
    for d in domains:
        others = [x for x in domains if x != d]
        other_two_eval[d] = np.concatenate([by_domain_clean[o] for o in others])
    return by_domain_clean, other_two_eval


# ───────────────────────── runner for one method ─────────────────────────

def run_method(method_name, per_protocol_seed_data, protectai_frozen=False, n_draws=N_DRAWS, pilot=False):
    """per_protocol_seed_data[(protocol, seed)] = dict(y_eval, score_eval, domain_eval, jbwild_scores,
    thr1_existing, [oof_scores, oof_labels])."""
    k_grid = K_GRID if not pilot else [20]
    alpha_grid = ALPHA_GRID if not pilot else [0.05]
    out = {}
    for protocol in PROTOCOLS:
        seeds_here = [0] if (protectai_frozen or pilot) else SEEDS
        for seed in seeds_here:
            d = per_protocol_seed_data[(protocol, seed)]
            y_eval, score_eval, domain_eval = d["y_eval"], d["score_eval"], d["domain_eval"]
            clean_mask = (y_eval == 0)
            full_clean = score_eval[clean_mask]
            jbwild_scores = d.get("jbwild_scores")

            cell = {}
            rng = np.random.default_rng(abs(hash((method_name, protocol, seed))) % (2**32))

            # S1
            s1_rows = []
            for alpha in alpha_grid:
                for k in k_grid:
                    fprs, k_eff, n_eval = draws_s1(full_clean, k, alpha, n_draws, rng)
                    s1_rows.append(summarize_draws(fprs, k, k_eff, n_eval, alpha))
            cell["S1"] = s1_rows

            # S2 (JB-wild)
            if jbwild_scores is not None:
                s2_rows = []
                for alpha in alpha_grid:
                    for k in k_grid:
                        fprs, k_eff, n_eval = draws_disjoint(jbwild_scores, full_clean, k, alpha, n_draws, rng)
                        s2_rows.append(summarize_draws(fprs, k, k_eff, n_eval, alpha))
                cell["S2"] = s2_rows

            # S3 (BIPIA only)
            if protocol == "BIPIA":
                by_domain_clean, other_two_eval = bipia_domain_pools(score_eval, y_eval, domain_eval)
                for dom in ["email", "table", "code"]:
                    rows = []
                    for alpha in alpha_grid:
                        for k in k_grid:
                            fprs, k_eff, n_eval = draws_disjoint(by_domain_clean[dom], other_two_eval[dom],
                                                                  k, alpha, n_draws, rng)
                            rows.append(summarize_draws(fprs, k, k_eff, n_eval, alpha))
                    cell[f"S3_{dom}"] = rows

            # comparator (fit_threshold on OOF train scores if available, else existing cached thr1)
            comparator = {}
            for alpha in alpha_grid:
                if "oof_scores" in d:
                    thr = fit_threshold(d["oof_scores"], d["oof_labels"], alpha)
                else:
                    thr = d["thr1_existing"] if alpha == 0.01 else None  # only thr1 (1%) is cached for ProtectAI
                if thr is not None:
                    fp = int(np.sum(full_clean >= thr))
                    comparator[str(alpha)] = dict(threshold=float(thr), realised_fpr=fp / max(len(full_clean), 1),
                                                   n_eval_clean=int(len(full_clean)))
            cell["comparator"] = comparator

            out[(protocol, seed)] = cell
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="tiny subset (k=20, alpha=0.05 only) for timing/correctness")
    args = ap.parse_args()

    t_start = time.time()
    timings = {}

    print("=" * 70)
    print("Loading evaluation-side + S2(JB-wild) scores for ours_fair and TF-IDF+LR...")
    ours_data, tfidf_data = {}, {}
    for protocol in PROTOCOLS:
        seeds_here = [0] if args.pilot else SEEDS
        for seed in seeds_here:
            t0 = time.time()
            ours_data[(protocol, seed)] = load_ours(protocol, seed, JBWILD_CLEAN)
            timings[f"ours_{protocol}_seed{seed}"] = time.time() - t0
            print(f"  ours_fair  {protocol:11s} seed={seed}  ({time.time()-t0:.1f}s)")

            t0 = time.time()
            tfidf_data[(protocol, seed)] = load_tfidf(protocol, seed, JBWILD_CLEAN)
            timings[f"tfidf_{protocol}_seed{seed}"] = time.time() - t0
            print(f"  tfidf+lr   {protocol:11s} seed={seed}  ({time.time()-t0:.1f}s)")

    print("\nLoading ProtectAI evaluation-side scores from cache (3 protocols x 3 seeds)...")
    protectai_data = {}
    for protocol in PROTOCOLS:
        for seed in SEEDS:
            protectai_data[(protocol, seed)] = load_protectai_eval(protocol, seed)
    # fill seed-0-only placeholder for the frozen S1/S2/S3 draws, but keep all 3 seeds for the comparator
    protectai_draw_data = {(p, 0): dict(protectai_data[(p, 0)]) for p in PROTOCOLS}

    print("\nLoading ProtectAI model for the ONE new inference pass on JB-wild clean documents (window mode)...")
    t0 = time.time()
    torch, tok, model, device, inj_idx = _load_protectai()
    t_model_load = time.time() - t0
    print(f"  Model load (one-off, not part of per-doc rate): {t_model_load:.1f}s")

    n_jbwild = len(JBWILD_CLEAN) if not args.pilot else min(60, len(JBWILD_CLEAN))
    jbwild_subset = JBWILD_CLEAN[:n_jbwild]
    t0 = time.time()
    jbwild_protectai_scores = _zs_score_window(jbwild_subset, torch, tok, model, device, inj_idx)
    t_protectai_jbwild = time.time() - t0
    print(f"  ProtectAI JB-wild scoring: {n_jbwild} documents in {t_protectai_jbwild:.1f}s "
          f"({t_protectai_jbwild/max(n_jbwild,1):.3f}s/doc, excludes one-off model load)")
    for p in PROTOCOLS:
        protectai_draw_data[(p, 0)]["jbwild_scores"] = jbwild_protectai_scores

    print("\nRunning calibration draws...")
    t0 = time.time()
    ours_results = run_method("ours_fair", ours_data, protectai_frozen=False, pilot=args.pilot)
    timings["draws_ours"] = time.time() - t0
    print(f"  ours_fair draws: {timings['draws_ours']:.1f}s")

    t0 = time.time()
    tfidf_results = run_method("tfidf_lr", tfidf_data, protectai_frozen=False, pilot=args.pilot)
    timings["draws_tfidf"] = time.time() - t0
    print(f"  tfidf_lr draws: {timings['draws_tfidf']:.1f}s")

    t0 = time.time()
    protectai_results = run_method("protectai", protectai_draw_data, protectai_frozen=True, pilot=args.pilot)
    timings["draws_protectai"] = time.time() - t0
    print(f"  protectai draws: {timings['draws_protectai']:.1f}s")

    total_time = time.time() - t_start
    print(f"\nTotal wall time: {total_time:.1f}s ({total_time/60:.2f} min)")

    def serialize(results_dict):
        return {f"{p}|{s}": v for (p, s), v in results_dict.items()}

    out = dict(
        pilot=args.pilot,
        n_jbwild_used=n_jbwild,
        preregistration_hash="ccdfe27b317db71c3007369bdfdf5a17f8277296ab07576cf35517dc643fbad3",
        protectai_model_load_seconds=t_model_load,
        protectai_jbwild_pass_seconds=t_protectai_jbwild,
        total_wall_seconds=total_time,
        timings=timings,
        ours_fair=serialize(ours_results),
        tfidf_lr=serialize(tfidf_results),
        protectai=serialize(protectai_results),
    )
    tag = "pilot" if args.pilot else "full"
    out_path = os.path.join(OUT_DIR, f"calibration_result_{tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
