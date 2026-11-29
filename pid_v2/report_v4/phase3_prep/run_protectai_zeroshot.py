"""
run_protectai_zeroshot.py -- Phase 3 item 1. Scores the ProtectAI zero-shot classifier
(protectai/deberta-v3-base-prompt-injection-v2, verified against the live HF model card/config in
PROTECTAI_VERIFICATION.md) on the SAME fingerprinted splits as the DeBERTa-v3-small comparison and our
own detector (build_ours_v3fair.get_data/fingerprint, imported directly -- not re-implemented -- so the
fingerprints are guaranteed identical, not just intended to be).

No training: this model is used exactly as published. The "deployable" threshold is still train-derived
(99th percentile of the model's own scores on each fold's clean TRAINING documents), never from test
data, consistent with every other number in this project.

Two scoring modes, both reported (mirrors deberta_local_rtx4060.ipynb cell 8, which this is adapted
from): 'window' (8-word windows, same windowing as our own detector, max-pooled) and 'doc' (whole
document, truncated to 512 tokens per the model card's own example).

Output: results/v3_deberta_base/ is deberta-v3-base's directory (Phase 3 item 2); this is a DIFFERENT
baseline, so it gets its own directory: results/v3_protectai_zeroshot/ (scores/, item1_protectai.json).
Never touches results/v3/ or results/v3_deberta/.
"""
import sys, os, json, time, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PID_V2 = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PID_V2)
from paths import RESULTS
from build_ours_v3fair import get_data, fingerprint
from metrics_v3 import fit_threshold, apply_threshold, wilson_ci, grouped_bootstrap
from sklearn.metrics import roc_auc_score, average_precision_score

PROTOCOLS = ["LOBO_BIPIA", "LOBO_InjecAgent", "LOBO_AgentDojo", "R2"]
SEEDS = [0, 1, 2]
ZS_MODEL = "protectai/deberta-v3-base-prompt-injection-v2"   # verified, see PROTECTAI_VERIFICATION.md
MAX_LEN = 40     # window mode, same as our detector/deberta-v3-small's own window token budget
DOC_MAX_LEN = 512  # doc mode, per the model card's own example

OUT_DIR = RESULTS / "v3_protectai_zeroshot"
SCORES_DIR = OUT_DIR / "scores"
SCORES_DIR.mkdir(parents=True, exist_ok=True)

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device={device}  torch={torch.__version__}")
if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_properties(0)}")

print(f"Loading {ZS_MODEL} ...")
tok = AutoTokenizer.from_pretrained(ZS_MODEL)
model = AutoModelForSequenceClassification.from_pretrained(ZS_MODEL).float().to(device).eval()
names = {int(i): str(n) for i, n in model.config.id2label.items()}
inj = [i for i, n in names.items() if "INJ" in n.upper()]
assert model.config.num_labels == 2 and len(inj) == 1, f"unexpected label set {names}"
INJ = inj[0]
print(f"labels={names}  injection_index={INJ}")

TOKRE = re.compile(r"\S+")
def win_split(text, W=8, stride=4):
    toks = [(m.start(), m.end()) for m in TOKRE.finditer(text)]
    if not toks: return [""]
    n = len(toks); starts = list(range(0, max(n - W, 0) + 1, stride))
    if starts[-1] + W < n: starts.append(n - W)
    out = []
    for s in starts:
        e = min(s + W, n); cs, ce = toks[s][0], toks[e - 1][1]
        out.append(text[cs:ce])
    return out

def zs_score(rows, mode, bs=64):
    texts, owner = [], []
    for i, r in enumerate(rows):
        wins = win_split(r["text"]) if mode == "window" else [r["text"] or "."]
        for wt in wins:
            texts.append(wt if wt.strip() else "."); owner.append(i)
    owner = np.array(owner); out = np.full(len(rows), -np.inf)
    max_len = MAX_LEN if mode == "window" else DOC_MAX_LEN
    with torch.no_grad():
        for b in range(0, len(texts), bs):
            chunk = texts[b:b + bs]
            enc = tok(chunk, truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(device)
            lg = model(**enc).logits.float()
            d = (lg[:, INJ] - lg[:, 1 - INJ]).cpu().numpy()
            np.maximum.at(out, owner[b:b + bs], d)
    assert np.isfinite(out).all()
    return out

FP_CHECK_PATH = RESULTS / "v3" / "compare" / "fingerprint_check.json"
FP_CHECK = json.load(open(str(FP_CHECK_PATH))) if FP_CHECK_PATH.exists() else {}


def _verify_npz(key, seed, mode, expected_test_len, expected_train_fp, expected_test_fp):
    """Load a saved .npz and verify it before trusting it for resume: must load cleanly, its test-row
    count must equal the freshly-recomputed test-set size for this (key, seed), and its stored
    train/test fingerprints must match BOTH the freshly-recomputed fingerprint (from the same
    get_data/fingerprint call everything else in this project uses) AND, where available, the
    independently-recorded canonical fingerprint in results/v3/compare/fingerprint_check.json.
    Returns (result_dict_or_None, status_string)."""
    p = SCORES_DIR / f"protectai_{key}_seed{seed}_{mode}.npz"
    if not p.exists():
        return None, "missing"
    try:
        d = np.load(str(p), allow_pickle=True)
        y_te, s_te, g_te = d["y"], d["score"], d["group"]
        thr1, thr5 = float(d["thr1"]), float(d["thr5"])
        tr_fp, te_fp = str(d["train_fingerprint"]), str(d["test_fingerprint"])
    except Exception as e:
        return None, f"load_error: {type(e).__name__}: {e}"
    if len(y_te) != expected_test_len:
        return None, f"row_count_mismatch: npz has {len(y_te)}, expected {expected_test_len}"
    if te_fp != expected_test_fp:
        return None, f"test_fingerprint_mismatch: npz={te_fp} fresh_recompute={expected_test_fp}"
    if tr_fp != expected_train_fp:
        return None, f"train_fingerprint_mismatch: npz={tr_fp} fresh_recompute={expected_train_fp}"
    fpc_entry = FP_CHECK.get(key, {}).get(str(seed))
    if fpc_entry is not None:
        if te_fp != fpc_entry["ours_test_fp"]:
            return None, f"test_fingerprint_vs_fingerprint_check_json_mismatch: npz={te_fp} fingerprint_check.json={fpc_entry['ours_test_fp']}"
        if tr_fp != fpc_entry["ours_train_fp"]:
            return None, f"train_fingerprint_vs_fingerprint_check_json_mismatch: npz={tr_fp} fingerprint_check.json={fpc_entry['ours_train_fp']}"
    auroc = float(roc_auc_score(y_te, s_te))
    auprc = float(average_precision_score(y_te, s_te))
    r1 = apply_threshold(s_te, y_te, thr1)
    ci = grouped_bootstrap(y_te, s_te, g_te, thr1, n=300, keys=("auroc", "recall", "realised_fpr"))
    result = dict(
        auroc=auroc, auprc=auprc, thr1=thr1, thr5=thr5,
        recall_at_thr1=r1["recall"], realised_fpr_at_thr1=r1["realised_fpr"],
        fpr_ci95=list(wilson_ci(r1["fp"], r1["n_clean"])),
        auroc_ci95=ci.get("auroc"), n=int(len(y_te)), n_pos=int(y_te.sum()),
        gpu_batched_ms_per_doc=None)
    return result, "ok"


results = {}
provenance = {}   # provenance[key][seed][mode] = "reconstructed_from_npz" | "freshly_scored" (+ why, if reconstruction was rejected)
t_all = time.time()
for key in PROTOCOLS:
    results[key] = {}
    provenance[key] = {}
    for seed in SEEDS:
        t0 = time.time()
        # Always recompute the data + fingerprint fresh (cheap: no GPU) -- this is both needed for
        # verification and, if resume fails, for fresh scoring; never trust a cached fingerprint alone.
        train, test = get_data(key, seed)
        fp_tr, fp_te = fingerprint(train), fingerprint(test)
        expected_test_len = len(test)

        verified = {}
        rejects = {}
        for mode in ("window", "doc"):
            r, status = _verify_npz(key, seed, mode, expected_test_len, fp_tr, fp_te)
            if status == "ok":
                verified[mode] = r
            else:
                rejects[mode] = status

        provenance[key][str(seed)] = {}
        if len(verified) == 2:
            results[key][seed] = {"train_fingerprint": fp_tr, "test_fingerprint": fp_te,
                                   "modes": {"window": verified["window"], "doc": verified["doc"]}}
            for mode, r in verified.items():
                provenance[key][str(seed)][mode] = "reconstructed_from_npz"
                print(f"{key:16s} seed={seed} mode={mode:6s} AUROC={r['auroc']:.3f} "
                      f"recall@t1={r['recall_at_thr1']:.3f} fpr@t1={r['realised_fpr_at_thr1']:.3f} "
                      f"[RESUMED from existing .npz, VERIFIED: rows={expected_test_len} match, "
                      f"fingerprints match fresh recompute + fingerprint_check.json]")
            continue
        if rejects:
            for mode, status in rejects.items():
                print(f"{key:16s} seed={seed} mode={mode:6s} VERIFICATION FAILED ({status}) "
                      f"-- will re-score fresh for this fold (both modes, to avoid partial state)")

        clean_tr = [r for r in train if r["label"] == 0]
        y_te = np.array([r["label"] for r in test])
        g_te = np.array([r["group"] for r in test])
        results[key][seed] = {"train_fingerprint": fp_tr, "test_fingerprint": fp_te, "modes": {}}
        for mode in ("window", "doc"):
            provenance[key][str(seed)][mode] = "freshly_scored"
            t_lat0 = time.perf_counter()
            s_cl = zs_score(clean_tr, mode)
            thr1 = fit_threshold(s_cl, [0] * len(s_cl), 0.01)
            thr5 = fit_threshold(s_cl, [0] * len(s_cl), 0.05)
            s_te = zs_score(test, mode)
            lat_ms = (time.perf_counter() - t_lat0) / max(len(clean_tr) + len(test), 1) * 1000
            auroc = float(roc_auc_score(y_te, s_te))
            auprc = float(average_precision_score(y_te, s_te))
            r1 = apply_threshold(s_te, y_te, thr1)
            ci = grouped_bootstrap(y_te, s_te, g_te, thr1, n=300, keys=("auroc", "recall", "realised_fpr"))
            results[key][seed]["modes"][mode] = dict(
                auroc=auroc, auprc=auprc, thr1=thr1, thr5=thr5,
                recall_at_thr1=r1["recall"], realised_fpr_at_thr1=r1["realised_fpr"],
                fpr_ci95=list(wilson_ci(r1["fp"], r1["n_clean"])),
                auroc_ci95=ci.get("auroc"), n=int(len(y_te)), n_pos=int(y_te.sum()),
                gpu_batched_ms_per_doc=lat_ms)
            np.savez(str(SCORES_DIR / f"protectai_{key}_seed{seed}_{mode}.npz"),
                     y=y_te, score=s_te, group=g_te,
                     doc_id=np.array([str(r["group"]) for r in test]),
                     domain=np.array([r.get("domain", "") for r in test]),
                     attack_cat=np.array([r.get("attack_cat") or "" for r in test]),
                     thr1=np.array(thr1), thr5=np.array(thr5),
                     train_fingerprint=np.array(fp_tr), test_fingerprint=np.array(fp_te))
            print(f"{key:16s} seed={seed} mode={mode:6s} AUROC={auroc:.3f} recall@t1={r1['recall']:.3f} "
                  f"fpr@t1={r1['realised_fpr']:.3f} {lat_ms:.1f}ms/doc  ({time.time()-t0:.0f}s)")
        if device == "cuda": torch.cuda.empty_cache()

NOTES = [
    "Model card states: \"THIS PROJECT HAS BEEN ARCHIVED\" -- no longer under active development or "
    "maintained. Any claim using these numbers should carry this caveat.",
    "Training-data overlap with BIPIA/InjecAgent/AgentDojo: not stated by the model card (none of the "
    "three names appear on it; neither confirmed nor denied).",
    "Training-data overlap with JB-in-the-wild (verazuo/jailbreak_llms): not assessed / unknown -- the "
    "card lists a differently-named 'jackhhao/jailbreak-classification' dataset among its 7 sources, "
    "but whether that dataset itself derives from or overlaps with verazuo/jailbreak_llms was not "
    "checked. See report_v4/phase3_prep/PROTECTAI_VERIFICATION.md for the full verification.",
]
PROVENANCE_NOTE = (
    "Some (protocol, seed, mode) folds may be 'reconstructed_from_npz': an earlier run of this script "
    "was interrupted (session-boundary process teardown) after writing some .npz score files but before "
    "writing this JSON. On restart, this script verified each pre-existing .npz before trusting it: "
    "loaded without error, test-row count equal to a freshly recomputed test split, and stored "
    "train/test fingerprints equal to BOTH a fresh fingerprint.fingerprint() recomputation AND (where "
    "available) the independent results/v3/compare/fingerprint_check.json. Any fold that failed any of "
    "these checks was re-scored fresh rather than reused. 'freshly_scored' folds were scored by this run."
)
with open(str(OUT_DIR / "item1_protectai.json"), "w") as f:
    json.dump({"notes": NOTES, "provenance_note": PROVENANCE_NOTE, "provenance": provenance,
               "results": results}, f, indent=2, default=float)
print(f"\nTotal: {(time.time()-t_all)/60:.1f} min. Saved {OUT_DIR}/item1_protectai.json")
for n in NOTES: print(f"NOTE: {n}")
n_recon = sum(1 for k in provenance for s in provenance[k] for m in provenance[k][s]
              if provenance[k][s][m] == "reconstructed_from_npz")
n_fresh = sum(1 for k in provenance for s in provenance[k] for m in provenance[k][s]
              if provenance[k][s][m] == "freshly_scored")
print(f"Provenance: {n_recon} (protocol,seed,mode) folds reconstructed from verified .npz, "
      f"{n_fresh} freshly scored this run.")
