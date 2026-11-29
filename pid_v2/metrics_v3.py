"""
metrics_v3.py  -- corrected metrics for v3.

Key change vs metrics.py:
  tpr_at_fpr() used TEST negatives to set the threshold -> oracle number.
  The deployable number uses only TRAINING (out-of-fold clean) scores.

  fit_threshold(train_scores, train_labels, fpr_target)
    -> returns a threshold derived ONLY from training data.

  apply_threshold(test_scores, thr)
    -> applies that threshold; returns recall, realised_fpr, tp, fp, tn, fn.

  oracle_tpr_at_fpr  = the OLD function, kept for ROC-style plots only.

  wilson_ci(k, n, z=1.96)  -> (lo, hi) 95% Wilson interval on a proportion.

  clopper_pearson(k, n)    -> (lo, hi) exact 95% Clopper-Pearson.
"""
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score


# ─────────────────────────────────────────────────────────────────────────────
# Threshold functions
# ─────────────────────────────────────────────────────────────────────────────

def fit_threshold(train_scores, train_labels, fpr_target):
    """
    Derive a decision threshold from TRAINING data only.
    Returns the (fpr_target * 100)th percentile of clean training scores.
    E.g. fpr_target=0.01 -> 99th percentile of clean scores.
    """
    train_scores = np.asarray(train_scores, dtype=float)
    train_labels = np.asarray(train_labels)
    clean = train_scores[train_labels == 0]
    if len(clean) == 0:
        return float("nan")
    return float(np.quantile(clean, 1.0 - fpr_target))


def apply_threshold(test_scores, test_labels, thr):
    """
    Apply a fixed threshold to test data.
    Returns dict with recall, realised_fpr, tp, fp, tn, fn, n_clean.
    """
    test_scores  = np.asarray(test_scores,  dtype=float)
    test_labels  = np.asarray(test_labels)
    pred = (test_scores >= thr).astype(int)
    tp = int(((pred==1) & (test_labels==1)).sum())
    fp = int(((pred==1) & (test_labels==0)).sum())
    tn = int(((pred==0) & (test_labels==0)).sum())
    fn = int(((pred==0) & (test_labels==1)).sum())
    n_clean = fp + tn
    recall       = tp / max(tp + fn, 1)
    realised_fpr = fp / max(fp + tn, 1)
    return dict(recall=recall, realised_fpr=realised_fpr,
                tp=tp, fp=fp, tn=tn, fn=fn,
                n_clean=n_clean, fnr=fn/max(tp+fn,1))


# ─────────────────────────────────────────────────────────────────────────────
# Oracle function — kept for ROC plots only
# ─────────────────────────────────────────────────────────────────────────────

def oracle_tpr_at_fpr(y, s, fpr_target):
    """
    WARNING: ORACLE — uses test negatives to set threshold.
    Use only for drawing ROC curves, never for headline tables.
    """
    y = np.asarray(y); s = np.asarray(s)
    neg = np.sort(s[y == 0])
    if len(neg) == 0: return float("nan")
    k = int(np.floor(fpr_target * len(neg)))
    thr = neg[-(k + 1)] if k < len(neg) else neg[0]
    return float(((s > thr) & (y == 1)).sum() / max((y == 1).sum(), 1))


# ─────────────────────────────────────────────────────────────────────────────
# Confidence intervals
# ─────────────────────────────────────────────────────────────────────────────

def wilson_ci(k, n, z=1.96):
    """Wilson score interval for proportion k/n."""
    if n == 0: return (0.0, 1.0)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2*n)) / denom
    half   = (z * (p*(1-p)/n + z**2/(4*n**2))**0.5) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def clopper_pearson(k, n, alpha=0.05):
    """Exact Clopper-Pearson interval for proportion k/n."""
    if n == 0: return (0.0, 1.0)
    lo = stats.beta.ppf(alpha/2, k,   n-k+1) if k > 0 else 0.0
    hi = stats.beta.ppf(1-alpha/2, k+1, n-k) if k < n else 1.0
    return (float(lo), float(hi))


# ─────────────────────────────────────────────────────────────────────────────
# Core metrics (unchanged from metrics.py, kept for compatibility)
# ─────────────────────────────────────────────────────────────────────────────

def load(p):
    import json
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def confusion(y, pred):
    y = np.asarray(y); pred = np.asarray(pred)
    tp = int(((pred==1) & (y==1)).sum()); fp = int(((pred==1) & (y==0)).sum())
    tn = int(((pred==0) & (y==0)).sum()); fn = int(((pred==0) & (y==1)).sum())
    return tp, fp, tn, fn


def summarize(y, s, thr=None):
    y = np.asarray(y); s = np.asarray(s, dtype=float)
    out = {"auroc":  roc_auc_score(y, s),
           "auprc":  average_precision_score(y, s),
           "prevalence": float(y.mean()),
           # oracle TPR values for ROC plots only:
           "oracle_tpr@1%fpr": oracle_tpr_at_fpr(y, s, 0.01),
           "oracle_tpr@5%fpr": oracle_tpr_at_fpr(y, s, 0.05)}
    if thr is not None:
        r = apply_threshold(s, y, thr)
        tp, fp, tn, fn = r["tp"], r["fp"], r["tn"], r["fn"]
        prec = tp / max(tp + fp, 1)
        out.update(dict(thr=float(thr),
                        precision=prec,
                        recall=r["recall"],
                        realised_fpr=r["realised_fpr"],
                        f1=2*prec*r["recall"] / max(prec+r["recall"], 1e-12),
                        fnr=r["fnr"],
                        tp=tp, fp=fp, tn=tn, fn=fn,
                        n_clean=r["n_clean"],
                        # Wilson CI on FPR
                        fpr_ci_wilson=wilson_ci(fp, fp+tn),
                        # Clopper-Pearson on recall
                        recall_ci_cp=clopper_pearson(tp, tp+fn)))
    return out


def grouped_bootstrap(y, s, groups, thr=None, n=500, seed=0,
                       keys=("auroc","recall","realised_fpr","fnr")):
    """Resample by source document group. Works with train-derived thr."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y); s = np.asarray(s); groups = np.asarray(groups)
    ug = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in ug}
    res = {k: [] for k in keys}
    for _ in range(n):
        gs  = rng.choice(ug, len(ug), replace=True)
        idx = np.concatenate([idx_by[g] for g in gs])
        if len(np.unique(y[idx])) < 2: continue
        m = summarize(y[idx], s[idx], thr)
        for k in keys:
            if k in m: res[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
            for k, v in res.items() if v}


def precision_at_prevalence(tpr, fpr, prev):
    tp = tpr * prev; fp = fpr * (1 - prev)
    return tp / max(tp + fp, 1e-12)
