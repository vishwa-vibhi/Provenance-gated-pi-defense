import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

def load(p):
    import json
    return [json.loads(l) for l in open(p, encoding="utf-8")]

def tpr_at_fpr(y, s, fpr_target):
    y = np.asarray(y); s = np.asarray(s)
    neg = np.sort(s[y == 0])
    if len(neg) == 0: return float("nan")
    # threshold = smallest value such that FPR <= target
    k = int(np.floor(fpr_target * len(neg)))
    thr = neg[-(k + 1)] if k < len(neg) else neg[0]
    # strictly greater than thr gives FPR <= target (ties handled conservatively)
    return float(((s > thr) & (y == 1)).sum() / max((y == 1).sum(), 1))

def confusion(y, pred):
    y = np.asarray(y); pred = np.asarray(pred)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    return tp, fp, tn, fn

def summarize(y, s, thr=None):
    y = np.asarray(y); s = np.asarray(s, dtype=float)
    out = {"auroc": roc_auc_score(y, s), "auprc": average_precision_score(y, s),
           "tpr@1%fpr": tpr_at_fpr(y, s, 0.01), "tpr@5%fpr": tpr_at_fpr(y, s, 0.05)}
    if thr is not None:
        tp, fp, tn, fn = confusion(y, (s >= thr).astype(int))
        prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
        out.update(dict(thr=float(thr), precision=prec, recall=rec, f1=2 * prec * rec / max(prec + rec, 1e-12),
                        asr=fn / max(tp + fn, 1), fpr=fp / max(fp + tn, 1), tp=tp, fp=fp, tn=tn, fn=fn))
    return out

def grouped_bootstrap(y, s, groups, thr=None, n=1000, seed=0, keys=("auroc", "f1", "fpr", "asr", "tpr@1%fpr")):
    """Resample *documents' groups* (a clean doc and its poisoned variants stay together)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y); s = np.asarray(s); groups = np.asarray(groups)
    ug = np.unique(groups); idx_by = {g: np.where(groups == g)[0] for g in ug}
    res = {k: [] for k in keys}
    for _ in range(n):
        gs = rng.choice(ug, len(ug), replace=True)
        idx = np.concatenate([idx_by[g] for g in gs])
        if len(np.unique(y[idx])) < 2: continue
        m = summarize(y[idx], s[idx], thr)
        for k in keys:
            if k in m: res[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in res.items() if v}

def precision_at_prevalence(tpr, fpr, prev):
    tp = tpr * prev; fp = fpr * (1 - prev)
    return tp / max(tp + fp, 1e-12)
