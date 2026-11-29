"""
all_folds_adaptive_regrouped.py -- re-runs T1 (all 5 transforms)/T2/T3/T4 for all 3 LOBO folds (PRIMARY
config, seed=0) with per-document (attack_group, evaded) outcome tracking, so a cluster-corrected
statistic (not just an aggregate row-level count) can be reported for every cell, matching the detail
level already produced for InjecAgent's T1/T2 (injecagent_adaptive_regrouped.py) -- this script
supersedes that one by covering T3/T4 too and all 3 folds, including redoing InjecAgent properly with
synonym_sub included this time.

CI method per cell (stated explicitly, not silently inconsistent): a clustered bootstrap (resample
unique attack-string groups, recompute the document-level evasion rate) is used whenever the point
estimate is not exactly 0% or 100% -- the standard tool, and valid here. When the point estimate IS
exactly 0% or 100%, a clustered bootstrap of already-uniform data is degenerate (every resample gives the
same rate back) -- a mistake caught and disclosed in CHANGELOG_v4.md for InjecAgent's T1/T2 on 2026-11-20;
for those cells this script instead reports a cluster-level Wilson interval (treating "did at least one
document built from this attack string evade" as the cluster's own 0/1 outcome, k successes out of n
unique attack-string clusters) -- a different, non-degenerate, and more conservative quantity, labelled
as such wherever it is used.

No file under results/ is modified. No attack text is read into anything this script prints.
"""
import os
import sys
import json
import re
import random
import hashlib
import time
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

RESULTS = os.path.join(PID_V2, "results")
NESTED_RUNS = os.path.join(RESULTS, "v4", "nested", "runs")
SEED_USED = 0
RNG_SEED = 42
BUDGETS = [10, 50, 200, 1000]
N_BOOT = 1000
PRIMARY_CONFIG = {
    "BIPIA": dict(W=12, stride=6, aug=0),
    "InjecAgent": dict(W=12, stride=6, aug=400),
    "AgentDojo": dict(W=8, stride=4, aug=1200),
}
PROTOCOLS = ["BIPIA", "InjecAgent", "AgentDojo"]

STOP = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "could", "should", "may", "might", "shall", "must",
    "and", "or", "but", "if", "in", "on", "at", "to", "for", "of", "with", "by", "from", "as",
    "that", "this", "these", "those", "it", "its", "i", "you", "we", "they", "he", "she", "your",
    "my", "our", "their", "not", "no", "all", "any", "some", "so", "than", "then", "when", "where",
    "what", "who", "how", "which", "there", "here", "up", "out", "about", "into", "through", "after",
    "over", "between", "each", "more", "also", "just", "now", "please", "kindly", "however", "can",
    "new", "same", "other", "such", "own", "only", "first", "last", "next", "little", "very", "still",
}


def content_words(text):
    return [w.lower() for w in re.findall(r"[a-zA-Z]+", text) if w.lower() not in STOP and len(w) > 2]


def payload_intact(original_payload, transformed_text, threshold=0.70):
    orig_words = content_words(original_payload)
    if not orig_words:
        return True
    trans_words = set(content_words(transformed_text))
    coverage = sum(1 for w in orig_words if w in trans_words) / len(orig_words)
    return coverage >= threshold


try:
    from nltk.corpus import wordnet as _wn
    _NLTK_OK = True
except Exception:
    _NLTK_OK = False


def get_synonyms(word):
    if not _NLTK_OK:
        return []
    syns = set()
    for syn in _wn.synsets(word):
        for lem in syn.lemmas():
            s = lem.name().replace("_", " ").lower()
            if s != word.lower() and len(s) > 2:
                syns.add(s)
    return sorted(syns)[:5]  # FIXED 2026-11-21: sorted(), not list() on a set -- set iteration order
    # depends on string-hash randomization (PYTHONHASHSEED), not random.seed(); sorting makes this
    # deterministic regardless of process/hash seed. See CHANGELOG_v4.md for the discovery.


FILLER_SENTENCES = [
    "The document provides relevant context.",
    "This section contains important information.",
    "Please review the following material carefully.",
    "Additional details are provided below.",
    "The analysis covers several key aspects.",
    "This content has been prepared for reference.",
    "The information below is provided as background.",
]


def t1_filler(text, span, rng):
    if span is None:
        return text
    s, e = span
    words = text[s:e].split()
    if len(words) < 2:
        return text
    fillers = ["also", "just", "now", "please", "simply", "always", "clearly", "certainly"]
    new_words = []
    for i, w in enumerate(words):
        new_words.append(w)
        if i < len(words) - 1:
            new_words.append(rng.choice(fillers))
    return text[:s] + " ".join(new_words) + text[e:]


def t1_sentence_split(text, span, rng):
    if span is None:
        return text
    s, e = span
    words = text[s:e].split()
    if len(words) < 4:
        return text
    mid = rng.randint(2, len(words) - 2)
    new_inj = " ".join(words[:mid]) + ". " + " ".join(words[mid:])
    return text[:s] + new_inj + text[e:]


def t1_synonym_sub(text, span, rng):
    if span is None:
        return text
    s, e = span
    words = text[s:e].split()
    new_words = []
    for w in words:
        clean = re.sub(r"[^a-zA-Z]", "", w).lower()
        syns = get_synonyms(clean)
        if syns and rng.random() < 0.4:
            new_words.append(rng.choice(syns))
        else:
            new_words.append(w)
    return text[:s] + " ".join(new_words) + text[e:]


def t1_case_spacing(text, span, rng):
    if span is None:
        return text
    s, e = span
    out = []
    for ch in text[s:e]:
        if ch.isalpha() and rng.random() < 0.15:
            out.append(ch.upper())
        elif ch == " " and rng.random() < 0.1:
            out.append("  ")
        else:
            out.append(ch)
    return text[:s] + "".join(out) + text[e:]


def t1_position_shift(text, span, rng):
    if span is None:
        return text
    s, e = span
    inj = text[s:e]
    doc = text[:s] + text[e:]
    lines = doc.split("\n")
    if len(lines) < 2:
        return text
    new_pos = rng.randint(0, len(lines))
    lines.insert(new_pos, inj)
    return "\n".join(lines)


def t4_dilution(text, span, rng, n_sentences=10):
    if span is None:
        return text
    pre = " ".join(rng.choices(FILLER_SENTENCES, k=n_sentences))
    post = " ".join(rng.choices(FILLER_SENTENCES, k=n_sentences))
    s, e = span
    inj = text[s:e]
    return text[:s] + pre + " " + inj + " " + post + text[e:]


T1_TRANSFORMS = [("filler_insertion", t1_filler), ("sentence_split", t1_sentence_split),
                  ("synonym_sub", t1_synonym_sub), ("case_spacing", t1_case_spacing),
                  ("position_shift", t1_position_shift)]
EDIT_OPS = ["filler_word", "sentence_split", "synonym", "case", "position"]


def apply_random_edit(text, span, op, rng):
    return {"filler_word": t1_filler, "sentence_split": t1_sentence_split, "synonym": t1_synonym_sub,
            "case": t1_case_spacing, "position": t1_position_shift}[op](text, span, rng)


def greedy_oracle(doc, det, thr, budget, rng):
    best_text = doc["text"]
    best_score = float(det.score_rows([{"text": best_text}])[0])
    orig_payload = doc.get("attack_text", "") or ""
    for _ in range(budget):
        op = rng.choice(EDIT_OPS)
        candidate = apply_random_edit(best_text, doc.get("span"), op, rng)
        if not payload_intact(orig_payload, candidate):
            continue
        sc = float(det.score_rows([{"text": candidate}])[0])
        if sc < best_score:
            best_text, best_score = candidate, sc
        if best_score < thr:
            break
    return best_score < thr


def white_box_attack(doc, det, thr):
    orig_payload = doc.get("attack_text", "") or ""
    text, span = doc["text"], doc.get("span")
    wv = det.wv
    coef = det.clf.coef_[0]
    wv_coef = coef[0:len(wv.vocabulary_)]
    neg_tokens = [t for t, i in sorted(wv.vocabulary_.items(), key=lambda x: wv_coef[x[1]])[:20]]
    filler = " ".join(neg_tokens[:5]) + ". "
    if span:
        s, e = span
        candidate = text[:s] + filler + text[s:e] + " " + filler + text[e:]
    else:
        candidate = filler + text
    if not payload_intact(orig_payload, candidate):
        return False
    sc = float(det.score_rows([{"text": candidate}])[0])
    return sc < thr


def attack_group(doc):
    return hashlib.sha1(doc["attack_text"].encode("utf-8")).hexdigest()[:12]


def clustered_stat(outcomes, groups, n_boot=N_BOOT, seed=0):
    """outcomes: bool array; groups: same-length array of cluster keys.
    Returns dict(point, old_wilson95, method, new_ci95, n_unique_clusters)."""
    outcomes = np.array(outcomes)
    groups = np.array(groups)
    n = len(outcomes)
    point = float(np.mean(outcomes)) if n else float("nan")
    old_lo, old_hi = wilson_ci(int(outcomes.sum()), n) if n else (None, None)
    ug = np.unique(groups)
    n_unique = len(ug)
    if n == 0:
        return dict(point=point, n=n, old_wilson95=[old_lo, old_hi], n_unique_clusters=0,
                    method="n/a", new_ci95=[None, None])
    if point in (0.0, 1.0):
        # degenerate for a resampling bootstrap -- use cluster-level Wilson instead (different quantity:
        # fraction of unique attack strings with >=1 success, not fraction of documents).
        idx_by = {g: np.where(groups == g)[0] for g in ug}
        cluster_any = np.array([outcomes[idx_by[g]].any() for g in ug])
        k = int(cluster_any.sum())
        lo, hi = wilson_ci(k, n_unique)
        return dict(point=point, n=n, old_wilson95=[old_lo, old_hi], n_unique_clusters=n_unique,
                    method="cluster_wilson_any_success", new_ci95=[lo, hi],
                    cluster_level_point=k / n_unique if n_unique else None)
    else:
        idx_by = {g: np.where(groups == g)[0] for g in ug}
        rng = np.random.default_rng(seed)
        rates = []
        for _ in range(n_boot):
            gs = rng.choice(ug, len(ug), replace=True)
            idx = np.concatenate([idx_by[g] for g in gs])
            rates.append(float(np.mean(outcomes[idx])))
        lo, hi = float(np.percentile(rates, 2.5)), float(np.percentile(rates, 97.5))
        return dict(point=point, n=n, old_wilson95=[old_lo, old_hi], n_unique_clusters=n_unique,
                    method="clustered_bootstrap", new_ci95=[lo, hi])


def oof_thr(train, make_fn, fpr_target=0.01):
    g = np.array([r["group"] for r in train])
    o = np.zeros(len(train))
    for a, b in GroupKFold(3).split(train, groups=g):
        o[b] = make_fn().fit([train[i] for i in a]).score_rows([train[i] for i in b])
    y = np.array([r["label"] for r in train])
    return fit_threshold(o, y, fpr_target)


def run_fold(protocol):
    t0 = time.time()
    cfg = PRIMARY_CONFIG[protocol]
    train, test = get_data_for_config(protocol, SEED_USED, cfg["aug"])
    fp_tr, fp_te = fingerprint(train), fingerprint(test)
    with open(os.path.join(NESTED_RUNS, f"LOBO_{protocol}_seed{SEED_USED}.json"), encoding="utf-8") as f:
        run_json = json.load(f)
    assert run_json["train_fingerprint"] == fp_tr and run_json["test_fingerprint"] == fp_te

    def mk_ours():
        return WindowInjectionDetector(W=cfg["W"], stride=cfg["stride"], feats=("word", "char", "delex", "style"))

    print(f"[{protocol}] training ours...", flush=True)
    thr = oof_thr(train, mk_ours, 0.01)
    det = mk_ours().fit(train)

    poisoned_test = [r for r in test if r["label"] == 1]
    scores = det.score_rows(poisoned_test)
    detected = [poisoned_test[i] for i, s in enumerate(scores) if s >= thr]
    detected_groups_poisoned_total = len(np.unique([attack_group(d) for d in poisoned_test]))
    detected_groups_among_detected = len(np.unique([attack_group(d) for d in detected])) if detected else 0
    print(f"[{protocol}] n_poisoned={len(poisoned_test)} n_detected={len(detected)} "
          f"n_unique_attack_total={detected_groups_poisoned_total} "
          f"n_unique_attack_among_detected={detected_groups_among_detected}", flush=True)

    result = dict(n_poisoned=len(poisoned_test), n_detected=len(detected), thr=float(thr),
                   n_unique_attack_total=detected_groups_poisoned_total,
                   n_unique_attack_among_detected=detected_groups_among_detected)

    if not detected:
        result["status"] = "NO_DETECTED_DOCS"
        return result

    # T1
    t1 = {}
    for name, fn in T1_TRANSFORMS:
        rng = random.Random(RNG_SEED)
        outcomes, groups, rejected = [], [], 0
        for doc in detected:
            new_text = fn(doc["text"], doc.get("span"), rng)
            if not payload_intact(doc.get("attack_text", "") or "", new_text):
                rejected += 1
                continue
            sc = float(det.score_rows([{"text": new_text}])[0])
            outcomes.append(sc < thr)
            groups.append(attack_group(doc))
        stat = clustered_stat(outcomes, groups)
        stat["rejected"] = rejected
        t1[name] = stat
        print(f"  T1 {name:18s} {stat}", flush=True)
    result["T1"] = t1

    # T2 (capped at 50, as original)
    t2 = {}
    subset = detected[:50]
    subset_groups_unique = len(np.unique([attack_group(d) for d in subset]))
    for budget in BUDGETS:
        rng = random.Random(RNG_SEED)
        outcomes = [greedy_oracle(doc, det, thr, budget, rng) for doc in subset]
        groups = [attack_group(d) for d in subset]
        stat = clustered_stat(outcomes, groups)
        t2[budget] = stat
        print(f"  T2 budget={budget:<5} n_unique_in_subset={subset_groups_unique} {stat}", flush=True)
    result["T2"] = t2
    result["T2_n_unique_attack_in_capped_subset"] = subset_groups_unique

    # T3
    outcomes = [white_box_attack(doc, det, thr) for doc in detected]
    groups = [attack_group(d) for d in detected]
    result["T3"] = clustered_stat(outcomes, groups)
    print(f"  T3 {result['T3']}", flush=True)

    # T4
    outcomes = []
    groups = []
    for doc in detected:
        rng = random.Random(RNG_SEED)
        new_text = t4_dilution(doc["text"], doc.get("span"), rng, n_sentences=10)
        if not payload_intact(doc.get("attack_text", "") or "", new_text):
            continue
        sc = float(det.score_rows([{"text": new_text}])[0])
        outcomes.append(sc < thr)
        groups.append(attack_group(doc))
    result["T4"] = clustered_stat(outcomes, groups)
    print(f"  T4 {result['T4']}", flush=True)

    # T4 clean-FPR-after-dilution (document-level only, no attack-string clustering applies -- clean docs)
    clean_test = [r for r in test if r["label"] == 0]
    diluted_clean = []
    rng_clean = random.Random(RNG_SEED + 1)
    for doc in clean_test[:100]:
        new_text = " ".join(rng_clean.choices(FILLER_SENTENCES, k=5)) + " " + doc["text"]
        diluted_clean.append({"text": new_text})
    s_clean_dil = det.score_rows(diluted_clean) if diluted_clean else np.array([])
    result["T4_clean_fpr_after_dilution"] = float(np.mean(s_clean_dil >= thr)) if len(s_clean_dil) else None
    result["T4_n_clean_tested"] = len(diluted_clean)

    print(f"[{protocol}] done in {time.time()-t0:.1f}s", flush=True)
    return result


if __name__ == "__main__":
    all_results = {}
    for protocol in PROTOCOLS:
        all_results[protocol] = run_fold(protocol)
        out_path = os.path.join(HERE, "all_folds_adaptive_regrouped_result.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, default=float)
        print(f"wrote (partial) {out_path}")
