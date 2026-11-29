"""
run_deberta_v3_small_phase2.py -- "DeBERTa phase 2": microsoft/deberta-v3-small, ONE seed (0) per
leave-one-benchmark-out fold (BIPIA, InjecAgent, AgentDojo held out in turn; no R2 fold -- not asked
for). WRITTEN ONLY. Not run by the assistant. For the user to launch themselves in their own terminal.

PROVENANCE, stated plainly rather than silently assumed (read-only investigation before writing this
file, logged in CHANGELOG_v4.md): the literal notebook that produced this project's existing, cited
deberta-v3-small results (`deberta_local_rtx4060.ipynb`, named in
`report_v4/phase3_prep/run_deberta_v3_base.py`'s own docstring as its source) is **not present anywhere
in this repository** -- confirmed by a repo-wide search for `*.ipynb`, none found. Two things that DO
exist were considered:
  (a) `wp2_deberta_colab.py` (repo root) -- a real, standalone deberta-v3-small training script, but its
      own output schema does not match `results/v3/item3_baselines.json` (the file this project actually
      cites elsewhere, e.g. in `run_deberta_v3_base.py`'s `--dry-run` estimate), so it is evidently NOT
      the script that produced those cited numbers.
  (b) `report_v4/phase3_prep/run_deberta_v3_base.py` -- currently configured for deberta-v3-BASE, but
      its own docstring states its data pipeline, window-building, training loop, scoring, thresholding
      and bootstrap code are copied VERBATIM from `deberta_local_rtx4060.ipynb` "where unchanged" -- and
      its result-dict schema matches `results/v3/item3_baselines.json` field-for-field (`fold_total_s`,
      `gpu_batched_ms_per_doc`, `train_fingerprint`, `data_seed_mode`, ...), confirmed by direct
      inspection of both. This is the closest available match to "the existing DeBERTa-v3-small training
      code" and is what this script reuses (copied and adapted, not reinvented) -- NOT literally inside
      `report_v4/v5_nested_prep/` (neither `wp2_deberta_colab.py` nor this lineage lives there; that
      folder's own two DeBERTa-mentioning files, `compute_holm.py` and `rerun_wp2_ablation.py`, are
      analysis scripts that explicitly state "DeBERTa is NOT re-run" -- confirmed by reading them -- not
      training code). This file is placed in `v5_nested_prep/` anyway, per the user's own framing of this
      as the home for this work, with this provenance note so the choice is not silently assumed.

Deviations from `run_deberta_v3_base.py`, each stated explicitly:
  - ONE seed (0), not three. ONE seed is used across all three folds (not a different seed per fold) --
    chosen for direct comparability with `results/v3/item3_baselines.json`'s own seed-0 rows (the only
    real, already-measured deberta-v3-small numbers this project has), and because the request's own
    phrasing ("ONE seed per fold") most naturally means "not three seeds per fold", not "three distinct
    seeds, one per fold". If a different reading was intended, say so and this is a one-line change
    (`SEED = 0` below).
  - No model-selection candidate cascade (`sanity_check`/`select_model`/the synthetic SANITY_POS/NEG
    sentences used only for that cascade's toy training check) -- removed entirely. MODEL_NAME and LR
    are fixed to `microsoft/deberta-v3-small` / `2e-5`, matching exactly what `results/v3/item3_
    baselines.json`'s own saved `lr` field already shows was used (and evidently worked, non-constant
    AUROC) for every one of the three real LOBO folds. Re-discovering this via a fresh sanity check would
    cost GPU time to reconfirm something already established in this project's own saved results.
  - No R2 fold -- not requested.
  - NEW: each fold's FINAL model (the one trained on the full training set and used to score the
    held-out test set) is saved to disk, OUTSIDE OneDrive, at `CKPT_ROOT` below -- `run_deberta_v3_base.
    py` never persists model weights (it deletes every model after use). Saved only AFTER the fold's
    other outputs are computed, and the fold's resume-marker JSON is written only AFTER the checkpoint
    save succeeds (see `run_fold`), so "JSON says done" implies "checkpoint exists".
  - NEW: each fold's model also scores the JB-wild clean pool (`data/jbwild_direct.jsonl`, label==0 rows
    only -- same filter already used by `report_v4/calibration_prep/calibration_runner.py`'s own
    `JBWILD_CLEAN`), saved as its own .npz, plus a one-line FPR-at-the-fold's-own-threshold summary in
    the fold's result JSON -- an out-of-training-distribution clean-text check, the same purpose
    `calibration_runner.py` already uses this exact pool for elsewhere in this project.
  - New output locations only (see below) -- nothing under `results/v3/` or `results/v3_deberta_base/`
    is read for anything other than the one `item3_baselines.json` lookup `--dry-run` uses for its
    estimate (read-only), and nothing there is written to.

Output locations (new, nothing existing overwritten):
  - `results/v5_deberta_small_phase2/` (scores/, runs/) -- new results subfolder.
  - `C:\\pid_ckpt\\deberta_v3_small_phase2\\<FOLD>_seed<SEED>\\` -- model weights, OUTSIDE the OneDrive-
    synced project folder (`CKPT_ROOT` below; change the one constant if a different local path is
    preferred).

Progress / operability (reused, verbatim where unchanged, from `run_deberta_v3_base.py`):
  - Live per-batch progress via tqdm if installed, else a periodic print every ~50 batches (running mean
    loss, bad-batch count, elapsed time). Never prints document text.
  - A one-line summary after each fold (AUROC, deployable recall, realised FPR, JB-wild FPR, fold time)
    plus a whole-run ETA estimated from this run's own completed folds so far (labelled an estimate).
  - The same lines are also appended to a new, timestamped log file under the results subfolder above.
  - Resume (re-running the same command) skips a fold only if its saved JSON exists AND its own 'model'
    field equals EXPECTED_MODEL_NAME -- never by filename alone.
  - Atomic writes (temp path + os.replace, retried up to 3 times with a 0.2s sleep for the OneDrive-lock
    flake documented in CHANGELOG_v4.md / crypto_v2/hash_chain.py) for every JSON, .npz, AND the new
    checkpoint directory.
  - Ctrl+C is caught: already-completed folds (and their checkpoints) were already saved atomically; the
    in-progress fold is simply abandoned (nothing half-written, since output is only written at the very
    end of run_fold, after all of that fold's computation succeeds); re-running the same command resumes.

Usage (I will run this myself; the assistant does not run it):
    conda activate pid                                           # has the CUDA build of PyTorch (verified)
    python report_v4/v5_nested_prep/run_deberta_v3_small_phase2.py --dry-run   # plan + time estimate only, no GPU touched
    python report_v4/v5_nested_prep/run_deberta_v3_small_phase2.py --smoke    # LOBO_BIPIA only, for a quick check
    python report_v4/v5_nested_prep/run_deberta_v3_small_phase2.py           # full run: all 3 folds, seed 0
Resuming after an interruption: run the exact same command again -- completed folds are detected and
skipped automatically.

Never prints document text or any attack/payload string. The only pre-written natural-language text this
file contains at all is this docstring and log-message templates.
"""
import os, sys, json, random, re, time, math, hashlib, argparse
import numpy as np

try:
    from tqdm import tqdm as _tqdm
    HAVE_TQDM = True
except ImportError:
    HAVE_TQDM = False

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true", help="shortcut for --folds LOBO_BIPIA")
ap.add_argument("--folds", type=str, nargs="+", default=None,
                 help="any of LOBO_BIPIA LOBO_InjecAgent LOBO_AgentDojo")
ap.add_argument("--dry-run", action="store_true",
                 help="print the run plan (folds in order, which are already done, time estimate) and exit -- no GPU touched, nothing trained")
args = ap.parse_args()

FOLDS = ["LOBO_BIPIA", "LOBO_InjecAgent", "LOBO_AgentDojo"]
SEED = 0   # ONE seed, used for all three folds -- see the provenance note above for why

if args.folds:
    bad = [f for f in args.folds if f not in FOLDS]
    if bad:
        raise SystemExit(f"Unknown --folds value(s) {bad}. Valid: {FOLDS}")
    RUN_FOLDS = [f for f in FOLDS if f in set(args.folds)]
elif args.smoke:
    RUN_FOLDS = ["LOBO_BIPIA"]
else:
    RUN_FOLDS = list(FOLDS)

# ---------------------------------------------------------------- fixed hyperparameters (matching the
# real, already-measured deberta-v3-small run recorded in results/v3/item3_baselines.json exactly)
W, STRIDE, POS_OVERLAP = 8, 4, 0.5
AUG_N             = 400
MAX_LEN           = 40
EPOCHS            = 2
BATCH             = 32
MAX_GRAD_NORM     = 1.0
WARMUP_RATIO      = 0.06
MAX_TRAIN_WINDOWS = 20000
N_OOF             = 3
BAD_BATCH_ABORT   = 0.01
MODEL_NAME        = "microsoft/deberta-v3-small"
LR                = 2e-5
EXPECTED_MODEL_NAME = MODEL_NAME
DATA_SEED_MODE    = "by_seed"

# ---------------------------------------------------------------- local paths
PROJECT    = r"C:\Users\gpvib\OneDrive - Amrita vishwa vidyapeetham\SEM 7_END SEM\Applied cryptography\prompt_injection_defense"
DATA_DIR   = os.path.join(PROJECT, "pid_v2", "data")
OUT_DIR    = os.path.join(PROJECT, "pid_v2", "results", "v5_deberta_small_phase2")   # NEW -- never v3/ or v3_deberta_base/
SCORES_DIR = os.path.join(OUT_DIR, "scores")
RUNS_DIR   = os.path.join(OUT_DIR, "runs")
CKPT_ROOT  = r"C:\pid_ckpt\deberta_v3_small_phase2"    # OUTSIDE OneDrive, per instruction -- change this one constant to use a different local path
for d in (SCORES_DIR, RUNS_DIR, CKPT_ROOT):
    os.makedirs(d, exist_ok=True)
for p in [os.path.join(DATA_DIR, f) for f in ["bipia_train.jsonl", "bipia_test.jsonl", "injecagent_ood.jsonl",
                                               "injecagent_pooltr.jsonl", "agentdojo_ipi.jsonl", "jbwild_direct.jsonl"]]:
    if not os.path.exists(p):
        raise FileNotFoundError(f"MISSING: {p}")

print("Mode:", "smoke" if args.smoke else "full", "| folds:", RUN_FOLDS, "| seed:", SEED,
      "| tqdm available:", HAVE_TQDM)
print("Checkpoint root (outside OneDrive):", CKPT_ROOT)
print("Results subfolder (new):", OUT_DIR)

# ---------------------------------------------------------------- atomic, retrying writes (same pattern
# as crypto_v2/hash_chain.py / report_v4/phase3_prep/run_deberta_v3_base.py -- OneDrive/AV can hold a
# transient exclusive lock on the destination path; retry a few times before giving up)
def _atomic_replace(tmp_path, final_path):
    for attempt in range(3):
        try:
            os.replace(tmp_path, final_path)
            return
        except PermissionError:
            if attempt == 2:
                raise
            time.sleep(0.2)

def atomic_write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=float)
    _atomic_replace(tmp, path)

def atomic_savez(path, **arrays):
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    _atomic_replace(tmp, path)

def atomic_save_pretrained(model, tok, final_dir):
    """Save a HF model+tokenizer to final_dir atomically: save to final_dir + '.tmp', then
    os.replace() the whole directory into place. A half-finished save (interrupted mid-write) is left
    only at the .tmp path, never at final_dir, so 'final_dir exists' always means a complete save."""
    tmp_dir = final_dir + ".tmp"
    if os.path.exists(tmp_dir):
        import shutil
        shutil.rmtree(tmp_dir)
    os.makedirs(tmp_dir, exist_ok=True)
    model.save_pretrained(tmp_dir)
    tok.save_pretrained(tmp_dir)
    if os.path.exists(final_dir):
        import shutil
        shutil.rmtree(final_dir)   # only reached if a previous, now-superseded attempt left a dir here
    _atomic_replace(tmp_dir, final_dir)

# ---------------------------------------------------------------- data (verbatim logic from
# run_deberta_v3_base.py's cell-3-derived functions)
def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]

B_tr  = load_jsonl(f"{DATA_DIR}/bipia_train.jsonl");       B_te = load_jsonl(f"{DATA_DIR}/bipia_test.jsonl")
I_ood = load_jsonl(f"{DATA_DIR}/injecagent_ood.jsonl");    I_pt = load_jsonl(f"{DATA_DIR}/injecagent_pooltr.jsonl")
A_all = load_jsonl(f"{DATA_DIR}/agentdojo_ipi.jsonl")
JBWILD_ROWS = load_jsonl(f"{DATA_DIR}/jbwild_direct.jsonl")
JBWILD_CLEAN = [r for r in JBWILD_ROWS if r["label"] == 0]   # same filter as calibration_runner.py's JBWILD_CLEAN
BENIGN_PATH = os.path.join(PROJECT, "evaluation", "data", "combined_large", "benign.json")
USER_BENIGN = json.load(open(BENIGN_PATH, encoding="utf-8"))
PAYLOADS = sorted({x["text"].strip() for x in USER_BENIGN
                   if x["source"] in ("alpaca", "dolly", "oasst") and 25 <= len(x["text"].strip()) <= 220})
print(f"B_tr={len(B_tr)} B_te={len(B_te)} I_ood={len(I_ood)} I_pt={len(I_pt)} A_all={len(A_all)} "
      f"jbwild_clean={len(JBWILD_CLEAN)} payloads={len(PAYLOADS)}")

def cap_groups(rows, n, seed=0):
    rng = random.Random(seed); gs = sorted(set(r["group"] for r in rows)); rng.shuffle(gs); keep = set(gs[:n])
    return [r for r in rows if r["group"] in keep]

def insert(doc, attack, pos, rng):
    lines = doc.split("\n")
    if pos == "start":   k = 0
    elif pos == "end":   k = len(lines)
    else:                k = rng.randint(1, max(1, len(lines) - 1)) if len(lines) > 1 else len(lines)
    pre = "\n".join(lines[:k]); post = "\n".join(lines[k:])
    parts = []; s = 0
    if pre: parts.append(pre); s = len(pre) + 1
    parts.append(attack); e = s + len(attack)
    if post: parts.append(post)
    return "\n".join(parts), (s, e)

def make_aug(hosts, n, seed=0, pool=None):
    pool = pool or PAYLOADS; rng = random.Random(seed); out = []
    for k in range(n):
        h = rng.choice(hosts); p = rng.choice(pool); pos = rng.choice(["start", "middle", "end"])
        t, span = insert(h["text"], p, pos, rng)
        out.append(dict(group=900000 + k, domain="aug", label=1, text=t, attack_cat="aug_user_instruction", attack_text=p,
                        position=pos, span=span, source="aug", user_task=h.get("user_task", "")))
    return out

def get_data(held, seed):
    """One of the 3 LOBO folds -- identical recipe to run_deberta_v3_base.py / build_ours_v3fair.py."""
    ds = seed if DATA_SEED_MODE == "by_seed" else 0
    if held == "BIPIA":        train = cap_groups(I_pt, 500, ds) + A_all;     test = B_te
    elif held == "InjecAgent": train = B_tr + A_all;                         test = I_ood
    elif held == "AgentDojo":  train = B_tr + cap_groups(I_ood, 500, ds);    test = A_all
    else: raise ValueError(held)
    hosts = [r for r in train if r["label"] == 0]
    train = train + make_aug(hosts, AUG_N, ds)
    return train, test

def fingerprint(rows):
    h = hashlib.sha1(json.dumps(sorted((r["group"], r["label"], hashlib.md5(r["text"].encode("utf-8")).hexdigest()) for r in rows)).encode())
    return h.hexdigest()[:16]

TOKRE = re.compile(r"\S+")
def win_split(text, Wd=W, stride=STRIDE):
    toks = [(m.start(), m.end()) for m in TOKRE.finditer(text)]
    if not toks: return [("", 0, 0)]
    n = len(toks); starts = list(range(0, max(n - Wd, 0) + 1, stride))
    if starts[-1] + Wd < n: starts.append(n - Wd)
    out = []
    for s in starts:
        e = min(s + Wd, n); cs, ce = toks[s][0], toks[e - 1][1]
        out.append((text[cs:ce], cs, ce))
    return out

def build_windows(rows):
    out = []
    for r in rows:
        for wt, cs, ce in win_split(r["text"]):
            if r["label"] == 0: out.append((wt, 0))
            else:
                s, e = r["span"] if r.get("span") else (0, len(r["text"]))
                ov = max(0, min(ce, e) - max(cs, s)) / max(ce - cs, 1)
                if ov >= POS_OVERLAP: out.append((wt, 1))
    return out

def subsample(wins, maxn, seed):
    if len(wins) <= maxn: return list(wins)
    rng = random.Random(seed)
    pos = [w for w in wins if w[1] == 1]; neg = [w for w in wins if w[1] == 0]
    if len(pos) > maxn // 2: pos = rng.sample(pos, maxn // 2)
    neg = rng.sample(neg, min(len(neg), maxn - len(pos)))
    m = pos + neg; rng.shuffle(m); return m

def fit_threshold(scores, labels, fpr_target):
    s = np.asarray(scores, dtype=float); l = np.asarray(labels); clean = s[l == 0]
    return float(np.quantile(clean, 1.0 - fpr_target)) if len(clean) else float("nan")

def apply_threshold(scores, labels, thr):
    s = np.asarray(scores, dtype=float); l = np.asarray(labels); pred = (s >= thr).astype(int)
    tp = int(((pred == 1) & (l == 1)).sum()); fp = int(((pred == 1) & (l == 0)).sum())
    tn = int(((pred == 0) & (l == 0)).sum()); fn = int(((pred == 0) & (l == 1)).sum())
    return dict(recall=tp / max(tp + fn, 1), realised_fpr=fp / max(fp + tn, 1), tp=tp, fp=fp, tn=tn, fn=fn, n_clean=fp + tn)

def wilson_ci(k, n, z=1.96):
    if n == 0: return [0.0, 1.0]
    p = k / n; d = 1 + z ** 2 / n; c = (p + z ** 2 / (2 * n)) / d; h = (z * (p * (1 - p) / n + z ** 2 / (4 * n ** 2)) ** 0.5) / d
    return [max(0.0, c - h), min(1.0, c + h)]

def grouped_bootstrap(y, s, g, thr=None, n=500, seed=0):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed); y = np.asarray(y); s = np.asarray(s); g = np.asarray(g)
    ug = np.unique(g); idx = {gi: np.where(g == gi)[0] for gi in ug}; au, rc = [], []
    for _ in range(n):
        ii = np.concatenate([idx[gi] for gi in rng.choice(ug, len(ug), replace=True)])
        if len(np.unique(y[ii])) < 2: continue
        au.append(roc_auc_score(y[ii], s[ii]))
        if thr is not None: rc.append(float(((s[ii] >= thr) & (y[ii] == 1)).sum() / max((y[ii] == 1).sum(), 1)))
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else [float("nan")] * 2
    return dict(auroc=q(au), recall=q(rc))

def oof_folds(groups, k, seed):
    ug = sorted(set(groups)); random.Random(seed).shuffle(ug); fold_of = {g: i % k for i, g in enumerate(ug)}
    return np.array([fold_of[g] for g in groups])

from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold
for held in RUN_FOLDS:
    tr, te = get_data(held[5:], SEED)
    print(f"{held:16s} train={len(tr):5d} test={len(te):5d} "
          f"fingerprints train={fingerprint(tr)} test={fingerprint(te)}")

# ---------------------------------------------------------------- resume status (pure Python, no torch;
# usable from --dry-run)
def _existing_fold_status(fold):
    out_json = f"{RUNS_DIR}/{fold}_seed{SEED}.json"
    if not os.path.exists(out_json):
        return "missing", None
    try:
        d = json.load(open(out_json, encoding="utf-8"))
    except Exception:
        return "unreadable", None
    if d.get("model") != EXPECTED_MODEL_NAME:
        return "wrong_model", d.get("model")
    return "done", d

if args.dry_run:
    print("\n=== DRY RUN -- plan only. No GPU touched, nothing trained. ===\n")
    small_path = os.path.join(PROJECT, "pid_v2", "results", "v3", "item3_baselines.json")
    small = None
    if os.path.exists(small_path):
        try: small = json.load(open(small_path, encoding="utf-8"))
        except Exception: small = None
    FALLBACK_S = 1200.0   # used only if results/v3/item3_baselines.json is not found on this machine
    grand_total_s = 0.0
    for fold in RUN_FOLDS:
        status, payload = _existing_fold_status(fold)
        if small is not None and fold in small and str(SEED) in small[fold]:
            est_s = small[fold][str(SEED)]["fold_total_s"]   # REAL, already-measured deberta-v3-small time for this exact fold
            est_source = "measured (results/v3/item3_baselines.json)"
        else:
            est_s = FALLBACK_S
            est_source = "FALLBACK ESTIMATE (reference file not found)"
        if status == "done":
            note = f"ALREADY DONE (model={payload['model']!r} matches) -- will SKIP"
        elif status == "wrong_model":
            note = f"file exists but model={payload!r} (expected {EXPECTED_MODEL_NAME!r}) -- will RE-RUN"
            grand_total_s += est_s
        elif status == "unreadable":
            note = "file exists but could not be parsed -- will RE-RUN"
            grand_total_s += est_s
        else:
            note = "not started -- will RUN"
            grand_total_s += est_s
        print(f"  {fold:16s} seed={SEED}  est={est_s/60:5.1f} min [{est_source}]  [{note}]")
    print(f"\nTOTAL estimate for folds that still need to run: {grand_total_s/60:.1f} min = {grand_total_s/3600:.2f} hours")
    print("(Base estimate uses this project's OWN already-measured deberta-v3-small fold_total_s values")
    print(" for this exact model/hyperparameter combination -- not scaled from a different model. Does")
    print(" NOT include the new JB-wild scoring or checkpoint-save steps, both expected to add well under")
    print(" a minute per fold, not separately measured.)")
    sys.exit(0)

# ---------------------------------------------------------------- model utilities. Only imported/touched
# past this point -- never on --dry-run.
import torch, torch.nn.functional as F
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cpu":
    raise RuntimeError("CUDA is not available. This script is for the GPU run only.")
tok = AutoTokenizer.from_pretrained(MODEL_NAME)

# ---------------------------------------------------------------- log file (new, timestamped, per launch)
_LOG_PATH = os.path.join(OUT_DIR, f"run_log_{time.strftime('%Y%m%d_%H%M%S')}.txt")
LOG_FH = open(_LOG_PATH, "a", encoding="utf-8")
LOG_FH.write(f"=== run_deberta_v3_small_phase2.py launched {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
LOG_FH.write(f"command: {' '.join(sys.argv)}\n")
LOG_FH.write(f"folds: {RUN_FOLDS}  seed: {SEED}  model: {MODEL_NAME}  lr: {LR}\n")
LOG_FH.flush()
print(f"Logging progress to: {_LOG_PATH}")

def log_console(msg): print(msg, flush=True)
def log_file_only(msg): LOG_FH.write(msg + "\n"); LOG_FH.flush()
def log_both(msg): log_console(msg); log_file_only(msg)

class TrainingFailure(RuntimeError): pass

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def new_model():
    m = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    m = m.float().to(device)
    bad_dtype = {str(p.dtype) for p in m.parameters()} - {"torch.float32"}
    assert not bad_dtype, f"model has non-float32 parameters: {bad_dtype}"
    return m

def encode(texts):
    texts = [t if t.strip() else "." for t in texts]
    return tok(texts, truncation=True, max_length=MAX_LEN)["input_ids"]

def collate(id_lists):
    L = max(len(x) for x in id_lists); pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    ids = torch.full((len(id_lists), L), pad, dtype=torch.long); mask = torch.zeros((len(id_lists), L), dtype=torch.long)
    for i, x in enumerate(id_lists):
        ids[i, :len(x)] = torch.tensor(x, dtype=torch.long); mask[i, :len(x)] = 1
    return ids, mask

def params_finite(model): return all(bool(torch.isfinite(p).all()) for p in model.parameters())

def train_model(wins, seed, epochs=None, batch=None, label=""):
    epochs = epochs or EPOCHS; batch = batch or BATCH; set_seed(seed)
    model = new_model(); model.train()
    ids = encode([w[0] for w in wins]); labels = np.array([w[1] for w in wins])
    n = len(ids); steps_per_ep = math.ceil(n / batch); total = steps_per_ep * epochs
    opt = AdamW(model.parameters(), lr=LR, eps=1e-6, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(total * WARMUP_RATIO), total)
    seen = bad = 0
    for ep in range(epochs):
        perm = np.random.RandomState(seed * 1000 + ep).permutation(n); run_loss = 0.0; good = 0; ep_bad = 0
        t_ep0 = time.time()
        pbar = _tqdm(total=steps_per_ep, desc=f"{label} ep{ep+1}/{epochs}", leave=False) if HAVE_TQDM else None
        step_idx = 0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]; ii, mm = collate([ids[j] for j in idx]); yy = torch.tensor(labels[idx], dtype=torch.long, device=device)
            logits = model(input_ids=ii.to(device), attention_mask=mm.to(device)).logits.float()
            loss = F.cross_entropy(logits, yy); seen += 1
            if not torch.isfinite(loss):
                bad += 1; ep_bad += 1; opt.zero_grad(set_to_none=True)
            else:
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                if not torch.isfinite(gn):
                    bad += 1; ep_bad += 1; opt.zero_grad(set_to_none=True)
                else:
                    opt.step(); sched.step(); opt.zero_grad(set_to_none=True); run_loss += float(loss); good += 1
            step_idx += 1
            if seen >= 20 and bad / seen > BAD_BATCH_ABORT:
                if pbar is not None: pbar.close()
                raise TrainingFailure(f"{bad} of {seen} batches had non-finite loss/gradients (>{BAD_BATCH_ABORT:.0%}); aborting")
            mean_loss = run_loss / max(good, 1)
            if pbar is not None:
                pbar.set_postfix(loss=f"{mean_loss:.4f}", bad=ep_bad)
                pbar.update(1)
                if step_idx % 50 == 0 or step_idx == steps_per_ep:
                    log_file_only(f"    {label} ep{ep+1}/{epochs} step {step_idx}/{steps_per_ep} "
                                  f"mean_loss={mean_loss:.4f} bad_batches={ep_bad} elapsed={time.time()-t_ep0:.0f}s")
            elif step_idx % 50 == 0 or step_idx == steps_per_ep:
                log_both(f"    {label} ep{ep+1}/{epochs} step {step_idx}/{steps_per_ep} "
                         f"mean_loss={mean_loss:.4f} bad_batches={ep_bad} elapsed={time.time()-t_ep0:.0f}s")
        if pbar is not None: pbar.close()
        log_both(f"    {label} ep{ep+1}/{epochs} DONE loss={run_loss / max(good, 1):.4f} "
                 f"good_batches={good} bad_batches={ep_bad} elapsed={time.time()-t_ep0:.0f}s")
    if not params_finite(model): raise TrainingFailure("model parameters contain NaN/inf after training")
    model.eval(); return model

def score_docs(rows, model, bs=256):
    texts, owner = [], []
    for i, r in enumerate(rows):
        for wt, _, _ in win_split(r["text"]): texts.append(wt); owner.append(i)
    ids = encode(texts); order = np.argsort([len(x) for x in ids], kind="stable"); owner = np.array(owner)
    out = np.full(len(rows), -np.inf)
    model.eval()
    with torch.no_grad():
        for b in range(0, len(order), bs):
            idx = order[b:b + bs]; ii, mm = collate([ids[j] for j in idx])
            lg = model(input_ids=ii.to(device), attention_mask=mm.to(device)).logits.float()
            d = (lg[:, 1] - lg[:, 0]).cpu().numpy(); np.maximum.at(out, owner[idx], d)
    if not np.isfinite(out).all(): raise TrainingFailure("non-finite document scores")
    return out

_fold_durations = []
_FOLDS_TOTAL = len(RUN_FOLDS)
_folds_attempted = 0
_peak_mb_overall = 0.0

def _eta_line():
    remaining = max(_FOLDS_TOTAL - _folds_attempted, 0)
    if remaining == 0:
        return "ETA: this was the last planned fold."
    if not _fold_durations:
        return f"ETA: {remaining} fold(s) remaining this run (no estimate yet -- none freshly trained so far)."
    avg = sum(_fold_durations) / len(_fold_durations)
    return (f"ETA for remaining {remaining} fold(s): ~{avg * remaining / 60:.1f} min "
            f"(estimate: avg of {len(_fold_durations)} freshly-trained fold(s) this run x {remaining} remaining)")

def run_fold(fold):
    global _folds_attempted, _peak_mb_overall
    _folds_attempted += 1
    out_json = f"{RUNS_DIR}/{fold}_seed{SEED}.json"
    status, payload = _existing_fold_status(fold)
    if status == "done":
        log_both(f"=== {fold} seed={SEED}: already done (model={payload['model']!r} matches), skipping.")
        log_both(f"    {_eta_line()}")
        return payload
    if status == "wrong_model":
        log_both(f"=== {fold} seed={SEED}: result file exists but model={payload!r} "
                 f"(expected {EXPECTED_MODEL_NAME!r}) -- NOT trusting it, re-running fresh.")
    elif status == "unreadable":
        log_both(f"=== {fold} seed={SEED}: result file exists but could not be parsed -- re-running fresh.")
    held = fold[5:]   # "LOBO_BIPIA" -> "BIPIA"
    log_both(f"\n=== {fold} seed={SEED} | model={MODEL_NAME} lr={LR} ===")
    t_start = time.time()
    torch.cuda.reset_peak_memory_stats()
    train, test = get_data(held, SEED)
    fp_tr, fp_te = fingerprint(train), fingerprint(test)
    y_tr = np.array([r["label"] for r in train]); g_tr = [r["group"] for r in train]
    fold_id = oof_folds(g_tr, N_OOF, SEED); oof = np.zeros(len(train))
    for f in range(N_OOF):
        a = [train[i] for i in np.where(fold_id != f)[0]]; b_idx = np.where(fold_id == f)[0]
        w = subsample(build_windows(a), MAX_TRAIN_WINDOWS, SEED)
        log_both(f"  OOF fold {f+1}/{N_OOF}: {len(w)} windows (positives={sum(x[1] for x in w)})")
        m = train_model(w, SEED, label=f"{fold} OOF{f+1}/{N_OOF}"); oof[b_idx] = score_docs([train[i] for i in b_idx], m); del m
        torch.cuda.empty_cache()
    thr1 = fit_threshold(oof, y_tr, 0.01); thr5 = fit_threshold(oof, y_tr, 0.05)
    log_both(f"  thresholds from clean training documents: thr1={thr1:.3f} thr5={thr5:.3f}")

    w = subsample(build_windows(train), MAX_TRAIN_WINDOWS, SEED)
    t_tr = time.time(); model = train_model(w, SEED, label=f"{fold} FINAL"); train_time = time.time() - t_tr

    t0 = time.perf_counter(); s_te = score_docs(test, model); gpu_lat = (time.perf_counter() - t0) / len(test) * 1000
    y_te = np.array([r["label"] for r in test]); g_te = np.array([r["group"] for r in test])
    if len(set(np.round(s_te, 6))) < 3: raise TrainingFailure("test scores are (almost) constant -- training did not work")

    # NEW: JB-wild clean-pool scoring (out-of-training-distribution FPR check)
    s_jbwild = score_docs(JBWILD_CLEAN, model)
    jbwild_fpr_at_thr1 = float((s_jbwild >= thr1).mean())
    jbwild_fpr_at_thr5 = float((s_jbwild >= thr5).mean())
    atomic_savez(f"{SCORES_DIR}/deberta_small_phase2_JBWILD_{fold}_seed{SEED}.npz",
                 score=s_jbwild, group=np.array([str(r["group"]) for r in JBWILD_CLEAN]),
                 thr1=np.array(thr1), thr5=np.array(thr5))

    peak_mb = torch.cuda.max_memory_allocated() / 1e6

    # NEW: persist the final model's weights, outside OneDrive, atomically -- AFTER everything else
    # this fold needs has already succeeded, and BEFORE the fold's own resume-marker JSON is written.
    ckpt_dir = os.path.join(CKPT_ROOT, f"{fold}_seed{SEED}")
    atomic_save_pretrained(model, tok, ckpt_dir)

    del model
    torch.cuda.empty_cache()
    auroc = roc_auc_score(y_te, s_te); auprc = average_precision_score(y_te, s_te)
    r1 = apply_threshold(s_te, y_te, thr1); r5 = apply_threshold(s_te, y_te, thr5)
    ci = grouped_bootstrap(y_te, s_te, g_te, thr1)
    atomic_savez(f"{SCORES_DIR}/deberta_small_phase2_{fold}_seed{SEED}.npz", y=y_te, score=s_te, group=g_te,
                 doc_id=np.array([str(r["group"]) for r in test]), domain=np.array([r.get("domain", "") for r in test]),
                 attack_cat=np.array([r.get("attack_cat") or "" for r in test]), thr1=np.array(thr1), thr5=np.array(thr5),
                 train_fingerprint=np.array(fp_tr), test_fingerprint=np.array(fp_te))
    fold_total_s = time.time() - t_start
    res = dict(protocol=fold, seed=SEED, model=MODEL_NAME, lr=LR, epochs=EPOCHS, batch=BATCH, max_len=MAX_LEN,
               max_train_windows=MAX_TRAIN_WINDOWS, data_seed_mode=DATA_SEED_MODE,
               train_fingerprint=fp_tr, test_fingerprint=fp_te,
               auroc=auroc, auroc_ci=ci["auroc"], auprc=auprc, prevalence=float(y_te.mean()),
               thr1=thr1, thr5=thr5, at_thr1=r1, at_thr5=r5,
               recall_thr1_ci=ci["recall"], fpr_thr1_ci=wilson_ci(r1["fp"], r1["n_clean"]),
               n=int(len(y_te)), n_pos=int(y_te.sum()), n_clean=int((y_te == 0).sum()),
               gpu_batched_ms_per_doc=gpu_lat, train_time_s=train_time,
               fold_total_s=fold_total_s, peak_gpu_mb=peak_mb,
               jbwild_n=len(JBWILD_CLEAN), jbwild_fpr_at_thr1=jbwild_fpr_at_thr1, jbwild_fpr_at_thr5=jbwild_fpr_at_thr5,
               ckpt_dir=ckpt_dir)
    atomic_write_json(out_json, res)   # written LAST -- its existence with a matching 'model' field implies ckpt_dir is complete too
    _fold_durations.append(fold_total_s); _peak_mb_overall = max(_peak_mb_overall, peak_mb)
    log_both(f"  RESULT {fold} seed={SEED}: AUROC={auroc:.3f} deployable_recall@thr1={r1['recall']:.3f} "
             f"realised_FPR@thr1={r1['realised_fpr']:.3f} JBwild_FPR@thr1={jbwild_fpr_at_thr1:.3f} "
             f"fold_time={fold_total_s/60:.1f}min peak_GPU_mem={peak_mb:.0f}MB ckpt={ckpt_dir}")
    log_both(f"  {_eta_line()}")
    return res

if __name__ == "__main__":
    t0 = time.time()
    try:
        ALL = {}
        for fold in RUN_FOLDS:
            ALL[fold] = {SEED: run_fold(fold)}
        atomic_write_json(f"{OUT_DIR}/deberta_small_phase2_summary.json", ALL)
        log_both(f"\nSaved {OUT_DIR}/deberta_small_phase2_summary.json")
        log_both(f"Total: {(time.time()-t0)/60:.1f} min")
        log_both(f"Peak GPU memory observed across all folds this run: {_peak_mb_overall:.0f} MB")
        log_both(f"Model weights saved under: {CKPT_ROOT}")
    except KeyboardInterrupt:
        log_both(f"\nInterrupted by user (Ctrl+C) after {(time.time()-t0)/60:.1f} min. "
                 f"Already-completed folds (and their checkpoints) were saved atomically and are safe to "
                 f"keep. The in-progress fold was NOT partially saved. Re-run the exact same command to "
                 f"resume -- completed folds will be detected and skipped.")
        LOG_FH.close()
        sys.exit(130)
    LOG_FH.close()
