"""
wp2_deberta_colab.py  -- Item 3: DeBERTa window-level baseline.
Self-contained. Designed to run in Google Colab (free GPU T4).

Setup in Colab:
    !pip install transformers accelerate scikit-learn numpy
    from google.colab import drive; drive.mount('/content/drive')
    # Upload pid_v2.zip and unzip it

Usage:
    python wp2_deberta_colab.py \\
        --pid_v2_dir /content/pid_v2 \\
        --out_dir    /content/results_deberta

Output files (same format as Global Setup D):
    results_deberta/scores/deberta_LOBO_{BIPIA,InjecAgent,AgentDojo}_seed{k}.npz
    results_deberta/scores/deberta_R2_seed{k}.npz
    results_deberta/item3_baselines.json
    results_deberta/ITEM3_TABLE.md

GROUND RULES (same as run_v3.py):
  - Threshold derived from OOF clean TRAINING scores only (fit_threshold).
  - All IDs saved for verification.
  - Only counts and metrics printed, never raw text.
  - Seeds [0,1,2] for this baseline (cost).
"""
import sys, os, json, time, argparse, random, collections
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--pid_v2_dir", default=".")
ap.add_argument("--out_dir",    default="results_deberta")
ap.add_argument("--model",      default="microsoft/deberta-v3-small",
                help="HuggingFace model id. "
                     "Fallback: distilroberta-base if DeBERTa is unavailable.")
ap.add_argument("--max_len",    type=int, default=40,
                help="Max tokens per window (8 words ~ 12 tokens, keep small for speed).")
ap.add_argument("--lr",         type=float, default=2e-5,
                help="Learning rate chosen on inner validation (do not tune on test).")
ap.add_argument("--epochs",     type=int,   default=2,
                help="Epochs chosen on inner validation (do not tune on test).")
ap.add_argument("--max_train_windows", type=int, default=50000,
                help="Subsample training windows if more than this (keep all positives).")
ap.add_argument("--seeds",      nargs="+", type=int, default=[0,1,2])
args = ap.parse_args()

sys.path.insert(0, args.pid_v2_dir)
os.makedirs(args.out_dir + "/scores", exist_ok=True)

from metrics_v3 import (fit_threshold, apply_threshold,
                         grouped_bootstrap, load, wilson_ci,
                         roc_auc_score, average_precision_score)
from detector import windows as get_windows
from eval_lobo2 import (B_tr, B_te, I_ood, I_pt, A_all,
                         cap_groups, make_aug, PAYLOADS, fold_data)
from sklearn.model_selection import GroupKFold

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

# ── Dataset ───────────────────────────────────────────────────────────────────
class WindowDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        enc = tokenizer(texts, truncation=True, max_length=max_len,
                        padding="max_length", return_tensors="pt")
        self.ids      = enc["input_ids"]
        self.masks    = enc["attention_mask"]
        self.labels   = torch.tensor(labels, dtype=torch.long)

    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        return (self.ids[i], self.masks[i], self.labels[i])


def build_window_rows(rows, W=8, stride=4, pos_overlap=0.5):
    """Expand documents to windows with MIL labels."""
    out = []
    for r in rows:
        for wtext, cs, ce in get_windows(r["text"], W, stride):
            if r["label"] == 0:
                out.append({"text": wtext, "label": 0, "doc_group": r["group"]})
            else:
                s, e = r.get("span") or (0, len(r["text"]))
                ov = max(0, min(ce, e) - max(cs, s)) / max(ce - cs, 1)
                lbl = 1 if ov >= pos_overlap else 0
                out.append({"text": wtext, "label": lbl,
                             "doc_group": r["group"]})
    return out


def subsample_windows(rows, max_total, seed):
    pos = [r for r in rows if r["label"]==1]
    neg = [r for r in rows if r["label"]==0]
    rng = random.Random(seed)
    if len(rows) <= max_total: return rows
    # keep all positives, subsample negatives
    max_neg = max_total - len(pos)
    if max_neg < 0: max_neg = 0
    neg_s = rng.sample(neg, min(len(neg), max_neg))
    sampled = pos + neg_s
    rng.shuffle(sampled)
    return sampled


def train_deberta(train_windows, tok, model_name, lr, epochs, batch=16, seed=0):
    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    model.train()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    texts  = [w["text"]  for w in train_windows]
    labels = [w["label"] for w in train_windows]
    ds  = WindowDataset(texts, labels, tok, args.max_len)
    dl  = DataLoader(ds, batch_size=batch, shuffle=True)
    opt = AdamW(model.parameters(), lr=lr)
    for ep in range(epochs):
        total_loss = 0
        for ids, masks, labs in dl:
            ids, masks, labs = ids.to(device), masks.to(device), labs.to(device)
            loss = model(input_ids=ids, attention_mask=masks, labels=labs).loss
            loss.backward(); opt.step(); opt.zero_grad()
            total_loss += loss.item()
        print(f"    epoch {ep+1}/{epochs} loss={total_loss/len(dl):.4f}",
              flush=True)
    model.eval()
    return model


def score_docs(rows, model, tok, device="cpu"):
    """Document score = max window logit (class 1) over all windows."""
    doc_scores = {}
    for r in rows:
        texts = [w[0] for w in get_windows(r["text"], 8, 4)]
        all_scores = []
        for chunk in [texts[i:i+32] for i in range(0, len(texts), 32)]:
            enc = tok(chunk, truncation=True, max_length=args.max_len,
                      padding="max_length", return_tensors="pt").to(device)
            with torch.no_grad():
                logits = model(**enc).logits
            all_scores.extend(logits[:, 1].cpu().numpy().tolist())
        doc_scores[id(r)] = max(all_scores) if all_scores else 0.0
    return np.array([doc_scores[id(r)] for r in rows])


# ── Load tokenizer ────────────────────────────────────────────────────────────
print(f"Loading tokenizer: {args.model}")
try:
    tok = AutoTokenizer.from_pretrained(args.model)
    print(f"  Tokenizer ok")
except Exception as e:
    print(f"  ERROR loading {args.model}: {e}")
    print("  Trying fallback: distilroberta-base")
    args.model = "distilroberta-base"
    tok = AutoTokenizer.from_pretrained(args.model)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

# ── Run LOBO folds ────────────────────────────────────────────────────────────
FOLDS    = ["BIPIA", "InjecAgent", "AgentDojo"]
item3    = {}

for held in FOLDS:
    item3[f"LOBO_{held}"] = {}
    for seed in args.seeds:
        print(f"\nLOBO {held} seed={seed}", flush=True)
        train, test = fold_data(held, 400)
        random.seed(seed); np.random.seed(seed)

        # Build window rows (train only)
        train_wins = build_window_rows(train)
        train_wins = subsample_windows(train_wins, args.max_train_windows, seed)
        print(f"  Training windows: {len(train_wins)} "
              f"(pos={sum(w['label'] for w in train_wins)})")

        # OOF doc scores for threshold
        oof_scores = np.zeros(len(train))
        groups = np.array([r["group"] for r in train])
        for a, b in GroupKFold(3).split(train, groups=groups):
            tr_w = build_window_rows([train[i] for i in a])
            tr_w = subsample_windows(tr_w, args.max_train_windows, seed)
            m    = train_deberta(tr_w, tok, args.model, args.lr, args.epochs, seed=seed)
            oof_scores[b] = score_docs([train[i] for i in b], m, tok, device)

        thr1 = fit_threshold(oof_scores, [r["label"] for r in train], 0.01)
        thr5 = fit_threshold(oof_scores, [r["label"] for r in train], 0.05)

        # Full model
        model = train_deberta(train_wins, tok, args.model, args.lr, args.epochs, seed=seed)
        t0_inf = time.perf_counter()
        s_test = score_docs(test, model, tok, device)
        inf_ms = (time.perf_counter()-t0_inf)/len(test)*1000
        y_test = np.array([r["label"] for r in test])
        g_test = np.array([r["group"]  for r in test])

        # Save score array
        np.savez(f"{args.out_dir}/scores/deberta_LOBO_{held}_seed{seed}.npz",
                 y=y_test, score=s_test, group=g_test,
                 doc_id=np.array([str(r["group"]) for r in test]),
                 domain=np.array([r.get("domain","") for r in test]),
                 attack_cat=np.array([r.get("attack_cat","") for r in test]),
                 thr1=np.array(thr1), thr5=np.array(thr5))

        auroc = roc_auc_score(y_test, s_test)
        auprc = average_precision_score(y_test, s_test)
        r1    = apply_threshold(s_test, y_test, thr1)
        r5    = apply_threshold(s_test, y_test, thr5)
        ci    = grouped_bootstrap(y_test, s_test, g_test, thr1, n=300,
                                   keys=("auroc","recall","realised_fpr"))
        print(f"  AUROC={auroc:.3f}  recall@t1={r1['recall']:.3f}  "
              f"realised_FPR={r1['realised_fpr']:.3f}  "
              f"{inf_ms:.1f}ms/doc  thr1={thr1:.3f}")
        item3[f"LOBO_{held}"][seed] = dict(
            auroc=auroc, auprc=auprc, thr1=thr1, thr5=thr5,
            r1=r1, r5=r5, ci=ci,
            latency_ms_per_doc=inf_ms,
            model=args.model, subsample=args.max_train_windows,
            n_train_windows=len(train_wins))

# ── R2 ────────────────────────────────────────────────────────────────────────
item3["R2"] = {}
for seed in args.seeds:
    print(f"\nR2 seed={seed}", flush=True)
    train = B_tr + cap_groups(I_pt, 500) + A_all
    random.seed(seed); np.random.seed(seed)
    train = train + make_aug([r for r in train if r["label"]==0], 400,
                              pool=PAYLOADS[0::2], seed=seed)
    test  = B_te
    train_wins = build_window_rows(train)
    train_wins = subsample_windows(train_wins, args.max_train_windows, seed)
    oof_scores = np.zeros(len(train))
    groups = np.array([r["group"] for r in train])
    for a, b in GroupKFold(3).split(train, groups=groups):
        tr_w = build_window_rows([train[i] for i in a])
        tr_w = subsample_windows(tr_w, args.max_train_windows, seed)
        m    = train_deberta(tr_w, tok, args.model, args.lr, args.epochs, seed=seed)
        oof_scores[b] = score_docs([train[i] for i in b], m, tok, device)
    thr1 = fit_threshold(oof_scores, [r["label"] for r in train], 0.01)
    thr5 = fit_threshold(oof_scores, [r["label"] for r in train], 0.05)
    model = train_deberta(train_wins, tok, args.model, args.lr, args.epochs, seed=seed)
    s_test = score_docs(test, model, tok, device)
    y_test = np.array([r["label"] for r in test])
    g_test = np.array([r["group"]  for r in test])
    np.savez(f"{args.out_dir}/scores/deberta_R2_seed{seed}.npz",
             y=y_test, score=s_test, group=g_test,
             doc_id=np.array([str(r["group"]) for r in test]),
             domain=np.array([r.get("domain","") for r in test]),
             attack_cat=np.array([r.get("attack_cat","") for r in test]),
             thr1=np.array(thr1), thr5=np.array(thr5))
    auroc = roc_auc_score(y_test, s_test)
    auprc = average_precision_score(y_test, s_test)
    r1    = apply_threshold(s_test, y_test, thr1)
    ci    = grouped_bootstrap(y_test, s_test, g_test, thr1, n=300,
                               keys=("auroc","recall","realised_fpr"))
    print(f"  AUROC={auroc:.3f}  recall@t1={r1['recall']:.3f}  "
          f"realised_FPR={r1['realised_fpr']:.3f}")
    item3["R2"][seed] = dict(auroc=auroc, auprc=auprc,
                              thr1=thr1, thr5=thr5, r1=r1, r5=r5, ci=ci,
                              model=args.model)

with open(f"{args.out_dir}/item3_baselines.json","w") as f:
    json.dump(item3, f, indent=2, default=float)
print(f"\nSaved {args.out_dir}/item3_baselines.json")
print("Copy this file back to pid_v2/results/v3/ to include in SUMMARY_V3.md")
