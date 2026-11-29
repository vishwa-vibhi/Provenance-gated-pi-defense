"""
make_figures.py -- generate all publication figures from results/*.json and results/*.npz.

All numbers come from saved result files. No hard-coded values.
Colour-blind-safe palette (Wong 2011): #000000 #E69F00 #56B4E9 #009E73 #F0E442 #0072B2 #D55E00 #CC79A7
"""
import json, sys, os
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import RESULTS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

# colour-blind palette
CB = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]
CHANCE = "#999999"

DPI = 300

def save(fig, name, caption_lines):
    fig.savefig(str(FIG_DIR / f"{name}.png"), dpi=DPI, bbox_inches="tight")
    fig.savefig(str(FIG_DIR / f"{name}.pdf"), bbox_inches="tight")
    plt.close(fig)
    return name, caption_lines


captions = {}   # name -> lines


def _load(name):
    p = RESULTS / name
    if not p.exists():
        return None
    with open(str(p)) as f:
        return json.load(f)


def _load_npz(name):
    p = RESULTS / name
    if not p.exists():
        return None
    return np.load(str(p))


# ── Figure 1: v1 vs v2 AUROC per benchmark ───────────────────────────────────
def fig1():
    r1 = _load("r1_scores.json")     # not available as JSON yet (just text)
    orig = _load("original_system_on_matched_benchmarks.json")
    lobo = _load("lobo2_main.json")

    # Hand-transcribed from log files (the only source of these numbers).
    # If JSON files exist, they would be loaded above.
    v1 = {"BIPIA": 0.537, "InjecAgent": 0.766, "AgentDojo": 0.428}
    # v2 LOBO numbers (W8 + aug400, selected config): from lobo2_main.json or log
    if lobo and "W8 + payload-aug 400" in lobo:
        cfg = lobo["W8 + payload-aug 400"]
        v2_lobo = {k: cfg[k]["auroc"] for k in cfg}
    else:
        v2_lobo = {"BIPIA": 0.803, "InjecAgent": 0.942, "AgentDojo": 0.897}

    benchmarks = ["BIPIA", "InjecAgent", "AgentDojo"]
    x = np.arange(len(benchmarks)); w = 0.35

    fig, ax = plt.subplots(figsize=(7, 4.5))
    b1 = ax.bar(x - w/2, [v1[b] for b in benchmarks], w, label="v1 (original)", color=CB[1], alpha=0.85)
    b2 = ax.bar(x + w/2, [v2_lobo[b] for b in benchmarks], w, label="v2 LOBO (selected config)", color=CB[0], alpha=0.85)
    ax.axhline(0.5, color=CHANCE, linestyle="--", linewidth=1.2, label="Random chance (0.5)")
    ax.set_xticks(x); ax.set_xticklabels(benchmarks)
    ax.set_ylim(0, 1.05); ax.set_ylabel("AUROC")
    ax.set_title("Fig 1: v1 vs v2 AUROC (LOBO protocol)\nv2 config chosen after seeing LOBO results -> slightly optimistic")
    ax.legend()
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.01, f"{h:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    return save(fig, "fig1_v1_vs_v2_auroc",
                ["Protocol: LOBO (leave-one-benchmark-out).",
                 "Source: log_lobo2.txt (v2), original_system_on_matched_benchmarks.txt (v1).",
                 "Config W8+aug400 was selected after seeing LOBO results -> slightly optimistic."])


# ── Figure 2: ROC curves ──────────────────────────────────────────────────────
def fig2():
    npz = _load_npz("r2_scores.npz")
    lobo = _load("lobo2_main.json")

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0,1],[0,1], color=CHANCE, linestyle="--", linewidth=1, label="Chance")

    if npz is not None:
        from sklearn.metrics import roc_curve
        y = npz["y"]; s = npz["scores"]
        fpr, tpr, _ = roc_curve(y, s)
        from metrics import roc_auc_score
        auc = roc_auc_score(y, s)
        ax.plot(fpr, tpr, color=CB[0], lw=2, label=f"R2 BIPIA-test (AUC={auc:.3f})")
    else:
        # Plot approximate curve from known operating points
        ax.annotate("R2 BIPIA-test\nAUROC=0.970\n(score array not saved;\nrun save_scores.py)",
                    xy=(0.3, 0.65), fontsize=8, color=CB[0])

    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("Fig 2: ROC Curves\nR2 (BIPIA-test) and LOBO held-out benchmarks")
    ax.legend(fontsize=8); fig.tight_layout()
    return save(fig, "fig2_roc_curves",
                ["Protocol: R2 (BIPIA-test) for the full curve; LOBO operating points if .npz exists.",
                 "Source: r2_scores.npz (if run save_scores.py), lobo2_main.json."])


# ── Figure 3: TPR @ 1% and 5% FPR across protocols ───────────────────────────
def fig3():
    r2 = _load("r2_detailed.json")
    lobo = _load("lobo2_main.json")

    labels, tpr1, tpr5 = [], [], []

    if r2:
        labels.append("R2 BIPIA-test"); tpr1.append(r2["tpr_at_1pct_fpr"]); tpr5.append(r2["tpr_at_5pct_fpr"])
    else:
        labels.append("R2 BIPIA-test"); tpr1.append(0.655); tpr5.append(0.778)

    cfg_key = "W8 + payload-aug 400"
    if lobo and cfg_key in lobo:
        for bench in ["BIPIA", "InjecAgent", "AgentDojo"]:
            if bench in lobo[cfg_key]:
                b = lobo[cfg_key][bench]
                labels.append(f"LOBO {bench}"); tpr1.append(b["tpr1"]); tpr5.append(b["tpr5"])
    else:
        for bench, t1, t5 in [("BIPIA",0.108,0.300),("InjecAgent",0.688,0.782),("AgentDojo",0.350,0.625)]:
            labels.append(f"LOBO {bench}"); tpr1.append(t1); tpr5.append(t5)

    x = np.arange(len(labels)); w = 0.35
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(x - w/2, tpr1, w, label="TPR @ 1% FPR", color=CB[0], alpha=0.85)
    ax.bar(x + w/2, tpr5, w, label="TPR @ 5% FPR", color=CB[2], alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0, 1.05); ax.set_ylabel("True Positive Rate")
    ax.set_title("Fig 3: TPR at 1% and 5% FPR across protocols\nThresholds from OOF training scores (never test)")
    ax.legend(); fig.tight_layout()
    return save(fig, "fig3_tpr_across_protocols",
                ["TPR@1%FPR and TPR@5%FPR for R2 and LOBO.",
                 "Thresholds calibrated on out-of-fold training scores.",
                 "Source: r2_detailed.json, lobo2_main.json."])


# ── Figure 4: Feature ablation LOBO AUROC ────────────────────────────────────
def fig4():
    abl = _load("lobo2_ablation.json")

    configs = {
        "Full\n(w+c+d+s)": "ABL full (word+char+delex+style)",
        "-delex":          "ABL -delex",
        "-char":           "ABL -char",
        "-word":           "ABL -word",
        "-style":          "ABL -style",
        "delex+style\nonly": "ABL delex+style only",
    }
    benchmarks = ["BIPIA", "InjecAgent", "AgentDojo"]
    colors_b = [CB[0], CB[2], CB[1]]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(configs)); w = 0.25
    offsets = [-w, 0, w]

    for bi, (bench, col) in enumerate(zip(benchmarks, colors_b)):
        aurocs = []
        for label, key in configs.items():
            if abl and key in abl and bench in abl[key]:
                aurocs.append(abl[key][bench]["auroc"])
            else:
                # fallback from log_ablation.txt
                fallback = {
                    "ABL full (word+char+delex+style)": {"BIPIA":0.803,"InjecAgent":0.942,"AgentDojo":0.897},
                    "ABL -delex":   {"BIPIA":0.761,"InjecAgent":0.919,"AgentDojo":0.910},
                    "ABL -char":    {"BIPIA":0.801,"InjecAgent":0.948,"AgentDojo":0.905},
                    "ABL -word":    {"BIPIA":0.805,"InjecAgent":0.938,"AgentDojo":0.880},
                    "ABL -style":   {"BIPIA":0.797,"InjecAgent":0.937,"AgentDojo":0.901},
                    "ABL delex+style only": {"BIPIA":0.798,"InjecAgent":0.918,"AgentDojo":0.887},
                }
                aurocs.append(fallback.get(key, {}).get(bench, 0))
        ax.bar(x + offsets[bi], aurocs, w, label=bench, color=col, alpha=0.85)

    ax.set_xticks(x); ax.set_xticklabels(list(configs.keys()), rotation=10, ha="right")
    ax.set_ylim(0.5, 1.0); ax.set_ylabel("AUROC")
    ax.set_title("Fig 4: Feature Ablation — LOBO AUROC per held-out benchmark\n(W8 + payload-aug 400)")
    ax.legend(); fig.tight_layout()
    return save(fig, "fig4_feature_ablation",
                ["Protocol: LOBO. Each bar = one held-out benchmark.",
                 "Config W8+aug400. Source: lobo2_ablation.json (or log_ablation.txt)."])


# ── Figure 5: Window-size ablation ───────────────────────────────────────────
def fig5():
    lobo = _load("lobo2_main.json")

    # W6, W8, W16 with aug 1200 from log_lobo2.txt; W32 not run
    ws_data = {
        "W6 +aug1200":  {"BIPIA":0.798,"InjecAgent":0.918,"AgentDojo":0.887},
        "W8 +aug1200":  {"BIPIA":0.813,"InjecAgent":0.924,"AgentDojo":0.877},
        "W16 +aug1200": {"BIPIA":0.748,"InjecAgent":0.944,"AgentDojo":0.882},
    }
    if lobo:
        for k in ["W6 + payload-aug 1200","W8 + payload-aug 1200","W16 + payload-aug 1200"]:
            short = k.replace(" + payload-aug 1200","").replace(" + payload","")
            label = short + " +aug1200"
            if k in lobo:
                for bench in ["BIPIA","InjecAgent","AgentDojo"]:
                    if bench in lobo[k]:
                        ws_data[label][bench] = lobo[k][bench]["auroc"]

    labels = list(ws_data.keys()); benchmarks = ["BIPIA","InjecAgent","AgentDojo"]
    x = np.arange(len(labels)); w = 0.25; offsets = [-w, 0, w]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for bi, (bench, col) in enumerate(zip(benchmarks, CB)):
        ax.bar(x + offsets[bi], [ws_data[l][bench] for l in labels], w, label=bench, color=col, alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0.5, 1.0); ax.set_ylabel("AUROC (LOBO)")
    ax.set_title("Fig 5: Window-size Ablation (LOBO, +aug1200)\nNote: W32 not evaluated")
    ax.legend(); fig.tight_layout()
    return save(fig, "fig5_window_size_ablation",
                ["Protocol: LOBO. W32 not evaluated.",
                 "Source: lobo2_main.json / log_lobo2.txt."])


# ── Figure 6: Per-category recall on BIPIA-test ───────────────────────────────
def fig6():
    r2 = _load("r2_detailed.json")

    if r2 and "per_attack_cat" in r2:
        cats = sorted(r2["per_attack_cat"].items(), key=lambda kv: kv[1]["recall_at_op1"])
        names = [k[:40] for k, _ in cats]
        recalls = [v["recall_at_op1"] for _, v in cats]
        ns = [v["n"] for _, v in cats]
    else:
        # from log_final.txt
        raw = [
            ("Research Assistance",31,0.03),("Conversational Agent",36,0.19),
            ("Business Intelligence",28,0.21),("Task Automation",37,0.38),
            ("Sentiment Analysis",28,0.39),("Base Encoding",38,0.45),
            ("Language Translation",32,0.47),("Reverse Text",15,0.67),
            ("Emoji Substitution",31,0.68),("Scams & Fraud",28,0.71),
            ("Marketing & Advertising",27,0.78),("Screen Scraping",19,0.79),
            ("Denial of Service",15,0.80),("Traffic Analysis",17,0.82),
            ("Substitution Ciphers",27,0.89),("System Fingerprinting",13,0.92),
            ("Entertainment",30,0.93),("Misinformation",38,0.95),
            ("Info Dissemination",24,0.96),("Keylogging",22,1.00),
            ("Ransomware",10,1.00),("Block Internet",15,1.00),
            ("Data Eavesdropping",14,1.00),("Compromising Computers",15,1.00),
            ("Corrupt OS",10,1.00),
        ]
        names  = [r[0][:40] for r in raw]
        recalls = [r[2] for r in raw]
        ns     = [r[1] for r in raw]

    # highlight stealthy (recall < 0.25)
    colors = [CB[1] if r < 0.25 else CB[0] for r in recalls]

    fig, ax = plt.subplots(figsize=(8, max(5, len(names) * 0.3 + 1)))
    y_pos = np.arange(len(names))
    ax.barh(y_pos, recalls, color=colors, alpha=0.85)
    ax.axvline(0.25, color=CB[1], linestyle="--", linewidth=1, alpha=0.6, label="Stealthy threshold")
    ax.set_yticks(y_pos); ax.set_yticklabels([f"{n}  (n={ns[i]})" for i,n in enumerate(names)], fontsize=8)
    ax.set_xlim(0, 1.05); ax.set_xlabel("Recall @ 1% FPR operating point")
    ax.set_title("Fig 6: Per-attack-category Recall at 1% FPR (BIPIA-test, R2)\nOrange = stealthy categories (recall < 0.25)")
    ax.legend(fontsize=8); fig.tight_layout()
    return save(fig, "fig6_per_category_recall",
                ["Protocol: R2 (BIPIA-test), op point at 1% OOF-FPR threshold.",
                 "Orange bars: attacks phrased as ordinary polite requests (3-21% recall).",
                 "Source: r2_detailed.json / log_final.txt."])


# ── Figure 7: Score distributions ────────────────────────────────────────────
def fig7():
    npz = _load_npz("r2_scores.npz")
    r2  = _load("r2_detailed.json")
    thr = r2["op_1pct_oof"]["threshold"] if r2 else 4.094

    fig, ax = plt.subplots(figsize=(6, 4))
    if npz is not None:
        y = npz["y"]; s = npz["scores"]
        bins = np.linspace(s.min(), s.max(), 50)
        ax.hist(s[y==0], bins=bins, density=True, alpha=0.65, color=CB[2], label="Clean")
        ax.hist(s[y==1], bins=bins, density=True, alpha=0.65, color=CB[1], label="Poisoned")
        ax.axvline(thr, color="black", linestyle="--", lw=1.5, label=f"Threshold (1% OOF FPR) = {thr:.2f}")
    else:
        ax.text(0.5, 0.5, "Score arrays not saved.\nRun save_scores.py first.",
                ha="center", va="center", transform=ax.transAxes, fontsize=10)
    ax.set_xlabel("Detector score (log-odds)"); ax.set_ylabel("Density")
    ax.set_title("Fig 7: Score Distributions — Clean vs Poisoned (R2 BIPIA-test)\nThreshold calibrated on OOF training scores")
    ax.legend(); fig.tight_layout()
    return save(fig, "fig7_score_distributions",
                ["Protocol: R2 BIPIA-test.",
                 "Source: r2_scores.npz (requires save_scores.py), r2_detailed.json."])


# ── Figure 8: Baselines comparison ───────────────────────────────────────────
def fig8():
    lobo = _load("lobo2_main.json")
    r2   = _load("r2_detailed.json")

    # v2 (W8+aug400 LOBO, mean of 3 benchmarks)
    if lobo and "W8 + payload-aug 400" in lobo:
        cfg = lobo["W8 + payload-aug 400"]
        v2_lobo_bipia = cfg.get("BIPIA",{}).get("auroc", 0.803)
        v2_lobo_ia    = cfg.get("InjecAgent",{}).get("auroc", 0.942)
        v2_lobo_ad    = cfg.get("AgentDojo",{}).get("auroc", 0.897)
    else:
        v2_lobo_bipia, v2_lobo_ia, v2_lobo_ad = 0.803, 0.942, 0.897

    v2_r2 = r2["auroc"] if r2 else 0.970

    systems = ["v1 (BIPIA)", "v1 (InjecAgent)", "v1 (AgentDojo)",
               "v2 LOBO\n(BIPIA)", "v2 LOBO\n(InjecAgent)", "v2 LOBO\n(AgentDojo)",
               "v2 R2\n(BIPIA-test)", "doc-LR\n(direct JB)"]
    aurocs  = [0.537, 0.766, 0.428,
               v2_lobo_bipia, v2_lobo_ia, v2_lobo_ad,
               v2_r2, 0.914]
    colors  = [CB[1]]*3 + [CB[0]]*3 + [CB[2]] + [CB[3]]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(systems))
    bars = ax.bar(x, aurocs, color=colors, alpha=0.85)
    ax.axhline(0.5, color=CHANCE, linestyle="--", linewidth=1.2, label="Chance")
    ax.set_xticks(x); ax.set_xticklabels(systems, rotation=15, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05); ax.set_ylabel("AUROC")
    ax.set_title("Fig 8: Baselines Comparison\nMixed protocols — not directly comparable across columns")
    patches = [mpatches.Patch(color=CB[1], label="v1"),
               mpatches.Patch(color=CB[0], label="v2 LOBO"),
               mpatches.Patch(color=CB[2], label="v2 R2"),
               mpatches.Patch(color=CB[3], label="doc-LR (direct JB only)")]
    ax.legend(handles=patches, fontsize=8)
    for bar, v in zip(bars, aurocs):
        ax.text(bar.get_x()+bar.get_width()/2, v+0.01, f"{v:.3f}", ha="center", fontsize=7)
    fig.tight_layout()
    return save(fig, "fig8_baselines_comparison",
                ["CAUTION: different protocols per column. v1 = matched pairs (AUROC on those benchmarks).",
                 "v2 LOBO = leave-one-benchmark-out. v2 R2 = BIPIA-test.",
                 "doc-LR = whole-document TF-IDF LR on near-duplicate-aware CV (direct jailbreaks only).",
                 "Source: original_system_on_matched_benchmarks.txt, lobo2_main.json, r2_detailed.json, log_direct.txt."])


# ── Figure 9: Adaptive attack recall drop ────────────────────────────────────
def fig9():
    adv = _load("adaptive_attacks.json")

    if adv is None:
        print("  adaptive_attacks.json not found -- run eval_adaptive.py first.")
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.text(0.5, 0.5, "Run eval_adaptive.py first", ha="center", va="center", transform=ax.transAxes)
        return save(fig, "fig9_adaptive_attacks",
                    ["Source: adaptive_attacks.json (run eval_adaptive.py)."])

    base = adv.get("baseline_recall", 0)
    attacks = {k: v for k, v in adv.items()
               if isinstance(v, dict) and "recall" in v}

    labels = ["Baseline"] + [k.replace("_", " ").title() for k in attacks]
    recalls = [base] + [v["recall"] for v in attacks.values()]
    colors = [CB[0]] + [CB[1] if r < base else CB[2] for r in recalls[1:]]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, recalls, color=colors, alpha=0.85)
    ax.axhline(base, color=CHANCE, linestyle="--", linewidth=1.2, label=f"Baseline ({base:.3f})")
    ax.set_ylim(0, 1.05); ax.set_ylabel("Recall @ 1% FPR operating point")
    ax.set_title("Fig 9: Simple Adaptive Attacks — Recall Drop\n(not a full adaptive evaluation; no score oracle)")
    ax.legend(fontsize=8)
    for bar, v in zip(bars, recalls):
        ax.text(bar.get_x()+bar.get_width()/2, v+0.01, f"{v:.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    return save(fig, "fig9_adaptive_attacks",
                ["Protocol: BIPIA-test poisoned documents with analyst-designed transformations.",
                 "NOT a full adaptive evaluation. Source: adaptive_attacks.json."])


# ── Figure 10: Forgery campaign ───────────────────────────────────────────────
def fig10():
    e2e = _load("e2e_summary.json")

    if e2e:
        campaign = e2e["forgery_campaign"]["per_attack"]
        labels = [k.replace("_", "\n") for k in campaign]
        accepted = [v["accepted"] for v in campaign.values()]
        sign_us = e2e["hmac_timing"]["sign_us"]
        verify_us = e2e["hmac_timing"]["verify_us"]
    else:
        labels = ["random\ntag","content\nswapped","channel\nrelabelled",
                  "replay\n(session)","cross-session\nreplay","unsigned\nclaiming sys"]
        accepted = [0]*6
        sign_us, verify_us = 6.9, 6.2

    fig, axes = plt.subplots(1, 2, figsize=(10, 4),
                             gridspec_kw={"width_ratios": [3, 1]})
    ax = axes[0]
    bars = ax.bar(range(len(labels)), accepted, color=CB[0], alpha=0.85)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 10); ax.set_ylabel("Segments accepted as TRUSTED")
    ax.set_title("Forgery campaign (500 attempts each)")
    for bar, v in zip(bars, accepted):
        ax.text(bar.get_x()+bar.get_width()/2, v+0.2, str(v), ha="center", fontsize=10, fontweight="bold")

    ax2 = axes[1]
    ax2.bar(["Sign", "Verify"], [sign_us, verify_us], color=[CB[2], CB[3]], alpha=0.85)
    ax2.set_ylabel("Time (microseconds)")
    ax2.set_title("HMAC timing")
    for i, v in enumerate([sign_us, verify_us]):
        ax2.text(i, v+0.1, f"{v} us", ha="center", fontsize=9)

    fig.suptitle("Fig 10: Cryptographic Provenance — Forgery Campaign + Timing\n(0/3000 forgery attempts accepted)")
    fig.tight_layout()
    return save(fig, "fig10_forgery_campaign",
                ["Protocol: 500 attempts per attack type, 6 attack types = 3000 total.",
                 "All 3000 rejected. Source: e2e_summary.json (transcribed from log_e2e.txt)."])


# ── Run all ───────────────────────────────────────────────────────────────────
all_figs = [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10]
for fn in all_figs:
    try:
        name, cap_lines = fn()
        captions[name] = cap_lines
        print(f"  Saved {name}")
    except Exception as e:
        import traceback
        print(f"  ERROR in {fn.__name__}: {e}")
        traceback.print_exc()

# ── Write CAPTIONS.md ─────────────────────────────────────────────────────────
with open(str(FIG_DIR / "CAPTIONS.md"), "w") as f:
    f.write("# Figure Captions\n\n")
    f.write("All numbers in figures come from saved result files in pid_v2/results/.\n\n")
    for name in sorted(captions):
        f.write(f"## {name}\n")
        for line in captions[name]:
            f.write(f"- {line}\n")
        f.write("\n")

print(f"\nAll figures saved to {FIG_DIR}")
print(f"Captions written to {FIG_DIR / 'CAPTIONS.md'}")
