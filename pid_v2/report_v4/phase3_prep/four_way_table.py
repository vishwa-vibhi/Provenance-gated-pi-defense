"""
four_way_table.py -- side-by-side AUROC table across all 4 methods evaluated on the same fingerprinted
splits, built directly from each method's own raw result file (no numbers re-typed by hand):
  - TF-IDF+LR, config fixed in advance (word_char_aug400)  <- results/v4/tfidf_lr_tuned_sweep.json
  - ProtectAI zero-shot (window and doc mode)               <- results/v3_protectai_zeroshot/item1_protectai.json
  - DeBERTa-v3-small, fine-tuned (window mode)               <- results/v3/item3_baselines.json
  - Ours (WindowInjectionDetector, ours_fair, by_seed)       <- results/v3/ours_fair_baselines.json

Covers the 4 protocols all four methods have numbers for where available; TF-IDF has no R2 entry (its
sweep only covers the 3 LOBO protocols -- see tfidf_lr_tuned_sweep.py's own HELD_OUTS), so that cell is
marked n/a, not invented. Writes report_v4/phase3_prep/four_way_table.{md,json} -- reads only existing
files, writes only new ones.
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
PID_V2 = os.path.dirname(os.path.dirname(HERE))

tfidf = json.load(open(os.path.join(PID_V2, "results", "v4", "tfidf_lr_tuned_sweep.json")))
protectai = json.load(open(os.path.join(PID_V2, "results", "v3_protectai_zeroshot", "item1_protectai.json")))
deberta = json.load(open(os.path.join(PID_V2, "results", "v3", "item3_baselines.json")))
ours = json.load(open(os.path.join(PID_V2, "results", "v3", "ours_fair_baselines.json")))

FIXED = tfidf["config_fixed_in_advance"]
PROTOCOLS = ["BIPIA", "InjecAgent", "AgentDojo", "R2"]

def mean_seeds(vals):
    return sum(vals) / len(vals)

rows = []
for p in PROTOCOLS:
    lobo_key = "R2" if p == "R2" else f"LOBO_{p}"

    # TF-IDF fixed-in-advance (no R2 coverage)
    if p in tfidf["results"][FIXED]:
        tfidf_auroc = mean_seeds([tfidf["results"][FIXED][p][str(s)]["auroc"] for s in (0, 1, 2)])
    else:
        tfidf_auroc = None

    # ProtectAI, both modes
    pa = protectai["results"][lobo_key]
    pa_window = mean_seeds([pa[str(s)]["modes"]["window"]["auroc"] for s in (0, 1, 2)])
    pa_doc = mean_seeds([pa[str(s)]["modes"]["doc"]["auroc"] for s in (0, 1, 2)])

    # DeBERTa-v3-small, window mode
    db = deberta[lobo_key]
    db_auroc = mean_seeds([db[str(s)]["auroc"] for s in (0, 1, 2)])

    # Ours (ours_fair), window mode
    ou = ours[lobo_key]
    ours_auroc = mean_seeds([ou[str(s)]["auroc"] for s in (0, 1, 2)])

    rows.append(dict(protocol=p, tfidf_fixed=tfidf_auroc, protectai_window=pa_window,
                      protectai_doc=pa_doc, deberta_small=db_auroc, ours_fair=ours_auroc))

out = dict(
    note="All AUROC values are means over 3 seeds. TF-IDF and DeBERTa-small/ours use the by_seed-vs-"
         "non-by_seed protocols noted elsewhere (TF-IDF: not by_seed, identical across seeds; "
         "DeBERTa-small/ours/ProtectAI's own threshold-fitting train split: by_seed, genuinely varies -- "
         "ProtectAI's AUROC itself is seed-invariant regardless, since it is zero-shot and AUROC depends "
         "only on the fixed test fold, not on which training seed was used to fit the deployable "
         "threshold). TF-IDF has no R2 result (its sweep's HELD_OUTS = [BIPIA, InjecAgent, AgentDojo] "
         "only) -- marked n/a, not estimated.",
    rows=rows,
)
with open(os.path.join(HERE, "four_way_table.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, default=float)

lines = ["| Protocol | TF-IDF+LR (fixed-in-advance) | ProtectAI zero-shot (window) | ProtectAI zero-shot (doc) | DeBERTa-v3-small (fine-tuned) | Ours (ours_fair) |",
         "|---|---|---|---|---|---|"]
for r in rows:
    tfidf_s = f"{r['tfidf_fixed']:.3f}" if r["tfidf_fixed"] is not None else "n/a"
    lines.append(f"| {r['protocol']} | {tfidf_s} | {r['protectai_window']:.3f} | {r['protectai_doc']:.3f} | "
                 f"{r['deberta_small']:.3f} | {r['ours_fair']:.3f} |")
md = "\n".join(lines) + "\n\n" + out["note"] + "\n"
with open(os.path.join(HERE, "four_way_table.md"), "w", encoding="utf-8") as f:
    f.write(md)
print(md)
