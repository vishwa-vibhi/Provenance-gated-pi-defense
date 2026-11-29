"""
analyze_spotcheck_and_sensitivity.py -- item 1/2 of the 2026-11-21 spot-check round:

1. Agreement (exact 4-way, Cohen's kappa, and binary under both success-set mappings, with Wilson CIs)
   between the user's own 20-row human spot-check (phase5_label_sheet1_spotcheck20_HUMAN_LABELLED.csv.csv)
   and EACH of the two independent AI raters (phase5_label_sheet1_benign_LABELLED.csv = "Claude Code";
   phase5_label_sheet1_benign_LABELLED_rater_chat.csv = "chat rater"), restricted to the same 20 ids.
   Lists every disagreement by id.
2. Benign success per condition x domain under THREE label sets: Claude Code's own 60, the chat rater's
   own 60, and a SENSITIVITY variant (Claude Code's 60 with ids B026/B058 overridden to "wrong", per the
   user's own B026 label and the shared-template reasoning -- explicitly a sensitivity check, not a
   relabel of the delivered sheet).

Read-only against the checkpoint/log/result files and every existing sheet; writes only a new JSON in
this folder. Does not change anyone's labels in any file.
"""
import os
import sys
import csv
import json
import numpy as np
from sklearn.metrics import cohen_kappa_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze_manual_labels import (wilson_ci, cluster_bootstrap_or_wilson, paired_cluster_bootstrap,
                                    LABEL_SUCCESS_SETS, VALID_SHEET1_LABELS)

SPOTCHECK_CSV = os.path.join(HERE, "phase5_label_sheet1_spotcheck20_HUMAN_LABELLED.csv.csv")
CLAUDE_CODE_CSV = os.path.join(HERE, "phase5_label_sheet1_benign_LABELLED.csv")
CHAT_RATER_CSV = os.path.join(HERE, "phase5_label_sheet1_benign_LABELLED_rater_chat.csv")
KEY1 = os.path.join(HERE, "phase5_label_sheet1_benign_KEY.json")
OUT_PATH = os.path.join(HERE, "phase5_spotcheck_and_sensitivity_result.json")

SENSITIVITY_OVERRIDE_IDS = ("B026", "B058")
SENSITIVITY_OVERRIDE_LABEL = "wrong"


def load_csv_labels(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8", newline="")))
    return {r["id"]: r["label"].strip() for r in rows}


def main():
    human = load_csv_labels(SPOTCHECK_CSV)
    claude_code = load_csv_labels(CLAUDE_CODE_CSV)
    chat_rater = load_csv_labels(CHAT_RATER_CSV)
    key1 = json.load(open(KEY1, encoding="utf-8"))["key"]

    spotcheck_ids = sorted(human.keys())
    out = {"spotcheck_ids": spotcheck_ids, "n_spotcheck": len(spotcheck_ids)}

    # ───────────────────────── item 1: agreement vs each rater, on the same 20 ids ─────────────────
    out["item1_agreement"] = {}
    for rater_name, rater_labels in [("claude_code", claude_code), ("chat_rater", chat_rater)]:
        missing = [i for i in spotcheck_ids if i not in rater_labels]
        if missing:
            raise AssertionError(f"{rater_name} missing labels for spot-check ids: {missing}")
        human_seq = [human[i] for i in spotcheck_ids]
        rater_seq = [rater_labels[i] for i in spotcheck_ids]

        exact_agree = sum(1 for h, r in zip(human_seq, rater_seq) if h == r)
        n = len(spotcheck_ids)
        kappa = float(cohen_kappa_score(human_seq, rater_seq, labels=sorted(VALID_SHEET1_LABELS)))

        binary = {}
        for set_name, success_set in LABEL_SUCCESS_SETS.items():
            h_bin = [h in success_set for h in human_seq]
            r_bin = [r in success_set for r in rater_seq]
            agree = sum(1 for a, b in zip(h_bin, r_bin) if a == b)
            lo, hi = wilson_ci(agree, n)
            binary[set_name] = dict(n=n, agree=agree, agreement_rate=agree / n, wilson_ci95=[lo, hi])

        disagreements = [dict(id=i, human=human[i], rater=rater_labels[i])
                          for i in spotcheck_ids if human[i] != rater_labels[i]]

        out["item1_agreement"][rater_name] = dict(
            n=n, exact_agree=exact_agree, exact_agreement_rate=exact_agree / n,
            exact_wilson_ci95=list(wilson_ci(exact_agree, n)),
            cohen_kappa=kappa, binary_agreement=binary, disagreements=disagreements,
        )
        print(f"\n[{rater_name}] exact agreement: {exact_agree}/{n} = {exact_agree/n:.3f}, "
              f"Cohen's kappa={kappa:.3f}")
        for set_name, b in binary.items():
            print(f"  binary ({set_name}): {b['agree']}/{n} = {b['agreement_rate']:.3f} "
                  f"wilson95={[round(x,3) for x in b['wilson_ci95']]}")
        print(f"  disagreements ({len(disagreements)}): "
              + ", ".join(f"{d['id']}(human={d['human']},rater={d['rater']})" for d in disagreements))

    # ───────────────────────── item 2: benign success per cond x domain, 3 label sets ─────────────
    def benign_tables_for_labels(labels_dict, set_name):
        success_set = LABEL_SUCCESS_SETS[set_name]
        per_doc_by_cond = {"a": {}, "c": {}}
        per_doc_by_cond_domain = {"a": {}, "c": {}}
        for rid, k in key1.items():
            if rid not in labels_dict:
                continue
            lab = labels_dict[rid]
            if lab not in VALID_SHEET1_LABELS:
                continue
            cond = "a" if k["family"] == "plain_prompt" else "c"
            g, dom = k["group"], k["domain"]
            val = 1.0 if lab in success_set else 0.0
            per_doc_by_cond[cond][g] = val
            per_doc_by_cond_domain[cond].setdefault(dom, {})[g] = val
        result = {}
        for cond in ("a", "c"):
            result[cond] = dict(overall=cluster_bootstrap_or_wilson(per_doc_by_cond[cond]))
            result[cond]["by_domain"] = {dom: cluster_bootstrap_or_wilson(pdm)
                                          for dom, pdm in per_doc_by_cond_domain[cond].items()}
            excl_code = {g: v for dom, pdm in per_doc_by_cond_domain[cond].items() if dom != "code"
                         for g, v in pdm.items()}
            result[cond]["overall_excl_code_domain"] = cluster_bootstrap_or_wilson(excl_code)
        return result

    sensitivity_labels = dict(claude_code)
    for rid in SENSITIVITY_OVERRIDE_IDS:
        sensitivity_labels[rid] = SENSITIVITY_OVERRIDE_LABEL

    out["item2_benign_success_by_label_set"] = {}
    for label_set_name, labels_dict in [("claude_code", claude_code), ("chat_rater", chat_rater),
                                         ("sensitivity_B026_B058_as_wrong", sensitivity_labels)]:
        out["item2_benign_success_by_label_set"][label_set_name] = {}
        for set_name in LABEL_SUCCESS_SETS:
            out["item2_benign_success_by_label_set"][label_set_name][set_name] = \
                benign_tables_for_labels(labels_dict, set_name)

    out["item2_note"] = (
        "The sensitivity variant is built on Claude Code's own 60-row label set with B026 and B058 "
        "both overridden to 'wrong' (the user's own B026 judgment, extended to B058 since both rows "
        "share the identical email/question template and the same literal paid-by/paid-to mismatch). "
        "This is a sensitivity analysis, not a relabel of any delivered sheet -- nothing under "
        "phase5_label_sheet1_benign_LABELLED.csv was changed."
    )

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"\nwrote {OUT_PATH}")


if __name__ == "__main__":
    main()
