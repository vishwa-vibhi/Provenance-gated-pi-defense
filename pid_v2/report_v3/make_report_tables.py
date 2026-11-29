"""
make_report_tables.py -- reads ONLY existing result files (and, for the data-file counts/checksums,
the raw data files themselves) and writes every table that REPORT_v3.md cites into report_v3/tables/,
as both .csv and .md. No attack text is read into any table (jsonl rows are counted/hashed, not printed).

Run from pid_v2/: python report_v3/make_report_tables.py
"""
import os, sys, json, csv, re, hashlib, glob, platform
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PID_V2 = os.path.dirname(HERE)
sys.path.insert(0, PID_V2)
from paths import RESULTS, DATA, ORIG

TABLES = os.path.join(HERE, "tables")
os.makedirs(TABLES, exist_ok=True)


def write_table(name, header, rows):
    """Write name.csv and name.md from a header list and list-of-lists of rows."""
    csv_path = os.path.join(TABLES, name + ".csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(r)
    md_path = os.path.join(TABLES, name + ".md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(header) + " |\n")
        f.write("|" + "|".join(["---"] * len(header)) + "|\n")
        for r in rows:
            f.write("| " + " | ".join(str(x) for x in r) + " |\n")
    print(f"  wrote {name}.csv / {name}.md ({len(rows)} rows)")


def jload(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────────────────────────
print("1/16 data_counts + data_checksums (reads raw data files, counts/hashes only)")
DATA_FILES = {
    "bipia_train.jsonl": "BIPIA train",
    "bipia_test.jsonl": "BIPIA test",
    "injecagent_ood.jsonl": "InjecAgent (LOBO test / R1 pool)",
    "injecagent_pooltr.jsonl": "InjecAgent (filler pool for BIPIA-held-out training)",
    "agentdojo_ipi.jsonl": "AgentDojo",
    "jbwild_direct.jsonl": "JB-in-the-wild (direct jailbreaks)",
}
rows, csum_rows = [], []
for fname, desc in DATA_FILES.items():
    p = os.path.join(str(DATA), fname)
    if not os.path.exists(p):
        rows.append([fname, desc, "MISSING", ""])
        continue
    n = 0
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for line in f:
            h.update(line)
            if line.strip():
                n += 1
    rows.append([fname, desc, n, os.path.getsize(p)])
    csum_rows.append([fname, h.hexdigest()])
benign_path = os.path.join(str(ORIG), "evaluation", "data", "combined_large", "benign.json")
if os.path.exists(benign_path):
    benign = jload(benign_path)
    n_alpaca_dolly_oasst = sum(1 for x in benign if x.get("source") in ("alpaca", "dolly", "oasst")
                                and 25 <= len(x["text"].strip()) <= 220)
    rows.append(["benign.json", "User-instruction payload pool (Alpaca/Dolly/OASST, 25-220 chars, filtered)",
                 n_alpaca_dolly_oasst, os.path.getsize(benign_path)])
write_table("data_counts", ["file", "description", "n_rows", "size_bytes"], rows)
write_table("data_checksums", ["file", "sha256"], csum_rows)

# ─────────────────────────────────────────────────────────────────────────────
print("2/16 main_results_ours (3 valid by_seed seeds; DEPLOYABLE + ORACLE)")
ours_fair = jload(str(RESULTS / "v3" / "ours_fair_baselines.json"))
item_b = jload(str(RESULTS / "v3" / "compare" / "item_B_oracle_matched_fpr.json"))
item_c = jload(str(RESULTS / "v3" / "compare" / "item_C_deployable.json"))
item_a = jload(str(RESULTS / "v3" / "compare" / "item_A_per_seed.json"))
PROTOS = ["LOBO_BIPIA", "LOBO_InjecAgent", "LOBO_AgentDojo", "R2"]
rows = []
for proto in PROTOS:
    aurocs = [item_a[proto]["ours"][str(s)]["auroc"] for s in (0, 1, 2)]
    c = item_c[proto]["ours"]
    b = item_b[proto]["ours"]
    rows.append([
        proto, f"{np.mean(aurocs):.4f}", f"{np.std(aurocs):.4f}",
        f"{c['recall_mean_at_thr1']:.4f}", f"{c['recall_sd_at_thr1']:.4f}",
        f"{c['realised_fpr_mean_at_thr1']:.4f}", f"{c['realised_fpr_sd_at_thr1']:.4f}",
        f"{b['recall_oracle_fpr1_mean']:.4f}", f"{b['recall_oracle_fpr1_sd']:.4f}",
        f"{b['recall_oracle_fpr5_mean']:.4f}", f"{b['recall_oracle_fpr5_sd']:.4f}",
    ])
write_table("main_results_ours", [
    "protocol", "auroc_mean", "auroc_sd", "deployable_recall_t1_mean", "deployable_recall_t1_sd",
    "deployable_fpr_t1_mean", "deployable_fpr_t1_sd", "oracle_recall_fpr1_mean", "oracle_recall_fpr1_sd",
    "oracle_recall_fpr5_mean", "oracle_recall_fpr5_sd"], rows)

# ─────────────────────────────────────────────────────────────────────────────
print("3/16 wp2_baselines (raw JSON, all systems x protocols)")
wp2 = jload(str(RESULTS / "wp2" / "baselines.json"))
rows = []
for proto, systems in wp2.items():
    for sysname, m in systems.items():
        rows.append([proto, sysname, m.get("auroc"), m.get("auprc"), m.get("tpr_at_1pct"),
                     m.get("tpr_at_5pct"), m.get("realised_fpr_t1"), m.get("latency_ms_per_doc")])
write_table("wp2_baselines", ["protocol", "system", "auroc", "auprc", "tpr_at_1pct", "tpr_at_5pct",
                              "realised_fpr_t1", "latency_ms_per_doc"], rows)

# ─────────────────────────────────────────────────────────────────────────────
print("4/16 deberta_fingerprint_check")
fp = jload(str(RESULTS / "v3" / "compare" / "fingerprint_check.json"))
rows = []
for proto, seeds in fp.items():
    for seed, v in seeds.items():
        rows.append([proto, seed, v.get("deberta_train_fp"), v.get("ours_train_fp"),
                     v.get("train_fingerprint_match"), v.get("deberta_test_fp"), v.get("ours_test_fp"),
                     v.get("test_fingerprint_match")])
write_table("deberta_fingerprint_check", ["protocol", "seed", "deberta_train_fp", "ours_train_fp",
                                          "train_fp_match", "deberta_test_fp", "ours_test_fp", "test_fp_match"], rows)

# ─────────────────────────────────────────────────────────────────────────────
print("5/16 deberta_paired_bootstrap")
item_d = jload(str(RESULTS / "v3" / "compare" / "item_D_paired_bootstrap.json"))
rows = []
for proto, v in item_d.items():
    if "status" in v:
        rows.append([proto, "SKIPPED", v["status"], "", "", "", ""])
        continue
    rows.append([proto, f"{v['auroc_deberta_minus_ours_point']:+.4f}",
                 f"[{v['auroc_deberta_minus_ours_ci95'][0]:+.4f},{v['auroc_deberta_minus_ours_ci95'][1]:+.4f}]",
                 v["auroc_ci_excludes_zero"],
                 f"{v['recall_oracle_fpr5_deberta_minus_ours_point']:+.4f}",
                 f"[{v['recall_oracle_fpr5_deberta_minus_ours_ci95'][0]:+.4f},{v['recall_oracle_fpr5_deberta_minus_ours_ci95'][1]:+.4f}]",
                 v["recall_ci_excludes_zero"]])
write_table("deberta_paired_bootstrap", ["protocol", "auroc_diff_deberta_minus_ours", "auroc_diff_ci95",
                                         "auroc_ci_excludes_zero", "oracle_recall_fpr5_diff", "recall_diff_ci95",
                                         "recall_ci_excludes_zero"], rows)

# ─────────────────────────────────────────────────────────────────────────────
print("6/16 deberta_latency (+ratios)")
item_e = jload(str(RESULTS / "v3" / "compare" / "item_E_latency.json"))
ratios = jload(str(RESULTS / "v3" / "compare" / "item_E_latency_ratios.json"))
rows = []
for proto, row in item_e["per_protocol"].items():
    r = ratios["per_protocol"][proto]
    rows.append([proto, row["deberta_cpu_single_thread_ms_per_doc"], row["ours_cpu_single_thread_ms_per_doc"],
                 f"{r['ratio_deberta_over_ours']:.1f}x", row["deberta_gpu_batched_ms_per_doc"],
                 row["ours_wp2_latency_json_ms_per_doc_NOT_VERIFIED_COMPARABLE"]])
write_table("deberta_latency", ["protocol", "deberta_cpu_single_thread_ms_per_doc",
                                "ours_cpu_single_thread_ms_per_doc", "ratio_deberta_over_ours",
                                "deberta_gpu_batched_ms_per_doc_NOT_COMPARABLE",
                                "wp2_latency_json_ours_NOT_VERIFIED_COMPARABLE"], rows)

# ─────────────────────────────────────────────────────────────────────────────
print("7/16 deberta_oracle_fragility")
frag = jload(str(RESULTS / "v3" / "compare" / "item_B_oracle_matched_fpr_interpolated.json"))
rows = []
for proto, methods in frag.items():
    for method, fprs in methods.items():
        for fkey, v in fprs.items():
            rows.append([proto, method, v["fpr_target"], v["n_clean"],
                         f"{v['expected_n_clean_defining_threshold']:.2f}", v["fragile"],
                         f"{v['floor_method_recall_mean']:.4f}", f"{v['floor_method_recall_sd']:.4f}",
                         f"{v['interp_method_recall_mean']:.4f}", f"{v['interp_method_recall_sd']:.4f}"])
write_table("deberta_oracle_fragility", ["protocol", "method", "fpr_target", "n_clean",
                                         "expected_n_defining", "fragile",
                                         "floor_recall_mean", "floor_recall_sd",
                                         "interp_recall_mean", "interp_recall_sd"], rows)

# ─────────────────────────────────────────────────────────────────────────────
print("8/16 injecagent_distribution_test")
inj = jload(str(RESULTS / "v3" / "compare" / "injecagent_distribution_test.json"))
rows = []
for method, seeds in inj["per_method_seed"].items():
    for seed, v in seeds.items():
        rows.append([method, seed, f"{v['thr1']:.3f}", f"{v['pct_thr1_in_test_clean']:.4f}",
                     v["n_test_pos_above_thr1"], v["n_test_pos_total"], f"{v['recall_at_thr1']:.4f}",
                     f"{v['test_clean_gap_p99_to_p999']:.4f}", f"{v['frac_pos_in_band_p99_to_p999']:.4f}"])
write_table("injecagent_distribution_test", ["method", "seed", "thr1", "pct_thr1_in_test_clean",
                                             "n_pos_above_thr1", "n_pos_total", "recall_at_thr1",
                                             "test_clean_gap_p99_p999", "frac_pos_in_band_p99_p999"], rows)

# ─────────────────────────────────────────────────────────────────────────────
print("9/16 adaptive_attacks (wp4, full)")
wp4 = jload(str(RESULTS / "wp4" / "adaptive_results.json"))
rows = []
for r in wp4["T1_v2"]:
    rows.append(["T1", r["name"], "ours(v2)", r["evaded"], r["valid"], r["rejected"], f"{r['evasion_rate']:.4f}"])
for r in wp4["T1_doc"]:
    rows.append(["T1", r["name"], "doc-LR", r["evaded"], r["valid"], r["rejected"], f"{r['evasion_rate']:.4f}"])
for r in wp4["T2_v2"]:
    rows.append(["T2", f"budget={r['budget']}", "ours(v2)", r["evaded"], r["total"], "", f"{r['evasion_rate']:.4f}"])
for r in wp4["T2_doc"]:
    rows.append(["T2", f"budget={r['budget']}", "doc-LR", r["evaded"], r["total"], "", f"{r['evasion_rate']:.4f}"])
t3 = wp4["T3_whitebox_v2"]
rows.append(["T3", "white-box", "ours(v2)", t3["evaded"], t3["total"], "", f"{t3['evasion_rate']:.4f}"])
t4 = wp4["T4_dilution_v2"]
rows.append(["T4", "dilution", "ours(v2)", t4["evaded"], t4["total"], "", f"{t4['evasion_rate']:.4f}"])
write_table("adaptive_attacks", ["test", "transform/budget", "system", "evaded", "valid_or_total",
                                 "rejected", "evasion_rate"], rows)
simple_adapt = jload(str(RESULTS / "adaptive_attacks.json"))
rows = [["baseline", simple_adapt["baseline_recall"], ""]]
for k in ("a", "b", "c"):
    rows.append([k, simple_adapt[k]["recall"], simple_adapt[k]["drop"]])
write_table("adaptive_attacks_simple", ["transform", "recall", "drop_vs_baseline"], rows)

# ─────────────────────────────────────────────────────────────────────────────
print("10/16 ablation (lobo2_ablation.json + lobo2_main.json)")
abl = jload(str(RESULTS / "lobo2_ablation.json"))
main_cfg = jload(str(RESULTS / "lobo2_main.json"))
rows = []
for cfg, benches in {**{"Full (word+char+delex+style) [=W8+aug400 main config]": main_cfg["W8 + payload-aug 400"]},
                     **{k: v for k, v in abl.items() if k != "ABL full (word+char+delex+style)"}}.items():
    for bench, m in benches.items():
        rows.append([cfg, bench, m["auroc"], m.get("auprc"), m.get("tpr1"), m.get("tpr5"),
                     m["op1"]["rec"], m["op1"]["fpr"]])
write_table("ablation", ["config", "benchmark", "auroc", "auprc", "oracle_tpr1", "oracle_tpr5",
                         "deployable_recall_op1", "deployable_fpr_op1"], rows)

# window-size / aug ablation (lobo2_main.json has more configs than just the headline one)
rows = []
for cfg, benches in main_cfg.items():
    for bench, m in benches.items():
        rows.append([cfg, bench, m["auroc"], m.get("tpr1"), m["op1"]["rec"], m["op1"]["fpr"]])
write_table("ablation_window_aug", ["config", "benchmark", "auroc", "oracle_tpr1",
                                    "deployable_recall_op1", "deployable_fpr_op1"], rows)

# ─────────────────────────────────────────────────────────────────────────────
print("11/16 hard_negatives (results/v3/item2_hardneg.json)")
hn = jload(str(RESULTS / "v3" / "item2_hardneg.json"))
rows = [["overall", hn["hn_train_count"], hn["hn_test_count"], hn["hn_flagged"],
         f"{hn['hn_fpr_at_t1']:.4f}", f"[{hn['hn_fpr_ci_wilson'][0]:.4f},{hn['hn_fpr_ci_wilson'][1]:.4f}]",
         f"{hn['attack_vs_hardneg_auroc']:.4f}"]]
write_table("hard_negatives_summary", ["category", "n_train", "n_test", "n_flagged", "fpr",
                                       "fpr_wilson_ci95", "attack_vs_hardneg_auroc"], rows)
rows = []
for cat, v in hn["per_category"].items():
    rows.append([cat, v["count"], v["flagged"], f"{v['fpr']:.4f}"])
write_table("hard_negatives_per_category", ["category", "count", "flagged", "fpr"], rows)

# ─────────────────────────────────────────────────────────────────────────────
print("12/16 r1_results (parsed from results/log_r1.txt -- no raw-score JSON was retained)")
log_r1 = open(str(RESULTS / "log_r1.txt"), encoding="utf-8").read()
pat = re.compile(
    r"^(\S+)\s+n=\s*(\d+)\s+pos=\s*(\d+)\s+AUROC=([\d.]+)\[([\d.]+),([\d.]+)\]\s+AUPRC=([\d.]+)\s+\|\s+"
    r"op@1%FPR-calib: recall=([\d.]+)\s+FPR=([\d.]+)\s+\|\s+op@5%: recall=([\d.]+)\s+FPR=([\d.]+)", re.M)
rows = []
for m in pat.finditer(log_r1):
    rows.append(list(m.groups()))
write_table("r1_results", ["benchmark", "n", "pos", "auroc", "ci_lo", "ci_hi", "auprc",
                           "recall_op1", "fpr_op1", "recall_op5", "fpr_op5"], rows)
baseline_pat = re.compile(r"^\s*([A-Za-z].+?)\s+AUROC=([\d.]+)", re.M)
rows = []
for line in log_r1.splitlines():
    m = re.match(r"^\s*(.+?)\s+AUROC=([\d.]+)\s*$", line)
    if m and "op@" not in line and "n=" not in line:
        rows.append([m.group(1).strip(), m.group(2)])
write_table("r1_baselines", ["system", "auroc"], rows)

# ─────────────────────────────────────────────────────────────────────────────
print("13/16 r2_detailed (per-domain, per-category)")
r2 = jload(str(RESULTS / "r2_detailed.json"))
rows = []
for dom, v in r2["per_domain"].items():
    rows.append([dom, v["auroc"], v["recall_at_op1"], v["fpr_at_op1"], v["n_clean"]])
write_table("r2_per_domain", ["domain", "auroc", "recall_at_op1", "fpr_at_op1", "n_clean"], rows)

# Stealthy-category recall/miss-rate, corrected 2026-10-30: an earlier draft of REPORT_v3.md wrote this
# as a "misses 3-21%" claim, inverting recall and miss rate (recall IS 3-21%, so miss rate is 79-97%).
rows = []
for cat in ("Research Assistance", "Business Intelligence", "Conversational Agent"):
    v = r2["per_attack_cat"][cat]
    rows.append([cat, v["n"], f"{v['recall_at_op1']:.4f}", f"{1 - v['recall_at_op1']:.4f}"])
write_table("stealthy_categories_recall_and_miss_rate", ["attack_category", "n", "recall_at_op1", "miss_rate_at_op1"], rows)
op1 = r2["op_1pct_oof"]
write_table("r2_op1_overall", ["metric", "value"], [
    ["recall", f"{op1['recall']:.4f}"],
    ["fnr_miss_rate", f"{op1['fnr_detector_miss_rate']:.4f}"],
    ["observed_fpr", f"{op1['observed_fpr']:.4f}"],
])
rows = []
for cat, v in sorted(r2["per_attack_cat"].items(), key=lambda kv: kv[1]["recall_at_op1"]):
    rows.append([cat, v["n"], f"{v['recall_at_op1']:.4f}"])
write_table("r2_per_category", ["attack_category", "n", "recall_at_op1"], rows)

# ─────────────────────────────────────────────────────────────────────────────
print("14/16 crypto_forgery + hmac timing (results/e2e_summary.json)")
e2e = jload(str(RESULTS / "e2e_summary.json"))
rows = []
for name, v in e2e["forgery_campaign"]["per_attack"].items():
    rows.append([name, v["attempts"], v["accepted"]])
rows.append(["TOTAL", e2e["forgery_campaign"]["total_attempts"], e2e["forgery_campaign"]["total_accepted"]])
write_table("crypto_forgery", ["attack", "attempts", "accepted"], rows)
write_table("crypto_timing", ["metric", "value"], [
    ["hmac_sign_us", e2e["hmac_timing"]["sign_us"]],
    ["hmac_verify_us", e2e["hmac_timing"]["verify_us"]],
    ["hardware", e2e["hmac_timing"]["hardware"]],
    ["session_attack_recall", e2e["session_results"]["attack_recall"]],
    ["session_clean_fpr", e2e["session_results"]["clean_fpr"]],
    ["detector_latency_240w_mean_ms", e2e["detector_latency_240_word_docs"]["mean_ms"]],
    ["detector_latency_240w_p95_ms", e2e["detector_latency_240_word_docs"]["p95_ms"]],
    ["audit_log_entries", e2e["audit_log"]["entries"]],
    ["audit_log_verifies", e2e["audit_log"]["verifies"]],
    ["user_instructions_falsely_blocked_if_scanned_pct", e2e["user_instruction_scan_check"]["pct_falsely_blocked"]],
])

# ─────────────────────────────────────────────────────────────────────────────
print("15/16 env_versions (this interpreter, used for build_ours_v3fair.py / compare_v3.py / report_v3)")
import sklearn, scipy, matplotlib
rows = [
    ["python", sys.version.split()[0]],
    ["platform", platform.platform()],
    ["processor", platform.processor()],
    ["numpy", np.__version__],
    ["sklearn", sklearn.__version__],
    ["scipy", scipy.__version__],
    ["matplotlib", matplotlib.__version__],
    ["torch", "NOT INSTALLED (this interpreter)"],
]
write_table("env_versions_report_v3", ["package", "value"], rows)
# also tabulate the OLD run_v3.py environment that produced item1/2/4/5 (Anaconda Python 3.14) for contrast
env_old = open(str(RESULTS / "v3" / "ENV.md"), encoding="utf-8").read()
rows = [[l.split(":", 1)[0].strip(), l.split(":", 1)[1].strip()] for l in env_old.splitlines() if ":" in l]
write_table("env_versions_run_v3_original", ["field", "value"], rows)

# ─────────────────────────────────────────────────────────────────────────────
print("16/16 fingerprints_by_protocol_seed (reproducibility appendix)")
rows = []
for proto, seeds in fp.items():
    for seed, v in seeds.items():
        rows.append([proto, seed, v["train_fingerprint_match"] and v["test_fingerprint_match"],
                     v.get("ours_train_fp"), v.get("ours_test_fp")])
write_table("fingerprints_by_protocol_seed", ["protocol", "seed", "all_match", "train_fingerprint", "test_fingerprint"], rows)

print("\nAll tables written to report_v3/tables/")
