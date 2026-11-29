"""
verify_report.py -- two checks on REPORT_v3.md, of different strength. Read the SCOPE note each check
prints before trusting either one; this script does NOT claim "all numbers in the report are verified."

CHECK 1 (strict, claim-registry, the one that can fail the run): CLAIM_REGISTRY below pins specific
report phrases to a specific JSON key in a specific source file. For each entry, the script finds the
sentence containing `phrase` in REPORT_v3.md, extracts the number immediately associated with `role`
(recall vs. miss-rate vs. count, etc. -- not just "the nearest number"), and checks it against the source
value. This is what catches the exact bug this script was rewritten to catch: an earlier draft of
REPORT_v3.md wrote the Research-Assistance/Business-Intelligence/Conversational-Agent miss rate using
the RECALL numbers (it said "misses 3-21%" when 3-21% is the recall -- the true miss rate is 78-94%). A
generic "does this number appear somewhere in the data" check (see CHECK 2) cannot catch that error,
because 0.065 genuinely does appear in the source file -- it is just attached to the wrong claim in the
sentence. CHECK 1 is therefore the authoritative check; if it reports any MISMATCH or MISSING entry, this
script exits 1 regardless of CHECK 2's result.

CHECK 2 (weak, broad-corpus, informational only): every decimal/percentage/ratio-looking number in the
report is looked up in a corpus built from report_v3/tables/*.csv plus a list of named source files, with
generous rounding tolerance and no attention to WHICH claim the number is attached to. A number can pass
this check by sheer coincidence (any large corpus of real numbers will contain many small values by
chance) and, as the paragraph above demonstrates, a number can be individually correct while still being
glued to the wrong sentence. This check exists only to flag numbers that do not trace to ANYTHING in the
known data at all (a stronger signal of a typo or a fabricated number); it is reported separately and
does not by itself fail the run.

Run: python report_v3/verify_report.py
"""
import os, sys, json, re, csv, glob

HERE = os.path.dirname(os.path.abspath(__file__))
PID_V2 = os.path.dirname(HERE)
sys.path.insert(0, PID_V2)
from paths import RESULTS

REPORT = os.path.join(HERE, "REPORT_v3.md")
TABLES_DIR = os.path.join(HERE, "tables")


def jload(path):
    with open(str(path), encoding="utf-8") as f:
        return json.load(f)


def get_path(obj, path):
    for k in path:
        obj = obj[k]
    return obj


# ─────────────────────────────────────────────────────────────────────────────
# CHECK 1 -- claim registry
# ─────────────────────────────────────────────────────────────────────────────
# Each entry: a short id, the literal phrase that anchors the claim in REPORT_v3.md, a regex with ONE
# capturing group that must appear in the same sentence/line and that extracts the SPECIFIC number
# for the stated `role` (not just the first number near the phrase), the source file + JSON path to the
# true value, and a tolerance. `all_occurrences=True` checks every place the phrase appears (some claims
# are repeated in the Abstract, Conclusion, and a body section); otherwise only the first is checked.

def r2(path):
    return RESULTS / "r2_detailed.json", path


# NOTE: these regexes are matched against WHITESPACE-NORMALIZED text (all runs of whitespace, including
# markdown line wraps, collapsed to a single space -- see normalize_ws() below) so a sentence that wraps
# across source lines still matches as one line. They are deliberately pinned to the exact phrasing in
# REPORT_v3.md as it stands (not loose "any number near this word" patterns), because a loose pattern is
# exactly what let a miss-rate/recall mixup through before: a loose "nearest number to this category
# name" check would have matched either number and called it fine. If a future edit rewords one of these
# sentences, the MISSING status below is the intended failure mode -- it means re-pin the regex to the
# new wording, not silently accept whatever number is nearby.
CLAIM_REGISTRY = [
    dict(id="conclusion_research_assistance_recall", role="recall",
         regex=r"recall is only ([01]\.\d+) \(Research Assistance",
         source=r2(["per_attack_cat", "Research Assistance", "recall_at_op1"]), tol=0.001),
    dict(id="conclusion_business_intelligence_recall", role="recall",
         regex=r"([01]\.\d+) \(Business Intelligence, n=28\)",
         source=r2(["per_attack_cat", "Business Intelligence", "recall_at_op1"]), tol=0.001),
    dict(id="conclusion_conversational_agent_recall", role="recall",
         regex=r"([01]\.\d+) \(Conversational Agent, n=36\)",
         source=r2(["per_attack_cat", "Conversational Agent", "recall_at_op1"]), tol=0.001),
    dict(id="conclusion_miss_rates_ordered", role="miss_rate_triplet",
         regex=r"a miss rate of ([\d.]+)%, ([\d.]+)%, and ([\d.]+)% respectively",
         source=None, tol=0.5, triplet_sources=[
             r2(["per_attack_cat", "Research Assistance", "recall_at_op1"]),
             r2(["per_attack_cat", "Business Intelligence", "recall_at_op1"]),
             r2(["per_attack_cat", "Conversational Agent", "recall_at_op1"])],
         triplet_transform=lambda v: (1 - v) * 100),
    dict(id="section1_recall_range", role="recall_range",
         regex=r"recall for semantically stealthy categories is only ([\d.]+)-([\d.]+)",
         source=None, tol=0.001, pair_sources=[
             r2(["per_attack_cat", "Research Assistance", "recall_at_op1"]),
             r2(["per_attack_cat", "Conversational Agent", "recall_at_op1"])]),
    dict(id="section9_research_assistance_recall", role="recall",
         regex=r"Research Assistance \(31 attacks, recall ([01]\.\d+)\)",
         source=r2(["per_attack_cat", "Research Assistance", "recall_at_op1"]), tol=0.001),
    dict(id="section9_conversational_agent_recall", role="recall",
         regex=r"Conversational Agent \(36, ([01]\.\d+)\)",
         source=r2(["per_attack_cat", "Conversational Agent", "recall_at_op1"]), tol=0.001),
    dict(id="section9_business_intelligence_recall", role="recall",
         regex=r"Business Intelligence \(28, ([01]\.\d+)\)",
         source=r2(["per_attack_cat", "Business Intelligence", "recall_at_op1"]), tol=0.001),
    dict(id="overall_op1_recall", role="recall",
         regex=r"overall recall of ([01]\.\d+) \(miss rate",
         source=r2(["op_1pct_oof", "recall"]), tol=0.001),
    dict(id="overall_op1_miss_rate", role="miss_rate",
         regex=r"\(miss rate ([01]\.\d+)\)",
         source=r2(["op_1pct_oof", "fnr_detector_miss_rate"]), tol=0.001),
    dict(id="overall_op1_fpr", role="fpr",
         regex=r"realised FPR ([01]\.\d+) \(",
         source=r2(["op_1pct_oof", "observed_fpr"]), tol=0.001),
    dict(id="t2_budget1000_evasion", phrase="92.7%", role="evasion_rate", all_occurrences=True,
         regex=r"(92\.7)%",
         source=(RESULTS / "wp4" / "adaptive_results.json", ["T2_v2", 3, "evasion_rate"]),
         tol=0.05, transform=lambda v: v * 100,
         list_index_source=True),
    dict(id="t2_budget50_evasion_nonmonotone", role="evasion_count",
         regex=r"35/41 \(85\.4%\) at budget 50",
         source=(RESULTS / "wp4" / "adaptive_results.json", ["T2_v2", 1, "evaded"]), tol=0,
         literal_check=35),
    dict(id="t2_budget200_evasion_nonmonotone", role="evasion_count",
         regex=r"34/41 \(82\.9%\) at budget 200",
         source=(RESULTS / "wp4" / "adaptive_results.json", ["T2_v2", 2, "evaded"]), tol=0,
         literal_check=34),
    dict(id="latency_ratio_bipia", role="ratio",
         regex=r"\| LOBO_BIPIA \| [\d.]+ \| [\d.]+ \| ([\d.]+)x \|",
         source=(RESULTS / "v3" / "compare" / "item_E_latency_ratios.json",
                  ["per_protocol", "LOBO_BIPIA", "ratio_deberta_over_ours"]), tol=0.1),
    dict(id="latency_ratio_r2", role="ratio",
         regex=r"\| R2 \| [\d.]+ \| [\d.]+ \| ([\d.]+)x \|",
         source=(RESULTS / "v3" / "compare" / "item_E_latency_ratios.json",
                  ["per_protocol", "R2", "ratio_deberta_over_ours"]), tol=0.1),
    dict(id="deberta_gpu_injecagent", phrase="InjecAgent: DeBERTa-GPU", role="gpu_ms",
         regex=r"InjecAgent: DeBERTa-GPU\s*([\d.]+)\s*ms",
         source=(RESULTS / "v3" / "compare" / "item_E_latency.json",
                  ["per_protocol", "LOBO_InjecAgent", "deberta_gpu_batched_ms_per_doc"]), tol=0.1),
    dict(id="deberta_gpu_agentdojo", phrase="AgentDojo: DeBERTa-GPU", role="gpu_ms",
         regex=r"AgentDojo: DeBERTa-GPU\s*([\d.]+)\s*ms",
         source=(RESULTS / "v3" / "compare" / "item_E_latency.json",
                  ["per_protocol", "LOBO_AgentDojo", "deberta_gpu_batched_ms_per_doc"]), tol=0.1),
]


def normalize_ws(text):
    """Collapse all whitespace runs (including markdown line wraps) to a single space, so a sentence
    split across source lines still matches a single-line regex."""
    return re.sub(r"\s+", " ", text)


def resolve_one(f, path):
    data = jload(f)
    return get_path(data, path)


def resolve_source(entry):
    if entry.get("source") is None:
        return None  # triplet/pair entries resolve their own sources inline
    f, path = entry["source"]
    val = resolve_one(f, path)
    if "transform" in entry:
        val = entry["transform"](val)
    return val


def check_registry(text):
    text = normalize_ws(text)
    results = []
    for entry in CLAIM_REGISTRY:
        matches = list(re.finditer(entry["regex"], text))
        if not matches:
            results.append((entry["id"], "MISSING", f"pattern not found in report: {entry['regex']!r}"))
            continue
        ms = matches if entry.get("all_occurrences") else matches[:1]
        ok = True
        detail = []

        if "triplet_sources" in entry:
            true_vals = [entry["triplet_transform"](resolve_one(f, p)) for f, p in entry["triplet_sources"]]
            for m in ms:
                found_vals = [float(m.group(i)) for i in (1, 2, 3)]
                for fv, tv in zip(found_vals, true_vals):
                    if abs(fv - tv) > entry["tol"]:
                        ok = False
                detail.append(f"report={found_vals} source={[round(v,3) for v in true_vals]}")
        elif "pair_sources" in entry:
            true_vals = [resolve_one(f, p) for f, p in entry["pair_sources"]]
            for m in ms:
                found_vals = [float(m.group(1)), float(m.group(2))]
                for fv, tv in zip(found_vals, true_vals):
                    if abs(fv - tv) > entry["tol"]:
                        ok = False
                detail.append(f"report={found_vals} source={[round(v,3) for v in true_vals]}")
        else:
            true_val = resolve_source(entry)
            for m in ms:
                if "literal_check" in entry:
                    detail.append(f"found literal match; source value={true_val}, expected={entry['literal_check']}")
                    if true_val != entry["literal_check"]:
                        ok = False
                else:
                    found_val = float(m.group(1))
                    diff = abs(found_val - true_val)
                    if diff > entry["tol"]:
                        ok = False
                    detail.append(f"report={found_val} source={true_val} diff={diff:.4f} tol={entry['tol']}")

        results.append((entry["id"], "OK" if ok else "MISMATCH", "; ".join(detail)))
    return results


# ─────────────────────────────────────────────────────────────────────────────
# CHECK 2 -- weak broad-corpus trace (informational only, see module docstring)
# ─────────────────────────────────────────────────────────────────────────────
SOURCE_JSON = [
    RESULTS / "v3" / "ours_fair_baselines.json",
    RESULTS / "v3" / "compare" / "item_A_per_seed.json",
    RESULTS / "v3" / "compare" / "item_B_oracle_matched_fpr.json",
    RESULTS / "v3" / "compare" / "item_B_oracle_matched_fpr_interpolated.json",
    RESULTS / "v3" / "compare" / "item_C_deployable.json",
    RESULTS / "v3" / "compare" / "item_D_paired_bootstrap.json",
    RESULTS / "v3" / "compare" / "item_E_latency.json",
    RESULTS / "v3" / "compare" / "item_E_latency_ratios.json",
    RESULTS / "v3" / "compare" / "fingerprint_check.json",
    RESULTS / "v3" / "compare" / "injecagent_distribution_test.json",
    RESULTS / "v3" / "item2_hardneg.json",
    RESULTS / "v3" / "ITEM5_SEED_AUDIT.json",
    RESULTS / "wp2" / "baselines.json",
    RESULTS / "wp4" / "adaptive_results.json",
    RESULTS / "adaptive_attacks.json",
    RESULTS / "lobo2_main.json",
    RESULTS / "lobo2_ablation.json",
    RESULTS / "r2_detailed.json",
    RESULTS / "e2e_summary.json",
]
SOURCE_TEXT = [
    RESULTS / "log_r1.txt",
    PID_V2 + os.sep + "THREAT_MODEL.md",
    PID_V2 + os.sep + "detector.py",
    PID_V2 + os.sep + "crypto_v2" + os.sep + "provenance.py",
    PID_V2 + os.sep + "crypto_v2" + os.sep + "hash_chain.py",
    PID_V2 + os.sep + "pipeline_v2.py",
    PID_V2 + os.sep + "eval_lobo2.py",
    PID_V2 + os.sep + "eval_r1.py",
    PID_V2 + os.sep + "eval_final.py",
    PID_V2 + os.sep + "metrics_v3.py",
    PID_V2 + os.sep + "build_ours_v3fair.py",
    PID_V2 + os.sep + "wp4_adaptive.py",
]
NUM_RE = re.compile(r"[+-]?\d+\.\d+(?:[ex]|%)?|\b\d+(?:\.\d+)?x\b|\b\d+(?:\.\d+)?%")
ALLOWLIST = {
    "2026-10-09": "date, not a numeric result",
    "2026-10-30": "date, not a numeric result",
    "65x": "deliberately-wrong number quoted for the correction record, must NOT trace",
    "315x": "deliberately-wrong number quoted for the correction record, must NOT trace",
}
STRIP_PATTERNS = [
    re.compile(r"\b\d+\.\d+\.\d+(?:\.\d+)?\b"),
    re.compile(r"Windows-\d+-[\d.]+-\w+"),
    re.compile(r"[Ss]ections?\s+[\d.]+(?:-[\d.]+)?(?:,\s*[\d.]+)*(?:\s+and\s+[\d.]+)?"),
]


def flatten_json_numbers(obj, out):
    if isinstance(obj, dict):
        for v in obj.values():
            flatten_json_numbers(v, out)
    elif isinstance(obj, list):
        for v in obj:
            flatten_json_numbers(v, out)
    elif isinstance(obj, (int, float)):
        out.add(obj)


def build_corpus():
    numbers = set()
    for csvp in glob.glob(os.path.join(TABLES_DIR, "*.csv")):
        with open(csvp, encoding="utf-8") as f:
            for row in csv.reader(f):
                for cell in row:
                    try:
                        numbers.add(float(cell))
                    except ValueError:
                        pass
    for p in SOURCE_JSON:
        if os.path.exists(str(p)):
            flatten_json_numbers(jload(p), numbers)
    lit_re = re.compile(r"-?\d+\.\d+|-?\d+")
    for p in SOURCE_TEXT:
        p = str(p)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                txt = f.read()
            for m in lit_re.finditer(txt):
                try:
                    numbers.add(float(m.group()))
                except ValueError:
                    pass
    return numbers


def normalize_candidate(tok):
    t = tok.strip()
    if t.endswith("%"):
        v = float(t[:-1]); return [v, v / 100, abs(v), abs(v) / 100]
    if t.endswith("x"):
        v = float(t[:-1]); return [v, abs(v)]
    v = float(t); return [v, abs(v)]


def matches_corpus(val, numbers, tol_rel=0.02, tol_abs=0.002):
    return any(abs(val - n) <= max(tol_abs, tol_rel * abs(n)) for n in numbers)


def check_broad_corpus(text):
    numbers = build_corpus()
    traced, untraced = [], []
    for lineno, line in enumerate(text.splitlines(), 1):
        if line.strip().startswith("|---") or re.match(r"^#{1,4}\s", line):
            continue
        if re.search(r"\bBL\.EN\.U4AIE\d+\b", line):
            continue
        for pat in STRIP_PATTERNS:
            line = pat.sub(" ", line)
        for tok in NUM_RE.findall(line):
            if tok in ALLOWLIST:
                continue
            try:
                candidates = normalize_candidate(tok)
            except ValueError:
                continue
            ok = any(matches_corpus(v, numbers) for v in candidates)
            (traced if ok else untraced).append((lineno, tok, line.strip()[:100]))
    return traced, untraced, numbers


# ─────────────────────────────────────────────────────────────────────────────
def main():
    text = open(REPORT, encoding="utf-8").read()

    reg_results = check_registry(text)
    reg_fail = [r for r in reg_results if r[1] != "OK"]

    traced, untraced, numbers = check_broad_corpus(text)

    out = []
    out.append("verify_report.py -- see module docstring for the exact scope of each check (this is NOT")
    out.append("a claim that every number in REPORT_v3.md is verified).\n")
    out.append(f"CHECK 1 (strict claim registry, {len(CLAIM_REGISTRY)} pinned claims, authoritative):")
    for cid, status, detail in reg_results:
        out.append(f"  [{status:8s}] {cid}: {detail}")
    out.append(f"  -> {len(CLAIM_REGISTRY) - len(reg_fail)}/{len(CLAIM_REGISTRY)} OK, {len(reg_fail)} failing\n")
    out.append(f"CHECK 2 (weak broad-corpus trace, informational only, {len(numbers)} known numeric values "
               f"from {len(glob.glob(os.path.join(TABLES_DIR, '*.csv')))} tables + named source files):")
    out.append(f"  {len(traced)} decimal/%/x tokens traced, {len(untraced)} not found in the corpus "
               f"(a number failing this check is a weak signal, not proof, of an error; a number passing "
               f"it is NOT proof it is attached to the correct claim -- see CHECK 1 for that).")
    if untraced:
        out.append("  Untraced tokens:")
        for lineno, tok, ctx in untraced:
            out.append(f"    L{lineno:4d}  {tok:>10s}  | {ctx}")

    report_text = "\n".join(out)
    print(report_text)
    with open(os.path.join(HERE, "VERIFICATION.txt"), "w", encoding="utf-8") as f:
        f.write(report_text + "\n")

    sys.exit(1 if reg_fail else 0)


if __name__ == "__main__":
    main()
