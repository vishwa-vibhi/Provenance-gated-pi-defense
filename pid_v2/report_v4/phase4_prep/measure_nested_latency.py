"""
measure_nested_latency.py -- re-measures CPU single-thread latency (ms/doc) for the window configs the
nested-LOBO selection actually picked (W=12 for BIPIA and InjecAgent, W=8 for AgentDojo), using the EXACT
same method as the canonical latency table (`report_v4/LATENCY_CANONICAL.md` row 3 /
`build_ours_v3fair.py::cpu_single_thread_latency`): OMP/MKL/OPENBLAS_NUM_THREADS pinned to 1 (set BEFORE
numpy/sklearn import, not after), one document at a time via time.perf_counter(), n=30 test documents,
seed 0. Same physical machine as every other latency number in this project.

Reads only existing files (via nested_lobo_v2.get_data_for_config, which reads data/*). Writes
report_v4/phase4_prep/nested_latency.{json,md}. Does not touch any existing result file.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys, json, time, platform
HERE = os.path.dirname(os.path.abspath(__file__))
PID_V2 = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, PID_V2)
from nested_lobo_v2 import mk, get_data_for_config

SELECTED = {"BIPIA": dict(W=12, stride=6, aug=0), "InjecAgent": dict(W=12, stride=6, aug=400),
            "AgentDojo": dict(W=8, stride=4, aug=1200)}


def cpu_single_thread_latency(det, rows, n_docs=30):
    sample = rows[:n_docs]
    t0 = time.perf_counter()
    for r in sample:
        det.score_rows([r])
    return (time.perf_counter() - t0) / len(sample) * 1000.0


def main():
    results = {}
    for proto, cfg in SELECTED.items():
        train, test = get_data_for_config(proto, 0, cfg["aug"])
        det = mk(cfg["W"], cfg["stride"]).fit(train)
        ms_per_doc = cpu_single_thread_latency(det, test)
        results[proto] = dict(config=cfg, ms_per_doc=ms_per_doc, n_docs_timed=min(30, len(test)))
        print(f"{proto:11s} W={cfg['W']:2d} aug={cfg['aug']:4d}  {ms_per_doc:.2f} ms/doc  "
              f"(n={results[proto]['n_docs_timed']} docs, 1 thread)", flush=True)

    out = dict(method="OMP/MKL/OPENBLAS_NUM_THREADS=1 (pinned before numpy/sklearn import), one document "
               "at a time via time.perf_counter(), n=30 test documents, seed 0 -- identical method to "
               "build_ours_v3fair.py::cpu_single_thread_latency, the source of the existing canonical "
               "latency table's W8+aug400 row.",
               hardware="same physical machine as every other latency number in this project (model/CPU "
               "not recorded in any source file this project has -- same limitation stated already in "
               "LATENCY_CANONICAL.md)",
               python_version=platform.python_version(), results=results)
    with open(os.path.join(HERE, "nested_latency.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=float)

    lines = ["| Protocol | Selected config | Threads | ms/doc | Existing W8+aug400 ms/doc (from LATENCY_CANONICAL.md) |",
              "|---|---|---|---|---|"]
    existing = {"BIPIA": 24.1, "InjecAgent": 9.3, "AgentDojo": 18.2}
    for proto, cfg in SELECTED.items():
        lines.append(f"| {proto} | W={cfg['W']},aug={cfg['aug']} | 1 | {results[proto]['ms_per_doc']:.2f} | {existing[proto]} |")
    md = "\n".join(lines) + "\n"
    with open(os.path.join(HERE, "nested_latency.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print("\n" + md)


if __name__ == "__main__":
    main()
