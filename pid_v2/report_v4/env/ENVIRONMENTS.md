# Environments captured for the v4 freeze (2026-11-22)

No installs were performed. All commands below are read-only.

| Environment | Invocation | Python version | pip freeze file |
|---|---|---|---|
| `pid` (conda, `D:\anaconda\envs\pid`) | `conda run -n pid python ...` | 3.12.15 | `pip_freeze_pid.txt` |
| `agentdojo_eval` (conda, `D:\anaconda\envs\agentdojo_eval`) | `conda run -n agentdojo_eval python ...` | 3.11.17 | `pip_freeze_agentdojo_eval.txt` |
| `.venv311` (local venv, `pid_v2/.venv311`) | `.venv311/Scripts/python.exe ...` | 3.11.9 | `pip_freeze_venv311.txt` -- **confirmed genuinely empty**: `pip --version` reports a working `pip 24.0` inside this venv's own `site-packages`, but `pip freeze` lists zero packages. This venv is functional but has nothing installed in it; not a capture failure. |
| base (conda `base`, `D:\anaconda`) -- only env with `pytest` installed; used to run the test suite (see FREEZE_MANIFEST.md / CHANGELOG_v4.md) | `conda activate base` | 3.14.6 | not captured separately (not one of the three named project environments) |

**Ollama**: version `0.40.16` (`ollama --version`, read-only). Local models (`ollama list`, read-only, no model invoked):
- `llama3.2:3b` -- id `a80c4f17acd5`, 2.0 GB
- `llama3.2:1b` -- id `baf6a787fdff`, 1.3 GB

**Note on test execution**: none of `pid`, `agentdojo_eval`, or `.venv311` has `pytest` installed (checked directly, `ModuleNotFoundError: No module named 'pytest'` in all three). The project's own established convention (per `CHANGELOG_v4.md` history) is `pytest tests/ -q --ignore=tests/test_v1_defects.py` run under the `base` conda environment's Python -- this is not a new choice made for this freeze, it matches how every prior test run in this project was performed.
