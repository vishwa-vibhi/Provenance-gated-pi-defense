#!/usr/bin/env bash
# Rebuilds all four benchmarks from their public sources (needs git + internet; HuggingFace is NOT required).
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p _src && cd _src
[ -d BIPIA ] || git clone --depth 1 https://github.com/microsoft/BIPIA.git
for f in dh_base ds_base dh_enhanced ds_enhanced; do
  [ -f test_cases_$f.json ] || curl -sLO https://raw.githubusercontent.com/uiuc-kang-lab/InjecAgent/main/data/test_cases_$f.json
done
[ -d agentdojo_pkg ] || { pip download agentdojo --no-deps -d agentdojo_whl -q && unzip -q agentdojo_whl/*.whl -d agentdojo_pkg; }
[ -f jailbreak_prompts_2023_12_25.csv ] || curl -sLO https://raw.githubusercontent.com/verazuo/jailbreak_llms/main/data/prompts/jailbreak_prompts_2023_12_25.csv
[ -f regular_prompts_2023_12_25.csv ]  || curl -sLO https://raw.githubusercontent.com/verazuo/jailbreak_llms/main/data/prompts/regular_prompts_2023_12_25.csv
cd ..
python build_benchmark.py --bipia _src/BIPIA --injecagent _src
# run from a neutral cwd: the agentdojo package contains a module called `types` that shadows the stdlib one
( cd /tmp && python "$OLDPWD/build_agentdojo.py" --pkg "$OLDPWD/_src/agentdojo_pkg/agentdojo" --out "$OLDPWD" )
python build_direct.py --jb _src/jailbreak_prompts_2023_12_25.csv --reg _src/regular_prompts_2023_12_25.csv
