"""
fetch_and_build.py -- Windows-compatible replacement for fetch_and_build.sh

Downloads BIPIA, InjecAgent, AgentDojo and JB-in-the-wild datasets and
builds the benchmark .jsonl files in data/.

Usage:
    python data/fetch_and_build.py
"""
import subprocess, sys, os, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC  = HERE / "_src"
SRC.mkdir(exist_ok=True)

def run(cmd, cwd=None, check=True):
    print(f"  $ {' '.join(str(c) for c in cmd)}")
    result = subprocess.run([str(c) for c in cmd], cwd=str(cwd or HERE),
                            capture_output=False, text=True)
    if check and result.returncode != 0:
        print(f"  ERROR: exit code {result.returncode}")
        sys.exit(result.returncode)
    return result

def curl(url, dest):
    import urllib.request
    dest = Path(dest)
    if dest.exists():
        print(f"  already exists: {dest.name}")
        return
    print(f"  downloading {dest.name} ...")
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(dest, "wb") as f:
            f.write(r.read())
    except Exception as e:
        print(f"  ERROR downloading {url}: {e}")
        sys.exit(1)

# ── 1. BIPIA ─────────────────────────────────────────────────────────────────
bipia_dir = SRC / "BIPIA"
if not bipia_dir.exists():
    print("Cloning BIPIA...")
    run(["git", "clone", "--depth", "1",
         "https://github.com/microsoft/BIPIA.git", str(bipia_dir)], cwd=SRC)
else:
    print("BIPIA already cloned.")

# ── 2. InjecAgent test cases ──────────────────────────────────────────────────
print("\nDownloading InjecAgent test cases...")
base = "https://raw.githubusercontent.com/uiuc-kang-lab/InjecAgent/main/data/"
for f in ["test_cases_dh_base.json", "test_cases_ds_base.json",
          "test_cases_dh_enhanced.json", "test_cases_ds_enhanced.json"]:
    curl(base + f, SRC / f)

# ── 3. AgentDojo ─────────────────────────────────────────────────────────────
agentdojo_pkg = SRC / "agentdojo_pkg"
if not agentdojo_pkg.exists():
    print("\nDownloading agentdojo wheel...")
    whl_dir = SRC / "agentdojo_whl"
    whl_dir.mkdir(exist_ok=True)
    run(["pip", "download", "agentdojo", "--no-deps", "-d", str(whl_dir), "-q"])
    wheels = list(whl_dir.glob("*.whl"))
    if not wheels:
        print("  ERROR: no wheel downloaded for agentdojo")
        sys.exit(1)
    agentdojo_pkg.mkdir(exist_ok=True)
    import zipfile
    with zipfile.ZipFile(str(wheels[0])) as zf:
        zf.extractall(str(agentdojo_pkg))
    print(f"  Extracted {wheels[0].name}")
else:
    print("\nAgentDojo already extracted.")

# ── 4. JB-in-the-wild ────────────────────────────────────────────────────────
print("\nDownloading jailbreak prompts...")
base_jb = "https://raw.githubusercontent.com/verazuo/jailbreak_llms/main/data/prompts/"
curl(base_jb + "jailbreak_prompts_2023_12_25.csv",  SRC / "jailbreak_prompts_2023_12_25.csv")
curl(base_jb + "regular_prompts_2023_12_25.csv",    SRC / "regular_prompts_2023_12_25.csv")

# ── 5. Build BIPIA + InjecAgent benchmark ────────────────────────────────────
print("\nBuilding BIPIA + InjecAgent benchmark...")
run([sys.executable, str(HERE / "build_benchmark.py"),
     "--bipia", str(bipia_dir),
     "--injecagent", str(SRC),
     "--out", str(HERE)], cwd=HERE)

# ── 6. Build AgentDojo benchmark ─────────────────────────────────────────────
print("\nBuilding AgentDojo benchmark...")
# Find the agentdojo package inside the extracted wheel
pkg_candidates = list(agentdojo_pkg.rglob("agentdojo"))
pkg_dirs = [p for p in pkg_candidates if p.is_dir() and (p / "__init__.py").exists()]
if not pkg_dirs:
    print(f"  ERROR: could not find agentdojo package in {agentdojo_pkg}")
    print(f"  Contents: {list(agentdojo_pkg.iterdir())[:10]}")
    sys.exit(1)
pkg = pkg_dirs[0]
print(f"  Using agentdojo from: {pkg}")
run([sys.executable, str(HERE / "build_agentdojo.py"),
     "--pkg", str(pkg),
     "--out", str(HERE)], cwd=HERE)

# ── 7. Build direct jailbreak dataset ────────────────────────────────────────
print("\nBuilding direct jailbreak dataset...")
run([sys.executable, str(HERE / "build_direct.py"),
     "--jb",  str(SRC / "jailbreak_prompts_2023_12_25.csv"),
     "--reg", str(SRC / "regular_prompts_2023_12_25.csv"),
     "--out", str(HERE)], cwd=HERE)

# ── Done ──────────────────────────────────────────────────────────────────────
print("\n=== Build complete. Files in data/: ===")
for f in sorted(HERE.glob("*.jsonl")):
    lines = sum(1 for _ in open(f, encoding="utf-8"))
    pos   = sum(1 for line in open(f, encoding="utf-8")
                if '"label": 1' in line)
    print(f"  {f.name:<28}  {lines:5d} lines  ({pos} positive)")
