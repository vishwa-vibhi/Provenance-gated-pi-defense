import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"; RESULTS.mkdir(exist_ok=True)
# root of the ORIGINAL project (v1 code + its Alpaca/Dolly/OASST benign corpus). Default: this folder sits inside it.
ORIG = Path(os.environ.get("PID_V1_ROOT", ROOT.parent))
