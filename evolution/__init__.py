"""PP45 league. Keep the original players and the desktop release immutable."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PP = ROOT / "projects" / "pp45"
RULES = "qsai2_pp45_v1"
if str(PP) not in sys.path:
    sys.path.insert(0, str(PP))
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
