"""Human300 with residual action control and a training-only motion decoder."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP010 = HERE.parent / "exp010_robonly_suffix_70k"
STATS = HERE / "stats_v2.json"

# EXP-010 shares several script-local imports, including its canonical sampler.
for source in (ROOT / "runtimes", EXP010):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
