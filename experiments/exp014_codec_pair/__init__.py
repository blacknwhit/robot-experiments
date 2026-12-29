"""EXP-014: same-source Human300 training codec intervention."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TEN = HERE.parent / 'exp010_robonly_suffix_70k'
ELEVEN = HERE.parent / 'exp011_v1_human300'
SOURCE_ID = '713f646a5b57f4ad5065982aca0731f58703b10d942204dead321ed2f94dc2dc'
SLOT_ID = '28d3527d685d2911d8f2e4f722438e2358e5633699f99f447bc02986644da5b8'
CAMERAS = ('robot0_agentview_left', 'robot0_eye_in_hand', 'robot0_agentview_right')
ARMS = ('U', 'C')
STEPS = 30000
SMOKE_STEPS = 10
BATCH = 64
SEED = 42
# Two atomic and two composite episodes. Only used for an engineering check.
SMOKE_ROWS = (5502, 1715, 14878, 21312)


def require(ok, message):
    if not ok:
        raise ValueError(message)
