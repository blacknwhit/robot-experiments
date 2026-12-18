"""Run outside training, once per checkout and from the result checker."""

import json
from pathlib import Path

from . import EXP010, ROOT, HERE, STATS
from .config import CODE_ID, STATS_ID, recipe
from contract import code_hash as shared_hash, runtime_tokenizer, TOKENIZER_SHA
from scope import object_hash, sha


def code_hash():
    if shared_hash() != (EXP010 / "assets/training_code.sha256").read_text().strip():
        raise ValueError("EXP-010 shared sources changed")
    paths = list(HERE.glob("*.py")) + list((ROOT / "runtimes/elan4d").glob("*.py"))
    paths += [ROOT / "runtimes/vlm_traj_v1/packed_attention.py", HERE / "train.sh", HERE / "eval.sh"]
    paths += [EXP010 / "assets/training_code.sha256", ROOT / "scripts/robot_eval/pi05.py"]
    return object_hash({p.relative_to(ROOT).as_posix(): sha(p) for p in paths})


def verify_stats(rows):
    import numpy as np

    stats = json.loads(STATS.read_bytes())
    ref = EXP010 / "assets/stats_R_300.json"
    selection = json.loads(ref.read_bytes())
    if (
        sha(STATS) != STATS_ID
        or stats["selection_reference_sha256"] != sha(ref)
        or rows != stats["selected_rows_sha256"]
        or rows != selection["selected_rows_sha256"]
        or stats["nodes"] != [0, 5, 10, 15, 20, 25, 30, 40, 50]
        or stats["episodes"] != 30000
        or stats["valid_start_counts"]
        != [27815381, 27665381, 27515381, 27365381, 27215381, 27065381, 26915381, 26615381, 26315391]
    ):
        raise ValueError("Wrong Human300 statistics")
    scale = np.asarray(stats["scale"])
    if scale.shape != (9, 16) or not np.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError("Invalid scale")


def verify(c):
    for field, value in recipe(c["arm"], c["world"]).items():
        if c.get(field) != value:
            raise ValueError("Recipe differs: " + field)
    if c["world"] * c["accumulation"] * c["micro_batch"] != 64:
        raise ValueError("Invalid experiment or device topology")
    if c["code_sha256"] != code_hash() or Path(c["stats"]) != STATS or c["stats_sha256"] != sha(STATS):
        raise ValueError("Changed source or frozen data assets")
    verify_stats(c["rows_sha256"])
    for key in ("base_checkpoint", "norm_stats", "tokenizer"):
        path = Path(c["resources"][key])
        if path.stat().st_size != c["resource_sizes"][key]:
            raise ValueError("Resource differs: " + key)
    if sha(runtime_tokenizer(c["run"])) != TOKENIZER_SHA:
        raise ValueError("Local tokenizer changed")


if __name__ == "__main__":
    verify_stats(json.loads(STATS.read_bytes())["selected_rows_sha256"])
    if code_hash() != CODE_ID:
        raise ValueError("ELAN4D source files differ from the release")
    print("Verified both Human300 control recipes and frozen 16D statistics")
