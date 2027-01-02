"""Check both real-data smoke receipts and across-model comparability of targets."""
from pathlib import Path
import json
import math
import sys


def check(results):
    rows=[]
    for arm in ("alpha","groot"):
        record = json.loads((results/f"{arm}_smoke.json").read_bytes())
        if record["arm"]!=arm or not record["accepted"] or record["formal_updates"]!=0:
            raise ValueError(f"Invalid smoke receipt for {arm}")
        b = record["branches"]
        if b["repeat_max"] or b["action_shape"]!=[2,16,12] or len(record["debug_steps"])!=4:
            raise ValueError("Unexpected inference or update count")
        if not all(math.isfinite(x) and x>0 for x in b["action_only_grad"]):
            raise ValueError("No action gradient into both queries")
        for group in ("appearance","change"):
            if b[group]["cross"]!=0 or not b[group]["action"]>0:
                raise ValueError(f"Perturbation failed for {group}")
        rows.append(record)
    for key in ("sources","windows","images_sha256","action_sha256","teacher","targets"):
        if rows[0][key]!=rows[1][key]:
            raise ValueError(f"Mismatch in {key}. Check data, cuDNN and PyTorch versions.")
    print("PAIR_ACCEPTED",rows[0]["targets"]["target_sha256"])


if __name__=="__main__":
    check(Path(sys.argv[1]))
