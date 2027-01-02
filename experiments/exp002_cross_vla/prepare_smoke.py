"""Materialize and verify the small public RGB fixture. Does not touch model weights."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
REPO = "nvidia/PhysicalAI-Robotics-Manipulation-Kitchen-Demos"
REV = "522e4ffa3bb9d9729f79b241c65fc9e589f2659c"


def source(row, key):
    kind = key.split("_",1)[1].rsplit(".",1)[0]
    directory = ("data/chunk-000" if kind == "numeric"
                 else "videos/chunk-000/observation.images."+kind)
    return f"{row['folder']}/{directory}/episode_{row['episode']:06d}{Path(key).suffix}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--local", type=Path, help="Flat directory of pre-downloaded files, names as in sources.json")
    parser.add_argument("--controls",action="store_true",help="Only prepare the separate 6664 episode for check_controls.py")
    args = parser.parse_args()
    dest = args.home / "original"
    dest.mkdir(parents=True,exist_ok=True)
    inputs = json.loads((HERE/"sources.json").read_bytes())
    for eid,row in inputs.items():
        if (eid=="6664") != args.controls:
            continue
        for key,check in row["files"].items():
            dst = dest/key
            if dst.exists():
                src = dst
            elif args.local:
                src = args.local/key
            else:
                from huggingface_hub import hf_hub_download
                src = Path(hf_hub_download(repo_id=REPO, repo_type="dataset", revision=REV,
                                            filename=source(row,key)))
            if hashlib.sha256(src.read_bytes()).hexdigest() != check:
                raise ValueError(f"Unexpected public data bytes at {src}")
            if src != dst:
                shutil.copyfile(src,dst)
        print("verified",eid)
    if args.controls:
        import pyarrow.parquet as pq
        table=pq.read_table(dest/"6664_numeric.parquet",columns=["timestamp","action"])
        (args.home/"controls_6664.json").write_text(json.dumps(table.to_pydict()))
    else:
        panel=args.home/"panel.json"
        data=(HERE/"panel.json").read_bytes()
        if panel.exists() and json.loads(panel.read_bytes())!=json.loads(data):
            raise ValueError("Select an isolated directory for this five-window panel")
        panel.write_bytes(data)


if __name__=="__main__":
    main()
