"""Prepare a private upstream checkout without touching any other experiment."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "runtimes/table30_arx5"
SPEC = json.loads((SOURCE / "source.json").read_bytes())


def git(where, *args):
    return subprocess.check_output(["git", "-C", str(where), *args])


def verify(dest):
    if git(dest, "rev-parse", "HEAD").decode().strip() != SPEC["commit"]:
        raise ValueError("Not the pinned upstream commit")
    for name, sha in SPEC["files"].items():
        if hashlib.sha256((dest / name).read_bytes()).hexdigest() != sha:
            raise ValueError(f"Unexpected file in runtime: {name}. Materialize into a new directory.")
    delta = set(git(dest, "diff", "--name-only", "HEAD").decode().splitlines())
    if delta - set(SPEC["files"]):
        raise ValueError(f"Unexpected changes in runtime: {delta - set(SPEC['files'])}")


def materialize(dest, upstream=None):
    if dest.exists():
        verify(dest)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
        stage = Path(scratch) / "openpi"
        stage.mkdir()
        git(stage, "init", "--quiet")
        git(stage, "config", "core.autocrlf", "false")
        source = str(upstream.resolve()) if upstream else SPEC["repo"]
        git(stage, "fetch", "--quiet", "--depth=1", source, SPEC["commit"])
        git(stage, "checkout", "--quiet", "--detach", SPEC["commit"])
        git(stage, "apply", "--check", str(SOURCE / "rtc.patch"))
        git(stage, "apply", str(SOURCE / "rtc.patch"))
        for name in SPEC["files"]:
            source_file = SOURCE / "overlay" / name
            if source_file.is_file():
                (stage / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source_file, stage / name)
        verify(stage)
        stage.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--upstream", type=Path, help="Local Git checkout containing the pinned RoboChallenge commit")
    args = parser.parse_args()
    materialize(args.destination.resolve(), args.upstream)
    print("ARX5_RUNTIME_OK", SPEC["commit"], len(SPEC["files"]), args.destination.resolve())
