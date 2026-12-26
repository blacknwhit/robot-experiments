"""Fetch the pinned ARX5 volumes and unpack them without an extra joined tar."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile

INDEX = json.loads(Path(__file__).with_name("dataset.json").read_bytes())
TASKS = tuple(INDEX["tasks"])
WANTED = {
    "meta/episode_meta.json",
    "states/states.jsonl",
    "videos/cam_arm_rgb.mp4",
    "videos/cam_global_rgb.mp4",
    "videos/cam_side_rgb.mp4",
}


class Volumes:
    def __init__(self, paths):
        self.paths = iter(paths)
        self.fp = None

    def read(self, n):
        result = bytearray()
        while len(result) < n:
            if self.fp is None:
                path = next(self.paths, None)
                if path is None:
                    break
                self.fp = path.open("rb")
            chunk = self.fp.read(n - len(result))
            if not chunk:
                self.close()
            result.extend(chunk)
        return bytes(result)

    def close(self):
        if self.fp:
            self.fp.close()
            self.fp = None


def unpack(paths, task, raw):
    target = raw / task
    staging = raw / (task + ".partial")
    if target.exists() or staging.exists():
        raise FileExistsError(f"Use an empty extraction root for {task} or reuse the existing data directly.")
    staging.mkdir(parents=True)
    stream = Volumes(paths)
    seen = {}
    try:
        with tarfile.open(fileobj=stream, mode="r|", bufsize=2**20) as tar:
            for member in tar:
                path = PurePosixPath(member.name)
                if path.is_absolute() or ".." in path.parts or "\\" in member.name or path.parts[:1] != (task,):
                    raise ValueError(f"Unexpected member {member.name!r}")
                if not member.isfile():
                    continue
                sub = path.relative_to(task)
                if sub.as_posix() != "meta/task_info.json":
                    if len(sub.parts) != 4 or sub.parts[0] != "data" or not sub.parts[1].startswith("episode_"):
                        continue
                    part = "/".join(sub.parts[2:])
                    if part not in WANTED:
                        continue
                    seen.setdefault(sub.parts[1], set()).add(part)
                dest = staging / sub
                dest.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src, dest.open("xb") as out:
                    shutil.copyfileobj(src, out, 2**20)
                if dest.stat().st_size != member.size or not member.size:
                    raise ValueError(f"Short member {sub}")
    finally:
        stream.close()
    if not seen or any(items != WANTED for items in seen.values()):
        raise ValueError(f"Incomplete episodes in {task}")
    desc = json.loads((staging / "meta/task_info.json").read_bytes())["task_desc"]
    if desc["task_name"] != task or "ARX5" not in desc["task_tag"]:
        raise ValueError(task)
    (staging / "source.json").write_text(json.dumps(dict(revision=INDEX["revision"], episodes=len(seen))))
    staging.rename(target)
    print("EXTRACTED", task, len(seen), flush=True)


def volumes(task, root, offline, verify):
    parts = INDEX["tasks"][task]
    paths = []
    for i, part in enumerate(parts):
        assert part["file"] == f"{task}.tar.part-{i:04d}"
        path = root / part["file"]
        if not offline and (not path.exists() or path.stat().st_size != part["bytes"]):
            from huggingface_hub import hf_hub_download

            hf_hub_download(
                repo_id=INDEX["dataset"],
                repo_type="dataset",
                revision=INDEX["revision"],
                local_dir=str(root),
                filename=path.name,
            )
        if path.stat().st_size != part["bytes"]:
            raise ValueError(f"Short volume {path}")
        if verify:
            with path.open("rb") as fh:
                if hashlib.file_digest(fh, "sha256").hexdigest() != part["sha256"]:
                    raise ValueError(f"Source digest mismatch {path}")
        paths.append(path)
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parts", type=Path, required=True)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--verify", action="store_true", help="Also hash the local input volumes once")
    args = ap.parse_args()
    for task in args.tasks:
        done = args.raw / task / "source.json"
        if done.exists():
            if json.loads(done.read_bytes())["revision"] != INDEX["revision"]:
                raise ValueError(f"Wrong revision: {done}")
            print("REUSE", task)
            continue
        unpack(volumes(task, args.parts, args.offline, args.verify), task, args.raw)


if __name__ == "__main__":
    main()
