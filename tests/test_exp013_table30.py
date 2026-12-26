"""Offline release contract. Does not install JAX, fetch inputs or start a training process."""

import hashlib
import io
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
import json

ROOT = Path(__file__).resolve().parents[1]
X = ROOT / "experiments/exp013_table30_arx5"
R = ROOT / "runtimes/table30_arx5"
sys.path.insert(0, str(X))
import fetch
import launch


class Table30Tests(unittest.TestCase):
    def test_variants_and_resume(self):
        opts = dict(gpus=8, workers=8, root=ROOT, base=Path("model/params"), cache=Path("cache"), run="arx7-s42")
        dest = set()
        for mode, flags in {
            "base": [],
            "appearance": ["--appearance"],
            "change": ["--change"],
            "both": ["--appearance", "--change"],
        }.items():
            jobs = {s: launch.plan(mode, s, **opts) for s in launch.STAGES}
            train = jobs["train"]
            self.assertEqual([x for x in train["args"] if x in ("--appearance", "--change")], flags)
            self.assertEqual(train["args"] + ["--resume"], jobs["resume"]["args"])
            self.assertEqual(jobs["gate"]["destination"], jobs["gate-resume"]["destination"])
            self.assertNotEqual(jobs["gate"]["destination"], train["destination"])
            self.assertEqual([jobs[k]["next_slot"] for k in ("gate", "gate-resume", "train")], [128, 192, 6400000])
            self.assertEqual(train["batch_per_gpu"], 8)
            dest.add(train["destination"])
        self.assertEqual(len(dest), 4)

    def test_release_identity(self):
        spec = json.loads((R / "source.json").read_bytes())
        self.assertEqual(spec["commit"], "dd5c5ca93ce229017477a75fdda9f16654ab91ef")
        for f in (R / "overlay").rglob("*"):
            if f.is_file() and "__pycache__" not in f.parts:
                self.assertEqual(
                    hashlib.sha256(f.read_bytes()).hexdigest(), spec["files"][f.relative_to(R / "overlay").as_posix()]
                )
        self.assertEqual(len(fetch.TASKS), 7)
        files = [item for volumes in fetch.INDEX["tasks"].values() for item in volumes]
        self.assertEqual(len(files), 42)
        self.assertEqual(sum(item["bytes"] for item in files), 410628075520)
        if sys.platform != "win32":
            subprocess.run(["bash", "-n", str(X / "run.sh")], check=True)

    def test_joined_tar_and_isolation(self):
        task = fetch.TASKS[0]
        data = io.BytesIO()
        with tarfile.open(mode="w", fileobj=data) as arc:
            for part in sorted(fetch.WANTED | {"meta/task_info.json"}):
                meta = part.endswith("task_info.json")
                name = task + ("/" if meta else "/data/episode_000001/") + part
                b = json.dumps({"task_desc": {"task_name": task, "task_tag": ["ARX5"]}}).encode() if meta else b"payload"
                item = tarfile.TarInfo(name)
                item.size = len(b)
                arc.addfile(item, io.BytesIO(b))
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            a, b = Path(tmp) / "first", Path(tmp) / "second"
            a.write_bytes(data.getvalue()[:515])
            b.write_bytes(data.getvalue()[515:])
            fetch.unpack([a, b], task, raw)
            self.assertEqual((raw / task / "data/episode_000001/videos/cam_side_rgb.mp4").read_bytes(), b"payload")
            self.assertRaises(FileExistsError, fetch.unpack, [a, b], task, raw)
            with self.assertRaises(FileNotFoundError):
                launch.audit_cache(raw)

    def test_no_tiny_cache_in_production(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "index.json").write_text(
                json.dumps(
                    {
                        "views": ["cam_global", "cam_arm", "cam_side"],
                        "fps": 30,
                        "episodes": [{"key": "hang_the_cup/episode_sdk", "train": True, "frames": 738}],
                    }
                )
            )
            self.assertRaises(ValueError, launch.audit_cache, p)
