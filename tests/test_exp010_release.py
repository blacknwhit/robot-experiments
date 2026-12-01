"""Check the EXP-010 release independently of legacy checkpoint manifests."""
import hashlib
from pathlib import Path
import unittest


class RobotOnlyReleaseTest(unittest.TestCase):
    def test_scoped_release_manifest(self):
        root = Path(__file__).resolve().parents[1]
        experiment = root / "experiments/exp010_robonly_suffix_70k"
        rows = (experiment / "SHA256SUMS").read_text(encoding="utf8").splitlines()
        hashes = {name: digest for digest, name in (row.split("  ", 1) for row in rows)}
        self.assertEqual(len(rows), len(hashes))
        for folder in (experiment, root / "runtimes/robonly_suffix", root / "deployment/exp010_sim_tmp"):
            for path in folder.rglob("*.py"):
                self.assertIn(path.relative_to(root).as_posix(), hashes)
        self.assertIn("configs/robonly_suffix_70k.json", hashes)
        for name, expected in hashes.items():
            path = (root / name).resolve()
            self.assertTrue(path.is_relative_to(root), name)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected, name)
