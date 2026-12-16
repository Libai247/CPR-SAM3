import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from reproduce import FOLDERS, ROOT, verify


class ReplayTests(unittest.TestCase):
    def test_reference_files(self):
        for name in FOLDERS:
            profile = json.loads((ROOT / "configs" / (name + ".json")).read_text())
            plan = json.loads((ROOT / "configs/references" / (name + ".json")).read_text())
            self.assertEqual(name, plan["dataset"])
            self.assertEqual(profile["reported_evaluation_images"], plan["inputs"])
            self.assertFalse(plan["uses_ground_truth"])
            self.assertEqual(len({r["image"] for r in plan["references"]}), 64)
            for ref in plan["references"]:
                self.assertRegex(ref["sha256"], r"^[a-f0-9]{64}$")
                self.assertEqual(Path(ref["image"]).name, ref["image"])

    def test_reference_integrity_and_order(self):
        with tempfile.TemporaryDirectory() as root:
            refs = []
            for i in range(64):
                path = Path(root) / str(i)
                path.write_bytes(bytes([i]))
                refs.append(dict(image=str(i), sha256=hashlib.sha256(bytes([i])).hexdigest()))
            self.assertEqual(verify(Path(root), refs), [str(i) for i in range(64)])
            with self.assertRaises(ValueError):
                verify(Path(root), refs[1:] + refs[-1:])
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                verify(Path(root), refs)
