import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from example import generate


class GridTest(unittest.TestCase):
    def test_known_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "demo"
            generate(root)
            self.check_fit(root, Path(tmp), 16500)

    def test_zpektr(self):
        root = Path(__file__).parent / "examples" / "zpektr"
        with tempfile.TemporaryDirectory() as tmp:
            result = self.check_fit(root, Path(tmp), 18000)
            self.assertEqual(result["logg"], 4.0)
            self.assertEqual(result["inclination_deg"], 50)

    def check_fit(self, root, tmp, temperature):
        out = Path(tmp) / "results"
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("advi3_zpektr.py")),
                "--input",
                root / "observations",
                "--grid",
                root / "grid",
                "--list",
                root / "models.txt",
                "--output",
                out,
                "--skip-advi",
            ],
            check=True,
        )
        result = json.loads((out / "Jdemo" / "result.json").read_text())
        self.assertEqual(result["Teff_K"], temperature)
        self.assertEqual(result["shift_A"], 0)
        self.assertEqual(result["advi_status"], "not_run")
        return result
