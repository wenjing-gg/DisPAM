import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.statistical_tests import holm_adjust


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "statistical_tests.py"


class HolmTests(unittest.TestCase):
    def test_step_down_order_ties_and_cap(self):
        adjusted = holm_adjust([0.014, 0.9, 0.01, 0.014, 0.8])
        for actual, expected in zip(adjusted, [0.056, 1.0, 0.05, 0.056, 1.0]):
            self.assertAlmostEqual(actual, expected)

    def test_paired_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline, method = root / "baseline.csv", root / "method.csv"
            header = "case_id,dice,iou,hd95,assd\n"
            baseline.write_text(header + "".join(f"{i},0,0,{i},0\n" for i in range(1, 7)))
            method.write_text(header + "".join(
                f"{i},{i/8},0,{i},0\n" for i in range(6, 0, -1)
            ))
            cmd = [sys.executable, SCRIPT, "--baseline", baseline, "--method", method]
            output = root / "results.json"
            subprocess.run([*cmd, "--output", output], check=True, capture_output=True)
            report = json.loads(output.read_text())
            self.assertEqual(report["correction"], "Holm")
            self.assertEqual(report["family_size"], 4)
            self.assertEqual(report["matched_case_count"], 6)
            self.assertEqual(report["results"]["hd95"]["p_value"], 1.0)
            dice = report["results"]["dice"]
            self.assertAlmostEqual(dice["p_value"], 0.03125)
            self.assertAlmostEqual(dice["adjusted_p_value"], 0.125)
            self.assertFalse(dice["significant"])

            custom = [*cmd, "--metric-column", "dice"]
            single = json.loads(subprocess.check_output(custom))
            self.assertEqual(single["correction"], "none")
            self.assertTrue(single["results"]["dice"]["significant"])
            pair = json.loads(subprocess.check_output([*custom, "--metric-column", "iou"]))
            self.assertEqual(pair["family_size"], 2)
            self.assertAlmostEqual(pair["results"]["dice"]["adjusted_p_value"], 0.0625)
