"""Run from the project root: python -m unittest tests.test_summarize_runs"""
import csv
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import summarize_runs as sr  # noqa: E402


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class SummarizeRunsTest(unittest.TestCase):
    def test_row_matches_hand_computed_values(self):
        with tempfile.TemporaryDirectory() as d:
            pairs = [("a", "Success", "1", 26.0), ("b", "Success", "0", 24.0), ("c", "Failed", "0", "")]
            write_csv(os.path.join(d, "per_pair_t_ccs_eval.csv"), [
                {"pair_id": p, "status": s, "pass_IR152": ok, "psnr": q, "ssim": 0.97, "victim_queries": 44}
                for p, s, ok, q in pairs])
            write_csv(os.path.join(d, "qa_t.csv"), [
                {"tau": 0.3, "n_passing": 2, "control_best_cos": 0.1},
                {"tau": 0.3, "n_passing": 0, "control_best_cos": 0.4}])
            with open(os.path.join(d, "fid_t_x.json"), "w") as f:
                json.dump({"run": {sr.FID_KEY: {"n": 2, "fid_vs_source": 12.34}}}, f)
            row = sr.row_for(d, "arm", "t", "IR152")
        # ASR counts the failed pair as a miss; PSNR averages the successful pairs only.
        self.assertEqual(row, ["arm", "IR152", "3", "33.3", "25.00", "0.970", "12.3", "44", "50.0", "50.0"])

    def test_bad_spec_is_rejected(self):
        with self.assertRaises(Exception):
            sr.parse_spec("no-colon")


if __name__ == "__main__":
    unittest.main()
