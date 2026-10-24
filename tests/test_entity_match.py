"""В3 tool: the fuzzy entity-match script must merge jittered entities and stay deterministic."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "entity_match_fuzzy.py"


def make_data(root):
    import pandas as pd
    rows = []
    for period in (1, 2, 3):
        for cluster in range(30):
            base_area = 50 + 10 * cluster
            for jitter in (0.0, 0.3):  # the same building, two measurements
                rows.append({"row_id": len(rows), "Year_Factor": period,
                             "building_class": "A" if cluster % 2 else "B",
                             "floor_area": base_area + jitter,
                             "year_built": 1970 + (cluster % 10),
                             "target": cluster})
    frame = pd.DataFrame(rows)
    frame.iloc[:120].to_csv(root / "train.csv", index=False)
    frame.iloc[120:].drop(columns=["target"]).to_csv(root / "test.csv", index=False)


class EntityMatchToolTests(unittest.TestCase):
    def run_tool(self, root, output=None):
        command = [sys.executable, str(SCRIPT), "--data", str(root),
                   "--categories", "building_class"]
        if output is not None:
            command += ["--output", str(output)]
        process = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)
        return json.loads(process.stdout)

    def test_fuzzy_key_merges_jittered_copies_and_scores_panel(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_data(root)
            report = self.run_tool(root)
            exact = report["keys_compared"]["exact"]
            fuzzy = report["keys_compared"]["fuzzy"]
            # 180 rows; each entity was measured twice (jitter 0.3) in each
            # of 3 periods. The exact key already merges periods but splits
            # the jitter pair: 60 keys. Fuzzy reuniting the pair gives 30.
            self.assertEqual(report["rows"], 180)
            self.assertEqual(exact["distinct_keys"], 60)
            self.assertEqual(fuzzy["distinct_keys"], 30)
            self.assertEqual(report["merges"]["exact_keys_merged_into_fuzzy"], 30)
            # Every entity carries two exact keys (the jitter pair), so all
            # 180 rows land in a fuzzy cluster holding more than one key.
            self.assertEqual(report["merges"]["rows_in_mixed_clusters"], 180)
            # Panel signature: both keys form compact multi-period groups
            # here (exact already merges periods); the fuzzy win is the key
            # count, not the signature.
            signature = report["panel_signature"]
            self.assertGreater(signature["fuzzy"], 0.5)
            self.assertGreaterEqual(signature["fuzzy"], signature["exact"])

    def test_report_is_deterministic(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_data(root)
            first = self.run_tool(root)
            second = self.run_tool(root)
            self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
