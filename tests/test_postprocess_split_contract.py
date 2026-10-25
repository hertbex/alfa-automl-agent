"""C1 split-contract tests: the measurement itself must be correct.

Synthetic fixtures only; success is not evidence of ML quality (AGENTS.md).
Covers the final-c-validation checklist: dev/audit disjoint and exactly
covering, per-class audit counts, one inner fold per dev row, inner-train
isolation, and seed reproducibility across fresh processes.
"""
import json
import subprocess
import sys
import unittest

import numpy as np

from tools.bench_postprocess_tau import (INNER_FOLDS, index_hash,
                                         stratified_split)
from qwen_research.postprocessing import _stratified_folds

LABELS = np.array(["a"] * 517 + ["b"] * 311 + ["c"] * 137 + ["d"] * 23 + ["e"] * 8)


def split_folds(y, seed, folds=INNER_FOLDS):
    dev, audit = stratified_split(y, 0.2, seed)
    fold_ids = _stratified_folds(y[dev], folds, seed + 1)
    return dev, audit, fold_ids


class SplitContractTests(unittest.TestCase):
    def test_dev_audit_disjoint_and_exact_cover(self):
        for seed in (42, 7):
            dev, audit, _ = split_folds(LABELS, seed)
            self.assertEqual(len(set(dev) & set(audit)), 0)
            self.assertEqual(sorted(np.concatenate([dev, audit])),
                             list(range(len(LABELS))))
            self.assertEqual(len(dev) + len(audit), len(LABELS))

    def test_audit_class_counts_follow_rule(self):
        for seed in (42, 7):
            _, audit, _ = split_folds(LABELS, seed)
            for name in np.unique(LABELS):
                expected = max(1, int(round(int((LABELS == name).sum()) * 0.2)))
                self.assertEqual(int((LABELS[audit] == name).sum()), expected,
                                 f"class {name} seed {seed}")

    def test_every_dev_row_gets_exactly_one_fold(self):
        dev, audit, fold_ids = split_folds(LABELS, 42)
        self.assertEqual(len(fold_ids), len(dev))
        self.assertTrue(np.isin(fold_ids, np.arange(INNER_FOLDS)).all())
        fold_full = np.full(len(LABELS), -1, dtype="int64")
        fold_full[dev] = fold_ids
        self.assertEqual(int((fold_full[dev] >= 0).sum()), len(dev))
        self.assertEqual(int((fold_full[audit] == -1).sum()), len(audit))

    def test_inner_train_excludes_inner_validation_and_outer_audit(self):
        dev, audit, fold_ids = split_folds(LABELS, 42)
        audit_set = set(audit)
        for fold in range(INNER_FOLDS):
            inner_valid = set(dev[fold_ids == fold].tolist())
            inner_train = set(dev[fold_ids != fold].tolist())
            self.assertEqual(len(inner_valid & inner_train), 0)
            self.assertEqual(len(inner_train & audit_set), 0,
                             "audit rows must never enter inner training")
            self.assertEqual(len(inner_valid & audit_set), 0)

    def test_seed_reproducible_in_fresh_processes(self):
        script = (
            "import json,sys;import numpy as np;"
            "sys.path.insert(0,{root!r});"
            "from tools.bench_postprocess_tau import stratified_split,index_hash;"
            "from qwen_research.postprocessing import _stratified_folds;"
            "y=np.array({labels!r},dtype=object);"
            "dev,audit=stratified_split(y,0.2,42);"
            "folds=_stratified_folds(y[dev],{folds},43);"
            "print(json.dumps({{'dev':index_hash(dev),'audit':index_hash(audit),"
            "'folds':index_hash(folds)}}))"
        ).format(root=".", labels=LABELS.tolist(), folds=INNER_FOLDS)
        expected = {"dev": index_hash(stratified_split(LABELS, 0.2, 42)[0]),
                    "audit": index_hash(stratified_split(LABELS, 0.2, 42)[1])}
        outputs = []
        for _ in range(2):
            result = subprocess.run([sys.executable, "-c", script],
                                    capture_output=True, text=True, check=True)
            outputs.append(json.loads(result.stdout.strip().splitlines()[-1]))
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(outputs[0]["dev"], expected["dev"])
        self.assertEqual(outputs[0]["audit"], expected["audit"])


if __name__ == "__main__":
    unittest.main()
