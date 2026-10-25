"""Integration guards: task-local opt-in, benchmark split, build provenance."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from tools.bench_postprocess_tau import stratified_split
from qwen_research.platform_entry import run_task
from build_solution import build

class MergeGuards(unittest.TestCase):
    def test_split_has_exact_class_counts_and_covers_every_row(self):
        y=np.array(["a"]*51+["b"]*32+["c"]*17)
        # Uninitialized bool storage may legally contain all True.
        original_empty=np.empty
        def dirty_empty(shape,*args,**kwargs):
            if shape==len(y) and kwargs.get("dtype") is bool:
                return np.ones(shape,dtype=bool)
            return original_empty(shape,*args,**kwargs)
        with patch("tools.bench_postprocess_tau.np.empty",side_effect=dirty_empty):
            dev,audit=stratified_split(y,.2,42)
        self.assertFalse(set(dev)&set(audit))
        self.assertEqual(sorted([*dev,*audit]),list(range(len(y))))
        for name in np.unique(y):
            self.assertEqual(int((y[audit]==name).sum()),
                             max(1,round(int((y==name).sum())*.2)))
        again=stratified_split(y,.2,42)
        np.testing.assert_array_equal(dev,again[0])
        np.testing.assert_array_equal(audit,again[1])

    def test_global_build_flag_only_reaches_macro_f1_task(self):
        for kind,metric,expected in (("regression","RMSE",False),
                                     ("regression","R2",False),
                                     ("classification","LogLoss",False),
                                     ("classification","Weighted F1",False),
                                     ("classification","Macro F1",True)):
            with self.subTest(metric=metric),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);task=root/"task.md";task.write_text(metric)
                spec={"task_type":kind,"target":"target","metric":metric,"files":{}}
                with patch("qwen_research.platform_entry.discover_task",return_value=spec), \
                     patch("qwen_research.platform_entry.signal.signal"), \
                     patch("qwen_research.train.main",return_value=0) as train:
                    run_task(task,480,2,panel_research_v2=True,postprocess_f1_bias=True,
                             panel_final_r=True)
                argv=train.call_args.args[0]
                self.assertEqual("--postprocess-f1-bias" in argv,expected)
                self.assertIn("--panel-research-v2",argv)
                self.assertEqual("--panel-final-r" in argv,kind == "regression" and metric == "RMSE")

    def test_benchmark_cannot_mislabel_lightgbm_as_another_family(self):
        from tools.bench_postprocess_tau import predict_raw
        with self.assertRaisesRegex(ValueError, "lightgbm only"):
            predict_raw("xgboost", {}, None, None, [], None, None, None, [], 8, 42)

    def test_manifest_records_both_independent_flags(self):
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            m=build(root,root/"requirements.txt",Path(tmp)/"candidate.zip",
                    panel_research_v2=True,postprocess_f1_bias=True)
            self.assertTrue(m["panel_research_v2"])
            self.assertTrue(m["postprocess_f1_bias"])
