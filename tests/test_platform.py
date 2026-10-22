"""Platform contract guards. All constructed CSV/Markdown are isolated unit fixtures."""
import ast
import tempfile
import unittest
from pathlib import Path
import zipfile
from qwen_research.platform_entry import discover_task
from qwen_research.tabular import DataError
from build_solution import build

class PlatformContractTests(unittest.TestCase):
    def fixture(self, root, metric='RMSE', extra=''):
        data=root/'supplied'/'participants';data.mkdir(parents=True)
        (data/'train.csv').write_text('sample_id,feature,unusual_target\n')
        (data/'test.csv').write_text('sample_id,feature\n')
        (data/'sample_submission.csv').write_text('sample_id,unusual_target\n')
        task=root/'task.md'
        task.write_text(metric+'\n'+ '\n'.join('`supplied/participants/'+n+'`' for n in ('train.csv','test.csv','sample_submission.csv'))+'\n'+extra)
        return task

    def test_unseen_target_and_nested_paths_are_discovered(self):
        with tempfile.TemporaryDirectory() as d:
            task=self.fixture(Path(d));spec=discover_task(task)
            self.assertEqual(spec['target'],'unusual_target')
            self.assertEqual(spec['task_type'],'regression')
            self.assertEqual(spec['id_columns'],['sample_id'])

    def test_macro_is_primary_despite_supplementary_accuracy(self):
        with tempfile.TemporaryDirectory() as d:
            task=self.fixture(Path(d),'Macro F1; supplementary Accuracy and Weighted F1')
            self.assertEqual(discover_task(task)['metric'],'Macro F1')

    def test_every_registered_metric_is_detected_with_task_type(self):
        for metric, kind in (('RMSE','regression'),('root mean squared error','regression'),
                             ('MAE','regression'),('mean absolute error','regression'),
                             ('R2','regression'),('R-squared','regression'),
                             ('Macro F1','classification'),('Weighted F1','classification'),
                             ('ROC AUC','classification'),('ROC-AUC','classification'),
                             ('log loss','classification'),('cross-entropy','classification')):
            with tempfile.TemporaryDirectory() as d:
                spec=discover_task(self.fixture(Path(d),metric))
                self.assertEqual(spec['metric'],({'R-squared':'R2','mean absolute error':'MAE',
                    'root mean squared error':'RMSE','ROC AUC':'ROC-AUC','log loss':'LogLoss',
                    'cross-entropy':'LogLoss'}.get(metric,metric)),metric)
                self.assertEqual(spec['task_type'],kind,metric)

    def test_unknown_metric_still_fails_loudly(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(DataError):discover_task(self.fixture(Path(d),'accuracy only'))

    def test_escape_path_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            task=self.fixture(Path(d),extra='`../train.csv`')
            with self.assertRaises(DataError):discover_task(task)

    def test_dictionary_is_discovered_without_dataset_values(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); task=self.fixture(root)
            (root/'supplied/participants/data_dictionary.csv').write_text('feature,dtype,unit\nfeature,numeric,kg\n')
            spec=discover_task(task)
            self.assertEqual(spec['dictionary_summary']['entries'][0]['unit'],'kg')
            self.assertIn('data_dictionary.csv',spec['files'])

    def test_dictionary_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            task=self.fixture(Path(d),extra='`../data_dictionary.csv`')
            with self.assertRaises(DataError):discover_task(task)

    def test_ambiguous_target_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            task=self.fixture(Path(d))
            (Path(d)/'supplied/participants/train.csv').write_text('sample_id,feature,target_one,target_two\n')
            with self.assertRaises(DataError):discover_task(task)

    def test_built_archive_has_only_flat_python_and_exact_requirements(self):
        source=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'solution.zip'
            build(source,source/'requirements.txt',out)
            with zipfile.ZipFile(out) as archive:
                names=archive.namelist()
                self.assertIn('solution.py',names)
                self.assertIn('automl_platform_entry.py',names)
                self.assertEqual(archive.read('requirements.txt'),(source/'requirements.txt').read_bytes())
                for name in names:
                    self.assertNotIn('/',name)
                    if name.endswith('.py'):
                        tree=ast.parse(archive.read(name))
                        self.assertFalse(any(isinstance(n,ast.ImportFrom) and n.level for n in ast.walk(tree)))

if __name__=='__main__':unittest.main()
