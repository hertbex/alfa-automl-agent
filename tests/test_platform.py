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
    def fixture(self, root, metric='RMSE', extra='', train_rows=None):
        data=root/'supplied'/'participants';data.mkdir(parents=True)
        train = 'sample_id,feature,unusual_target\n'
        if train_rows is not None:
            train += train_rows
        (data/'train.csv').write_text(train)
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
            task=self.fixture(Path(d),'Macro F1; supplementary Accuracy and Weighted F1',
                              train_rows='0,1.0,0\n1,2.0,1\n')
            self.assertEqual(discover_task(task)['metric'],'Macro F1')

    def test_accuracy_is_primary_despite_supplementary_f1(self):
        # Accuracy is a fully supported primary metric: classification task
        # type, maximize direction, label output. The metric is read from the
        # description, never guessed from the target type.
        with tempfile.TemporaryDirectory() as d:
            task=self.fixture(Path(d),'Accuracy; supplementary Macro F1 and Weighted F1',
                              train_rows='0,1.0,0\n1,2.0,1\n')
            spec=discover_task(task)
            self.assertEqual(spec['metric'],'Accuracy')
            self.assertEqual(spec['task_type'],'classification')
            self.assertEqual(spec['prediction_kind'],'label')

    def test_every_registered_metric_is_detected_with_task_type(self):
        for metric, kind in (('RMSE','regression'),('root mean squared error','regression'),
                             ('MAE','regression'),('mean absolute error','regression'),
                             ('R2','regression'),('R-squared','regression'),
                             ('Macro F1','classification'),('Weighted F1','classification'),
                             ('Accuracy','classification'),('accuracy','classification'),
                             ('ROC AUC','classification'),('ROC-AUC','classification'),
                             ('log loss','classification'),('cross-entropy','classification')):
            with tempfile.TemporaryDirectory() as d:
                # Probability metrics need real classes to bind the template.
                rows = '0,1.0,0\n1,2.0,1\n' if kind == 'classification' else None
                spec=discover_task(self.fixture(Path(d),metric,train_rows=rows))
                self.assertEqual(spec['metric'],({'R-squared':'R2','mean absolute error':'MAE',
                    'root mean squared error':'RMSE','ROC AUC':'ROC-AUC','log loss':'LogLoss',
                    'cross-entropy':'LogLoss','accuracy':'Accuracy'}.get(metric,metric)),metric)
                self.assertEqual(spec['task_type'],kind,metric)

    def test_wide_probability_template_is_discovered(self):
        # REVIEW P1 regression guard: multiclass probability templates with one
        # column per class must be accepted and bound to their classes.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); task=self.fixture(root,'LogLoss',
                train_rows='0,1.0,a\n1,2.0,b\n2,3.0,c\n')
            data=root/'supplied/participants'
            (data/'sample_submission.csv').write_text('sample_id,prob_a,prob_b,prob_c\n')
            spec=discover_task(task)
            self.assertEqual(spec['prediction_kind'],'probability')
            self.assertEqual(spec['output_columns'],['prob_a','prob_b','prob_c'])
            self.assertEqual(spec['probability_columns'],
                             {'prob_a':'a','prob_b':'b','prob_c':'c'})
            self.assertEqual(spec['output_contract']['probability_columns']['prob_b'],'b')

    def test_binary_probability_single_column_needs_positive_class(self):
        # Non-0/1 binary labels without a declared positive class are ambiguous.
        with tempfile.TemporaryDirectory() as d:
            task=self.fixture(Path(d),'ROC AUC',train_rows='0,1.0,a\n1,2.0,b\n')
            with self.assertRaises(DataError):
                discover_task(task)
        # 0/1 labels bind the positive class implicitly.
        with tempfile.TemporaryDirectory() as d:
            task=self.fixture(Path(d),'ROC AUC',train_rows='0,1.0,0\n1,2.0,1\n')
            spec=discover_task(task)
            self.assertEqual(spec['probability_columns'],{'unusual_target':'1'})

    def test_binary_probability_with_declared_positive_class(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            task=self.fixture(root,'ROC AUC',
                extra='positive_class: yes\n', train_rows='0,1.0,no\n1,2.0,yes\n')
            spec=discover_task(task)
            self.assertEqual(spec['probability_columns'],{'unusual_target':'yes'})

    def test_unknown_metric_still_fails_loudly(self):
        # Accuracy is supported now; the refusal contract is checked with a
        # genuinely unsupported metric.
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(DataError):discover_task(self.fixture(Path(d),'cohen kappa only'))

    def test_rare_class_fails_loudly_before_baseline_and_fallback(self):
        # P6 reproduction: a class with 1-2 rows stops prepare_data before any
        # baseline training or fallback publication can happen. Documented
        # known limitation; no classes are ever dropped silently.
        import pandas as pd
        from qwen_research.tabular import prepare_data
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            rows=[{'sample_id':f'r{i:03d}','feature':float(i%17),'unusual_target':
                   'rare' if i<2 else f'common{i%3}'} for i in range(90)]
            pd.DataFrame(rows).to_csv(root/'train.csv',index=False)
            pd.DataFrame([{'sample_id':'t0','feature':1.0}]).to_csv(root/'test.csv',index=False)
            pd.DataFrame([{'sample_id':'t0','unusual_target':'common0'}]).to_csv(
                root/'sample_submission.csv',index=False)
            with self.assertRaises(DataError) as caught:
                prepare_data(str(root),'unusual_target','classification',root/'config.json')
            self.assertIn('Rare class',str(caught.exception))
            self.assertFalse((root/'config.json').exists())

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
