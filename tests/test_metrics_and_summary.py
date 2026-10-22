"""Isolated fixtures only. These checks do not establish API access or ML quality."""
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from qwen_research.metrics import (METRICS, detect_metric, score_metric,
                                   output_contract, submission_schema)
from qwen_research.dictionary import read_dictionary
from qwen_research.run_summary import summarize_run, write_summary
from qwen_research.tabular import prepare_data, CatBoostRunner, DataError
from qwen_research.predict import predict_saved
from qwen_research.submission import inspect_submission, SubmissionError
from qwen_research.algorithms import FAMILIES, available_algorithms


class MetricReferenceTests(unittest.TestCase):
    def test_regression_against_independent_formulas(self):
        y = [1., 3., 7., 9.]; p = [2., 2., 6., 8.]
        self.assertAlmostEqual(score_metric('MAE', y, p), sum(abs(a-b) for a,b in zip(y,p))/4)
        self.assertAlmostEqual(score_metric('RMSE', y, p), math.sqrt(sum((a-b)**2 for a,b in zip(y,p))/4))
        avg = sum(y)/len(y)
        self.assertAlmostEqual(score_metric('R2', y, p), 1-sum((a-b)**2 for a,b in zip(y,p))/sum((a-avg)**2 for a in y))
        self.assertEqual(METRICS['R2'][1], 'maximize')
        self.assertEqual(METRICS['LogLoss'][1], 'minimize')

    def test_f1_against_per_class_confusion_counts(self):
        y = ['a','a','a','b','b','c']; p = ['a','a','b','b','a','b']
        f = []; weighted = 0
        for c in ['a','b','c']:
            tp = sum(a == c and b == c for a,b in zip(y,p))
            fp = sum(a != c and b == c for a,b in zip(y,p))
            fn = sum(a == c and b != c for a,b in zip(y,p))
            value = 2*tp/(2*tp+fp+fn)
            f.append(value); weighted += value*y.count(c)/len(y)
        self.assertAlmostEqual(score_metric('Macro F1', y,p), sum(f)/3)
        self.assertAlmostEqual(score_metric('Weighted F1', y,p), weighted)

    def test_logloss_and_auc_against_independent_math(self):
        y = ['yes','no','yes','no']; p = np.array([[.8,.2],[.3,.7],[.6,.4],[.5,.5]])
        classes = ['yes','no']  # Deliberately non-alphabetic model order.
        expected = -sum(math.log(p[i,classes.index(label)]) for i,label in enumerate(y))/4
        self.assertAlmostEqual(score_metric('LogLoss',y,p,classes=classes), expected)
        positive = [p[i,1] for i,label in enumerate(y) if label == 'no']
        negative = [p[i,1] for i,label in enumerate(y) if label != 'no']
        auc = sum((a>b)+.5*(a==b) for a in positive for b in negative)/4
        self.assertAlmostEqual(score_metric('ROC-AUC',y,p,classes=classes),auc)

    def test_multiclass_auc_independent_one_vs_rest_ranks(self):
        y = ['b','c','a','a','b','c']; classes = ['c','a','b']
        p = np.array([[.1,.2,.7],[.5,.4,.1],[.3,.6,.1],[.1,.4,.5],[.1,.6,.3],[.8,.1,.1]])
        aucs=[]
        for j,c in enumerate(classes):
            pos=[p[i,j] for i,v in enumerate(y) if v==c]; neg=[p[i,j] for i,v in enumerate(y) if v!=c]
            aucs.append(sum((a>b)+.5*(a==b) for a in pos for b in neg)/(len(pos)*len(neg)))
        self.assertAlmostEqual(score_metric('ROC-AUC',y,p,classes=classes),sum(aucs)/3)

    def test_bad_probabilities_missing_classes_and_constant_r2_fail(self):
        for p in ([[.2,.2],[.5,.5]], [[-1,2],[.5,.5]], [[float('nan'),1],[.5,.5]]):
            with self.assertRaises(ValueError):score_metric('LogLoss',['0','1'],p,classes=['0','1'])
        with self.assertRaises(ValueError):score_metric('ROC-AUC',['a','a'],[[.5,.5]]*2,classes=['a','b'])
        with self.assertRaises(ValueError):score_metric('R2',[1,1],[1,1])

    def test_metric_detection_is_explicit_and_primary(self):
        for name, text in [('MAE','MAE'),('R2','R²'),('LogLoss','Log Loss'),('ROC-AUC','ROC_AUC'),('Weighted F1','Weighted F1')]:
            self.assertEqual(detect_metric(text),name)
        self.assertEqual(detect_metric('Primary metric: MAE\nRMSE also reported'), 'MAE')
        self.assertEqual(detect_metric('Macro F1; supplementary Accuracy and Weighted F1'),'Macro F1')
        with self.assertRaises(ValueError):detect_metric('MAE or RMSE')

    def test_probability_mapping_and_sum_validation(self):
        contract = output_contract(['id','prob_b','prob_a'],['id','x'],'target','classification','LogLoss',['a','b'])
        self.assertEqual(contract['probability_columns'],{'prob_b':'b','prob_a':'a'})
        with self.assertRaises(ValueError):output_contract(['id','target'],['id','x'],'target','classification','ROC-AUC',['yes','no'])
        with self.assertRaises(ValueError):output_contract(['id','p0','p1'],['id'],'target','classification','LogLoss',['a','b'])
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); sample=root/'sample.csv'; sample.write_text('id,prob_b,prob_a\n1,0,0\n')
            schema=submission_schema(sample,dict(contract,target='target',task_type='classification'),['a','b'])
            candidate=root/'candidate.csv';candidate.write_text('id,prob_b,prob_a\n1,0.2,0.8\n')
            inspect_submission(schema,candidate)
            candidate.write_text('id,prob_b,prob_a\n1,0.2,0.2\n')
            with self.assertRaises(SubmissionError):inspect_submission(schema,candidate)


class ObservabilityTests(unittest.TestCase):
    def test_dictionary_is_bounded_filtered_and_redacted(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'data_dictionary.csv'
            path.write_text('feature,dtype,unit,description_ru\nx,numeric,kg,sk-abcdefgh123456\nnot_a_feature,text,,excluded\n')
            result=read_dictionary(path,{'x'})
            self.assertEqual(result['matched_features'],1)
            self.assertEqual(result['entries'][0]['unit'],'kg')
            self.assertNotIn('sk-abcdefgh',json.dumps(result))
            path.write_text('feature\nx\nx\n')
            with self.assertRaises(ValueError):read_dictionary(path,{'x'})

    def test_finished_and_interrupted_summary_use_only_journal_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); journal=root/'journals/fixture';journal.mkdir(parents=True)
            (root/'data-config.json').write_text(json.dumps({'metric':'LogLoss'}))
            events=[{'event':'started','data':{'task':{'metric':'LogLoss','direction':'minimize'}}},
                {'event':'experiment_result','data':{'result':{'experiment_id':'e000','status':'succeeded','score':1.,'duration_s':2.}}},
                {'event':'accepted','data':{'experiment_id':'e001','score':.6}},
                {'event':'rejected','data':{'experiment_id':'e002','reason':'not_improved'}}]
            (journal/'events.jsonl').write_text('\n'.join(map(json.dumps,events))+'\n{')
            summary=write_summary(root)
            self.assertEqual(summary['status'],'unfinished_or_interrupted')
            self.assertAlmostEqual(summary['improvement'],.4)
            self.assertIsNone(summary['elapsed_s']); self.assertIsNone(summary['usage'])
            self.assertEqual(summary['incomplete_journal_lines'],1)
            self.assertEqual(summary['rejected_count'],1)
            self.assertTrue((root/'run-summary.md').exists())


class TrainingContractIntegration(unittest.TestCase):
    def test_metric_directions_and_binary_probability_through_real_trainer(self):
        for metric in ('MAE','R2','Weighted F1','ROC-AUC'):
            with self.subTest(metric=metric), tempfile.TemporaryDirectory() as d:
                root=Path(d); kind=METRICS[metric][0]
                rng=np.random.default_rng(31)
                x=rng.normal(size=180)
                target=x*2+rng.normal(size=180)*.1 if kind=='regression' else (x>0).astype(int)
                pd.DataFrame({'id':range(180),'x':x,'target':target}).to_csv(root/'train.csv',index=False)
                pd.DataFrame({'id':[1000,1001],'x':[-1.,1.]}).to_csv(root/'test.csv',index=False)
                (root/'sample_submission.csv').write_text('id,target\n1000,0\n1001,0\n')
                config=prepare_data(root,'target',kind,root/'config.json',metric=metric)
                runner=CatBoostRunner(root/'config.json',root/'experiments',threads=1)
                champion=1e9 if METRICS[metric][1]=='minimize' else -1e9
                result=runner._launch('fixture','catboost',{'iterations':50,'depth':3},60,champion_score=champion)
                self.assertEqual(result['status'],'succeeded',result.get('error'))
                self.assertTrue(result['diagnostics']['full_refit_performed'])
                schema=submission_schema(root/'sample_submission.csv',config,['0','1'] if kind=='classification' else ())
                inspect_submission(schema,Path(result['artifacts']['submission']))

    def test_probability_training_saved_prediction_and_schema(self):
        self._check_probability_training('catboost')

    def test_available_generic_families_preserve_probability_columns(self):
        for algorithm in available_algorithms():
            if algorithm != 'catboost':
                with self.subTest(algorithm=algorithm):
                    self._check_probability_training(algorithm)

    def _check_probability_training(self, algorithm):
        # Actual CatBoost training on an isolated fixture, not a product dataset or quality claim.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); rng=np.random.default_rng(23)
            train=pd.DataFrame({'id':range(180),'x':rng.normal(size=180),'target':['b','a','c']*60})
            test=pd.DataFrame({'id':range(1000,1012),'x':rng.normal(size=12)})
            sample=pd.DataFrame({'id':test.id,'prob_c':0.,'prob_b':0.,'prob_a':0.})
            train.to_csv(root/'train.csv',index=False);test.to_csv(root/'test.csv',index=False)
            sample.to_csv(root/'sample_submission.csv',index=False)
            config=prepare_data(root,'target','classification',root/'config.json',metric='LogLoss')
            runner=CatBoostRunner(root/'config.json',root/'experiments',threads=1)
            family=FAMILIES[algorithm]
            parameters={k:family['defaults'][k] for k in family['required']}
            iteration=family['iterations_key']
            if iteration:
                parameters[iteration]=family['bounds'][iteration][0]
            if algorithm=='catboost':parameters['depth']=3
            result=runner._launch('fixture',algorithm,parameters,60,champion_score=1e9)
            self.assertEqual(result['status'],'succeeded',result.get('error'))
            out=Path(result['artifacts']['metadata']).parent
            schema=submission_schema(root/'sample_submission.csv',config,['a','b','c'])
            inspect_submission(schema,out/'candidate.csv')
            saved=root/'saved.csv'
            predict_saved(out,root/'test.csv',root/'sample_submission.csv',saved,threads=1)
            pd.testing.assert_frame_equal(pd.read_csv(saved),pd.read_csv(out/'candidate.csv'))

    def test_rare_class_is_not_silently_dropped(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            pd.DataFrame({'id':range(50),'x':range(50),'target':['a']*49+['b']}).to_csv(root/'train.csv',index=False)
            pd.DataFrame({'id':[100],'x':[100]}).to_csv(root/'test.csv',index=False)
            (root/'sample_submission.csv').write_text('id,target\n100,a\n')
            with self.assertRaisesRegex(DataError,'Rare class'):
                prepare_data(root,'target','classification',root/'config.json')
