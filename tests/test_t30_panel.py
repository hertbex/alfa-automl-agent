"""Isolated leakage/identity fixtures; not evidence of real ML quality."""
import unittest
import numpy as np
import pandas as pd
from qwen_research.panel_history import numeric_key, key_for, add_panel_history, eb_strength
from qwen_research.features import build_feature_frame

class PanelHistoryTests(unittest.TestCase):
    def fixture(self):
        entity = np.repeat(np.arange(250), 5)
        x = pd.DataFrame({'year_factor': np.tile(np.arange(5),250),
                          'area': 100000+entity, 'category': (entity%3).astype(str)})
        y = pd.Series(entity*1.5 + x.year_factor*2.)
        config = {'task_type':'regression','train_indices': list(range(1000))}
        return x, y, config
    def test_exact_integral_identity(self):
        self.assertEqual(numeric_key(pd.Series([1952,1953,165983,165984])).tolist(),
                         ['1952','1953','165983','165984'])
        self.assertEqual(key_for(pd.DataFrame({'a':[1952,1953]}),['a'],None).nunique(),2)
    def test_outer_validation_labels_cannot_change_any_features(self):
        x,y,c=self.fixture(); xt=x.iloc[:3].copy().reset_index(drop=True)
        a,b,info=add_panel_history(x,xt,y,c,lags=True)
        self.assertTrue(info['active'])
        yy=y.copy(); yy.iloc[1000:]+=1000000
        aa,bb,_=add_panel_history(x,xt,yy,c,lags=True)
        pd.testing.assert_frame_equal(a,aa);pd.testing.assert_frame_equal(b,bb)
    def test_own_label_is_excluded_from_own_encoding(self):
        # Entity 0 occupies rows 0..4 (one row per period, all inside the
        # training pool): its own label must not enter its own encoding, and
        # the encoded value is the exact mean of the entity's other rows.
        x, y, c = self.fixture()
        a, _, _ = add_panel_history(x, x.iloc[:3].copy(), y, dict(c), lags=False)
        expected = float((y.iloc[1] + y.iloc[2] + y.iloc[3] + y.iloc[4]) / 4)
        # EB keeps a tiny coarse-level share; the value must still be the
        # entity's other-row mean, not the category/global prior.
        self.assertAlmostEqual(float(a.entity_v2__mean.iloc[0]), expected, delta=1.0)
        self.assertAlmostEqual(float(a.entity_v2__count.iloc[0]), 4.0, places=4)
        yy = y.copy(); yy.iloc[0] += 1000000
        b, _, _ = add_panel_history(x, x.iloc[:3].copy(), yy, dict(c), lags=False)
        # Own label mutation leaves own row unchanged; entity mates may move.
        pd.testing.assert_frame_equal(a.iloc[[0]], b.iloc[[0]])
    def test_last_uses_strict_past_and_averages_ties(self):
        x,y,c=self.fixture();c['train_indices']=list(range(len(x)))
        test=x.iloc[[0,0]].copy().reset_index(drop=True);test.year_factor=[2,9]
        y.iloc[:5]=[10.,20.,900000.,800000.,30.]
        _,out,_=add_panel_history(x,test,y,c,lags=True)
        self.assertAlmostEqual(out.entity_v2__last.iloc[0],20.)
        self.assertAlmostEqual(out.entity_v2__last.iloc[1],30.)
    def test_loo_excludes_own_label_beyond_first_group_and_sparse_pool(self):
        x,y,c=self.fixture()
        c['train_indices']=[i for i in range(1000) if i%5 != 4]
        a,_,_=add_panel_history(x,x.iloc[:3].copy(),y,c)
        for row in (1,7,158,997):
            yy=y.copy();yy.iloc[row]+=100000
            b,_,_=add_panel_history(x,x.iloc[:3].copy(),yy,c)
            np.testing.assert_allclose(a.filter(like='entity_v2__').iloc[row],
                                       b.filter(like='entity_v2__').iloc[row],rtol=1e-5,atol=1e-4)
            self.assertEqual(a.entity_v2__count.iloc[row],3)
    def test_temporal_oof_retains_past_fit_indices(self):
        from qwen_research.tabular import build_oof_folds
        time=np.repeat(np.arange(6),5)
        info,_=build_oof_folds('regression',range(30),pd.Series(np.arange(30)),order=time)
        for tr,va in zip(info['train_folds'],info['folds']):
            self.assertLess(time[tr].max(),time[va].min())
            self.assertFalse(set(tr)&set(va))
    def test_future_labels_do_not_change_directed_history(self):
        x,y,c=self.fixture();c['train_indices']=list(range(len(x)))
        test=x.iloc[[0]].copy().reset_index(drop=True);test.year_factor=[2]
        _,a,_=add_panel_history(x,test,y,c,lags=True)
        yy=y.copy();yy.loc[x.year_factor>=2]+=1000000
        _,b,_=add_panel_history(x,test,yy,c,lags=True)
        cols=[v for v in a if v.startswith('entity_v2__') and v not in
              ('entity_v2__mean','entity_v2__std','entity_v2__count')]
        pd.testing.assert_frame_equal(a[cols],b[cols])
    def test_statistics_pool_order_does_not_change_features(self):
        x,y,c=self.fixture();xt=x.iloc[:3].copy().reset_index(drop=True)
        a,b,_=add_panel_history(x,xt,y,c)
        c['train_indices']=list(reversed(c['train_indices']))
        aa,bb,_=add_panel_history(x,xt,y,c)
        pd.testing.assert_frame_equal(a,aa);pd.testing.assert_frame_equal(b,bb)
    def test_key_parts_cannot_collide_on_delimiters(self):
        x=pd.DataFrame({'one':['a|b','a'], 'two':['c','b|c']})
        self.assertEqual(key_for(x,[],None).nunique(),2)
    def test_eb_estimate_is_not_forced_to_research_guess(self):
        t=pd.DataFrame({'key':['a','a','b','b'],'y':[0.,0.,100.,100.]})
        self.assertAlmostEqual(eb_strength(t.groupby('key').y),.001)
    def test_classification_unsupervised_duplicates(self):
        x=pd.DataFrame({'sbytes':[1.,1.,3.,4.], 'dbytes':[2.,2.,1.,4.]})
        xt=x.iloc[:1].copy();y=pd.Series(['a','b','a','b'])
        a,b,info=build_feature_frame(x,xt,y,{'task_type':'classification'},['classification_v2'])
        self.assertIn('row__log_multiplicity',a)
        self.assertAlmostEqual(a['pair_v2__sbytes__asym__dbytes'].iloc[0],-1/3,places=5)
        self.assertEqual(a['row__log_multiplicity'].iloc[0],b['row__log_multiplicity'].iloc[0])
