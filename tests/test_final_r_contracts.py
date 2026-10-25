"""Brute-force contracts; synthetic fixtures are not quality measurements."""
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from qwen_research.panel_history import add_panel_history


@pytest.mark.parametrize("adaptive", [False, True])
def test_hierarchical_loo_matches_physical_row_removal(adaptive):
    rng = np.random.default_rng(31)
    entity = np.repeat(np.arange(250), 5)
    x = pd.DataFrame({"year_factor": np.tile(np.arange(5), 250),
                      "area": 100000 + entity,
                      "category": (entity % 3).astype(str)})
    y = pd.Series((entity % 3) * 100 + entity * .1 + rng.normal(0, 10, len(x)))
    # Sparse pool, exact singletons, multiple parents, untouched query groups.
    pool = np.array([i for i in range(1100) if i % 7 != 0 and (i // 5 != 20 or i % 5 == 1)])
    query = x.iloc[[1, 101, 1200]].copy()
    cfg = {"task_type": "regression", "feature_statistics_indices": pool.tolist(),
           "panel_hierarchical_loo": True}
    with patch("qwen_research.panel_history.choose_keys", return_value=(["area"], 1.0)):
        encoded, _, info = add_panel_history(x, query, y, cfg, adaptive=adaptive)
        assert info["active"]
        for row in [1, 8, 101, 1098]:
            assert row in pool
            removed = dict(cfg, feature_statistics_indices=pool[pool != row].tolist())
            brute, _, _ = add_panel_history(x, query, y, removed, adaptive=adaptive)
            np.testing.assert_allclose(
                encoded.filter(like="entity_v2__").iloc[row],
                brute.filter(like="entity_v2__").iloc[row], rtol=2e-5, atol=1e-4)
            mutated = y.copy(); mutated.iloc[row] += 10000
            own, _, _ = add_panel_history(x, query, mutated, cfg, adaptive=adaptive)
            np.testing.assert_allclose(encoded.filter(like="entity_v2__").iloc[row],
                                       own.filter(like="entity_v2__").iloc[row], rtol=2e-5, atol=1e-4)
        _, q1, _ = add_panel_history(x, query, y, cfg, adaptive=adaptive)
        yy = y.copy(); yy.iloc[np.setdiff1d(np.arange(len(y)), pool)] += 10000
        _, q2, _ = add_panel_history(x, query, yy, cfg, adaptive=adaptive)
        pd.testing.assert_frame_equal(q1, q2)
        shuffled = dict(cfg, feature_statistics_indices=pool[::-1].tolist())
        reordered, _, _ = add_panel_history(x, query, y, shuffled, adaptive=adaptive)
        pd.testing.assert_frame_equal(encoded, reordered)


@pytest.mark.parametrize("metric,expected", [("RMSE", "l2"), ("MAE", "l1"), ("R2", "l2")])
def test_lightgbm_stops_on_requested_metric_and_refits_exact_count(metric, expected):
    from qwen_research.algorithms import prepare_and_fit, predict_family
    rng = np.random.default_rng(51)
    x = pd.DataFrame(rng.normal(size=(180, 4)), columns=list("abcd"))
    y = pd.Series(x.a * 2 + x.b ** 2 + rng.normal(0, .2, len(x)))
    spec = dict(n_estimators=120, num_leaves=7, learning_rate=.1, min_child_samples=5)
    prep, model, iterations = prepare_and_fit(
        'lightgbm', 'regression', spec, x.iloc[:120], y.iloc[:120],
        x.iloc[120:], y.iloc[120:], x, x.iloc[120:], [], threads=2, seed=51,
        optimize_macro_f1=False, target_metric=metric)
    assert list(model.evals_result_['valid_0']) == [expected]
    assert iterations == model.best_iteration_
    refit = dict(spec, n_estimators=iterations)
    _, full, count = prepare_and_fit('lightgbm','regression',refit,x,y,None,None,
        x,x.iloc[120:],[],threads=2,seed=51,optimize_macro_f1=False,target_metric=metric)
    assert count == iterations == full.n_estimators_
    assert np.isfinite(predict_family('lightgbm','regression',model,prep.transform(x))).all()


def test_diagnostics_distinguish_exact_from_coarse_without_new_features():
    entity = np.repeat(np.arange(250), 5)
    x = pd.DataFrame({'year_factor': np.tile(np.arange(5),250),
                      'area':100000+entity,'category':(entity%3).astype(str)})
    y = pd.Series(entity.astype(float))
    cfg = {'task_type':'regression','train_indices':list(range(1000))}
    xt = x.iloc[[0,1000]].copy().reset_index(drop=True)
    new = xt.iloc[[0]].copy(); new['category'] = 'unseen'; new['area'] = -1
    xt = pd.concat([xt,new],ignore_index=True)
    with patch('qwen_research.panel_history.choose_keys',return_value=(["area"],1.0)):
        a,b,plain = add_panel_history(x,xt,y,cfg)
        aa,bb,info = add_panel_history(x,xt,y,dict(cfg,panel_history_diagnostics=True))
    pd.testing.assert_frame_equal(a,aa); pd.testing.assert_frame_equal(b,bb)
    assert info['availability']['test'] == [2,1,0]
    assert info['availability']['test_exact_count'] == [5,0,0]
    assert info['availability']['test_fallback_level'] == [1,0,-1]
    assert b.entity_v2__count.iloc[1] > 0  # old column intentionally preserves fallback semantics


@pytest.mark.parametrize('pool', [[0,5], [0,1,5,6], [0,5,10,15]])
def test_nonidentifiable_eb_matches_scalar_fallback(pool):
    entity = np.repeat(np.arange(250),5)
    x = pd.DataFrame({'year_factor':np.tile(np.arange(5),250),
                      'area':100000+entity,'category':(entity%3).astype(str)})
    y = pd.Series(entity.astype(float) + np.tile([0,1,3,2,4],250))
    cfg = {'task_type':'regression','feature_statistics_indices':pool,
           'panel_hierarchical_loo':True}
    with patch('qwen_research.panel_history.choose_keys',return_value=(["area"],1.0)):
        encoded,_,_ = add_panel_history(x,x.iloc[:2],y,cfg)
        for row in pool:
            other,_,_ = add_panel_history(x,x.iloc[:2],y,
                dict(cfg,feature_statistics_indices=[v for v in pool if v!=row]))
            if len(pool)>2:
                np.testing.assert_allclose(encoded.filter(like='entity_v2__').iloc[row],
                    other.filter(like='entity_v2__').iloc[row],rtol=2e-5,atol=1e-4)
        assert np.isfinite(encoded.filter(like='entity_v2__').to_numpy()).all()


def test_key_refinement_uses_collision_and_period_structure_without_column_names():
    from qwen_research.panel_history import choose_keys
    entity = np.repeat(np.arange(250),5)
    x = pd.DataFrame({'t':np.tile(np.arange(5),250),
                      'dimension':100000+entity//4,
                      'stable_component':entity%4,
                      'weather':np.tile(np.arange(5),250)*100})
    with patch('qwen_research.features._greedy_panel_key',return_value=(None,['dimension'],1.0)):
        assert choose_keys(x,'t')[0] == ['dimension']
        refined, coverage = choose_keys(x,'t',refine=True)
    assert refined == ['dimension','stable_component']
    assert coverage == 1.0
