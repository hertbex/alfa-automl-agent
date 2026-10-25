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


def test_final_policy_is_opt_in_family_metric_and_regime_gated():
    from qwen_research.tabular import panel_model_config
    base = dict(task_type='regression',metric='RMSE',panel_final_r=True,panel_research_v2=True)
    assert panel_model_config(base,'lightgbm')['panel_refine_keys'] is True
    assert 'panel_refine_keys' not in base
    for family in ('catboost','xgboost'):
        assert panel_model_config(base,family) == base
    for field,value in [('task_type','classification'),('metric','MAE'),('metric','R2'),
                        ('panel_final_r',False),('panel_research_v2',False)]:
        config = dict(base,**{field:value})
        assert panel_model_config(config,'lightgbm') == config


@pytest.mark.parametrize('metric', ['balanced accuracy','balanced  accuracy','balanced-accuracy',
                                   'balanced_accuracy','BALANCED\tACCURACY'])
def test_accuracy_does_not_silently_accept_a_different_metric(metric):
    from qwen_research.metrics import resolve_metric_from_text, MetricError
    with pytest.raises(MetricError): resolve_metric_from_text('Primary metric: '+metric)


def test_saved_panel_pipeline_rebuilds_exact_feature_recipe(tmp_path):
    from qwen_research.predict import _rebuild_block_features
    from qwen_research.features import build_feature_frame
    from qwen_research.tabular import load_frames
    entity = np.repeat(np.arange(250),5)
    frame = pd.DataFrame({'row_id':np.arange(len(entity)),
        'year_factor':np.tile(np.arange(1,6),250),'dimension':100000+entity//4,
        'stable_component':entity%4,'target':entity.astype(float)**2})
    frame.to_csv(tmp_path/'train.csv',index=False)
    test = frame.iloc[:10].drop(columns='target').copy(); test['year_factor'] = 6
    test.to_csv(tmp_path/'test.csv',index=False)
    test[['row_id']].assign(target=0.).to_csv(tmp_path/'sample_submission.csv',index=False)
    pipeline = dict(blocks=['panel_bayes_v2'],data_directory=str(tmp_path),target='target',
        task_type='regression',seed=42,panel_research_v2=True,panel_refine_keys=True,
        panel_hierarchical_loo=True,statistics_indices=list(range(len(frame))))
    actual,_ = _rebuild_block_features(pipeline,tmp_path/'test.csv',add_missing_count=False)
    config = dict(pipeline,feature_statistics_indices=pipeline['statistics_indices'])
    _,_,x,xt,y,_ = load_frames(config)
    _,expected,_ = build_feature_frame(x,xt,y,config,pipeline['blocks'])
    pd.testing.assert_frame_equal(actual,expected)
    _,old,_ = build_feature_frame(x,xt,y,dict(config,panel_refine_keys=False),pipeline['blocks'])
    assert (actual.entity_v2__count != old.entity_v2__count).any()


def test_final_flag_survives_flat_archive(tmp_path):
    import ast
    import json
    import zipfile
    from pathlib import Path
    from build_solution import build
    root = Path(__file__).resolve().parents[1]
    path = tmp_path/'candidate.zip'
    manifest = build(root,root/'requirements.txt',path,panel_research_v2=True,
                     panel_final_r=True,postprocess_f1_bias=True)
    assert manifest['panel_final_r'] is True
    assert json.loads(path.with_suffix('.manifest.json').read_text())['panel_final_r'] is True
    with zipfile.ZipFile(path) as z:
        calls = [n for n in ast.walk(ast.parse(z.read('solution.py'))) if isinstance(n,ast.Call)]
        main = next(n for n in calls if isinstance(n.func,ast.Name) and n.func.id=='main')
        assert next(n.value.value for n in main.keywords if n.arg=='default_panel_final_r') is True


def test_forecast_member_restores_the_full_feature_recipe(tmp_path):
    import json
    from qwen_research.tabular import TabularRunner
    metadata = dict(algorithm='lightgbm',audit_parameters=dict(n_estimators=89,num_leaves=31),
        feature_blocks=['panel_bayes_v2','group_numeric_stats'],add_missing_count=True,
        log_target=False,best_iterations=89,residual_prior={'column':'entity_v2__mean'},
        panel_two_stage=False)
    path = tmp_path/'model-metadata.json'; path.write_text(json.dumps(metadata))
    # No training in this contract: capture the recipe at the process boundary.
    runner = object.__new__(TabularRunner)
    with patch.object(runner,'_launch',return_value={'status':'failed'}) as launch:
        assert runner.forecast_member({'experiment_id':'e002','artifacts':{'metadata':str(path)}},
                                      timeout_s=60) is None
    params = launch.call_args.args[2]
    assert params['feature_blocks'] == metadata['feature_blocks']
    assert params['add_missing_count'] is True
    assert params['log_target'] is False
    assert params['residual_prior'] is True
    assert params['n_estimators'] == 89
    assert launch.call_args.kwargs['fixed_iterations'] == 89


def test_forecast_accepts_trusted_early_stop_below_proposal_minimum(tmp_path):
    import json
    from qwen_research.tabular import TabularRunner
    metadata = dict(algorithm='xgboost',audit_parameters=dict(n_estimators=9,max_depth=8,
        learning_rate=.04),feature_blocks=['panel_bayes_v2'],best_iterations=9)
    path = tmp_path/'metadata.json';path.write_text(json.dumps(metadata))
    runner = object.__new__(TabularRunner)
    with patch.object(runner,'_launch',return_value={'status':'failed'}) as launch:
        runner.forecast_member({'experiment_id':'x','artifacts':{'metadata':str(path)}},timeout_s=60)
    assert launch.call_args.args[2]['n_estimators'] == 20
    assert launch.call_args.kwargs['fixed_iterations'] == 9


def test_real_forecast_worker_uses_nine_trees_and_keeps_feature_blocks(tmp_path):
    import json
    from qwen_research.tabular import TabularRunner,prepare_data
    rows = np.arange(200)
    frame = pd.DataFrame({'row_id':rows,'x':rows%13,'group':(rows%4).astype(str),
                          'target':(rows%13)*2. + rows%4})
    frame.iloc[:160].to_csv(tmp_path/'train.csv',index=False)
    frame.iloc[160:].drop(columns='target').to_csv(tmp_path/'test.csv',index=False)
    frame.iloc[160:][['row_id']].assign(target=0.).to_csv(tmp_path/'sample_submission.csv',index=False)
    prepare_data(tmp_path,'target','regression',tmp_path/'config.json')
    metadata = dict(algorithm='xgboost',audit_parameters=dict(n_estimators=9,max_depth=3,
        learning_rate=.04),feature_blocks=['group_numeric_stats'],best_iterations=9)
    path = tmp_path/'metadata.json';path.write_text(json.dumps(metadata))
    runner = TabularRunner(tmp_path/'config.json',tmp_path/'experiments',threads=2)
    member = runner.forecast_member({'experiment_id':'x','artifacts':{'metadata':str(path)}},timeout_s=60)
    assert member is not None
    results = list((tmp_path/'experiments').rglob('worker-result.json'))
    assert len(results) == 1
    result = json.loads(results[0].read_text())
    assert result['diagnostics']['best_iterations'] == 9
    assert result['diagnostics']['feature_blocks']['requested_blocks'] == ['group_numeric_stats']


def test_saved_classifier_replays_legacy_and_f1_policy_only_for_macro_f1():
    from qwen_research.predict import _saved_label_predictions
    p = np.array([[.6,.4],[.2,.8]])
    classes = ['a','b']
    meta = dict(metric='Macro F1',calibration=dict(multipliers={'a':1.,'b':2.}))
    assert _saved_label_predictions(p,classes,meta).tolist() == ['b','b']
    for metric in ['Accuracy','Weighted F1']:
        assert _saved_label_predictions(p,classes,dict(meta,metric=metric)).tolist() == ['a','b']
    meta['calibration'] = dict(policy=dict(method='f1_bias',temperature=1.,
        delta=[0.,np.log(2.)],classes=classes))
    assert _saved_label_predictions(p,classes,meta).tolist() == ['b','b']
