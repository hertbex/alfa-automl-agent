"""Paired final-sprint regression ablations. No API, one sequential process.

Every variant sees identical rows, parameters and categorical vocabulary.
The two previously used future periods are replay/selection, not untouched test.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import time
import types


def git_module(ref, name):
    source = subprocess.check_output(['git', 'show', f'{ref}:qwen_research/{name}.py'], text=True)
    module = types.ModuleType('qwen_research._ablation_' + name)
    module.__package__ = 'qwen_research'
    exec(compile(source, f'{ref}/{name}.py', 'exec'), module.__dict__)
    return module, hashlib.sha256(source.encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=['panel', 'earlystop', 'key'], required=True)
    p.add_argument('--base-ref', default='df161f2')
    p.add_argument('--data', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--threads', type=int, default=8)
    args = p.parse_args()
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = str(args.threads)
    import numpy as np
    import pandas as pd
    import psutil
    from qwen_research import panel_history, algorithms
    from qwen_research.tabular import load_frames, prepare_data
    from qwen_research.features import detect_time_column
    from qwen_research.two_stage import _fit_any, _predict_any
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    config = prepare_data(args.data, 'site_eui', 'regression', out/'config.json', seed=args.seed)
    _, _, x, xt, y, cats = load_frames(config)
    x['__automl_missing_count'] = x.isna().sum(axis=1)
    xt['__automl_missing_count'] = xt.isna().sum(axis=1)
    tcol = detect_time_column(x)
    periods = np.sort(x[tcol].dropna().unique())[-2:]
    base_panel, panel_hash = git_module(args.base_ref, 'panel_history')
    base_algorithms, algo_hash = git_module(args.base_ref, 'algorithms')
    report = dict(phase=args.phase, seed=args.seed, threads=args.threads,
                  base_ref=args.base_ref, source_sha=subprocess.check_output(
                      ['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  versions={n: importlib.metadata.version(n) for n in
                      ['numpy','scipy','pandas','scikit-learn','catboost','lightgbm','xgboost','psutil']},
                  file_hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in
                      [Path('qwen_research/panel_history.py'),Path('qwen_research/algorithms.py'),Path(__file__)]},
                  baseline_source_hashes=dict(panel=panel_hash, algorithms=algo_hash),
                  data_hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest()
                               for f in Path(args.data).glob('*.csv')},
                  interpretation='previously used temporal replay; not independent test', results=[])
    families = ['lightgbm','catboost'] if args.phase in ('panel','key') else ['lightgbm']
    for family in families:
        params = (dict(iterations=2000,depth=8,learning_rate=.05,l2_leaf_reg=3.) if family=='catboost'
                  else dict(n_estimators=2000,num_leaves=127,learning_rate=.03,
                            min_child_samples=20,feature_fraction=.7,bagging_fraction=.8,reg_lambda=5.))
        for period in periods:
            fit = np.flatnonzero((x[tcol]<period).to_numpy())
            valid = np.flatnonzero((x[tcol]==period).to_numpy())
            assert x.iloc[fit][tcol].max()<x.iloc[valid][tcol].min()
            cfg = dict(config, train_indices=fit.tolist(),valid_indices=valid.tolist(),
                       feature_statistics_indices=fit.tolist())
            split = hashlib.sha256(fit.tobytes()+valid.tobytes()).hexdigest()
            for variant in ['base','candidate']:
                started = time.monotonic()
                panel = base_panel if variant=='base' or args.phase=='earlystop' else panel_history
                settings = dict(cfg, panel_hierarchical_loo=args.phase=='panel' and variant=='candidate')
                settings['panel_refine_keys'] = args.phase=='key' and variant=='candidate'
                a, b, info = panel.add_panel_history(x,xt,y,settings,adaptive=True,lags=False)
                assert info['active']
                if family=='lightgbm':
                    alg = (algorithms if args.phase=='earlystop' and variant=='candidate' else base_algorithms)
                    kwargs = dict(threads=args.threads,seed=args.seed,optimize_macro_f1=False)
                    if args.phase=='earlystop' and variant=='candidate': kwargs['target_metric']='RMSE'
                    prep, model, it = alg.prepare_and_fit(family,'regression',params,a.iloc[fit],y.iloc[fit],
                                                         a.iloc[valid],y.iloc[valid],a,b,cats,**kwargs)
                    pred = alg.predict_family(family,'regression',model,prep.transform(a.iloc[valid]))
                else:
                    prep,model,it,_ = _fit_any(family,'regression',params,a.iloc[fit],y.iloc[fit],
                                               a.iloc[valid],y.iloc[valid],a,b,cats,
                                               threads=args.threads,seed=args.seed)
                    pred = _predict_any(family,'regression',prep,model,a.iloc[valid])
                assert np.isfinite(pred).all()
                # Distinguish exact entity history from fallback-group count.
                # Use the same keys/healing as the panel operator for diagnostics.
                _, _, diagnostic = panel_history.add_panel_history(x,xt,y,
                    dict(settings,panel_history_diagnostics=True),adaptive=True,lags=False)
                groups = np.asarray(diagnostic['availability']['train'])[valid]
                err = y.iloc[valid].to_numpy()-pred
                scores = {label:dict(rows=int((groups==code).sum()),
                    rmse=float(np.sqrt(np.mean(err[groups==code]**2))) if (groups==code).any() else None)
                    for code,label in [(2,'exact'),(1,'coarse_only'),(0,'unseen')]}
                row = dict(family=family,variant=variant,period=float(period),split_id=split,
                           fit_rows=len(fit),valid_rows=len(valid),parameters=params,
                           rmse=float(np.sqrt(np.mean(err**2))),iterations=it,
                           seconds=time.monotonic()-started,rss_mb=psutil.Process().memory_info().rss/2**20,
                           groups=scores,panel=info)
                np.savez_compressed(out/f'{family}-{period}-{variant}.npz',valid=valid,y=y.iloc[valid],prediction=pred)
                report['results'].append(row)
                (out/'results.json').write_text(json.dumps(report,indent=2,default=str))
                print(json.dumps(row,default=str),flush=True)


if __name__=='__main__': main()
