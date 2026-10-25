"""Sequential R1/R2/R3 rolling-origin benchmarks; pinned Python, no API."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import time
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['R1','R2','R3'],default='R1')
    parser.add_argument('--data',default='work/data/regression')
    parser.add_argument('--output',default='work/v14-bench')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--threads',type=int,default=8)
    args=parser.parse_args()
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[name]=str(args.threads)
    import numpy as np
    import pandas as pd
    import psutil
    from qwen_research.tabular import load_frames,prepare_data
    from qwen_research.features import detect_time_column
    from qwen_research.panel_history import add_panel_history
    from qwen_research.two_stage import _fit_any,_predict_any,hybrid_init_scores
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    config=prepare_data(args.data,'site_eui','regression',out/'config.json',seed=args.seed)
    _,_,x,xt,y,cats=load_frames(config)
    x['__automl_missing_count']=x.isna().sum(axis=1)
    xt['__automl_missing_count']=xt.isna().sum(axis=1)
    tcol=detect_time_column(x)
    if tcol is None:raise RuntimeError('No temporal factor')
    periods=np.sort(x[tcol].dropna().unique())
    if len(periods)<4:raise RuntimeError('Need >=4 periods')
    versions={n:importlib.metadata.version(n) for n in
              ['numpy','scipy','pandas','scikit-learn','catboost','lightgbm','xgboost','psutil']}
    report={'phase':args.phase,'seed':args.seed,'threads':args.threads,'versions':versions,
            'time_column':tcol,'rows':len(x),'source_sha':subprocess.check_output(
            ['git','rev-parse','HEAD'],text=True).strip(),'working_diff_sha256':hashlib.sha256(
            subprocess.check_output(['git','diff'])).hexdigest(),'train_sha256':hashlib.sha256(
            (Path(args.data)/'train.csv').read_bytes()).hexdigest(),'results':[]}
    baseline=None
    if args.phase!='R1':
        baseline=json.loads((out/'R1.json').read_text())
        if baseline['train_sha256']!=report['train_sha256'] or baseline['seed']!=args.seed:
            raise RuntimeError('R1 data/seed mismatch')
    def save():
        (out/(args.phase+'.json')).write_text(json.dumps(report,indent=2,default=str))
    for family in (['lightgbm','catboost'] if args.phase=='R1' else ['lightgbm']):
        params=(dict(iterations=2000,depth=8,learning_rate=.05,l2_leaf_reg=3.)
                if family=='catboost' else dict(n_estimators=2000,num_leaves=127,
                learning_rate=.03,min_child_samples=20,feature_fraction=.7,
                bagging_fraction=.8,reg_lambda=5.))
        winner=None
        if baseline:
            scores={v:np.mean([r['rmse'] for r in baseline['results']
                    if r['family']==family and r['variant']==v]) for v in ('control','loo_eb')}
            winner=min(scores,key=scores.get)
        stage_base=False
        if args.phase=='R3' and (out/'R2.json').is_file():
            r2=json.loads((out/'R2.json').read_text())['results']
            deltas=[next(r['rmse'] for r in r2 if r['period']==float(p) and r['variant']==winner)
                    -next(r['rmse'] for r in r2 if r['period']==float(p) and r['variant']=='two_stage')
                    for p in periods[-2:]]
            stage_base=all(d>=.5 for d in deltas)
        variants=['control','loo_eb'] if args.phase=='R1' else (
            [winner,'two_stage'] if args.phase=='R2' else
            ['two_stage' if stage_base else winner,'capacity'])
        for period in periods[-2:]:
            fit=np.flatnonzero((x[tcol]<period).to_numpy())
            valid=np.flatnonzero((x[tcol]==period).to_numpy())
            assert x.iloc[fit][tcol].max()<x.iloc[valid][tcol].min()
            cfg=dict(config,train_indices=fit.tolist(),valid_indices=valid.tolist(),
                     feature_statistics_indices=fit.tolist())
            split_id=hashlib.sha256(fit.tobytes()+valid.tobytes()).hexdigest()
            for variant in variants:
                started=time.monotonic()
                legacy=variant=='control' or (variant in ('two_stage','capacity') and winner=='control')
                settings=dict(cfg)
                if legacy:settings['panel_key_policy']='legacy_ablation'
                a,b,info=add_panel_history(x,xt,y,settings,adaptive=not legacy,lags=False)
                if not info.get('active'):raise RuntimeError('Panel inactive')
                spec=dict(params)
                if variant=='capacity':spec.update(n_estimators=3000,num_leaves=255)
                f0=f0_test=None;stage=None
                if variant=='two_stage' or (args.phase=='R3' and stage_base):
                    f0,f0_test,stage=hybrid_init_scores(a,b,y,fit,family,spec,cats,
                                                     threads=args.threads,seed=args.seed)
                    if not stage.get('active'):raise RuntimeError('Two-stage inactive')
                labels=y if f0 is None else y-pd.Series(f0,index=y.index)
                prep,model,it,_=_fit_any(family,'regression',spec,a.iloc[fit],labels.iloc[fit],
                    a.iloc[valid],labels.iloc[valid],a,b,cats,threads=args.threads,seed=args.seed)
                prediction=_predict_any(family,'regression',prep,model,a.iloc[valid])
                if f0 is not None:prediction=prediction+f0[valid]
                if not np.isfinite(prediction).all():raise RuntimeError('Nonfinite prediction')
                row={'family':family,'variant':variant,'parent':winner,'period':float(period),
                     'split_id':split_id,'fit_rows':len(fit),'valid_rows':len(valid),
                     'rmse':float(np.sqrt(np.mean((y.iloc[valid].to_numpy()-prediction)**2))),
                     'iterations':it,'seconds':time.monotonic()-started,
                     'rss_mb_after_fit':psutil.Process().memory_info().rss/2**20,
                     'parameters':spec,'panel':info,'two_stage':stage}
                report['results'].append(row);save();print(json.dumps(row,default=str),flush=True)
    save()

if __name__=='__main__':main()
