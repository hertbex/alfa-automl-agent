"""Run an unpacked ZIP on a target-hidden temporal replay or supplied task.

No API credentials are passed to the child. The external truth never enters
its task directory. Local replay periods were previously researched.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--zip', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--replay', action='store_true')
    p.add_argument('--seconds', type=int, default=900)
    p.add_argument('--experiments', type=int, default=6)
    p.add_argument('--holdout-period', type=int, default=None,
                   help='replay holdout period value; default = last train period')
    args = p.parse_args()
    import numpy as np
    import pandas as pd
    from qwen_research.platform_entry import discover_task
    from qwen_research.features import detect_time_column
    spec = discover_task(args.data/'task.md')
    target = spec['target']
    root = args.output.resolve(); root.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(args.zip) as z:
        assert z.testzip() is None
        assert all('/' not in n and (n.endswith('.py') or n=='requirements.txt') for n in z.namelist())
        z.extractall(root)
    truth = None
    if args.replay:
        train = pd.read_csv(spec['files']['train.csv'])
        tcol = detect_time_column(train.drop(columns=[target]))
        period = (args.holdout_period if args.holdout_period is not None
                  else train[tcol].max())
        holdout = train.loc[train[tcol]==period].copy()
        train.loc[train[tcol]<period].to_csv(root/'train.csv',index=False)
        holdout.drop(columns=[target]).to_csv(root/'test.csv',index=False)
        sample = holdout[spec['id_columns']].copy(); sample[target] = 0.
        sample.to_csv(root/'sample_submission.csv',index=False)
        truth = holdout[target].to_numpy()
        # y is kept by this parent process, outside the child's input directory.
        task = (f'# Temporal replay\nTrain from scratch on `train.csv`. '
                f'Predict {target} for `test.csv`, template `sample_submission.csv`. '
                f'Metric: RMSE. Save submission.csv with columns '+','.join(sample.columns)+'.\n')
        (root/'task.md').write_text(task)
    else:
        for name, source in spec['files'].items():
            shutil.copyfile(source,root/name)
        # Flatten references while preserving the official task description.
        text = (args.data/'task.md').read_text()
        import re
        text = re.sub(r'`[^`\n]*/(train|test|sample_submission|data_dictionary)\.csv`',
                      lambda m: '`'+m.group(1)+'.csv`',text)
        (root/'task.md').write_text(text)
    env = dict(os.environ)
    for key in list(env):
        if key.startswith(('OPENAI_', 'QWEN_')): env.pop(key,None)
    env['RUN_LIVE_QWEN'] = '0'
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','LOKY_MAX_CPU_COUNT'):
        env[name] = '8'
    started = time.monotonic()
    with (root/'run.log').open('w') as log:
        result = subprocess.run([sys.executable,'solution.py','task.md','--seconds',str(args.seconds),
            '--max-experiments',str(args.experiments)],cwd=root,env=env,
            stdout=log,stderr=subprocess.STDOUT,timeout=args.seconds+30)
    if result.returncode:
        raise RuntimeError(f'exit {result.returncode}; see {root}/run.log')
    actual = pd.read_csv(root/'submission.csv')
    template = pd.read_csv(root/'sample_submission.csv')
    assert actual.columns.tolist() == template.columns.tolist()
    assert len(actual) == len(template)
    for col in spec['id_columns']: assert actual[col].equals(template[col])
    if spec['task_type']=='regression': assert np.isfinite(actual[target]).all()
    else:
        labels = set(pd.read_csv(root/'train.csv',usecols=[target],dtype=str)[target])
        assert set(actual[target].astype(str)) <= labels
    summaries = []
    for path in root.rglob('result.json'):
        d = json.loads(path.read_text())
        if isinstance(d,dict) and 'research' in d and 'llm_usage' in d['research']:
            assert d['research']['llm_usage']['requests'] == 0
            summaries.append(d)
    assert len(summaries) == 1, 'Expected one real training summary with API usage accounting'
    configs = [json.loads(p.read_text()) for p in root.rglob('data-config.json')]
    report = dict(zip_sha256=hashlib.sha256(args.zip.read_bytes()).hexdigest(),
                  seconds=time.monotonic()-started,exit_code=result.returncode,
                  rows=len(actual),columns=actual.columns.tolist(),replay=args.replay,
                  metric=spec['metric'],api_credentials_removed=True,
                  rmse=float(np.sqrt(np.mean((truth-actual[target].to_numpy())**2))) if truth is not None else None,
                  config=[{k:c.get(k) for k in ('validation_strategy','panel_research_v2','panel_final_r','forecast_period_column','seed')}
                          for c in configs],results=summaries,
                  trained_model_published=summaries[0]['research']['best_result'] is not None)
    (root/'verification.json').write_text(json.dumps(report,indent=2,default=str))
    print(json.dumps({k:v for k,v in report.items() if k!='results'},indent=2))
    assert report['trained_model_published'], 'Only constant fallback was published; not an ML training smoke success'


if __name__=='__main__': main()
