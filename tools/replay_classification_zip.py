"""Run an unpacked ZIP on a stratified target-hidden classification replay.

The official classification train is split stratified 80/20: the child gets
80% as train.csv and the held-out 20% as test.csv (target stripped). Macro F1
of the published submission against the held-out labels is the replay score.
Truth never enters the child's task directory.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--zip', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--seconds', type=int, default=900)
    p.add_argument('--experiments', type=int, default=6)
    args = p.parse_args()
    import numpy as np
    import pandas as pd
    from sklearn.metrics import f1_score
    from sklearn.model_selection import train_test_split
    from qwen_research.platform_entry import discover_task
    spec = discover_task(args.data / 'task.md')
    target = spec['target']
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(args.zip) as z:
        assert z.testzip() is None
        assert all('/' not in n and (n.endswith('.py') or n == 'requirements.txt')
                   for n in z.namelist())
        z.extractall(root)
    train = pd.read_csv(spec['files']['train.csv'])
    dev_idx, hold_idx = train_test_split(
        np.arange(len(train)), test_size=0.2, random_state=args.seed,
        stratify=train[target].astype(str))
    dev, holdout = train.iloc[np.sort(dev_idx)].copy(), train.iloc[np.sort(hold_idx)].copy()
    dev.to_csv(root / 'train.csv', index=False)
    holdout.drop(columns=[target]).to_csv(root / 'test.csv', index=False)
    sample = holdout[spec['id_columns']].copy()
    sample[target] = train[target].astype(str).value_counts().idxmax()
    sample.to_csv(root / 'sample_submission.csv', index=False)
    truth = holdout[target].astype(str).to_numpy()
    task = ('# Stratified replay\nTrain from scratch on `train.csv`. '
            f'Predict {target} for `test.csv`, template `sample_submission.csv`. '
            'Metric: Macro F1. Save submission.csv with columns '
            + ','.join(sample.columns) + '.\n')
    (root / 'task.md').write_text(task, encoding='utf-8')
    env = dict(os.environ)
    for key in list(env):
        if key.startswith(('OPENAI_', 'QWEN_')):
            env.pop(key, None)
    env['RUN_LIVE_QWEN'] = '0'
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONUTF8'] = '1'
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'LOKY_MAX_CPU_COUNT'):
        env[name] = '8'
    started = time.monotonic()
    with (root / 'run.log').open('w', encoding='utf-8') as log:
        result = subprocess.run([sys.executable, 'solution.py', 'task.md',
                                 '--seconds', str(args.seconds),
                                 '--max-experiments', str(args.experiments)],
                                cwd=root, env=env, stdout=log,
                                stderr=subprocess.STDOUT,
                                timeout=args.seconds + 60)
    if result.returncode:
        raise RuntimeError(f'exit {result.returncode}; see {root}/run.log')
    actual = pd.read_csv(root / 'submission.csv')
    template = pd.read_csv(root / 'sample_submission.csv')
    assert actual.columns.tolist() == template.columns.tolist()
    assert len(actual) == len(template)
    for col in spec['id_columns']:
        assert actual[col].astype(str).equals(template[col].astype(str))
    labels = sorted(pd.read_csv(root / 'train.csv', usecols=[target],
                                dtype=str)[target].unique())
    prediction = actual[target].astype(str).to_numpy()
    assert set(prediction) <= set(labels)
    score = float(f1_score(truth, prediction, labels=labels, average='macro',
                           zero_division=0))
    summaries = []
    for path in root.rglob('result.json'):
        d = json.loads(path.read_text(encoding='utf-8'))
        if isinstance(d, dict) and 'research' in d and 'llm_usage' in d['research']:
            assert d['research']['llm_usage']['requests'] == 0
            summaries.append(d)
    assert len(summaries) == 1, 'expected exactly one real training summary'
    report = dict(zip_sha256=hashlib.sha256(args.zip.read_bytes()).hexdigest(),
                  seed=args.seed, seconds=time.monotonic() - started,
                  exit_code=result.returncode, rows=len(actual),
                  macro_f1=score, api_credentials_removed=True,
                  trained_model_published=summaries[0]['research']['best_result'] is not None)
    (root / 'verification.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    assert report['trained_model_published'], 'constant fallback is not an ML success'


if __name__ == '__main__':
    main()
