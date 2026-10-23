"""Task-local platform entry. Reads supplied files, never downloads data or code."""
from __future__ import annotations
import argparse
import json
import multiprocessing
import os
from pathlib import Path
import re
import signal
import sys
import time

from .journal import atomic_json
from .tabular import DataError
from .metrics import METRICS, detect_metric, output_contract
from .dictionary import read_dictionary


def discover_task(task_path):
    import pandas as pd
    path = Path(task_path).resolve()
    text = path.read_text(encoding='utf-8-sig')
    if len(text) > 250000:
        raise DataError('Task description exceeds 250000 characters')
    root = path.parent
    references = re.findall(r'`([^`\n]+\.csv)`', text)
    selected = {}
    for name in ('train.csv', 'test.csv', 'sample_submission.csv'):
        candidates = []
        for reference in references:
            if Path(reference).name != name:
                continue
            candidate = (root / reference).resolve()
            if not candidate.is_relative_to(root):
                raise DataError('Task data path escapes task directory')
            if candidate.is_file() and candidate not in candidates:
                candidates.append(candidate)
        if not candidates and (root/name).is_file():
            candidates = [(root/name).resolve()]
        if not candidates:
            candidates = [p.resolve() for p in root.rglob(name)
                          if '.automl' not in p.parts and not p.is_symlink()]
        if len(candidates) != 1:
            raise DataError('Ambiguous or missing supplied file: '+name)
        if not candidates[0].is_relative_to(root):
            raise DataError('Resolved data path escapes task directory')
        selected[name] = candidates[0]
    train_columns = pd.read_csv(selected['train.csv'], nrows=0).columns.tolist()
    test_columns = pd.read_csv(selected['test.csv'], nrows=0).columns.tolist()
    targets = list(set(train_columns)-set(test_columns))
    if len(targets) != 1:
        raise DataError('Need exactly one target column present only in train')
    target = targets[0]
    sample_columns = pd.read_csv(selected['sample_submission.csv'], nrows=0).columns.tolist()
    try:
        metric = detect_metric(text)
        kind = METRICS[metric][0]
        classes = (pd.read_csv(selected['train.csv'], usecols=[target], dtype=str)[target].dropna().unique()
                   if METRICS[metric][2] == 'probability' else ())
        positive = re.search(r'(?im)^\s*(?:positive_class|positive class|положительный класс)\s*[:=]\s*[`\'"]?([^`\'"\n]+)', text)
        contract = output_contract(sample_columns, test_columns, target, kind, metric, classes,
                                   positive.group(1).strip() if positive else None)
    except ValueError as exc:
        raise DataError(str(exc)) from None
    dictionaries = []
    for reference in references:
        if Path(reference).name == 'data_dictionary.csv':
            candidate = (root/reference).resolve()
            if not candidate.is_relative_to(root):
                raise DataError('Data dictionary path escapes task directory')
            if candidate.is_file() and candidate not in dictionaries:
                dictionaries.append(candidate)
    if len(dictionaries) > 1:
        raise DataError('Ambiguous supplied data dictionary')
    dictionary = dictionaries[0] if dictionaries else selected['train.csv'].parent/'data_dictionary.csv'
    dictionary_summary = None
    if dictionary.is_file():
        if not dictionary.resolve().is_relative_to(root):
            raise DataError('Data dictionary path escapes task directory')
        dictionary_summary = read_dictionary(dictionary, set(train_columns))
        selected['data_dictionary.csv'] = dictionary
    # No target names, dataset identities or learned parameters are hardcoded.
    return {'task_file': str(path), 'task_type': kind, 'metric': metric,
            'target': target, 'files': {k:str(v) for k,v in selected.items()},
            **contract, 'dictionary_summary': dictionary_summary}


def run_task(task_file, seconds, experiments):
    from .train import main as train
    import shutil
    started = time.monotonic()
    path = Path(task_file).resolve()
    root = path.parent
    def stop(*_):
        raise KeyboardInterrupt('Platform deadline')
    signal.signal(signal.SIGTERM, stop)
    spec = discover_task(path)
    workspace = root/'.automl'
    workspace.mkdir(exist_ok=True)
    atomic_json(workspace/'platform-spec.json', spec)
    data = workspace/'input'
    data.mkdir(exist_ok=True)
    for name, source in spec['files'].items():
        destination = data/name
        if destination.exists():
            destination.unlink()
        # Hard links avoid duplicating large datasets. Copy if not supported.
        try:
            os.link(source, destination)
        except OSError:
            shutil.copyfile(source, destination)
    remaining = seconds-(time.monotonic()-started)-15
    if remaining < 120:
        raise DataError('Not enough time left to train safely')
    code = train(['--data',str(data),'--target',spec['target'],
        '--task-type',spec['task_type'],'--metric',spec['metric'],'--seconds',str(remaining),
        '--max-experiments',str(experiments),'--threads','8',
        '--output',str(workspace/'runs'),'--task-description',str(path),
        '--published-output',str(root/'submission.csv'),'--skip-audit',
        '--adaptive-baseline', '--output-contract',str(workspace/'platform-spec.json')])
    if code:
        raise RuntimeError('No successful trained model')


def main(argv=None, *, default_seconds=10500, default_experiments=20):
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name]='8'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', type=Path)
    parser.add_argument('--seconds', type=float, default=default_seconds)
    parser.add_argument('--max-experiments', type=int, default=default_experiments)
    parser.add_argument('--inspect-only', action='store_true')
    args = parser.parse_args(argv)
    if not 150 <= args.seconds <= 10740 or not 1 <= args.max_experiments <= 30:
        parser.error('Use 150..10740 seconds and 1..30 experiments')
    task = args.task.resolve()
    if args.inspect_only:
        print(json.dumps(discover_task(task),ensure_ascii=False,indent=2))
        return 0
    output = task.parent/'submission.csv'
    if output.exists():
        stale=task.parent/'.automl'/'stale'
        stale.mkdir(parents=True,exist_ok=True)
        output.replace(stale/(str(time.time_ns())+'.csv'))
    process = multiprocessing.get_context('spawn').Process(target=run_task,
        args=(str(task),args.seconds,args.max_experiments))
    started=time.monotonic()
    process.start()
    try:
        while process.is_alive() and time.monotonic()-started < args.seconds:
            process.join(.5)
    finally:
        if process.is_alive():
            process.terminate()
            process.join(8)
            if process.is_alive():
                process.kill()
                process.join(2)
    if output.is_file():
        print('PLATFORM RESULT: validated predictions saved to',output,flush=True)
        return 0
    print('No validated submission.csv; see training diagnostics. Exit code:',process.exitcode,file=sys.stderr)
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
