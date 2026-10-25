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
    # Read the metric section, not incidental mentions of supplementary metrics.
    from .metrics import (MetricError, metric_requires_probabilities, output_contract,
                          positive_class_from_text, resolve_metric_from_text)
    try:
        detected = resolve_metric_from_text(text)
        metric, kind = detected['metric'], detected['task_type']
        classes = (pd.read_csv(selected['train.csv'], usecols=[target], dtype=str)[target]
                   .dropna().unique() if metric_requires_probabilities(metric) else ())
        contract = output_contract(sample_columns, test_columns, target, kind, metric,
                                   classes, positive_class_from_text(text))
    except MetricError as exc:
        raise DataError(str(exc)) from None
    # Optional supplied data dictionary: bounded, redacted planner context.
    dictionary_summary = None
    dictionary = []
    for reference in references:
        if Path(reference).name != 'data_dictionary.csv':
            continue
        candidate = (root / reference).resolve()
        if not candidate.is_relative_to(root):
            raise DataError('Task data path escapes task directory')
        if candidate.is_file() and candidate not in dictionary:
            dictionary.append(candidate)
    if not dictionary and (root/'data_dictionary.csv').is_file():
        dictionary = [(root/'data_dictionary.csv').resolve()]
    if not dictionary:
        dictionary = [p.resolve() for p in root.rglob('data_dictionary.csv')
                      if '.automl' not in p.parts and not p.is_symlink()]
    if len(dictionary) > 1:
        raise DataError('Ambiguous supplied file: data_dictionary.csv')
    if dictionary:
        from .dictionary import read_dictionary
        selected['data_dictionary.csv'] = dictionary[0]
        dictionary_summary = read_dictionary(dictionary[0], set(train_columns))
    # No target names, dataset identities or learned parameters are hardcoded.
    spec = {'task_file': str(path), 'task_type': kind, 'metric': metric,
            'target': target, 'files': {k:str(v) for k,v in selected.items()},
            'id_columns': contract['id_columns'],
            'output_columns': contract['output_columns'],
            'prediction_kind': contract['prediction_kind'],
            'probability_columns': contract['probability_columns'],
            'output_contract': contract}
    if dictionary_summary is not None:
        spec['dictionary_summary'] = dictionary_summary
    return spec


def run_task(task_file, seconds, experiments, panel_research_v2=False,
             postprocess_f1_bias=False, panel_final_r=False):
    from .openmp import ensure_openmp_runtime
    ensure_openmp_runtime(Path(__file__).resolve().parent)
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
        '--adaptive-baseline'] + (['--panel-research-v2'] if panel_research_v2 else [])
        + (['--postprocess-f1-bias'] if postprocess_f1_bias
           and spec['task_type'] == 'classification' and spec['metric'] == 'Macro F1' else [])
        + (['--panel-final-r'] if panel_final_r and spec['task_type'] == 'regression'
           and spec['metric'] == 'RMSE' else []))
    if code:
        raise RuntimeError('No successful trained model')


def main(argv=None, *, default_seconds=10740, default_experiments=20, default_panel_research_v2=False,
         default_postprocess_f1_bias=False, default_panel_final_r=False):
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name]='8'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', type=Path)
    parser.add_argument('--seconds', type=float, default=default_seconds)
    parser.add_argument('--max-experiments', type=int, default=default_experiments)
    parser.add_argument('--inspect-only', action='store_true')
    parser.add_argument('--panel-research-v2', action='store_true', default=default_panel_research_v2)
    parser.add_argument('--postprocess-f1-bias', action='store_true', default=default_postprocess_f1_bias)
    parser.add_argument('--panel-final-r', action='store_true', default=default_panel_final_r)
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
        args=(str(task),args.seconds,args.max_experiments,args.panel_research_v2,
              args.postprocess_f1_bias,args.panel_final_r))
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
