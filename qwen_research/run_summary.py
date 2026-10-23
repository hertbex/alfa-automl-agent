"""Concise evidence from existing artifacts; no LLM and no invented progress."""
import json
from pathlib import Path
from .journal import Redactor, atomic_json


def summarize_run(directory):
    root = Path(directory).resolve()
    config = json.loads((root/'data-config.json').read_text(encoding="utf-8"))
    final = json.loads((root/'result.json').read_text(encoding="utf-8")) if (root/'result.json').is_file() else None
    events, incomplete = [], 0
    for path in sorted((root/'journals').rglob('events.jsonl')):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                incomplete += 1  # Concurrent writes may leave an incomplete final line.
    baseline = None
    best = None
    task = {}
    rejected = []
    usage = None
    durations = 0.
    for event in events:
        data = event.get('data', {})
        name = event.get('event')
        if name == 'started':
            task = data.get('task', {})
        if name == 'experiment_result':
            result = data['result']
            durations += result.get('duration_s', 0)
            if baseline is None and result.get('experiment_id', '').startswith('e000') and result.get('status') == 'succeeded':
                baseline = result
        if name == 'accepted':
            best = {'experiment_id': data['experiment_id'], 'score': data['score']}
        if name in ('rejected', 'invalid_result', 'invalid_proposal', 'duplicate_proposal', 'publish_failed', 'llm_error'):
            rejected.append({'kind': name, 'experiment_id': data.get('experiment_id'),
                             'reason': data.get('reason', data.get('error', ''))})
        if 'usage' in data:
            usage = data['usage']
    if final:
        research = final['research']
        best = research.get('best_result')
        usage = research.get('llm_usage')
        task = final.get('task', task)
    metric = task.get('metric', config.get('metric'))
    direction = task.get('direction')
    if not direction and metric:
        from .metrics import METRICS
        direction = METRICS[metric][1]
    gain = None
    if baseline and best and best.get('score') is not None:
        gain = (baseline['score']-best['score']) if direction == 'minimize' else (best['score']-baseline['score'])
    return Redactor().clean({'run': str(root), 'status': 'finished' if final else 'unfinished_or_interrupted',
        'reason': final['research']['reason'] if final else None, 'metric': metric, 'direction': direction,
        'leader': {'experiment_id': best['experiment_id'], 'score': best['score']} if best else None,
        'baseline_score': baseline['score'] if baseline else None, 'improvement': gain,
        'elapsed_s': final.get('elapsed_s') if final else None,
        'measured_experiment_seconds': round(durations, 3), 'usage': usage,
        'rejected_count': len(rejected), 'recent_rejections': rejected[-10:],
        'incomplete_journal_lines': incomplete,
        'note': 'Development metrics, not a leaderboard score. Unfinished status does not prove the process is alive.'})


def render_summary(summary):
    leader = summary['leader']
    usage = summary.get('usage') or {}
    lines = ['# Сводка запуска', '', 'Статус: '+summary['status'],
        'Метрика: '+str(summary['metric'])+'; направление: '+str(summary['direction']),
        'Лидер: '+(leader['experiment_id']+'; оценка '+str(leader['score']) if leader else 'пока нет'),
        'Baseline: '+str(summary['baseline_score']),
        'Улучшение в направлении метрики: '+str(summary['improvement']),
        'Полное время, с: '+str(summary['elapsed_s']),
        'Измеренное время экспериментов, с: '+str(summary['measured_experiment_seconds']),
        'Запросы Qwen: '+str(usage.get('requests', 'неизвестно')),
        'Токены: вход '+str(usage.get('prompt_tokens', 'неизвестно'))+
        '; выход '+str(usage.get('completion_tokens', 'неизвестно')),
        'Отклонения/ошибки: '+str(summary['rejected_count']), '']
    for item in summary['recent_rejections']:
        reason = str(item['reason']).replace('\n', ' ').replace('\r', ' ')[:500]
        lines.append('- '+item['kind']+' '+str(item['experiment_id'] or '')+': '+reason)
    lines.extend(['', 'Это внутренняя валидация, не балл лидерборда.',
                  'Незавершённый журнал не доказывает, что процесс ещё работает.'])
    return '\n'.join(lines)+'\n'


def write_summary(directory):
    root = Path(directory)
    summary = summarize_run(root)
    atomic_json(root/'run-summary.json', summary)
    (root/'run-summary.md').write_text(render_summary(summary), encoding='utf-8')
    return summary
