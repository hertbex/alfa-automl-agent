"""Read a single run journal and export a portable, offline HTML dashboard.

Usage: python3 -m qwen_research.dashboard PATH_TO_RUN --output dashboard.html
The exporter never imports generated feature code or changes run artifacts.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import secrets
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from .journal import Redactor

MAX_BYTES = 10 * 1024 * 1024
MAX_EVENTS = 20000
MAX_LINE_BYTES = 256 * 1024


class DashboardError(ValueError):
    """An unreadable or inconsistent journal, reported without dumping its data."""


def _number(value: Any):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return value if math.isfinite(value) else None
        except OverflowError:
            pass
    return None


def _reject_constant(value):
    raise ValueError("non-finite JSON constant")


def _finite_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("non-finite JSON number")
    return result


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _text(value, limit=3000):
    return value[:limit] if isinstance(value, str) else ""


def read_run(directory: Path) -> dict:
    """Reduce durable events, retaining only explicitly accepted champions.

    A partially written last line is ignored; a mixed run is a hard error.
    The snapshot may be produced while the controller is still writing.
    """
    path = Path(directory) / "events.jsonl"
    try:
        with path.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
    except OSError:
        raise DashboardError("Не удалось прочитать events.jsonl в выбранной папке") from None
    if len(raw) > MAX_BYTES:
        raise DashboardError("Журнал превышает лимит 10 MiB")
    warnings = []
    events = []
    identity = None
    previous = 0
    lines = raw.splitlines(keepends=True)
    if len(lines) > MAX_EVENTS:
        raise DashboardError("В журнале больше 20 000 строк")
    for index, line in enumerate(lines, 1):
        if not line.strip():
            continue
        if len(line) > MAX_LINE_BYTES:
            raise DashboardError("Слишком большая строка журнала")
        if not line.endswith(b"\n"):
            warnings.append(f"Строка {index}: незавершённая запись пропущена; обновите снимок позже")
            continue
        try:
            item = json.loads(line.decode("utf-8"), parse_constant=_reject_constant,
                              parse_float=_finite_float,
                              object_pairs_hook=_unique_object)
        except (UnicodeError, ValueError, RecursionError):
            warnings.append(f"Строка {index}: повреждённый JSON пропущен")
            continue
        if (not isinstance(item, dict) or not isinstance(item.get("data"), dict)
                or not isinstance(item.get("event"), str)
                or not isinstance(item.get("seq"), int) or isinstance(item.get("seq"), bool)
                or not all(isinstance(item.get(k), str) and item[k] for k in ("run_id", "task_id"))):
            warnings.append(f"Строка {index}: неверный формат события пропущен")
            continue
        key = (item["run_id"], item["task_id"])
        if identity is None:
            identity = key
        elif identity != key:
            raise DashboardError("В одном журнале смешаны разные запуски или задачи")
        if item["seq"] <= previous:
            warnings.append(f"Строка {index}: повторный или нарушенный номер события пропущен")
            continue
        if item["seq"] != previous + 1:
            warnings.append(f"Строка {index}: обнаружен пропуск событий")
        previous = item["seq"]
        events.append(item)
    if not events or events[0]["event"] != "started":
        raise DashboardError("Не найдено начальное событие started")
    task = events[0]["data"].get("task")
    if (not isinstance(task, dict) or task.get("task_id") != identity[1]
            or task.get("direction") not in ("minimize", "maximize")
            or not isinstance(task.get("metric"), str)):
        raise DashboardError("Некорректный контракт задачи в начальном событии")
    rows = {}
    usage = {}
    timeline = []
    best = None
    stopped = False
    stop_reason = "Запуск ещё идёт или был прерван"
    first_time = None
    elapsed = 0.0
    for item in events:
        data, kind, seq = item["data"], item["event"], item["seq"]
        try:
            stamp = datetime.fromisoformat(item.get("time", "").replace("Z", "+00:00"))
            if stamp.tzinfo is None:
                raise ValueError("timezone required")
            if first_time is None:
                first_time = stamp
            elapsed = max(elapsed, (stamp - first_time).total_seconds(), 0)
        except (ValueError, TypeError, OverflowError):
            pass
        if stopped:
            warnings.append(f"Событие {seq}: запись после stopped не учитывается")
            continue
        candidate_usage = data.get("usage")
        if isinstance(candidate_usage, dict):
            for key in ("requests", "prompt_tokens", "completion_tokens", "usage_responses"):
                number = candidate_usage.get(key)
                if isinstance(number, int) and not isinstance(number, bool) and number >= 0:
                    usage[key] = max(usage.get(key, 0), number)
        if kind == "experiment_started":
            spec = data.get("spec", {})
            proposal = spec.get("proposal", {}) if isinstance(spec, dict) else {}
            ident = spec.get("experiment_id") if isinstance(spec, dict) else None
            if not isinstance(ident, str) or not isinstance(proposal, dict) or ident in rows:
                warnings.append(f"Событие {seq}: неверный или повторный старт эксперимента")
            else:
                rows[ident] = {"id": ident, "start_seq": seq, "end_seq": None,
                    "title": _text(proposal.get("title"), 300),
                    "algorithm": _text(proposal.get("algorithm"), 100),
                    "observation": _text(proposal.get("observation")),
                    "hypothesis": _text(proposal.get("hypothesis")),
                    "expected_effect": _text(proposal.get("expected_effect")),
                    "parameters": proposal.get("parameters", {}),
                    "repair_of": _text(spec.get("repair_of"), 100),
                    "status": "running", "score": None, "duration_s": None,
                    "decision": "pending", "decision_seq": None, "reason": "",
                    "error": "", "decision_error": "", "diagnostics": {}}
        elif kind == "experiment_result":
            result = data.get("result", {})
            row = rows.get(result.get("experiment_id")) if isinstance(result, dict) and isinstance(result.get("experiment_id"), str) else None
            if row is None or row["end_seq"] is not None:
                warnings.append(f"Событие {seq}: результат без уникального старта пропущен")
            else:
                row["end_seq"] = seq
                row["status"] = _text(result.get("status"), 50)
                row["duration_s"] = _number(result.get("duration_s"))
                row["error"] = _text(result.get("error"))
                row["diagnostics"] = result.get("diagnostics", {})
                row["score"] = _number(result.get("score"))
                if (result.get("metric") != task["metric"]
                        or result.get("validation_id") != task.get("validation_id")
                        or row["status"] not in ("succeeded", "failed", "timeout")
                        or (row["status"] == "succeeded" and row["score"] is None)):
                    row["status"], row["score"] = "invalid", None
                    warnings.append(f"Событие {seq}: результат нарушает контракт оценки")
        elif kind in ("accepted", "rejected", "publish_failed", "invalid_result"):
            ident = data.get("experiment_id")
            row = rows.get(ident) if isinstance(ident, str) else None
            if row is None:
                warnings.append(f"Событие {seq}: решение без эксперимента пропущено")
            elif row["decision_seq"] is not None:
                warnings.append(f"Событие {seq}: повторное решение пропущено")
            elif kind == "accepted" and (row["status"] != "succeeded"
                    or row["score"] is None or _number(data.get("score")) != row["score"]):
                warnings.append(f"Событие {seq}: принятие без валидного результата пропущено")
            else:
                if kind == "accepted" and best is not None:
                    improved = row["score"] < rows[best]["score"] if task["direction"] == "minimize" else row["score"] > rows[best]["score"]
                    if not improved:
                        warnings.append(f"Событие {seq}: ухудшение ошибочно помечено accepted; лидер сохранён")
                        continue
                row.update(decision=kind, decision_seq=seq,
                           reason=_text(data.get("reason")), decision_error=_text(data.get("error")))
                if kind == "invalid_result":
                    row.update(status="invalid", end_seq=seq, score=None)
                if kind == "accepted":
                    best = ident
        elif kind == "stopped":
            stopped = True
            stop_reason = _text(data.get("reason"))
        timeline.append({"seq": seq, "time": _text(item.get("time"), 60),
                         "elapsed_s": round(elapsed, 3), "event": kind,
                         "best_id": best, "usage": dict(usage), "data": data})
    # Clean a second time at export: old/external journals may bypass Journal.redactor.
    return Redactor([os.environ.get("OPENAI_API_KEY", "")]).clean({
        "run_id": identity[0], "task_id": identity[1],
        "metric": task["metric"], "direction": task["direction"],
        "validation_id": _text(task.get("validation_id"), 200),
        "description": _text(task.get("description")),
        "demo": identity[1] == "offline-demo", "finished": stopped,
        "stop_reason": stop_reason, "warnings": warnings,
        "experiments": list(rows.values()), "timeline": timeline})


def render_html(payload: dict) -> str:
    # Escaping '<' prevents log strings from terminating the inert JSON script.
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    nonce = secrets.token_hex(16)
    return HTML.replace("__NONCE__", nonce).replace("__PAYLOAD__", encoded)


def export_dashboard(directory: Path, output: Path) -> Path:
    output = Path(output)
    if output.suffix.lower() != ".html":
        raise DashboardError("Выходной файл должен иметь расширение .html")
    html = render_html(read_run(directory))
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".dashboard-", dir=str(output.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(html)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--output", type=Path, default=Path("dashboard.html"))
    args = parser.parse_args()
    try:
        result = export_dashboard(args.run_directory, args.output)
    except (DashboardError, OSError, ValueError, RecursionError) as exc:
        parser.exit(2, "Не удалось создать обзор: " + (str(exc) if isinstance(exc, DashboardError) else "ошибка чтения или записи") + "\n")
    print("Откройте в браузере:", result.resolve())


HTML = r'''<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'nonce-__NONCE__'; style-src 'unsafe-inline'; connect-src 'none'; base-uri 'none'; form-action 'none'">
<title>AutoResearch · Журнал экспериментов</title>
<style>
:root{color-scheme:dark;--bg:#0c111a;--panel:#141d2a;--line:#283448;--muted:#a1b1c8;--ink:#eef4ff;--green:#7ce6be;--red:#ff9f9d;--blue:#89baff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,sans-serif}main{max-width:1250px;margin:auto;padding:40px 28px}header{display:flex;justify-content:space-between;gap:20px;align-items:center}.eyebrow{letter-spacing:.16em;color:var(--green);font-size:11px;font-weight:700}h1{font-size:36px;letter-spacing:-.035em;margin:8px 0}h2{font-size:18px;margin:0 0 14px}p{margin:8px 0}.muted,small{color:var(--muted)}.tag{border:1px solid var(--line);padding:5px 10px;border-radius:20px;font-size:12px;white-space:nowrap}.notice{border-left:3px solid var(--blue);background:#14233a;padding:12px 16px;margin:22px 0}.warn{border-color:#efc375;background:#2b251b;color:#ffdfa5}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:26px 0}.card,.panel{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:20px}.value{font-size:30px;font-weight:650;letter-spacing:-.03em;overflow-wrap:anywhere}.green{color:var(--green)}.panel{margin-top:18px}.controls{display:flex;gap:14px;align-items:center;flex-wrap:wrap}button,input,select{font:inherit}button,select,input[type=search]{color:var(--ink);background:#1c293b;border:1px solid #3b4c65;border-radius:8px;padding:9px 12px}button{cursor:pointer}button:hover{border-color:var(--green)}input[type=range]{accent-color:var(--green);flex:1;min-width:140px}input[type=search]{min-width:240px;flex:1}svg{width:100%;height:auto;display:block}svg text{font-size:12px;fill:var(--muted)}.chart{margin-top:16px}.table-wrap{overflow:auto}table{border-collapse:collapse;width:100%;min-width:700px}td,th{padding:12px 10px;text-align:left;border-bottom:1px solid var(--line);font-size:13px}th{color:var(--muted);font-weight:500}tbody tr:hover{background:#1b2a3f}td button{padding:4px 8px;font-size:12px}.accepted{color:var(--green)}.failed,.invalid,.timeout,.publish_failed{color:var(--red)}.details-grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#0c1420;padding:14px;border-radius:8px;font:12px/1.65 ui-monospace,monospace;max-height:330px;overflow:auto}.timeline{max-height:280px;overflow:auto}.event{padding:8px 0;border-bottom:1px solid var(--line);font-size:13px;display:flex;gap:16px}.event code{color:var(--blue)}footer{font-size:12px;color:var(--muted);margin:30px 0} [hidden]{display:none!important}:focus-visible{outline:2px solid var(--green);outline-offset:4px}@media(max-width:740px){main{padding:25px 16px}.stats{grid-template-columns:1fr 1fr}.details-grid{grid-template-columns:1fr}header{align-items:flex-start}h1{font-size:28px}}
</style></head><body><main>
<header><div><div class="eyebrow">AUTORESEARCH / EXPERIMENT LAB</div><h1>Каждая гипотеза — с доказательством</h1><p class="muted" id="task"></p></div><span class="tag" id="state"></span></header>
<div id="demo" class="notice" hidden>Демонстрация: ответы Qwen и метрики имитированы. Это пример работы цикла, а не результат обучения.</div>
<div id="warnings" class="notice warn" hidden></div>
<section class="stats" aria-label="Итоги выбранного шага">
<div class="card"><small id="metric-label">Лучшая метрика</small><div class="value green" id="best">—</div><small id="best-id"></small></div>
<div class="card"><small>Изменение от baseline</small><div class="value" id="gain">—</div><small>Положительное = улучшение</small></div>
<div class="card"><small>Завершено / запущено</small><div class="value" id="count">0 / 0</div><small id="accepted-count"></small></div>
<div class="card"><small>Запросы к Qwen</small><div class="value" id="requests">—</div><small id="tokens"></small></div>
</section>
<section class="panel"><h2>Воспроизведение исследования</h2><div class="controls"><button id="play" type="button">▶ Воспроизвести</button><input id="step" type="range" min="0" value="0" aria-label="Шаг исследования"><span id="step-label"></span><button id="end" type="button">К итогу</button></div><p class="muted" id="step-note"></p><div class="chart" id="chart"></div><small>Точки — валидные успешные эксперименты; зелёная линия — принятый лидер. Лидер меняется после подтверждения принятия.</small></section>
<section class="panel"><h2>Эксперименты</h2><div class="controls"><input id="search" type="search" placeholder="Поиск по гипотезе, модели, ошибке…" aria-label="Поиск экспериментов"><select id="filter" aria-label="Фильтр экспериментов"><option value="all">Все эксперименты</option><option value="accepted">Принятые</option><option value="rejected">Отклонённые</option><option value="errors">Ошибки</option></select></div><div class="table-wrap"><table><thead><tr><th>ID / модель</th><th>Гипотеза</th><th>Метрика</th><th>Время, с</th><th>Решение</th><th></th></tr></thead><tbody id="rows"></tbody></table></div><p id="empty" class="muted" hidden>На этом шаге подходящих экспериментов нет.</p></section>
<section class="panel" id="details" hidden><h2 id="detail-title"></h2><div class="details-grid"><div><small>Наблюдение</small><p id="observation"></p><small>Почему должно помочь</small><p id="hypothesis"></p><small>Ожидаемый эффект</small><p id="expected"></p><p id="repair" class="muted"></p><p id="error" class="failed"></p></div><div><small>Параметры</small><pre id="parameters"></pre><small>Диагностика результата</small><pre id="diagnostics"></pre></div></div></section>
<section class="panel"><h2>Лента событий</h2><div class="timeline" id="events"></div><details><summary>Данные выбранного события</summary><pre id="event-data">Выберите событие в ленте.</pre></details></section>
<footer id="footer"></footer></main>
<script type="application/json" id="run-data" nonce="__NONCE__">__PAYLOAD__</script>
<script nonce="__NONCE__">
'use strict';
const run=JSON.parse(document.getElementById('run-data').textContent), $=id=>document.getElementById(id);
const labels={started:'Старт задачи',hypothesis:'Новая гипотеза',experiment_started:'Запуск эксперимента',experiment_result:'Результат',accepted:'Принят',rejected:'Отклонён',publish_failed:'Ошибка сохранения',invalid_result:'Неверный результат',invalid_proposal:'Исправление ответа Qwen',duplicate_proposal:'Повтор гипотезы',llm_error:'Qwen недоступен',llm_usage:'Запрос Qwen',planner_stop:'Qwen завершил исследование',stopped:'Завершение',pending:'Ожидает решения',running:'Выполняется',succeeded:'Успех',failed:'Ошибка',timeout:'Таймаут',invalid:'Неверный результат'};
const reasons={insufficient_improvement:'Нет достаточного улучшения',failed:'Ошибка',timeout:'Таймаут',planner_stop:'Qwen завершил исследование',experiment_limit:'Лимит экспериментов',research_deadline:'Исчерпано время исследования',llm_or_time_budget:'Лимит запросов или времени',llm_unavailable:'Qwen недоступен',evaluation_contract_error:'Ошибка контракта оценки',duplicate_limit:'Повторяющиеся гипотезы'};
const fmt=n=>typeof n==='number'&&Number.isFinite(n)?new Intl.NumberFormat('ru-RU',{maximumSignificantDigits:7}).format(n):'—';
const cell=(tag,text,cls)=>{const e=document.createElement(tag);e.textContent=text;if(cls)e.className=cls;return e;};
const pretty=x=>JSON.stringify(x,null,2);let timer=null,selected=null;
$('task').textContent=run.task_id+' · '+run.metric+' · '+(run.direction==='minimize'?'меньше — лучше':'больше — лучше');
$('state').textContent=run.finished?'Завершённый запуск':'Незавершённый запуск';$('demo').hidden=!run.demo;
$('warnings').hidden=!run.warnings.length;$('warnings').textContent=run.warnings.join('\n');$('warnings').style.whiteSpace='pre-line';
$('metric-label').textContent='Лучшая '+run.metric;$('step').max=run.timeline.length-1;$('step').value=run.timeline.length-1;
$('footer').textContent='Снимок одного запуска '+run.run_id+'. Фиксированное разбиение: '+run.validation_id+'. Файл работает без сети. Для обновления создайте снимок заново.';
function stop(){if(timer!==null)clearInterval(timer);timer=null;$('play').textContent='▶ Воспроизвести';}
function detail(row,seq){selected=row.id;$('details').hidden=false;$('detail-title').textContent=row.id+' · '+row.title;$('observation').textContent=row.observation||'—';$('hypothesis').textContent=row.hypothesis||'—';$('expected').textContent=row.expected_effect||'—';$('parameters').textContent=pretty(row.parameters);const done=row.end_seq!==null&&row.end_seq<=seq;$('diagnostics').textContent=done?pretty(row.diagnostics):'Результат ещё не получен.';$('error').textContent=(row.decision_seq!==null&&row.decision_seq<=seq?row.decision_error:'')||(done?row.error:'');$('repair').textContent=row.repair_of?'Исправляет эксперимент '+row.repair_of:'';}
const NS='http://www.w3.org/2000/svg';function svgEl(tag,attrs,text){const e=document.createElementNS(NS,tag);Object.entries(attrs).forEach(([k,v])=>e.setAttribute(k,String(v)));if(text!==undefined)e.textContent=text;return e;}
function chart(seq){const points=run.experiments.filter(r=>r.end_seq!==null&&r.end_seq<=seq&&r.status==='succeeded'&&r.score!==null);const box=$('chart');box.replaceChildren();if(!points.length){box.append(cell('p','График появится после первого валидного результата.','muted'));return;}
const W=1000,H=240,L=95,R=30,T=20,B=40,vals=points.map(r=>r.score),lo=Math.min(...vals),hi=Math.max(...vals);const scale=Math.max(Math.abs(lo),Math.abs(hi),1),normLo=lo/scale,normHi=hi/scale,spread=normHi-normLo;const y=v=>T+(spread===0?.5:1-(v/scale-normLo)/spread)*(H-T-B);const x=s=>L+(s-1)/Math.max(run.timeline[run.timeline.length-1].seq-1,1)*(W-L-R);const svg=svgEl('svg',{viewBox:'0 0 '+W+' '+H,role:'img','aria-label':'Метрики и принятый лидер по событиям'});
for(let i=0;i<3;i++){const n=i/2,yy=T+n*(H-T-B);svg.append(svgEl('line',{x1:L,y1:yy,x2:W-R,y2:yy,stroke:'#283448'}));svg.append(svgEl('text',{x:L-10,y:yy+4,'text-anchor':'end'},fmt(hi*(1-n)+lo*n)));}
svg.append(svgEl('text',{x:L,y:H-8},'Начало'),svgEl('text',{x:W-R,y:H-8,'text-anchor':'end'},'Конец журнала'));
let path='',last=null;for(const e of run.timeline.filter(e=>e.seq<=seq)){if(e.best_id===last)continue;const r=run.experiments.find(r=>r.id===e.best_id);if(r&&r.score!==null){if(path)path+=' H '+x(e.seq);path+=(path?' V ':'M '+x(e.seq)+' ')+y(r.score);last=r.id;}}if(path){path+=' H '+x(seq);svg.append(svgEl('path',{d:path,fill:'none',stroke:'#7ce6be','stroke-width':3}));}
for(const p of points){const accepted=p.decision==='accepted'&&p.decision_seq<=seq;const dot=svgEl('circle',{cx:x(p.end_seq),cy:y(p.score),r:5,fill:accepted?'#7ce6be':'#89baff'});dot.append(svgEl('title',{},p.id+': '+fmt(p.score)));svg.append(dot);}box.append(svg);}
function render(){const index=Number($('step').value),snap=run.timeline[index],seq=snap.seq;const visible=run.experiments.filter(r=>r.start_seq<=seq),best=visible.find(r=>r.id===snap.best_id),baseline=visible.find(r=>r.id==='e000'&&r.end_seq!==null&&r.end_seq<=seq&&r.status==='succeeded');
$('best').textContent=best?fmt(best.score):'—';$('best-id').textContent=best?best.id+' · '+best.algorithm:'Ещё нет принятого результата';let gain=null;if(best&&baseline)gain=run.direction==='minimize'?baseline.score-best.score:best.score-baseline.score;$('gain').textContent=gain===null?'—':fmt(gain);$('count').textContent=visible.filter(r=>r.end_seq!==null&&r.end_seq<=seq).length+' / '+visible.length;$('accepted-count').textContent='Принято: '+visible.filter(r=>r.decision==='accepted'&&r.decision_seq<=seq).length;
$('requests').textContent=snap.usage.requests===undefined?'—':fmt(snap.usage.requests);$('tokens').textContent=snap.usage.usage_responses?'Токены API: '+fmt(snap.usage.prompt_tokens||0)+' вход / '+fmt(snap.usage.completion_tokens||0)+' выход':'API не сообщил расход токенов';$('step-label').textContent='Событие '+(index+1)+' / '+run.timeline.length;$('step-note').textContent=fmt(snap.elapsed_s)+' с от старта · '+(labels[snap.event]||snap.event)+(snap.event==='stopped'?' · '+(reasons[run.stop_reason]||run.stop_reason):'');
const query=$('search').value.toLocaleLowerCase('ru'),filter=$('filter').value;$('rows').replaceChildren();let shown=0;
for(const r of visible){const done=r.end_seq!==null&&r.end_seq<=seq,decided=r.decision_seq!==null&&r.decision_seq<=seq,decision=decided?r.decision:'pending',status=done?r.status:'running',error=(decided?r.decision_error:'')||(done?r.error:'');if(![r.id,r.title,r.algorithm,r.hypothesis,error].join(' ').toLocaleLowerCase('ru').includes(query))continue;if(filter==='accepted'&&decision!=='accepted'||filter==='rejected'&&decision!=='rejected'||filter==='errors'&&!(['failed','invalid','timeout'].includes(status)||decision==='publish_failed'))continue;
const tr=document.createElement('tr');tr.append(cell('td',r.id+' / '+r.algorithm),cell('td',r.title),cell('td',done?fmt(r.score):'—'),cell('td',done?fmt(r.duration_s):'—'));const reason=decided?(reasons[r.reason]||r.reason):'';tr.append(cell('td',(labels[decision]||decision)+' · '+(labels[status]||status)+(reason?' / '+reason:''),decision==='pending'?status:decision));const td=document.createElement('td'),button=cell('button','Подробнее');button.type='button';button.addEventListener('click',()=>detail(r,seq));td.append(button);tr.append(td);$('rows').append(tr);shown++;}
$('empty').hidden=shown!==0;const chosen=visible.find(r=>r.id===selected);if(chosen)detail(chosen,seq);else{$('details').hidden=true;selected=null;}
$('events').replaceChildren();for(const e of run.timeline.slice(0,index+1).slice(-60).reverse()){const wrap=cell('div','','event'),b=cell('button',(labels[e.event]||e.event));b.type='button';b.addEventListener('click',()=>{$('event-data').textContent=pretty(e.data);$('event-data').parentElement.open=true;});wrap.append(cell('code','#'+e.seq),b,cell('span',fmt(e.elapsed_s)+' с','muted'));$('events').append(wrap);}$('event-data').textContent='Выберите событие в ленте.';chart(seq);}
$('step').addEventListener('input',()=>{stop();render();});$('search').addEventListener('input',render);$('filter').addEventListener('change',render);$('end').addEventListener('click',()=>{stop();$('step').value=run.timeline.length-1;render();});$('play').addEventListener('click',()=>{if(timer!==null){stop();return;}if(Number($('step').value)>=run.timeline.length-1)$('step').value=0;render();$('play').textContent='Ⅱ Пауза';timer=setInterval(()=>{const n=Number($('step').value)+1;if(n>=run.timeline.length){stop();return;}$('step').value=n;render();},650);});render();
</script></body></html>'''


if __name__ == "__main__":
    main()
