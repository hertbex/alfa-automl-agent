#!/usr/bin/env bash
# Docker validation of the flat solution ZIP on the target platform
# (Linux, Python 3.12, dependency pins from the ZIP's requirements.txt).
#
# Usage:
#   bash docker_check.sh [STAGE_DIR]
#
# STAGE_DIR (default: outputs/docker-check) must contain:
#   v8-flat/                 unpacked flat ZIP (solution.py + automl_*.py + requirements.txt)
#   regression/task.md       task description with CSVs in the same directory
#   classification/task.md   same
# A fresh stage can be prepared from the repository:
#   python build_solution.py --requirements requirements.txt \
#     --output dist/alfa-automl-v8.zip --seconds 1800 --experiments 3
#   unzip dist/alfa-automl-v8.zip -d outputs/docker-check/v8-flat
#
# The script runs one container per task with:
#   OPENAI_API_KEY=dummy  OPENAI_BASE_URL=https://offline.invalid/v1
#   python solution.py task.md --seconds 1800 --max-experiments 3
# and samples container memory while the task runs.
#
# Logs, run summaries and RSS samples are written to
#   outputs/docker-check-logs/<UTC timestamp>/
# Exit code is non-zero if Docker is unavailable, a task fails, no champion
# metric line is found, or the published submission is missing.
set -uo pipefail

STAGE_DIR="${1:-outputs/docker-check}"
IMAGE="${IMAGE:-python:3.12-slim}"
SECONDS_BUDGET="${SECONDS_BUDGET:-1800}"
MAX_EXPERIMENTS="${MAX_EXPERIMENTS:-3}"
OUT_ROOT="${OUT_ROOT:-outputs/docker-check-logs}"
RUN_STAMP="$(date -u +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_ROOT}/${RUN_STAMP}"
CONTAINER_MEM_SAMPLE_SECS="${CONTAINER_MEM_SAMPLE_SECS:-5}"

log() { printf '[docker_check] %s\n' "$*"; }
fail() { printf '[docker_check] ERROR: %s\n' "$*" >&2; exit 1; }

command -v docker >/dev/null 2>&1 || fail "docker CLI not found"
docker info >/dev/null 2>&1 || fail "docker daemon unreachable (start Docker Desktop / dockerd first)"
[ -d "${STAGE_DIR}/v8-flat" ] || fail "${STAGE_DIR}/v8-flat not found; unpack the flat ZIP first"
[ -f "${STAGE_DIR}/v8-flat/requirements.txt" ] || fail "requirements.txt missing in v8-flat"

TASK_DIRS=()
for candidate in "${STAGE_DIR}"/*/; do
    name="$(basename "${candidate}")"
    [ "${name}" = "v8-flat" ] && continue
    [ -f "${candidate}/task.md" ] || continue
    TASK_DIRS+=("${name}")
done
[ ${#TASK_DIRS[@]} -gt 0 ] || fail "no task directories with task.md under ${STAGE_DIR}"

mkdir -p "${OUT_DIR}"
log "stage=${STAGE_DIR} image=${IMAGE} budget=${SECONDS_BUDGET}s experiments=${MAX_EXPERIMENTS}"
log "logs -> ${OUT_DIR}"

# pwd -W yields a Windows-style path under Git Bash (needed for the volume
# mount); on real Linux it fails and the plain POSIX pwd is used instead.
STAGE_ABS="$(cd "${STAGE_DIR}" && (pwd -W 2>/dev/null || pwd))"

overall=0

for task in "${TASK_DIRS[@]}"; do
    log "=== task ${task}"
    cname="automl-check-${task}-${RUN_STAMP}"
    stdout_log="${OUT_DIR}/${task}.stdout.log"
    stderr_log="${OUT_DIR}/${task}.stderr.log"
    rss_log="${OUT_DIR}/${task}.rss.log"

    docker run --rm --name "${cname}" \
        -e OPENAI_API_KEY=dummy \
        -e OPENAI_BASE_URL=https://offline.invalid/v1 \
        -e PYTHONHASHSEED=0 \
        -v "${STAGE_ABS}:/work" \
        -w "/work/${task}" \
        "${IMAGE}" bash -c "
            set -euo pipefail
            # lightgbm/xgboost need the OpenMP runtime which python:*-slim
            # images do not ship; install it before pip.
            apt-get update -qq && apt-get install -y -qq libgomp1 >/dev/null
            python - <<'PY'
import platform, sys
print('python', platform.python_version())
print('platform', platform.platform())
PY
            echo '--- installing pinned requirements from the ZIP'
            python -m pip install --no-cache-dir -r /work/v8-flat/requirements.txt
            echo '--- effective versions after install'
            python - <<'PY'
import importlib
for name in ('numpy', 'pandas', 'scipy', 'sklearn', 'catboost', 'lightgbm'):
    try:
        module = importlib.import_module(name)
        print(name, getattr(module, '__version__', 'unknown'))
    except Exception as exc:  # a missing optional family is not fatal here
        print(name, 'IMPORT FAILED:', exc)
PY
            echo '--- solution run'
            python /work/v8-flat/solution.py /work/${task}/task.md \
                --seconds ${SECONDS_BUDGET} --max-experiments ${MAX_EXPERIMENTS}
        " >"${stdout_log}" 2>"${stderr_log}" &
    container_pid=$!

    # Sample container memory usage while the task runs.
    (
        while kill -0 "${container_pid}" 2>/dev/null; do
            stats="$(docker stats --no-stream --format '{{.Name}} {{.MemUsage}} {{.CPUPerc}}' 2>/dev/null | grep "${cname}" || true)"
            if [ -n "${stats}" ]; then
                printf '%s %s\n' "$(date -u +%H:%M:%S)" "${stats}" >>"${rss_log}"
            fi
            sleep "${CONTAINER_MEM_SAMPLE_SECS}"
        done
    ) &
    sampler_pid=$!

    wait "${container_pid}"; rc=$?
    kill "${sampler_pid}" 2>/dev/null
    wait "${sampler_pid}" 2>/dev/null

    if [ ${rc} -ne 0 ]; then
        log "task ${task} FAILED (exit ${rc}); see ${stderr_log}"
        overall=1
        continue
    fi

    accepted="$(grep -c '^ACCEPTED ' "${stdout_log}" || true)"
    submission="${STAGE_DIR}/${task}/submission.csv"
    if [ ! -f "${submission}" ]; then
        log "task ${task} produced no submission.csv"
        overall=1
    fi
    if [ "${accepted}" -lt 1 ]; then
        log "task ${task} has no ACCEPTED champion metric lines"
        overall=1
    fi
    grep -E '^(ACCEPTED|BLEND|FINISHED)' "${stdout_log}" >"${OUT_DIR}/${task}.metrics.txt" || true
    log "task ${task} finished: $(tr '\n' ' ' <"${OUT_DIR}/${task}.metrics.txt")"
done

python - <<'PY' >"${OUT_DIR}/versions.json" 2>/dev/null || true
import json, importlib, platform
versions = {"python": platform.python_version()}
for name in ("numpy", "pandas", "scipy", "scikit-learn", "catboost", "lightgbm"):
    try:
        module = importlib.import_module(name.replace("-", "_"))
        versions[name] = getattr(module, "__version__", "unknown")
    except Exception:
        versions[name] = None
print(json.dumps(versions, indent=2))
PY

log "done; artifacts in ${OUT_DIR}; submissions beside task.md under ${STAGE_DIR}"
exit ${overall}
