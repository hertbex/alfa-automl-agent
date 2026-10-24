#!/usr/bin/env bash
# v10 submission smoke in the pinned target container (python:3.12-slim).
# Full install from the ZIP's requirements.txt, then a budget-limited run.
set -uo pipefail
FLAT="${1:-outputs/docker-check/v10-flat}"
TASK="${2:-regression}"
BUDGET="${3:-1800}"
EXPS="${4:-3}"
STAGE_ABS="$(cd "$(dirname "${FLAT}")" && (pwd -W 2>/dev/null || pwd))"
FLAT_NAME="$(basename "${FLAT}")"
STAMP="$(date -u +%Y%m%d-%H%M%S)"
OUT_DIR="outputs/docker-check-logs/${STAMP}-v10-${TASK}"
mkdir -p "${OUT_DIR}"
echo "[v10-smoke] logs -> ${OUT_DIR}"
MSYS_NO_PATHCONV=1 docker run --rm --name "v10-smoke-${STAMP}" \
  -e OPENAI_API_KEY=dummy \
  -e OPENAI_BASE_URL=https://offline.invalid/v1 \
  -e PYTHONHASHSEED=0 \
  -v "${STAGE_ABS}:/work" -w "/work/${FLAT_NAME}" \
  python:3.12-slim bash -c "
    set -euo pipefail
    python - <<'PY'
import platform
print('python', platform.python_version())
PY
    echo '--- pinned install from the ZIP requirements'
    python -m pip install --no-cache-dir --retries 10 --timeout 180 -r requirements.txt
    python - <<'PY'
import ctypes, importlib
from pathlib import Path
# Mimic the solution's bundled-OpenMP preload before importing GBDT wheels.
try:
    ctypes.CDLL('libgomp.so.1', mode=ctypes.RTLD_GLOBAL)
    print('libgomp: system runtime loaded')
except OSError:
    bundled = Path('libgomp.so.1').resolve()
    ctypes.CDLL(str(bundled), mode=ctypes.RTLD_GLOBAL)
    print('libgomp: bundled runtime preloaded from', bundled)
for name in ('numpy', 'pandas', 'scipy', 'sklearn', 'catboost', 'lightgbm', 'xgboost'):
    module = importlib.import_module(name)
    print(name, getattr(module, '__version__', 'unknown'))
PY
    echo '--- solution run'
    python solution.py /work/${TASK}/task.md --seconds ${BUDGET} --max-experiments ${EXPS}
  " >"${OUT_DIR}/stdout.log" 2>"${OUT_DIR}/stderr.log"
rc=$?
echo "[v10-smoke] exit=${rc}"
grep -E '^(ACCEPTED|BLEND|FINISHED|PLATFORM RESULT)' "${OUT_DIR}/stdout.log" || true
exit $rc
