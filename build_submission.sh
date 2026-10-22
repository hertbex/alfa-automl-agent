#!/usr/bin/env bash
# Automatic source archive for the alfa-automl-agent repository.
#
# Packs the project sources into one ZIP without the .git folder, caches,
# virtual environments, local runs, datasets, secrets and local logs.
# The file list comes from Git-tracked files (or a filtered directory walk
# when .git is absent); every candidate is re-checked against the exclusion
# rules in forbidden() below, and the finished archive is verified again,
# so local artefacts cannot leak into the submission.
#
# Usage:
#   bash build_submission.sh                # dist/alfa-automl-submission-<timestamp>.zip
#   bash build_submission.sh path/out.zip   # explicit output path
#
# The flat platform upload archive is a different artifact built by
# build_solution.py; both procedures are described in PLATFORM.md.

set -euo pipefail

# Accept Windows-style arguments too (Git Bash), then resolve the repo root.
SELF=${0//\\//}
ROOT=$(cd "$(dirname "$SELF")" && pwd)
cd "$ROOT"
OUTPUT=${1:-dist/alfa-automl-submission-$(date +%Y%m%d-%H%M%S).zip}
OUTPUT=${OUTPUT//\\//}

# Return 0 when the path must never be packed.
forbidden() {
    case "$1" in
        # repository metadata
        .git|.git/*|*/.git|*/.git/*) return 0 ;;
        # python bytecode and tool caches
        __pycache__/*|*/__pycache__/*|*.pyc|*.pyo|*.pyd) return 0 ;;
        .pytest_cache/*|*/.pytest_cache/*|.mypy_cache/*|*/.mypy_cache/*|.ruff_cache/*|*/.ruff_cache/*) return 0 ;;
        .coverage|htmlcov/*|*/htmlcov/*) return 0 ;;
        # virtual environments
        .venv/*|*/.venv/*|venv/*|*/venv/*) return 0 ;;
        # secrets and local environment files
        .secrets/*|*/.secrets/*|.env|.env.*) return 0 ;;
        # local runs, journals and build output
        .runs/*|*/.runs/*|.automl/*|*/.automl/*|work/*|*/work/*|outputs/*|*/outputs/*|dist/*|*/dist/*|preflight-report/*|*/preflight-report/*) return 0 ;;
        # temporary name list of this script
        .submission-names.*) return 0 ;;
        # local logs
        *.log) return 0 ;;
        # datasets, trained models, archives and manifests
        *.csv|*.parquet|*.pkl|*.joblib|*.cbm|*.zip|*.manifest.json) return 0 ;;
        # OS junk
        .DS_Store|*/.DS_Store|Thumbs.db|*/Thumbs.db|desktop.ini|*/desktop.ini) return 0 ;;
        *) return 1 ;;
    esac
}

# Find an interpreter with the stdlib zipfile module (python3, python or py).
pick_python() {
    for candidate in python3 python py; do
        if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import zipfile' >/dev/null 2>&1; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    return 1
}

# ---- collect candidate files -------------------------------------------------
candidates=()
source=git
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    while IFS= read -r -d '' path; do
        candidates+=("$path")
    done < <(git ls-files -z)
    if [ -n "$(git status --porcelain)" ]; then
        echo 'warning: uncommitted changes present; only committed files are packed' >&2
    fi
else
    source=find
    while IFS= read -r -d '' path; do
        path=${path#./}
        candidates+=("$path")
    done < <(find . -type f ! -type l -print0)
fi
if [ "${#candidates[@]}" -eq 0 ]; then
    echo 'error: no candidate files found' >&2
    exit 1
fi

# ---- apply exclusion rules ----------------------------------------------------
files=()
refused=0
for path in "${candidates[@]}"; do
    [ -n "$path" ] || continue
    if forbidden "$path"; then
        refused=$((refused + 1))
        if [ "$source" = git ]; then
            echo "refused: tracked file matches exclusion rules: $path" >&2
        fi
        continue
    fi
    if [ ! -f "$path" ]; then
        echo "missing: $path (tracked but absent?)" >&2
        continue
    fi
    files+=("$path")
done
if [ "${#files[@]}" -eq 0 ]; then
    echo 'error: nothing survived the exclusion rules' >&2
    exit 1
fi

# ---- build and verify the archive ---------------------------------------------
PYTHON=$(pick_python) || { echo 'error: python3 with stdlib zipfile is required' >&2; exit 1; }
NAMES_FILE=".submission-names.$$"
trap 'rm -f "$NAMES_FILE"' EXIT
mkdir -p "$(dirname "$OUTPUT")"
rm -f "$OUTPUT"

"$PYTHON" - "$OUTPUT" "$NAMES_FILE" "${files[@]}" <<'PYEOF'
import hashlib
import os
import sys
import zipfile
from pathlib import Path

output, names_file, expected = sys.argv[1], sys.argv[2], sys.argv[3:]
required = {'solution.py', 'requirements.txt', 'qwen_research/platform_entry.py'}
with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
    for name in sorted(expected):
        archive.write(name, name)
with zipfile.ZipFile(output) as archive:
    stored = archive.namelist()
missing = required - set(stored)
extra = [name for name in stored if name not in set(expected)]
if missing or extra:
    print('error: archive verification failed; missing: %s; unexpected: %s'
          % (sorted(missing), extra), file=sys.stderr)
    sys.exit(1)
if stored:
    data = b'\0'.join(name.encode('utf-8') for name in stored) + b'\0'
else:
    data = b''
with open(names_file, 'wb') as handle:
    handle.write(data)
print('%d files, %d bytes' % (len(stored), os.path.getsize(output)))
print('sha256 ' + hashlib.sha256(Path(output).read_bytes()).hexdigest())
PYEOF

while IFS= read -r -d '' stored_name; do
    if forbidden "$stored_name"; then
        echo "error: forbidden entry found in the finished archive: $stored_name" >&2
        rm -f "$OUTPUT"
        exit 1
    fi
done < "$NAMES_FILE"

if [ "$refused" -gt 0 ]; then
    echo "note: $refused local file(s) excluded by the rules" >&2
fi
echo "packed ${#files[@]} files -> $OUTPUT"
