"""Guards for build_submission.sh. Requires a working bash; skipped elsewhere."""
import shutil
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'build_submission.sh'
JUNK_DIRS = ('.git', '__pycache__', '.pytest_cache', '.mypy_cache', '.venv', 'venv',
             '.secrets', '.runs', '.automl', 'work', 'outputs', 'dist', 'preflight-report')
JUNK_SUFFIXES = ('.pyc', '.pyo', '.log', '.csv', '.parquet', '.pkl', '.joblib', '.cbm',
                 '.zip', '.manifest.json')


def find_bash():
    """Prefer a bash that actually starts; skip broken WSL stubs."""
    candidates = []
    found = shutil.which('bash')
    if found:
        candidates.append(found)
    candidates += [r'C:\Program Files\Git\bin\bash.exe',
                   r'C:\Program Files (x86)\Git\bin\bash.exe',
                   '/usr/bin/bash', '/bin/bash']
    for candidate in candidates:
        if not candidate or not Path(candidate).exists():
            continue
        try:
            probe = subprocess.run([candidate, '-c', 'printf ok'],
                                   capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.SubprocessError):
            continue
        if probe.returncode == 0 and probe.stdout == 'ok':
            return candidate
    return None


BASH = find_bash()


def forbidden_entry(name):
    parts = name.replace('\\', '/').lower().split('/')
    if '.git' in parts or '__pycache__' in parts:
        return True
    if name.lower().endswith(JUNK_SUFFIXES):
        return True
    if any(part in JUNK_DIRS for part in parts[:-1]):
        return True
    if parts[0] == '.env' or name.startswith('.env.') or parts[-1].startswith('.env.'):
        return True
    return False


@unittest.skipUnless(BASH and SCRIPT.is_file(), 'working bash or build_submission.sh not available')
class SourceArchiveTests(unittest.TestCase):
    def pack(self, script_root, output):
        completed = subprocess.run(
            [BASH, str(Path(script_root) / 'build_submission.sh'), str(output)],
            cwd=str(ROOT), capture_output=True, text=True, timeout=300)
        self.assertEqual(completed.returncode, 0, completed.stderr or completed.stdout)
        self.assertTrue(output.is_file())
        with zipfile.ZipFile(output) as archive:
            return archive.namelist()

    def test_repository_archive_has_sources_and_no_local_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            names = self.pack(ROOT, Path(directory) / 'from-git.zip')
        for required in ('solution.py', 'run_local.py', 'requirements.txt',
                         'qwen_research/platform_entry.py', 'tests/test_platform.py',
                         'README.md'):
            self.assertIn(required, names)
        for name in names:
            self.assertFalse(forbidden_entry(name), name)

    def test_walk_fallback_excludes_git_caches_and_local_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            sandbox = Path(directory) / 'repo'
            shutil.copytree(ROOT, sandbox, ignore=shutil.ignore_patterns(
                '.git', '__pycache__', '.pytest_cache', '.mypy_cache', '.venv', 'venv',
                '.venv312', '.secrets', '.runs', '.automl', 'work', 'outputs', 'dist',
                'preflight-report', '*.pyc', '*.log', '*.csv', '*.zip'))
            shutil.copy2(SCRIPT, sandbox / 'build_submission.sh')
            # Local junk that must never reach the archive.
            (sandbox / '.git').mkdir()
            (sandbox / '.git' / 'config').write_text('[core]\n')
            cache = sandbox / 'qwen_research' / '__pycache__'
            cache.mkdir()
            (cache / 'client.cpython-312.pyc').write_bytes(b'junk')
            (sandbox / 'work').mkdir()
            (sandbox / 'work' / 'run.log').write_text('local log\n')
            (sandbox / 'work' / 'train.csv').write_text('id,target\n')
            (sandbox / '.env').write_text('OPENAI_API_KEY=secret\n')
            (sandbox / 'leader.cbm').write_bytes(b'model')
            # Run the sandbox copy so ROOT resolves to the tree without .git.
            names = self.pack(sandbox, Path(directory) / 'from-walk.zip')
        for required in ('solution.py', 'requirements.txt',
                         'qwen_research/platform_entry.py', 'build_submission.sh'):
            self.assertIn(required, names)
        for name in names:
            self.assertFalse(forbidden_entry(name), name)
        self.assertNotIn('.git/config', names)
        self.assertNotIn('work/run.log', names)
        self.assertNotIn('work/train.csv', names)
        self.assertNotIn('.env', names)
        self.assertNotIn('leader.cbm', names)


if __name__ == '__main__':
    unittest.main()
