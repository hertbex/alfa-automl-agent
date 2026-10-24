"""One pinned-environment bench run: flat ZIP x task dir, budget-limited."""
import subprocess, sys, time

flat_name, task_dir = sys.argv[1], sys.argv[2]
container = "v10env"
started = time.monotonic()
proc = subprocess.run(
    ["docker", "exec",
     "-e", "OPENAI_API_KEY=dummy",
     "-e", "OPENAI_BASE_URL=https://offline.invalid/v1",
     "-e", "PYTHONHASHSEED=0",
     "-w", f"/work/{flat_name}", container,
     "python", "solution.py", f"/work/{task_dir}/task.md",
     "--seconds", "1800", "--max-experiments", "2"],
    capture_output=True, text=True)
elapsed = time.monotonic() - started
print(proc.stdout[-1500:])
print("STDERR:", proc.stderr[-800:] if proc.stderr else "(empty)")
print(f"bench {flat_name} exit={proc.returncode} elapsed={elapsed:.0f}s")
