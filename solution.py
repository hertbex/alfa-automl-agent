"""Platform source entry; build_solution.py produces the flat upload layout."""
import sys
from pathlib import Path

# Work from any current directory, including a symlinked script location.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qwen_research.platform_entry import main  # noqa: E402

if __name__ == '__main__':
    raise SystemExit(main())
