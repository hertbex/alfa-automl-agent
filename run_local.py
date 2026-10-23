"""Local launcher. Reads an optional private environment outside the source tree."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKAGE_ROOT = ROOT if (ROOT / "qwen_research").is_dir() else ROOT / "outputs/alfa-automl-agent-role4"
sys.path.insert(0, str(PACKAGE_ROOT))


def _load_private_env():
    """Set connection variables from .secrets/automl-api.json when present.

    Already-set environment variables always win; the file is gitignored and
    never part of the submission ZIP. The platform supplies its own env.
    """
    private = ROOT / ".secrets/automl-api.json"
    if private.exists():
        values = json.loads(private.read_text(encoding="utf-8-sig"))
        for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL"):
            if values.get(name):
                os.environ.setdefault(name, str(values[name]))


def main():
    args = sys.argv[1:]
    command = args.pop(0) if args and args[0] in ("train", "predict", "status", "live") else "train"
    if command == "predict":
        from qwen_research.predict import main as predict
        return predict(args)
    if command == "status":
        from qwen_research.status import main as status
        return status(args)
    _load_private_env()
    if command == "live":
        from qwen_research.live import main as live
        return live(args)
    from qwen_research.train import main as train
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
