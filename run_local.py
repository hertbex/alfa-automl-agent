"""Local launcher. Reads an optional private environment outside the source tree."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKAGE_ROOT = ROOT if (ROOT / "qwen_research").is_dir() else ROOT / "outputs/alfa-automl-agent-role4"
sys.path.insert(0, str(PACKAGE_ROOT))


def main():
    args = sys.argv[1:]
    command = args.pop(0) if args and args[0] in ("train", "predict", "status") else "train"
    if command == "predict":
        from qwen_research.predict import main as predict
        return predict(args)
    if command == "status":
        from qwen_research.status import main as status
        return status(args)
    private = ROOT / ".secrets/automl-api.json"
    if private.exists():
        values = json.loads(private.read_text())
        for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL"):
            if name in values:
                os.environ.setdefault(name, values[name])
    from qwen_research.train import main as train
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
