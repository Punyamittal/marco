import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.evaluation import evaluate_sync


def main() -> None:
    dataset_path = (
        sys.argv[1]
        if len(sys.argv) > 1
        else str(ROOT / "data" / "synthetic_eval.jsonl")
    )
    metrics = evaluate_sync(dataset_path)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
