"""uv run python scripts/benchmark.py --config configs/benchmark.yaml"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    from intercept.config import ConfigError
    from intercept.eval.benchmark import run_benchmark

    ap = argparse.ArgumentParser(description="Параллельный бенчмарк классики")
    ap.add_argument("--config", default="configs/benchmark.yaml")
    ap.add_argument("--output")
    ap.add_argument("--workers", type=int)
    args = ap.parse_args()
    try:
        cells = run_benchmark(args.config, args.output, args.workers)
    except (ConfigError, OSError) as exc:
        ap.exit(1, f"Ошибка: {exc}\n")
    print(f"Готово: {len(cells)} ячеек, {sum(len(c['episodes']) for c in cells)} эпизодов")


if __name__ == "__main__":
    main()
