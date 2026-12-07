"""uv run python scripts/make_dataset.py --config configs/dataset.yaml"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    from intercept.config import ConfigError
    from intercept.eval.dataset import make_dataset

    ap = argparse.ArgumentParser(description="Датасет траекторий с разбиением по картам")
    ap.add_argument("--config", default="configs/dataset.yaml")
    ap.add_argument("--output")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--maps", type=int)
    ap.add_argument("--episodes-per-map", type=int)
    args = ap.parse_args()
    try:
        manifest = make_dataset(args.config, args.output, args.workers, args.maps, args.episodes_per_map)
    except (ConfigError, OSError) as exc:
        ap.exit(1, f"Ошибка: {exc}\n")
    print(f"Готово: {len(manifest['episodes'])} эпизодов, {len(manifest['maps'])} карт")


if __name__ == "__main__":
    main()
