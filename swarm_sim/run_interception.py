#!/usr/bin/env python3
"""Запуск игры «нарушитель против перехватчиков» из YAML-конфига.

Пример:
    python run_interception.py --config configs/interception_01_basic.yaml \
        --output results/interception_01/

Игра идёт до перехвата, прорыва или тайм-аута. В каталог --output
сохраняются trajectory.csv и summary.json, итог печатается в JSON.
Код возврата: 0 — игра проведена, 2 — некорректный конфиг.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from swarm_sim.interception import ConfigError, export_episode, load_game


def main() -> int:
    parser = argparse.ArgumentParser(description="Игра «нарушитель против перехватчиков»")
    parser.add_argument(
        "--config",
        default=str(Path(__file__).parent / "configs" / "interception_01_basic.yaml"),
        help="Путь к YAML-конфигу игры (type: interception)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Каталог для trajectory.csv и summary.json "
             "(по умолчанию results/<имя конфига>/)",
    )
    args = parser.parse_args()

    try:
        game = load_game(args.config)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2

    output = Path(args.output) if args.output else (
        Path(__file__).parent / "results" / Path(args.config).stem
    )
    summary = game.run()
    paths = export_episode(game, output)

    print(f"Конфиг: {args.config}", file=sys.stderr)
    print(f"Траектория: {paths['trajectory']}", file=sys.stderr)
    print(f"Сводка: {paths['summary']}", file=sys.stderr)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
