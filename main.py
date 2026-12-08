"""Единая точка запуска лабораторной работы."""

import shutil

import numpy as np

from realization.paths import RANDOM_SEED, RESULTS_DIR
from realization.config import TASKS


def main() -> None:
    """Запускает выбранные эксперименты лабораторной работы."""
    np.random.seed(RANDOM_SEED)
    selected = [(name, task) for enabled, name, task in TASKS if enabled]

    if not selected:
        print("Включите нужные флаги заданий в realization/config.py")
        return

    # Очищаем результаты только если выбраны все задания.
    if len(selected) == len(TASKS) and RESULTS_DIR.exists():
        shutil.rmtree(RESULTS_DIR)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for name, task in selected:
        print(f"\n--- {name} ---")
        task()

    print(f"\nГрафики сохранены в {RESULTS_DIR}")


if __name__ == "__main__":
    main()
