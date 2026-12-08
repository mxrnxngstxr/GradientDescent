"""Настройки путей и отображения графиков."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = BASE_DIR / "results"
SHOW_PLOTS = False
RANDOM_SEED = 42
