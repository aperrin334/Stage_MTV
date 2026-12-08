"""Enregistrement des temps d'exécution par modèle."""

from __future__ import annotations

import csv
import pathlib
import time
from contextlib import contextmanager
from datetime import datetime

TIMING_PATH = pathlib.Path(__file__).resolve().parent.parent / "data" / "timings.csv"
FIELDNAMES  = ["timestamp", "model", "phase", "duration_s"]


def _ensure_header(path: pathlib.Path):
    """Crée le fichier avec l'en-tête s'il n'existe pas encore."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDNAMES).writeheader()


def log_timing(model: str, phase: str, duration_s: float, path: pathlib.Path = TIMING_PATH):
    """Ajoute une ligne au CSV (mode append)."""
    _ensure_header(path)
    with open(path, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=FIELDNAMES).writerow({
            "timestamp":  datetime.now().isoformat(timespec="seconds"),
            "model":      model,
            "phase":      phase,
            "duration_s": round(duration_s, 3),
        })


@contextmanager
def timer(model: str, phase: str = "train", path: pathlib.Path = TIMING_PATH):
    """Gestionnaire de contexte : mesure et enregistre automatiquement la durée.
    
    Usage :
        with timer("MLP", "train"):
            mlp_model, _ = mlp.train_mlp(...)
    """
    start = time.perf_counter()
    try:
        yield
    finally:
        log_timing(model, phase, time.perf_counter() - start, path)
        print(f"[timing] {model} / {phase} : {time.perf_counter() - start:.2f}s")