"""Ajuste automático de los parámetros Elo de cada deporte.

Prueba combinaciones de K, ventaja de local, margen de victoria y (en tenis)
K dinámico, y se queda con la que mejor predice (menor log loss). Solo usa
partidos ANTERIORES al periodo de prueba del backtest (el 30% más reciente),
para que la evaluación siga siendo honesta.
"""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from .config import SPORTS
from .features import ELO_PARAMS_JSON, build_features, outcome
from .models import _elo_probs

GRIDS = {
    "futbol":     {"k": [15, 20, 30, 40, 50, 60], "home_adv": [40, 60, 80, 100], "mov": [True, False], "dynamic_k": [False]},
    "baloncesto": {"k": [10, 15, 20, 25, 30, 40], "home_adv": [20, 30, 40, 60, 80], "mov": [True, False], "dynamic_k": [False]},
    "beisbol":    {"k": [2, 3, 4, 6, 8, 12], "home_adv": [0, 10, 20, 30], "mov": [True, False], "dynamic_k": [False]},
    "tenis":      {"k": [16, 24, 32, 40, 48, 60], "home_adv": [0], "mov": [False], "dynamic_k": [True, False]},
}


def score_params(matches: pd.DataFrame, sport: str, params: dict, lo=0.1, hi=0.7) -> float:
    feat, _ = build_features(matches, sport, params)
    fin = feat[(feat["status"] == "final") & feat["home_score"].notna() & (feat["min_played"] >= 3)]
    fin = fin.iloc[int(len(fin) * lo):int(len(fin) * hi)]
    has_draw = SPORTS[sport]["has_draw"]
    y = outcome(fin)
    if not has_draw:
        keep = y != "D"
        fin, y = fin[keep], y[keep]
    classes = ["H", "D", "A"] if has_draw else ["H", "A"]
    idx = np.array([classes.index(v) for v in y])
    return float(log_loss(idx, np.clip(_elo_probs(fin, has_draw), 1e-6, 1), labels=list(range(len(classes)))))


def tune(matches: pd.DataFrame, sports: list[str] | None = None) -> dict:
    saved = json.loads(ELO_PARAMS_JSON.read_text()) if ELO_PARAMS_JSON.exists() else {}
    for sport, grid in GRIDS.items():
        if sports and sport not in sports or not (matches["sport"] == sport).any():
            continue
        keys = list(grid)
        results = []
        for combo in itertools.product(*grid.values()):
            prm = dict(zip(keys, combo))
            results.append((score_params(matches, sport, prm), prm))
        results.sort(key=lambda r: r[0])
        best_ll, best = results[0]
        default_ll = score_params(matches, sport, {**SPORTS[sport]["elo"]})
        print(f"{SPORTS[sport]['label']:<11} mejor {best} log loss {best_ll:.4f} (antes {default_ll:.4f})")
        saved[sport] = best
    ELO_PARAMS_JSON.write_text(json.dumps(saved, indent=2))
    return saved
