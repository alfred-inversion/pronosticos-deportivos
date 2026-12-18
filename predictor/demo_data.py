"""Datos sintéticos para probar la app sin conexión a ninguna API."""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np

from .config import SPORTS


def _teams(prefix: str, n: int) -> list[str]:
    return [f"{prefix} {i + 1:02d}" for i in range(n)]


def generate(days_back: int = 365, days_ahead: int = 30, seed: int = 7) -> list[dict]:
    rng = np.random.default_rng(seed)
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    rows: list[dict] = []
    uid = 0
    for sport, cfg in SPORTS.items():
        for league, lname in cfg["leagues"].items():
            n = {"futbol": 20, "baloncesto": 30, "tenis": 64, "beisbol": 30}[sport]
            names = _teams(f"{lname}" if sport != "tenis" else f"Jugador {league.upper()}", n)
            strength = dict(zip(names, rng.normal(0, 1, n)))
            per_day = {"futbol": 1.4, "baloncesto": 6, "tenis": 8, "beisbol": 7}[sport]
            for d in range(-days_back, days_ahead + 1):
                day = now + timedelta(days=d)
                for _ in range(rng.poisson(per_day)):
                    h, a = rng.choice(names, 2, replace=False)
                    diff = strength[h] - strength[a]
                    start = day.replace(hour=int(rng.choice([13, 16, 18, 20, 22])))
                    final = start < now - timedelta(hours=3)
                    hs = as_ = None
                    if final:
                        if sport == "futbol":
                            hs = rng.poisson(math.exp(0.35 + 0.25 * diff))
                            as_ = rng.poisson(math.exp(0.10 - 0.25 * diff))
                        elif sport == "baloncesto":
                            m = rng.normal(3 + 6 * diff, 12)
                            base = rng.normal(112, 8)
                            hs, as_ = round(base + m / 2), round(base - m / 2)
                            if hs == as_:
                                hs += 1
                        elif sport == "beisbol":
                            hs = rng.poisson(4.5 * math.exp(0.05 + 0.15 * diff))
                            as_ = rng.poisson(4.5 * math.exp(-0.15 * diff))
                            if hs == as_:
                                hs += 1 if rng.random() < 0.52 else 0
                                as_ += 0 if hs > as_ else 1
                        else:
                            p = 1 / (1 + math.exp(-1.2 * diff))
                            win = rng.random() < p
                            loser_sets = int(rng.integers(0, 2))
                            hs, as_ = (2, loser_sets) if win else (loser_sets, 2)
                    uid += 1
                    rows.append({
                        "id": f"demo-{league}-{uid}",
                        "sport": sport,
                        "league": league,
                        "date": start.isoformat().replace("+00:00", "Z"),
                        "home": str(h),
                        "away": str(a),
                        "home_score": float(hs) if final else None,
                        "away_score": float(as_) if final else None,
                        "status": "final" if final else "scheduled",
                    })
    return rows
