"""Variables de cada partido, calculadas solo con información ANTERIOR al partido.

Se recorre el calendario en orden cronológico: para cada partido se anotan
las variables con el estado actual de los equipos y, si el partido ya
terminó, se actualiza ese estado (Elo, forma, medias de anotación).
Así ningún partido "ve" su propio resultado (sin fuga de información).
"""
from __future__ import annotations

import math
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from .config import (FINAL_STATES, LEAGUE_LEVEL, PROMOTION_ELO_SHIFT, SEASON_GAP_DAYS,
                     SEASON_REGRESSION, SPORTS)

FEATURES = ["elo_diff", "form_diff", "rest_diff", "att_diff", "def_diff", "exp_diff"]
# Para marcadores y totales hacen falta los niveles absolutos, no solo diferencias
SCORE_FEATURES = FEATURES + ["att_home", "att_away", "def_home", "def_away"]


class TeamState:
    __slots__ = ("elo", "results", "scored", "conceded", "last_date", "played", "level")

    def __init__(self, base_for: float):
        self.elo = 1500.0
        self.results = deque(maxlen=5)          # 1 victoria, 0.5 empate, 0 derrota
        self.scored = deque([base_for], maxlen=10)
        self.conceded = deque([base_for], maxlen=10)
        self.last_date = None
        self.played = 0
        self.level = None       # nivel de su liga doméstica actual

    def form(self) -> float:
        return float(np.mean(self.results)) if self.results else 0.5

    def rest(self, when) -> float:
        if self.last_date is None:
            return 7.0
        return float(min((when - self.last_date).total_seconds() / 86400, 14))


def elo_expected(diff: float) -> float:
    return 1.0 / (1.0 + 10 ** (-diff / 400.0))


def mov_multiplier(sport: str, margin: float, diff: float) -> float:
    """Multiplicador por margen de victoria (estilo FiveThirtyEight)."""
    if sport == "tenis" or margin == 0:
        return 1.0
    if sport == "baloncesto":
        margin = margin / 4.0            # escalar puntos a "goles"
    return math.log(abs(margin) + 1) * 2.2 / (abs(diff) * 0.001 + 2.2)


def build_features(matches: pd.DataFrame, sport: str) -> tuple[pd.DataFrame, dict]:
    """Devuelve (partidos con variables, estado final de equipos)."""
    cfg = SPORTS[sport]
    k, home_adv = cfg["elo"]["k"], cfg["elo"]["home_adv"]
    df = matches[matches["sport"] == sport].copy()
    df["dt"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    df = df.dropna(subset=["dt", "home", "away"]).sort_values("dt").reset_index(drop=True)

    finals = df[df["status"] == "final"]
    base_for = float(pd.concat([finals["home_score"], finals["away_score"]]).mean()) if len(finals) else 1.0
    if not np.isfinite(base_for):
        base_for = 1.0
    teams: dict[str, TeamState] = defaultdict(lambda: TeamState(base_for))

    feats = []
    domestic = sport == "futbol"
    for row in df.itertuples(index=False):
        h, a = teams[row.home], teams[row.away]
        for t in (h, a):        # nueva temporada: el Elo se acerca a la media
            if t.last_date is not None and (row.dt - t.last_date).days > SEASON_GAP_DAYS:
                t.elo = 1500.0 + (t.elo - 1500.0) * (1 - SEASON_REGRESSION)
                t.last_date = None     # para no volver a aplicarlo
                t.results.clear()
        if domestic and not str(row.league).startswith("uefa."):
            lvl = LEAGUE_LEVEL.get(row.league, 1)
            for t in (h, a):
                if t.level is not None and t.level != lvl and t.played:
                    if lvl < t.level:      # ascenso: empieza por debajo de la media
                        t.elo = min(t.elo, 1500.0) - PROMOTION_ELO_SHIFT
                    else:                  # descenso: empieza por encima de la media
                        t.elo = max(t.elo, 1500.0) + PROMOTION_ELO_SHIFT
                    t.results.clear()
                t.level = lvl
        diff = h.elo + home_adv - a.elo
        feats.append({
            "elo_home": h.elo, "elo_away": a.elo,
            "elo_diff": diff,
            "elo_prob": elo_expected(diff),
            "form_home": h.form(), "form_away": a.form(),
            "form_diff": h.form() - a.form(),
            "rest_diff": h.rest(row.dt) - a.rest(row.dt),
            "att_home": float(np.mean(h.scored)), "att_away": float(np.mean(a.scored)),
            "def_home": float(np.mean(h.conceded)), "def_away": float(np.mean(a.conceded)),
            "att_diff": float(np.mean(h.scored) - np.mean(a.scored)),
            "def_diff": float(np.mean(h.conceded) - np.mean(a.conceded)),
            "exp_diff": math.log1p(h.played) - math.log1p(a.played),
            "min_played": min(h.played, a.played),
        })
        if row.status in FINAL_STATES and pd.notna(row.home_score) and pd.notna(row.away_score):
            hs, as_ = float(row.home_score), float(row.away_score)
            s = 1.0 if hs > as_ else 0.0 if hs < as_ else 0.5
            delta = k * mov_multiplier(sport, hs - as_, diff) * (s - elo_expected(diff))
            h.elo += delta
            a.elo -= delta
            h.results.append(s)
            a.results.append(1 - s)
            h.scored.append(hs); h.conceded.append(as_)
            a.scored.append(as_); a.conceded.append(hs)
            h.last_date = a.last_date = row.dt
            h.played += 1
            a.played += 1

    out = pd.concat([df, pd.DataFrame(feats)], axis=1)
    return out, dict(teams)


def outcome(df: pd.DataFrame) -> pd.Series:
    """'H' gana local, 'D' empate, 'A' gana visitante."""
    return np.select(
        [df["home_score"] > df["away_score"], df["home_score"] < df["away_score"]],
        ["H", "A"], default="D")
