"""Modelos predictivos por deporte.

- Probabilidad de resultado: regresión logística sobre las variables de
  features.py (multiclase 1X2 en fútbol, binaria en el resto).
- Marcador esperado:
    * fútbol: dos regresiones de Poisson (goles local / visitante) → matriz
      de marcadores → over/under 2.5, ambos marcan, marcador más probable.
    * baloncesto y béisbol: regresiones lineales de diferencia y total.
- Si no hay datos suficientes se usa solo el Elo.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, poisson
from sklearn.linear_model import LinearRegression, LogisticRegression, PoissonRegressor
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import MIN_TRAIN_MATCHES, SPORTS
from .features import FEATURES, SCORE_FEATURES, outcome


def _elo_probs(df: pd.DataFrame, has_draw: bool) -> np.ndarray:
    p = df["elo_prob"].to_numpy()
    if not has_draw:
        return np.column_stack([p, 1 - p])
    draw = np.clip(0.30 - 0.35 * np.abs(p - 0.5), 0.12, 0.30)
    return np.column_stack([p * (1 - draw), draw, (1 - p) * (1 - draw)])


class SportModel:
    def __init__(self, sport: str):
        self.sport = sport
        self.has_draw = SPORTS[sport]["has_draw"]
        self.classes = ["H", "D", "A"] if self.has_draw else ["H", "A"]
        self.clf = None
        self.score_models = None
        self.n_train = 0
        self.blend = 0.5
        self.total_sd = None

    # ---------- entrenamiento ----------
    def fit(self, train: pd.DataFrame) -> "SportModel":
        # quitamos partidos en los que algún equipo apenas tenía historial
        train = train[train["min_played"] >= 3]
        self.n_train = len(train)
        if self.n_train < MIN_TRAIN_MATCHES:
            self.clf = None
            self.score_models = None
            return self
        X, y = train[FEATURES].to_numpy(), outcome(train)
        if not self.has_draw:
            keep = y != "D"
            X, y, train = X[keep], y[keep], train[keep]
        self.clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        self.clf.fit(X, y)

        Xs = train[SCORE_FEATURES].to_numpy()
        if self.sport == "futbol":
            self.score_models = (
                make_pipeline(StandardScaler(), PoissonRegressor(alpha=1e-3, max_iter=1000)).fit(Xs, train["home_score"]),
                make_pipeline(StandardScaler(), PoissonRegressor(alpha=1e-3, max_iter=1000)).fit(Xs, train["away_score"]),
            )
        elif self.sport in ("baloncesto", "beisbol"):
            margin = train["home_score"] - train["away_score"]
            total = train["home_score"] + train["away_score"]
            self.score_models = (
                make_pipeline(StandardScaler(), LinearRegression()).fit(Xs, margin),
                make_pipeline(StandardScaler(), LinearRegression()).fit(Xs, total),
            )
            self.total_sd = float(np.std(total - self.score_models[1].predict(Xs)))
        return self

    # ---------- predicción ----------
    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Columnas en el orden de self.classes."""
        if len(df) == 0:
            return np.zeros((0, len(self.classes)))
        if self.clf is None:
            return _elo_probs(df, self.has_draw)
        raw = self.clf.predict_proba(df[FEATURES].to_numpy())
        order = [list(self.clf.classes_).index(c) for c in self.classes]
        # Mezcla (ensemble) del modelo estadístico con el Elo puro: más estable
        return self.blend * raw[:, order] + (1 - self.blend) * _elo_probs(df, self.has_draw)

    def predict_scores(self, df: pd.DataFrame) -> list[dict]:
        n = len(df)
        if n == 0 or self.score_models is None:
            return [{} for _ in range(n)]
        X = df[SCORE_FEATURES].to_numpy()
        out = []
        if self.sport == "futbol":
            lh = np.clip(self.score_models[0].predict(X), 0.15, 5)
            la = np.clip(self.score_models[1].predict(X), 0.15, 5)
            goals = np.arange(11)
            for a, b in zip(lh, la):
                m = np.outer(poisson.pmf(goals, a), poisson.pmf(goals, b))
                i, j = np.unravel_index(m.argmax(), m.shape)
                tot = np.add.outer(goals, goals)
                out.append({
                    "xg_home": round(float(a), 2), "xg_away": round(float(b), 2),
                    "likely_score": f"{i}-{j}",
                    "over25": round(float(m[tot > 2.5].sum()), 3),
                    "btts": round(float((1 - poisson.pmf(0, a)) * (1 - poisson.pmf(0, b))), 3),
                })
        else:
            margin = self.score_models[0].predict(X)
            total = self.score_models[1].predict(X)
            for mg, tt in zip(margin, total):
                out.append({
                    "exp_home": round(float((tt + mg) / 2), 1),
                    "exp_away": round(float((tt - mg) / 2), 1),
                    "exp_margin": round(float(mg), 1),
                    "exp_total": round(float(tt), 1),
                })
        return out


def prob_over(sport: str, extra: dict, line: float, total_sd: float | None) -> float | None:
    """Probabilidad de que el total supere la línea de la casa."""
    if line is None or not np.isfinite(line):
        return None
    if sport == "futbol" and "xg_home" in extra:
        g = np.arange(15)
        m = np.outer(poisson.pmf(g, extra["xg_home"]), poisson.pmf(g, extra["xg_away"]))
        tot = np.add.outer(g, g)
        p_over, p_under = m[tot > line].sum(), m[tot < line].sum()
        return float(p_over / (p_over + p_under))      # líneas enteras: el empate se devuelve
    if "exp_total" in extra and total_sd:
        return float(1 - norm.cdf((line - extra["exp_total"]) / total_sd))
    return None


def _metrics(y: np.ndarray, probs: np.ndarray, classes: list[str]) -> dict:
    idx = np.array([classes.index(v) for v in y])
    onehot = np.eye(len(classes))[idx]
    pred = np.array(classes)[probs.argmax(1)]
    return {
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "log_loss": round(float(log_loss(idx, np.clip(probs, 1e-6, 1), labels=list(range(len(classes))))), 4),
        "brier": round(float(np.mean(np.sum((probs - onehot) ** 2, axis=1))), 4),
    }


def backtest(featured: pd.DataFrame, sport: str, test_frac: float = 0.2) -> tuple[SportModel, dict]:
    """Validación temporal: entrena con el pasado y evalúa con lo más reciente.

    Devuelve el modelo entrenado solo con la parte antigua (sirve para dar
    predicciones "honestas" de los partidos recientes) y las métricas.
    """
    finals = featured[(featured["status"] == "final") & featured["home_score"].notna()]
    finals = finals[finals["min_played"] >= 3]
    model = SportModel(sport)
    if len(finals) < 50:
        return model.fit(finals.iloc[:0]), {"n_test": 0}
    cut = int(len(finals) * (1 - test_frac))
    train, test = finals.iloc[:cut], finals.iloc[cut:]
    model.fit(train)
    y = outcome(test)
    if not model.has_draw:
        keep = y != "D"
        test, y = test[keep], y[keep]
    probs = model.predict_proba(test)
    elo = _elo_probs(test, model.has_draw)
    res = {
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "test_from": test["dt"].min().strftime("%Y-%m-%d"),
        "test_to": test["dt"].max().strftime("%Y-%m-%d"),
        "method": "Mezcla regresión logística + Elo" if model.clf is not None else "Solo Elo (pocos datos)",
        "model": _metrics(y, probs, model.classes),
        "elo_only": _metrics(y, elo, model.classes),
        "always_home_accuracy": round(float(np.mean(y == "H")), 4),
    }
    return model, res
