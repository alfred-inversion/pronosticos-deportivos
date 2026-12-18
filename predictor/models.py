"""Modelos predictivos por deporte.

- Probabilidad de resultado: se elige automáticamente, con una validación
  temporal, entre Elo solo, regresión logística y gradient boosting, y el
  peso con el que se mezclan con el Elo (multiclase 1X2 en fútbol,
  binaria en el resto).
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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression, PoissonRegressor
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import MIN_TRAIN_MATCHES, SPORTS

SELECTION_MARGIN = 0.003   # mejora mínima de log loss en validación para cambiar de modelo
from .features import FEATURES, SCORE_FEATURES, outcome


def _elo_probs(df: pd.DataFrame, has_draw: bool) -> np.ndarray:
    p = df["elo_prob"].to_numpy()
    if not has_draw:
        return np.column_stack([p, 1 - p])
    draw = np.clip(0.30 - 0.35 * np.abs(p - 0.5), 0.12, 0.30)
    return np.column_stack([p * (1 - draw), draw, (1 - p) * (1 - draw)])


def poisson_1x2(lh: np.ndarray, la: np.ndarray, max_goals: int = 10) -> np.ndarray:
    """Probabilidades [local, empate, visitante] a partir de los goles esperados."""
    g = np.arange(max_goals + 1)
    ph = poisson.pmf(g[None, :], np.asarray(lh)[:, None])      # (n, goles)
    pa = poisson.pmf(g[None, :], np.asarray(la)[:, None])
    m = ph[:, :, None] * pa[:, None, :]                          # (n, local, visitante)
    home = np.tril(np.ones((max_goals + 1,) * 2), -1)[None]
    p = np.stack([(m * home).sum((1, 2)), np.trace(m, axis1=1, axis2=2),
                  (m * home.transpose(0, 2, 1)).sum((1, 2))], axis=1)
    return p / p.sum(1, keepdims=True)


def _fit_goal_models(Xs: np.ndarray, home: pd.Series, away: pd.Series):
    mk = lambda: make_pipeline(StandardScaler(), PoissonRegressor(alpha=1e-3, max_iter=1000))
    return mk().fit(Xs, home), mk().fit(Xs, away)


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
    @staticmethod
    def _make(kind: str):
        if kind == "logistic":
            return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                              min_samples_leaf=40, l2_regularization=1.0)

    def _blend(self, raw: np.ndarray, classes, df: pd.DataFrame, w: float) -> np.ndarray:
        order = [list(classes).index(c) for c in self.classes]
        return w * raw[:, order] + (1 - w) * _elo_probs(df, self.has_draw)

    def _xy(self, df: pd.DataFrame):
        X, y = df[FEATURES].to_numpy(), outcome(df)
        if not self.has_draw:
            keep = y != "D"
            return X[keep], y[keep], df[keep]
        return X, y, df

    def fit(self, train: pd.DataFrame) -> "SportModel":
        # quitamos partidos en los que algún equipo apenas tenía historial
        train = train[train["min_played"] >= 3]
        self.n_train = len(train)
        self.kind, self.blend, self.selection = "elo", 0.0, {}
        if self.n_train < MIN_TRAIN_MATCHES:
            self.clf = None
            self.score_models = None
            return self
        X, y, train = self._xy(train)

        # Selección de modelo con validación temporal (el 30% más reciente del entrenamiento)
        cut = int(len(train) * 0.7)
        val_df, yv = train.iloc[cut:], y[cut:]
        idx = np.array([self.classes.index(v) for v in yv])
        ll = lambda pr: log_loss(idx, np.clip(pr, 1e-6, 1), labels=list(range(len(self.classes))))
        scores = {("elo", 0.0): ll(_elo_probs(val_df, self.has_draw))}
        raws = {}
        for kind in ("logistic", "hgb"):
            m = self._make(kind).fit(X[:cut], y[:cut])
            raws[kind] = (m.predict_proba(X[cut:]), m.classes_)
        Xs = train[SCORE_FEATURES].to_numpy()
        if self.sport == "futbol":     # candidato Poisson: goles esperados → 1X2
            gh, ga = _fit_goal_models(Xs[:cut], train["home_score"].iloc[:cut], train["away_score"].iloc[:cut])
            raws["poisson"] = (poisson_1x2(np.clip(gh.predict(Xs[cut:]), 0.15, 5),
                                           np.clip(ga.predict(Xs[cut:]), 0.15, 5)), np.array(["H", "D", "A"]))
        for kind, (raw, classes) in raws.items():
            for w in (0.25, 0.5, 0.75, 1.0):
                scores[(kind, w)] = ll(self._blend(raw, classes, val_df, w))
        best = min(scores, key=scores.get)
        default = ("logistic", 0.5)
        # Conservador: solo se cambia el modelo de siempre si otro es claramente mejor
        # (la validación es pequeña y elegir por diferencias mínimas sobreajusta).
        self.kind, self.blend = best if scores[default] - scores[best] > SELECTION_MARGIN else default
        self.selection = {f"{k}:{w}": round(v, 4) for (k, w), v in scores.items()}
        self.clf = self._make(self.kind).fit(X, y) if self.kind in ("logistic", "hgb") else None

        if self.sport == "futbol":
            self.score_models = _fit_goal_models(Xs, train["home_score"], train["away_score"])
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
        if self.kind == "poisson":
            Xs = df[SCORE_FEATURES].to_numpy()
            raw = poisson_1x2(np.clip(self.score_models[0].predict(Xs), 0.15, 5),
                              np.clip(self.score_models[1].predict(Xs), 0.15, 5))
            return self._blend(raw, np.array(["H", "D", "A"]), df, self.blend)
        if self.clf is None:
            return _elo_probs(df, self.has_draw)
        raw = self.clf.predict_proba(df[FEATURES].to_numpy())
        # Mezcla (ensemble) del modelo estadístico con el Elo puro: más estable
        return self._blend(raw, self.clf.classes_, df, self.blend)

    def describe(self) -> str:
        names = {"elo": "Solo Elo", "logistic": "Regresión logística", "hgb": "Gradient boosting",
                 "poisson": "Poisson de goles"}
        if self.kind == "elo":
            return "Solo Elo" if self.n_train >= MIN_TRAIN_MATCHES else "Solo Elo (pocos datos)"
        return f"{names[self.kind]} {round(self.blend * 100)}% + Elo {round((1 - self.blend) * 100)}%"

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


def backtest(featured: pd.DataFrame, sport: str, folds: int = 3, fold_frac: float = 0.1,
             recent_days: int = 14) -> tuple[SportModel, dict]:
    """Validación temporal en varios cortes (walk-forward).

    Para cada corte se entrena con todo lo anterior y se evalúa con el bloque
    siguiente; se juntan todas las predicciones de prueba. Devuelve también el
    modelo del último corte, entrenado sin los últimos `recent_days` días, que
    sirve para dar predicciones "honestas" de los partidos recientes.
    """
    finals = featured[(featured["status"] == "final") & featured["home_score"].notna()]
    finals = finals[finals["min_played"] >= 3].reset_index(drop=True)
    model = SportModel(sport)
    n = len(finals)
    if n < 50:
        return model.fit(finals.iloc[:0]), {"n_test": 0}
    recent_cut = int(finals["dt"].searchsorted(finals["dt"].max() - pd.Timedelta(days=recent_days)))
    last_start = min(int(n * (1 - fold_frac)), recent_cut)
    size = n - last_start
    starts = [max(int(n * 0.5), last_start - size * i) for i in range(folds - 1, -1, -1)]
    ys, ps, es, methods = [], [], [], []
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else n
        model = SportModel(sport).fit(finals.iloc[:start])
        test = finals.iloc[start:end]
        y = outcome(test)
        if not model.has_draw:
            keep = y != "D"
            test, y = test[keep], y[keep]
        ys.append(y); ps.append(model.predict_proba(test)); es.append(_elo_probs(test, model.has_draw))
        methods.append(model.describe())
    y, probs, elo = np.concatenate(ys), np.vstack(ps), np.vstack(es)
    test_from = finals["dt"].iloc[starts[0]]
    res = {
        "n_train": int(starts[-1]),
        "n_test": int(len(y)),
        "folds": len(starts),
        "test_from": test_from.strftime("%Y-%m-%d"),
        "test_to": finals["dt"].max().strftime("%Y-%m-%d"),
        "method": methods[-1],
        "model": _metrics(y, probs, model.classes),
        "elo_only": _metrics(y, elo, model.classes),
        "always_home_accuracy": round(float(np.mean(y == "H")), 4),
    }
    return model, res
