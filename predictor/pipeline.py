"""Orquesta todo: datos → variables → modelos → JSON para la web."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from . import demo_data, fetch
from .config import (MATCH_COLUMNS, MATCHES_CSV, PREDICTION_LOG_CSV,
                     SITE_DATA_DIR, SPORTS)
from .features import build_features, outcome
from .models import backtest, SportModel

RECENT_DAYS = 14


# ---------------- almacenamiento ----------------
def load_matches() -> pd.DataFrame:
    if MATCHES_CSV.exists():
        return pd.read_csv(MATCHES_CSV)
    return pd.DataFrame(columns=MATCH_COLUMNS)


def merge_matches(old: pd.DataFrame, rows: list[dict]) -> pd.DataFrame:
    new = pd.DataFrame(rows, columns=MATCH_COLUMNS)
    if old.empty:
        merged = new
    elif new.empty:
        merged = old
    else:
        merged = pd.concat([old, new], ignore_index=True)
    merged = merged.drop_duplicates("id", keep="last")
    merged = merged[merged["status"] != "cancelled"]
    return merged.sort_values("date").reset_index(drop=True)


def save_matches(df: pd.DataFrame) -> None:
    MATCHES_CSV.parent.mkdir(parents=True, exist_ok=True)
    df[MATCH_COLUMNS].to_csv(MATCHES_CSV, index=False)


# ---------------- utilidades ----------------
def _confidence(p: float, has_draw: bool) -> str:
    hi, mid = (0.60, 0.48) if has_draw else (0.70, 0.58)
    return "alta" if p >= hi else "media" if p >= mid else "baja"


def _pred_record(row, probs: np.ndarray, classes: list[str], extra: dict, sport: str) -> dict:
    pmap = {c: round(float(p), 4) for c, p in zip(classes, probs)}
    pick = classes[int(np.argmax(probs))]
    rec = {
        "id": row.id, "sport": sport, "league": row.league,
        "league_name": SPORTS[sport]["leagues"].get(row.league, row.league),
        "date": row.dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "home": row.home, "away": row.away, "status": row.status,
        "p_home": pmap["H"], "p_draw": pmap.get("D"), "p_away": pmap["A"],
        "pick": pick, "confidence": _confidence(float(np.max(probs)), "D" in classes),
        "elo_home": round(row.elo_home), "elo_away": round(row.elo_away),
        "form_home": round(row.form_home, 2), "form_away": round(row.form_away, 2),
        **extra,
    }
    if row.status == "final" and pd.notna(row.home_score):
        rec["home_score"] = int(row.home_score)
        rec["away_score"] = int(row.away_score)
        res = "H" if row.home_score > row.away_score else "A" if row.home_score < row.away_score else "D"
        rec["result"] = res
        rec["hit"] = res == pick
    return rec


# ---------------- registro de predicciones (historial real) ----------------
LOG_COLS = ["id", "predicted_at", "sport", "league", "date", "home", "away",
            "p_home", "p_draw", "p_away", "pick"]


def update_prediction_log(upcoming: list[dict], now: datetime) -> pd.DataFrame:
    log = pd.read_csv(PREDICTION_LOG_CSV) if PREDICTION_LOG_CSV.exists() else pd.DataFrame(columns=LOG_COLS)
    known = set(log["id"].astype(str))
    # solo se registra la primera predicción hecha ANTES de empezar el partido
    fresh = [{**{c: p.get(c) for c in LOG_COLS}, "predicted_at": now.strftime("%Y-%m-%dT%H:%M:%SZ")}
             for p in upcoming if p["status"] == "scheduled" and str(p["id"]) not in known]
    if fresh:
        log = pd.concat([log, pd.DataFrame(fresh, columns=LOG_COLS)], ignore_index=True)
    PREDICTION_LOG_CSV.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(PREDICTION_LOG_CSV, index=False)
    return log


def track_record(log: pd.DataFrame, matches: pd.DataFrame) -> dict:
    if log.empty:
        return {}
    res = matches[matches["status"] == "final"][["id", "home_score", "away_score"]]
    j = log.merge(res, on="id", how="inner")
    if j.empty:
        return {}
    j["result"] = outcome(j)
    out = {}
    for sport, g in j.groupby("sport"):
        p_true = np.where(g["result"] == "H", g["p_home"],
                          np.where(g["result"] == "A", g["p_away"], g["p_draw"].fillna(0)))
        out[sport] = {
            "n": int(len(g)),
            "hits": int((g["pick"] == g["result"]).sum()),
            "accuracy": round(float((g["pick"] == g["result"]).mean()), 4),
            "avg_prob_on_result": round(float(np.mean(p_true)), 4),
        }
    return out


# ---------------- proceso principal ----------------
def run(demo: bool = False, days_back: int = 400, days_ahead: int = 21,
        full: bool = False, skip_fetch: bool = False, sports: list[str] | None = None) -> dict:
    now = datetime.now(timezone.utc)

    if demo:
        matches = merge_matches(pd.DataFrame(columns=MATCH_COLUMNS), demo_data.generate(365, days_ahead))
    else:
        matches = load_matches()
        if not skip_fetch:
            back = days_back if (full or matches.empty) else 10
            rows = fetch.fetch_all(back, days_ahead, sports)
            matches = merge_matches(matches, rows)
            save_matches(matches)

    horizon = now + timedelta(days=days_ahead)
    recent_from = now - timedelta(days=RECENT_DAYS)
    upcoming_all, recent_all, metrics, teams = [], [], {}, {}

    for sport in SPORTS:
        if sports and sport not in sports:
            continue
        if not (matches["sport"] == sport).any():
            continue
        feat, state = build_features(matches, sport)
        honest_model, metrics[sport] = backtest(feat, sport)
        finals = feat[(feat["status"] == "final") & feat["home_score"].notna()]
        model = SportModel(sport).fit(finals)
        metrics[sport]["method_live"] = ("Mezcla regresión logística + Elo" if model.clf is not None
                                         else "Solo Elo (pocos datos)")
        metrics[sport]["n_matches"] = int(len(finals))

        up = feat[feat["status"].isin(["scheduled", "live"]) & (feat["dt"] >= now - timedelta(hours=4))
                  & (feat["dt"] <= horizon)]
        probs, scores = model.predict_proba(up), model.predict_scores(up)
        for row, p, s in zip(up.itertuples(index=False), probs, scores):
            upcoming_all.append(_pred_record(row, p, model.classes, s, sport))

        rec = finals[finals["dt"] >= recent_from]
        probs, scores = honest_model.predict_proba(rec), honest_model.predict_scores(rec)
        for row, p, s in zip(rec.itertuples(index=False), probs, scores):
            recent_all.append(_pred_record(row, p, honest_model.classes, s, sport))

        ranking = sorted(((n, t.elo, t.played) for n, t in state.items() if t.played >= 5),
                         key=lambda x: -x[1])
        teams[sport] = [{"name": n, "elo": round(e), "played": p} for n, e, p in ranking]

    log = pd.DataFrame(columns=LOG_COLS) if demo else update_prediction_log(upcoming_all, now)
    record = {} if demo else track_record(log, matches)
    if demo:   # en demo el historial sale de las predicciones fuera de muestra recientes
        for sport in {r["sport"] for r in recent_all}:
            g = [r for r in recent_all if r["sport"] == sport]
            record[sport] = {"n": len(g), "hits": sum(r["hit"] for r in g),
                             "accuracy": round(sum(r["hit"] for r in g) / len(g), 4)}

    meta = {
        "generated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "demo": demo,
        "days_ahead": days_ahead,
        "sports": {k: {"label": v["label"], "has_draw": v["has_draw"], "leagues": v["leagues"]}
                   for k, v in SPORTS.items()},
        "metrics": metrics,
        "track_record": record,
    }
    SITE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    _dump("predictions.json", sorted(upcoming_all, key=lambda r: r["date"]))
    _dump("recent.json", sorted(recent_all, key=lambda r: r["date"], reverse=True))
    _dump("teams.json", teams)
    _dump("meta.json", meta)
    print(f"Listo: {len(upcoming_all)} próximos partidos, {len(recent_all)} resultados recientes.")
    return meta


def _dump(name: str, obj) -> None:
    with open(SITE_DATA_DIR / name, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
