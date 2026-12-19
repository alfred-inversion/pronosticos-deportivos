"""Orquesta todo: datos → variables → modelos → JSON para la web."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from . import demo_data, fetch
from .config import (FINAL_STATES, MATCH_COLUMNS, MATCHES_CSV, ODDS_COLUMNS, PREDICTION_LOG_CSV,
                     SITE_DATA_DIR, SPORTS, VALUE_MARKET_WEIGHT, VALUE_MAX_ODDS,
                     VALUE_MIN_EV, VALUE_MIN_PROB)
from .features import build_features, outcome
from .models import backtest, prob_over, SportModel

RECENT_DAYS = 14


# ---------------- almacenamiento ----------------
def load_matches() -> pd.DataFrame:
    if MATCHES_CSV.exists():
        return pd.read_csv(MATCHES_CSV).reindex(columns=MATCH_COLUMNS)
    return pd.DataFrame(columns=MATCH_COLUMNS)


def merge_matches(old: pd.DataFrame, rows: list[dict]) -> pd.DataFrame:
    """Une lo guardado con lo nuevo. Para cada partido manda la versión
    más reciente, pero las cuotas se conservan aunque ESPN ya no las dé
    (las borra cuando el partido termina)."""
    new = pd.DataFrame(rows).reindex(columns=MATCH_COLUMNS)
    old = old.reindex(columns=MATCH_COLUMNS)
    frames = [f for f in (old, new) if not f.empty]
    if not frames:
        return pd.DataFrame(columns=MATCH_COLUMNS)
    merged = pd.concat(frames, ignore_index=True)
    latest = merged.drop_duplicates("id", keep="last").set_index("id")
    odds = merged.groupby("id")[ODDS_COLUMNS].last()        # último valor no vacío
    latest[ODDS_COLUMNS] = odds.reindex(latest.index)
    # un partido que vuelve a "scheduled" sin resultado no debe borrar uno final
    finals = merged[merged["status"].isin(FINAL_STATES)].drop_duplicates("id", keep="last").set_index("id")
    keep_final = finals.index.intersection(latest.index[~latest["status"].isin(FINAL_STATES)])
    keep_final = [i for i in keep_final if latest.at[i, "status"] != "cancelled"]
    if keep_final:
        cols = ["home_score", "away_score", "status"]
        latest.loc[keep_final, cols] = finals.loc[keep_final, cols]
    latest = latest.reset_index()
    latest = latest[latest["status"] != "cancelled"]
    return latest[MATCH_COLUMNS].sort_values("date").reset_index(drop=True)


def save_matches(df: pd.DataFrame) -> None:
    MATCHES_CSV.parent.mkdir(parents=True, exist_ok=True)
    df[MATCH_COLUMNS].to_csv(MATCHES_CSV, index=False)


# ---------------- utilidades ----------------
def _confidence(p: float, has_draw: bool) -> str:
    hi, mid = (0.60, 0.48) if has_draw else (0.70, 0.58)
    return "alta" if p >= hi else "media" if p >= mid else "baja"


def _num(v):
    return float(v) if v is not None and pd.notna(v) else None


def _odds_and_value(row, pmap: dict, extra: dict, sport: str, total_sd) -> dict:
    """Cuotas de la casa, probabilidad implícita y apuestas con valor esperado positivo."""
    names = {"H": row.home, "D": "Empate", "A": row.away}
    odds = {k: _num(getattr(row, f"odds_{n}", None))
            for k, n in (("H", "home"), ("D", "draw"), ("A", "away"))}
    out: dict = {}
    options = []
    if odds["H"] and odds["A"]:
        out["odds"] = {k: v for k, v in odds.items() if v}
        inv = sum(1 / v for k, v in odds.items() if v and (k != "D" or "D" in pmap))
        out["margin"] = round(inv - 1, 4)
        # favorito de la casa: menor cuota
        out["market_pick"] = min((k for k in out["odds"] if k in pmap), key=lambda k: out["odds"][k])
        keys = [k for k in pmap if odds.get(k)]
        fair = {k: (1 / odds[k]) / sum(1 / odds[j] for j in keys) for k in keys}
        for k in keys:
            options.append(("1X2", k, names[k], pmap[k], odds[k], fair[k]))
    line = _num(getattr(row, "ou_line", None))
    if line is not None:
        p_over = prob_over(sport, extra, line, total_sd)
        ou = {"line": line, "over": _num(row.odds_over), "under": _num(row.odds_under)}
        if p_over is not None:
            ou["p_over"] = round(p_over, 4)
            if ou["over"] and ou["under"]:
                f_over = (1 / ou["over"]) / (1 / ou["over"] + 1 / ou["under"])
                options.append(("Total", "OVER", f"Más de {line:g}", p_over, ou["over"], f_over))
                options.append(("Total", "UNDER", f"Menos de {line:g}", 1 - p_over, ou["under"], 1 - f_over))
        out["ou"] = ou
    values = []
    w = VALUE_MARKET_WEIGHT
    for market, sel, label, p_model, o, fair in options:
        p = (1 - w) * p_model + w * fair           # probabilidad estimada (modelo + mercado)
        ev = p * o - 1
        if ev >= VALUE_MIN_EV and p_model >= VALUE_MIN_PROB and o <= VALUE_MAX_ODDS:
            values.append({"market": market, "sel": sel, "label": label,
                           "p": round(p, 4), "p_model": round(p_model, 4), "p_market": round(fair, 4),
                           "odds": o, "ev": round(ev, 4),
                           "kelly": round(max(0.0, ev / (o - 1)) / 4, 4)})
    if values:
        out["values"] = sorted(values, key=lambda v: -v["ev"])
    return out


def _pred_record(row, probs: np.ndarray, classes: list[str], extra: dict, sport: str,
                 total_sd=None) -> dict:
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
    rec.update(_odds_and_value(row, pmap, extra, sport, total_sd))
    if rec.get("odds", {}).get(pick):
        rec["pick_odds"] = rec["odds"][pick]
    if row.status == "final" and pd.notna(row.home_score):
        rec["home_score"] = int(row.home_score)
        rec["away_score"] = int(row.away_score)
        res = "H" if row.home_score > row.away_score else "A" if row.home_score < row.away_score else "D"
        rec["result"] = res
        rec["hit"] = res == pick
        if rec.get("pick_odds"):   # beneficio por unidad apostada al pronóstico
            rec["pick_profit"] = round(rec["pick_odds"] - 1, 3) if rec["hit"] else -1.0
        total = row.home_score + row.away_score
        for v in rec.get("values", []):
            v["won"] = _bet_won(v["sel"], res, total, rec.get("ou", {}).get("line"))
    return rec


def _bet_won(sel: str, result: str, total: float, line) -> bool | None:
    """True gana, False pierde, None devuelta (total igual a la línea)."""
    if sel in ("H", "D", "A"):
        return sel == result
    if line is None or pd.isna(line) or total == line:
        return None
    return (total > line) == (sel == "OVER")


# ---------------- registro de predicciones (historial real) ----------------
LOG_COLS = ["id", "predicted_at", "sport", "league", "date", "home", "away",
            "p_home", "p_draw", "p_away", "pick",
            "odds_home", "odds_draw", "odds_away", "market_pick",
            "value_sel", "value_label", "value_p", "value_odds", "value_ev", "ou_line"]


def _log_row(p: dict, now: datetime) -> dict:
    odds = p.get("odds", {})
    best = (p.get("values") or [{}])[0]
    return {
        **{c: p.get(c) for c in ("id", "sport", "league", "date", "home", "away",
                                 "p_home", "p_draw", "p_away", "pick", "market_pick")},
        "predicted_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "odds_home": odds.get("H"), "odds_draw": odds.get("D"), "odds_away": odds.get("A"),
        "value_sel": best.get("sel"), "value_label": best.get("label"), "value_p": best.get("p"),
        "value_odds": best.get("odds"), "value_ev": best.get("ev"),
        "ou_line": p.get("ou", {}).get("line"),
    }


def update_prediction_log(upcoming: list[dict], now: datetime) -> pd.DataFrame:
    """Guarda la última predicción hecha ANTES de que empiece cada partido.

    Mientras el partido no ha empezado se actualiza (cuotas y lesiones cambian);
    una vez empezado, la fila queda congelada.
    """
    log = (pd.read_csv(PREDICTION_LOG_CSV).reindex(columns=LOG_COLS)
           if PREDICTION_LOG_CSV.exists() else pd.DataFrame(columns=LOG_COLS))
    fresh = [_log_row(p, now) for p in upcoming
             if p["status"] == "scheduled" and pd.Timestamp(p["date"]) > pd.Timestamp(now)]
    if fresh:
        fresh_df = pd.DataFrame(fresh, columns=LOG_COLS)
        log = log[~log["id"].astype(str).isin(set(fresh_df["id"].astype(str)))]
        log = pd.concat([log, fresh_df], ignore_index=True) if not log.empty else fresh_df
    PREDICTION_LOG_CSV.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(PREDICTION_LOG_CSV, index=False)
    return log


def track_record(log: pd.DataFrame, matches: pd.DataFrame) -> dict:
    """Aciertos reales y rentabilidad de las apuestas de valor (1 unidad por apuesta)."""
    if log.empty:
        return {}
    res = matches[matches["status"] == "final"][["id", "home_score", "away_score"]]
    j = log.merge(res, on="id", how="inner")
    if j.empty:
        return {}
    j["result"] = outcome(j)
    out = {}
    for sport, g in j.groupby("sport"):
        r = {"n": int(len(g)),
             "hits": int((g["pick"] == g["result"]).sum()),
             "accuracy": round(float((g["pick"] == g["result"]).mean()), 4)}
        with_odds = g[g["market_pick"].notna()]
        if len(with_odds):
            r["n_odds"] = int(len(with_odds))
            r["model_acc_odds"] = round(float((with_odds["pick"] == with_odds["result"]).mean()), 4)
            r["market_acc"] = round(float((with_odds["market_pick"] == with_odds["result"]).mean()), 4)
            col = {"H": "odds_home", "D": "odds_draw", "A": "odds_away"}
            po = with_odds.apply(lambda x: x[col[x["pick"]]], axis=1)
            ok = po.notna()
            if ok.any():
                won = (with_odds["pick"] == with_odds["result"])[ok]
                profit = float(np.where(won, po[ok] - 1, -1).sum())
                r["picks_bets"] = int(ok.sum())
                r["picks_profit_units"] = round(profit, 2)
                r["picks_roi"] = round(profit / ok.sum(), 4)
        bets = g[g["value_sel"].notna()]
        if len(bets):
            profit, settled, won = 0.0, 0, 0
            for b in bets.itertuples():
                w = _bet_won(b.value_sel, b.result, b.home_score + b.away_score, b.ou_line)
                if w is None:
                    continue
                settled += 1
                won += int(w)
                profit += (b.value_odds - 1) if w else -1
            if settled:
                r["bets"] = settled
                r["bets_won"] = won
                r["profit_units"] = round(profit, 2)
                r["roi"] = round(profit / settled, 4)
        out[sport] = r
    return out


# ---------------- proceso principal ----------------
def run(demo: bool = False, days_back: int = 400, days_ahead: int = 21,
        full: bool = False, skip_fetch: bool = False, sports: list[str] | None = None,
        rebuild: list[str] | None = None, history: int | None = None) -> dict:
    now = datetime.now(timezone.utc)

    if demo:
        matches = merge_matches(pd.DataFrame(columns=MATCH_COLUMNS), demo_data.generate(365, days_ahead))
    else:
        matches = load_matches()
        if rebuild:   # borrar esas ligas y volver a descargarlas enteras
            print("Reconstruyendo:", ", ".join(rebuild))
            matches = matches[~matches["league"].isin(rebuild)].reset_index(drop=True)
        if history:   # ampliar el histórico hacia atrás
            oldest = (pd.to_datetime(matches["date"], utc=True).groupby(matches["league"]).min()
                      .dt.date.to_dict() if not matches.empty else {})
            matches = merge_matches(matches, fetch.fetch_history(oldest, history, sports))
            save_matches(matches)
        if not skip_fetch:
            back = days_back if (full or matches.empty) else 10
            known = set(matches["league"].dropna()) if not matches.empty else set()
            new_leagues = {lg for cfg in SPORTS.values() for lg in cfg["leagues"]} - known
            if new_leagues and back < days_back:
                print("Ligas nuevas, se descarga su histórico:", ", ".join(sorted(new_leagues)))
            rows = fetch.fetch_all(back, days_ahead, sports, new_leagues, days_back)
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
        metrics[sport]["method_live"] = model.describe()
        metrics[sport]["selection"] = model.selection
        metrics[sport]["n_matches"] = int(len(finals))

        up = feat[feat["status"].isin(["scheduled", "live"]) & (feat["dt"] >= now - timedelta(hours=4))
                  & (feat["dt"] <= horizon)]
        probs, scores = model.predict_proba(up), model.predict_scores(up)
        for row, p, s in zip(up.itertuples(index=False), probs, scores):
            upcoming_all.append(_pred_record(row, p, model.classes, s, sport, model.total_sd))

        rec = finals[finals["dt"] >= recent_from]
        probs, scores = honest_model.predict_proba(rec), honest_model.predict_scores(rec)
        for row, p, s in zip(rec.itertuples(index=False), probs, scores):
            recent_all.append(_pred_record(row, p, honest_model.classes, s, sport, honest_model.total_sd))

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
            pk = [r["pick_profit"] for r in g if "pick_profit" in r]
            if pk:
                record[sport].update(picks_bets=len(pk), picks_profit_units=round(sum(pk), 2),
                                     picks_roi=round(sum(pk) / len(pk), 4))
            bets = [v for r in g for v in r.get("values", [])[:1] if v.get("won") is not None]
            if bets:
                profit = sum((v["odds"] - 1) if v["won"] else -1 for v in bets)
                record[sport].update(bets=len(bets), bets_won=sum(v["won"] for v in bets),
                                     profit_units=round(profit, 2), roi=round(profit / len(bets), 4))

    meta = {
        "generated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "demo": demo,
        "days_ahead": days_ahead,
        "sports": {k: {"label": v["label"], "has_draw": v["has_draw"], "leagues": v["leagues"]}
                   for k, v in SPORTS.items()},
        "metrics": metrics,
        "value_rules": {"min_ev": VALUE_MIN_EV, "min_prob": VALUE_MIN_PROB,
                        "max_odds": VALUE_MAX_ODDS, "market_weight": VALUE_MARKET_WEIGHT},
        "track_record": record,
    }
    SITE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if sports and not demo:   # actualización parcial: conservar los demás deportes
        upcoming_all += [r for r in _load("predictions.json", []) if r["sport"] not in sports]
        recent_all += [r for r in _load("recent.json", []) if r["sport"] not in sports]
        teams = {**{k: v for k, v in _load("teams.json", {}).items() if k not in sports}, **teams}
        old_meta = _load("meta.json", {})
        meta["metrics"] = {**{k: v for k, v in old_meta.get("metrics", {}).items() if k not in sports},
                           **meta["metrics"]}
    _dump("predictions.json", sorted(upcoming_all, key=lambda r: r["date"]))
    _dump("recent.json", sorted(recent_all, key=lambda r: r["date"], reverse=True))
    _dump("teams.json", teams)
    _dump("meta.json", meta)
    print(f"Listo: {len(upcoming_all)} próximos partidos, {len(recent_all)} resultados recientes.")
    return meta


def _load(name: str, default):
    path = SITE_DATA_DIR / name
    if not path.exists():
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _dump(name: str, obj) -> None:
    with open(SITE_DATA_DIR / name, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
