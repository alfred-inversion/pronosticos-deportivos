"""Descarga calendario y resultados desde la API pública de ESPN.

La API no necesita clave, pero no es oficial: si cambia de formato,
solo hay que tocar las funciones parse_* de este archivo.
"""
from __future__ import annotations

import time
from datetime import date, datetime, timedelta, timezone

import requests

from .config import ESPN_BASE, SPORTS

HEADERS = {"User-Agent": "pronosticos-deportivos/1.0"}


def _status(raw_status: dict) -> str:
    st = (raw_status or {}).get("type", {})
    if st.get("completed"):
        name = (st.get("name") or "").upper()
        # Fútbol con prórroga o penaltis: el marcador incluye la prórroga, pero las
        # apuestas 1X2 se liquidan a los 90 minutos, así que se marca aparte.
        if name.endswith("_AET") or name.endswith("_PEN") or "PENALT" in name:
            return "final_et"
        return "final"
    if st.get("state") == "in":
        return "live"
    name = (st.get("name") or "").upper()
    if "POSTPONED" in name or "CANCELED" in name or "CANCELLED" in name:
        return "cancelled"
    return "scheduled"


def _num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def american_to_decimal(value) -> float | None:
    """'+145' → 2.45 ; '-172' → 1.581 ; 'EVEN' → 2.0"""
    if value is None:
        return None
    txt = str(value).strip().upper()
    if txt in ("EVEN", "EV", "PK"):
        return 2.0
    try:
        a = float(txt.replace("+", ""))
    except ValueError:
        return None
    if a == 0 or -100 < a < 100:
        return None
    return round(1 + (a / 100 if a > 0 else 100 / -a), 3)


def parse_odds(comp: dict) -> dict:
    """Cuotas del primer proveedor: ganador (1X2) y más/menos."""
    odds_list = [o for o in (comp.get("odds") or []) if o]
    if not odds_list:
        return {}
    o = odds_list[0]
    pick = lambda d: (d or {}).get("close", {}).get("odds") or (d or {}).get("open", {}).get("odds")
    ml = o.get("moneyline") or {}
    out = {
        "odds_home": american_to_decimal(pick(ml.get("home"))),
        "odds_away": american_to_decimal(pick(ml.get("away"))),
        "odds_draw": american_to_decimal(pick(ml.get("draw")) or (o.get("drawOdds") or {}).get("moneyLine")),
    }
    tot = o.get("total") or {}
    line = None
    for side in ("over", "under"):
        d = (tot.get(side) or {})
        ln = (d.get("close") or d.get("open") or {}).get("line")
        if ln:
            try:
                line = float(str(ln).lstrip("ou"))
            except ValueError:
                pass
    out["ou_line"] = line if line is not None else o.get("overUnder")
    out["odds_over"] = american_to_decimal(pick(tot.get("over")))
    out["odds_under"] = american_to_decimal(pick(tot.get("under")))
    return {k: v for k, v in out.items() if v is not None}


def parse_team_event(event: dict, sport: str, league: str) -> list[dict]:
    """Fútbol, baloncesto y béisbol: un evento = un partido local/visitante."""
    rows = []
    # pretemporada (1) y fuera de temporada (4): amistosos que no reflejan el nivel real
    if (event.get("season") or {}).get("type") in (1, 4):
        return rows
    for comp in event.get("competitions", []):
        if (comp.get("type") or {}).get("abbreviation") in ("ALLSTAR", "EXHIB"):
            continue
        home = away = None
        for c in comp.get("competitors", []):
            if c.get("homeAway") == "home":
                home = c
            elif c.get("homeAway") == "away":
                away = c
        if not home or not away:
            continue
        status = _status(comp.get("status") or event.get("status"))
        rows.append({
            "id": f"{league}-{comp.get('id') or event.get('id')}",
            "sport": sport,
            "league": league,
            "date": comp.get("date") or event.get("date"),
            "home": home.get("team", {}).get("displayName"),
            "away": away.get("team", {}).get("displayName"),
            "home_score": _num(home.get("score")) if status.startswith("final") else None,
            "away_score": _num(away.get("score")) if status.startswith("final") else None,
            "status": status,
            **(parse_odds(comp) if status == "scheduled" else {}),
        })
    return rows


def _sets_won(p1: dict, p2: dict) -> tuple[int, int]:
    s1 = s2 = 0
    for a, b in zip(p1.get("linescores", []), p2.get("linescores", [])):
        va, vb = _num(a.get("value")), _num(b.get("value"))
        if va is None or vb is None or va == vb:
            continue
        if va > vb:
            s1 += 1
        else:
            s2 += 1
    return s1, s2


def parse_tennis_event(event: dict, sport: str, league: str) -> list[dict]:
    """Tenis: un evento es un torneo con muchos partidos.

    Solo individuales, y del circuito pedido: en los Grand Slam ESPN devuelve
    el cuadro masculino y el femenino tanto en /atp como en /wta.
    """
    rows = []
    wanted = "womens-singles" if league == "wta" else "mens-singles"
    groupings = event.get("groupings") or [{"grouping": {"slug": wanted},
                                            "competitions": event.get("competitions", [])}]
    for g in groupings:
        slug = (g.get("grouping", {}).get("slug") or "").lower()
        if slug != wanted:
            continue
        for comp in g.get("competitions", []):
            comps = comp.get("competitors", [])
            if len(comps) != 2:
                continue
            comps = sorted(comps, key=lambda c: c.get("order", 0))
            names = [c.get("athlete", {}).get("displayName") for c in comps]
            if not all(names) or any(n.strip().upper() in ("TBD", "BYE", "QUALIFIER") for n in names):
                continue
            status = _status(comp.get("status"))
            s1 = s2 = None
            if status == "final":
                s1, s2 = _sets_won(comps[0], comps[1])
                # Retiradas / walkovers: nos fiamos del flag de ganador
                if s1 == s2:
                    if comps[0].get("winner"):
                        s1 += 1
                    elif comps[1].get("winner"):
                        s2 += 1
                    else:
                        continue
            # A 5 sets solo el cuadro principal masculino de Grand Slam (ESPN marca 5 en todos)
            rnd = str((comp.get("round") or {}).get("displayName") or "")
            periods = 5 if (league == "atp" and event.get("major") and "Qualif" not in rnd) else 3
            rows.append({
                "id": f"{league}-{comp.get('id')}",
                "sport": sport,
                "league": league,
                "event": event.get("name"),
                "best_of": periods,
                "date": comp.get("date") or comp.get("startDate") or event.get("date"),
                "home": names[0],
                "away": names[1],
                "home_score": s1,
                "away_score": s2,
                "status": status,
            })
    return rows


def fetch_league(sport: str, league: str, start: date, end: date,
                 session: requests.Session | None = None, pause: float = 0.1) -> list[dict]:
    cfg = SPORTS[sport]
    session = session or requests.Session()
    url = f"{ESPN_BASE}/{cfg['espn_sport']}/{league}/scoreboard"
    parser = parse_tennis_event if sport == "tenis" else parse_team_event
    rows: list[dict] = []
    seen: set[str] = set()
    cur = start
    # ESPN solo admite un día por petición (dates=YYYYMMDD)
    while cur <= end:
        params = {"dates": f"{cur:%Y%m%d}", "limit": 1000}
        for attempt in range(3):
            try:
                resp = session.get(url, params=params, headers=HEADERS, timeout=30)
                resp.raise_for_status()
                for ev in resp.json().get("events", []):
                    for r in parser(ev, sport, league):
                        if r["id"] not in seen:     # el tenis repite torneos varios días
                            seen.add(r["id"])
                            rows.append(r)
                break
            except (requests.RequestException, ValueError) as exc:
                if attempt == 2:
                    print(f"  ! {league} {params['dates']}: {exc}")
                time.sleep(2 * (attempt + 1))
        cur += timedelta(days=1)
        time.sleep(pause)
    return rows


def fetch_all(days_back: int, days_ahead: int, sports: list[str] | None = None,
              backfill_leagues: set[str] | None = None, backfill_days: int = 400) -> list[dict]:
    """days_back: días hacia atrás para cada liga; las ligas de
    backfill_leagues (nuevas, sin historial) se descargan backfill_days."""
    today = datetime.now(timezone.utc).date()
    end = today + timedelta(days=days_ahead)
    session = requests.Session()
    rows: list[dict] = []
    for sport, cfg in SPORTS.items():
        if sports and sport not in sports:
            continue
        for league in cfg["leagues"]:
            back = backfill_days if backfill_leagues and league in backfill_leagues else days_back
            start = today - timedelta(days=back)
            print(f"Descargando {cfg['label']} / {league} ({start} → {end})")
            got = fetch_league(sport, league, start, end, session)
            print(f"  {len(got)} partidos")
            rows.extend(got)
    return rows


def fetch_history(matches_by_league: dict, days: int, sports: list[str] | None = None) -> list[dict]:
    """Descarga partidos más antiguos que los ya guardados, hasta `days` días atrás."""
    today = datetime.now(timezone.utc).date()
    start = today - timedelta(days=days)
    session = requests.Session()
    rows: list[dict] = []
    for sport, cfg in SPORTS.items():
        if sports and sport not in sports:
            continue
        for league in cfg["leagues"]:
            oldest = matches_by_league.get(league)
            end = (oldest - timedelta(days=1)) if oldest else today
            if end < start:
                continue
            print(f"Histórico {cfg['label']} / {league} ({start} → {end})")
            got = fetch_league(sport, league, start, end, session)
            print(f"  {len(got)} partidos")
            rows.extend(got)
    return rows
