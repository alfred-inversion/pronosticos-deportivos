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


def parse_team_event(event: dict, sport: str, league: str) -> list[dict]:
    """Fútbol, baloncesto y béisbol: un evento = un partido local/visitante."""
    rows = []
    for comp in event.get("competitions", []):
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
            "home_score": _num(home.get("score")) if status == "final" else None,
            "away_score": _num(away.get("score")) if status == "final" else None,
            "status": status,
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
            rows.append({
                "id": f"{league}-{comp.get('id')}",
                "sport": sport,
                "league": league,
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


def fetch_all(days_back: int, days_ahead: int, sports: list[str] | None = None) -> list[dict]:
    today = datetime.now(timezone.utc).date()
    start, end = today - timedelta(days=days_back), today + timedelta(days=days_ahead)
    session = requests.Session()
    rows: list[dict] = []
    for sport, cfg in SPORTS.items():
        if sports and sport not in sports:
            continue
        for league in cfg["leagues"]:
            print(f"Descargando {cfg['label']} / {league} ({start} → {end})")
            got = fetch_league(sport, league, start, end, session)
            print(f"  {len(got)} partidos")
            rows.extend(got)
    return rows
