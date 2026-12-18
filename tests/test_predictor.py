import numpy as np
import pandas as pd

from predictor import demo_data
from predictor.fetch import parse_team_event, parse_tennis_event
from predictor.features import build_features, elo_expected
from predictor.models import SportModel, backtest
from predictor.pipeline import merge_matches


def test_parse_team_event():
    ev = {"id": "1", "date": "2026-12-20T20:00Z", "competitions": [{
        "id": "1", "date": "2026-12-20T20:00Z",
        "status": {"type": {"completed": True, "state": "post"}},
        "competitors": [
            {"homeAway": "home", "score": "2", "team": {"displayName": "Real Madrid"}},
            {"homeAway": "away", "score": "1", "team": {"displayName": "Sevilla"}},
        ]}]}
    [row] = parse_team_event(ev, "futbol", "esp.1")
    assert row["home"] == "Real Madrid" and row["home_score"] == 2 and row["status"] == "final"


def test_parse_tennis_event_skips_doubles_and_counts_sets():
    comp = lambda cid, slug: {"grouping": {"slug": slug}, "competitions": [{
        "id": cid, "date": "2026-01-20T10:00Z",
        "status": {"type": {"completed": True, "state": "post"}},
        "competitors": [
            {"order": 1, "winner": True, "athlete": {"displayName": "A"},
             "linescores": [{"value": 6}, {"value": 3}, {"value": 7}]},
            {"order": 2, "winner": False, "athlete": {"displayName": "B"},
             "linescores": [{"value": 4}, {"value": 6}, {"value": 6}]},
        ]}]}
    ev = {"id": "t", "groupings": [comp("9", "mens-singles"), comp("10", "mens-doubles"),
                                   comp("11", "womens-singles")]}
    rows = parse_tennis_event(ev, "tenis", "atp")
    assert len(rows) == 1 and (rows[0]["home_score"], rows[0]["away_score"]) == (2, 1)
    assert [r["id"] for r in parse_tennis_event(ev, "tenis", "wta")] == ["wta-11"]


def test_no_leakage_features_use_only_past():
    df = pd.DataFrame([
        {"id": "1", "sport": "baloncesto", "league": "nba", "date": "2026-01-01T00:00Z",
         "home": "X", "away": "Y", "home_score": 120, "away_score": 90, "status": "final"},
        {"id": "2", "sport": "baloncesto", "league": "nba", "date": "2026-01-02T00:00Z",
         "home": "X", "away": "Y", "home_score": None, "away_score": None, "status": "scheduled"},
    ])
    feat, _ = build_features(df, "baloncesto")
    assert feat.loc[0, "elo_home"] == 1500            # el primer partido no ve su resultado
    assert feat.loc[1, "elo_home"] > 1500 > feat.loc[1, "elo_away"]


def test_merge_prefers_latest_version():
    old = pd.DataFrame([{"id": "a", "sport": "futbol", "league": "esp.1", "date": "2026-01-01",
                         "home": "H", "away": "A", "home_score": None, "away_score": None, "status": "scheduled"}])
    new = [{**old.iloc[0].to_dict(), "home_score": 1, "away_score": 0, "status": "final"}]
    m = merge_matches(old, new)
    assert len(m) == 1 and m.iloc[0]["status"] == "final"


def test_models_beat_baseline_on_demo_data():
    matches = pd.DataFrame(demo_data.generate(365, 10))
    for sport in ["futbol", "baloncesto", "tenis", "beisbol"]:
        feat, _ = build_features(matches, sport)
        _, m = backtest(feat, sport)
        assert m["model"]["accuracy"] > m["always_home_accuracy"]
        model = SportModel(sport).fit(feat[feat.status == "final"])
        up = feat[feat.status == "scheduled"].head(20)
        probs = model.predict_proba(up)
        assert np.allclose(probs.sum(1), 1, atol=1e-6)


def test_elo_expected_symmetry():
    assert abs(elo_expected(0) - 0.5) < 1e-9
    assert abs(elo_expected(200) + elo_expected(-200) - 1) < 1e-9


# ---------- cuotas y apuestas de valor ----------
from predictor.fetch import american_to_decimal, parse_odds
from predictor.pipeline import _bet_won, _odds_and_value


def test_american_to_decimal():
    assert american_to_decimal("+145") == 2.45
    assert american_to_decimal("-200") == 1.5
    assert american_to_decimal("EVEN") == 2.0
    assert american_to_decimal(None) is None


def test_parse_odds_from_espn_format():
    comp = {"odds": [{"moneyline": {"home": {"close": {"odds": "-190"}}, "away": {"open": {"odds": "+450"}},
                                    "draw": {"close": {"odds": "+380"}}},
                      "total": {"over": {"close": {"line": "o2.5", "odds": "+110"}},
                                "under": {"close": {"line": "u2.5", "odds": "-140"}}}}]}
    o = parse_odds(comp)
    assert o["odds_home"] == round(1 + 100 / 190, 3) and o["odds_away"] == 5.5 and o["odds_draw"] == 4.8
    assert o["ou_line"] == 2.5 and o["odds_over"] == 2.1


def test_merge_keeps_odds_when_match_finishes():
    base = {"id": "a", "sport": "futbol", "league": "esp.1", "date": "2026-01-01", "home": "H", "away": "A"}
    old = pd.DataFrame([{**base, "status": "scheduled", "odds_home": 2.0, "odds_away": 3.5}])
    m = merge_matches(old, [{**base, "status": "final", "home_score": 1, "away_score": 0}])
    assert m.iloc[0]["status"] == "final" and m.iloc[0]["odds_home"] == 2.0


def test_value_bet_detected_and_capped():
    class Row:
        home, away = "H", "A"
        odds_home, odds_draw, odds_away = 3.0, 3.3, 2.5
        ou_line = odds_over = odds_under = None
    # el modelo ve al local mucho más fuerte que la casa
    v = _odds_and_value(Row, {"H": 0.50, "D": 0.25, "A": 0.25}, {}, "futbol", None)
    assert v["values"][0]["sel"] == "H" and v["values"][0]["ev"] > 0
    assert v["market_pick"] == "A"
    Row.odds_home = 9.0                       # cuota demasiado alta: se descarta
    assert "values" not in _odds_and_value(Row, {"H": 0.30, "D": 0.35, "A": 0.35}, {}, "futbol", None) or \
        all(x["sel"] != "H" for x in _odds_and_value(Row, {"H": 0.30, "D": 0.35, "A": 0.35}, {}, "futbol", None)["values"])


def test_bet_settlement():
    assert _bet_won("H", "H", 3, None) is True
    assert _bet_won("OVER", "H", 3, 2.5) is True
    assert _bet_won("UNDER", "H", 3, 2.5) is False
    assert _bet_won("OVER", "H", 3, 3.0) is None      # devuelta


# ---------- fallos corregidos ----------
def _ev(status_name="STATUS_FINAL", season_type=2, comp_type=None):
    comp = {"id": "1", "date": "2026-03-10T18:00Z",
            "status": {"type": {"completed": True, "state": "post", "name": status_name}},
            "competitors": [
                {"homeAway": "home", "score": "3", "team": {"displayName": "A"}},
                {"homeAway": "away", "score": "1", "team": {"displayName": "B"}}]}
    if comp_type:
        comp["type"] = {"abbreviation": comp_type}
    return {"id": "1", "season": {"type": season_type}, "competitions": [comp]}


def test_preseason_and_allstar_are_skipped():
    assert parse_team_event(_ev(season_type=1), "beisbol", "mlb") == []
    assert parse_team_event(_ev(comp_type="ALLSTAR"), "baloncesto", "nba") == []
    assert len(parse_team_event(_ev(), "baloncesto", "nba")) == 1


def test_extra_time_is_not_a_normal_final():
    [row] = parse_team_event(_ev("STATUS_FINAL_AET"), "futbol", "uefa.champions")
    assert row["status"] == "final_et" and row["home_score"] == 3


def test_season_gap_regresses_elo():
    rows = [{"id": str(i), "sport": "baloncesto", "league": "nba", "date": f"2026-01-{i + 1:02d}T00:00Z",
             "home": "X", "away": "Y", "home_score": 130, "away_score": 90, "status": "final"} for i in range(10)]
    rows.append({"id": "n", "sport": "baloncesto", "league": "nba", "date": "2026-10-20T00:00Z",
                 "home": "X", "away": "Y", "home_score": None, "away_score": None, "status": "scheduled"})
    feat, _ = build_features(pd.DataFrame(rows), "baloncesto")
    before = feat.loc[9, "elo_home"]
    assert 1500 < feat.loc[10, "elo_home"] < before + 30


# ---------- mejoras del modelo ----------
from predictor.models import poisson_1x2
from predictor.surface import surface


def test_surface_from_tournament_name():
    assert surface("Roland Garros") == "clay" and surface("Wimbledon") == "grass"
    assert surface("Australian Open") == "hard" and surface(None) == "hard"
    assert surface("Stuttgart", 4) == "clay" and surface("Stuttgart", 6) == "grass"


def test_poisson_1x2_sums_to_one_and_favours_stronger_side():
    p = poisson_1x2(np.array([2.0, 0.7]), np.array([0.7, 2.0]))
    assert np.allclose(p.sum(1), 1)
    assert p[0, 0] > p[0, 2] and p[1, 2] > p[1, 0]
