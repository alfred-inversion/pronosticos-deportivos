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
