"""Deportes y ligas que analiza la app.

Para añadir una liga basta con añadir su código de ESPN aquí
(por ejemplo "por.1" para la Liga Portugal o "mex.1" para la Liga MX).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SITE_DATA_DIR = ROOT / "site" / "data"
MATCHES_CSV = DATA_DIR / "matches.csv"
PREDICTION_LOG_CSV = DATA_DIR / "prediction_log.csv"

ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports"

SPORTS = {
    "futbol": {
        "label": "Fútbol",
        "espn_sport": "soccer",
        "has_draw": True,
        "leagues": {
            "esp.1": "LaLiga",
            "eng.1": "Premier League",
            "ita.1": "Serie A",
            "ger.1": "Bundesliga",
            "fra.1": "Ligue 1",
            "uefa.champions": "Champions League",
        },
        # Parámetros Elo: K, ventaja de local (puntos Elo)
        "elo": {"k": 20, "home_adv": 65},
        "fetch_chunk_days": 7,
    },
    "baloncesto": {
        "label": "Baloncesto",
        "espn_sport": "basketball",
        "has_draw": False,
        "leagues": {"nba": "NBA"},
        "elo": {"k": 20, "home_adv": 70},
        "fetch_chunk_days": 3,
    },
    "tenis": {
        "label": "Tenis",
        "espn_sport": "tennis",
        "has_draw": False,
        "leagues": {"atp": "ATP", "wta": "WTA"},
        "elo": {"k": 32, "home_adv": 0},
        "fetch_chunk_days": 3,
    },
    "beisbol": {
        "label": "Béisbol",
        "espn_sport": "baseball",
        "has_draw": False,
        "leagues": {"mlb": "MLB"},
        "elo": {"k": 8, "home_adv": 25},
        "fetch_chunk_days": 3,
    },
}

MATCH_COLUMNS = [
    "id", "sport", "league", "date", "home", "away",
    "home_score", "away_score", "status",
]

# Mínimo de partidos terminados para entrenar un modelo estadístico;
# por debajo se usa solo el Elo.
MIN_TRAIN_MATCHES = 300
