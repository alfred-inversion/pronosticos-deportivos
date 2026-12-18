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
            "uefa.europa": "Europa League",
            "esp.2": "LaLiga Hypermotion",
            "ned.1": "Eredivisie",
            "por.1": "Liga Portugal",
            "mex.1": "Liga MX",
        },
        # Parámetros Elo: K, ventaja de local (puntos Elo)
        "elo": {"k": 20, "home_adv": 65},
    },
    "baloncesto": {
        "label": "Baloncesto",
        "espn_sport": "basketball",
        "has_draw": False,
        "leagues": {"nba": "NBA"},
        "elo": {"k": 20, "home_adv": 70},
    },
    "tenis": {
        "label": "Tenis",
        "espn_sport": "tennis",
        "has_draw": False,
        "leagues": {"atp": "ATP", "wta": "WTA"},
        "elo": {"k": 32, "home_adv": 0},
    },
    "beisbol": {
        "label": "Béisbol",
        "espn_sport": "baseball",
        "has_draw": False,
        "leagues": {"mlb": "MLB"},
        "elo": {"k": 8, "home_adv": 25},
    },
}

# Nivel de cada liga doméstica (1 = primera). Al cambiar de nivel se ajusta el Elo:
# el de un ascendido baja y el de un descendido sube. Las copas europeas no cuentan.
LEAGUE_LEVEL = {"esp.2": 2}
PROMOTION_ELO_SHIFT = 120

MATCH_COLUMNS = [
    "id", "sport", "league", "date", "home", "away",
    "home_score", "away_score", "status",
    # cuotas decimales antes del partido (DraftKings vía ESPN; vacías si no hay)
    "odds_home", "odds_draw", "odds_away", "ou_line", "odds_over", "odds_under",
    # tenis: nombre del torneo (para deducir la superficie) y sets necesarios
    "event", "best_of",
]
ODDS_COLUMNS = MATCH_COLUMNS[9:15]

# Apuesta de valor: valor esperado mínimo y probabilidad mínima del modelo
# (las cuotas muy altas son donde el modelo más se equivoca)
VALUE_MIN_EV = 0.03
VALUE_MIN_PROB = 0.20
VALUE_MAX_ODDS = 5.0
# Peso del mercado al estimar la probabilidad para buscar valor: el mercado
# suele ser muy preciso, así que solo nos fiamos a medias del modelo.
VALUE_MARKET_WEIGHT = 0.5

# "final_et": fútbol decidido en prórroga/penaltis. Cuenta para el Elo, pero no
# para entrenar el 1X2 ni para liquidar apuestas (no sabemos el resultado a 90').
FINAL_STATES = ("final", "final_et")

# Entre temporadas el Elo se acerca a la media (los equipos cambian)
SEASON_GAP_DAYS = 60
SEASON_REGRESSION = 0.25

# Mínimo de partidos terminados para entrenar un modelo estadístico;
# por debajo se usa solo el Elo.
MIN_TRAIN_MATCHES = 300
