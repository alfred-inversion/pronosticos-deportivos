"""Uso:
    python -m predictor               # descarga incremental + predicciones
    python -m predictor --full        # vuelve a descargar todo el histórico
    python -m predictor --demo        # datos sintéticos, sin internet
    python -m predictor --sports futbol tenis
"""
import argparse
import json

from .config import SPORTS
from .pipeline import run


def main() -> None:
    ap = argparse.ArgumentParser(description="Pronósticos deportivos")
    ap.add_argument("--demo", action="store_true", help="usar datos de demostración")
    ap.add_argument("--full", action="store_true", help="descargar todo el histórico de nuevo")
    ap.add_argument("--skip-fetch", action="store_true", help="no descargar, usar data/matches.csv")
    ap.add_argument("--days-back", type=int, default=400)
    ap.add_argument("--days-ahead", type=int, default=21)
    ap.add_argument("--sports", nargs="*", choices=list(SPORTS))
    ap.add_argument("--history", type=int, metavar="DIAS",
                    help="ampliar el histórico guardado hasta DIAS días atrás (p. ej. 1100)")
    ap.add_argument("--rebuild", nargs="*", metavar="LIGA",
                    help="borrar estas ligas (p. ej. nba mlb) y volver a descargar su histórico")
    ap.add_argument("--tune", action="store_true",
                    help="ajustar los parámetros Elo con los datos guardados (tarda unos minutos)")
    a = ap.parse_args()
    if a.tune:
        from .pipeline import load_matches
        from .tune import tune
        tune(load_matches(), a.sports)
    meta = run(demo=a.demo, days_back=a.days_back, days_ahead=a.days_ahead,
               full=a.full, skip_fetch=a.skip_fetch, sports=a.sports,
               rebuild=a.rebuild, history=a.history)
    for sport, m in meta["metrics"].items():
        if m.get("n_test"):
            print(f"{SPORTS[sport]['label']:<11} acierto modelo {m['model']['accuracy']:.1%} | "
                  f"solo Elo {m['elo_only']['accuracy']:.1%} | siempre local {m['always_home_accuracy']:.1%} "
                  f"({m['n_test']} partidos de prueba)")


if __name__ == "__main__":
    main()
