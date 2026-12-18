"""Superficie de un torneo de tenis a partir de su nombre (ESPN no la da)."""
from __future__ import annotations

CLAY = ["roland garros", "french open", "madrid", "rome", "italian", "internazionali", "monte",
        "barcelona", "hamburg", "gstaad", "kitzb", "umag", "bastad", "båstad", "estoril", "munich",
        "geneva", "lyon", "houston", "buenos aires", "rio", "santiago", "marrakech", "bucharest",
        "charleston", "bogota", "bogotá", "rabat", "strasbourg", "palermo", "prague", "iasi",
        "parma", "lausanne", "budapest", "cordoba", "córdoba", "portoroz", "rouen", "oeiras",
        "cagliari", "aix", "bordeaux", "heilbronn", "sardegna", "belgrade", "serbia", "parma"]
GRASS = ["wimbledon", "queen", "halle", "hertogenbosch", "libema", "eastbourne", "mallorca",
         "bad homburg", "nottingham", "birmingham", "berlin", "ilkley", "surbiton"]


def surface(event: str | None, month: int | None = None) -> str:
    name = event.lower() if isinstance(event, str) else ""
    if "stuttgart" in name:              # WTA en abril (tierra), ATP en junio (hierba)
        return "grass" if month == 6 else "clay"
    if any(k in name for k in GRASS):
        return "grass"
    if any(k in name for k in CLAY):
        return "clay"
    return "hard"
