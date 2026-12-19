# Pronósticos deportivos ⚽🏀🎾⚾

App que recoge partidos de **fútbol** (LaLiga, LaLiga Hypermotion, Premier, Serie A, Bundesliga,
Ligue 1, Eredivisie, Liga Portugal, Liga MX, Champions y Europa League), **baloncesto (NBA),
tenis (ATP/WTA) y béisbol (MLB)**,
entrena modelos predictivos y publica una web con:

- **Filtro por deporte** y por liga
- **Calendario** con los próximos partidos por fecha (pulsa un día para filtrarlo)
- **Buscador por equipo o jugador** (o pulsa el nombre de un equipo para ver todos sus partidos)
- **Cuotas automáticas** (DraftKings vía ESPN) en cada partido: 1X2 y más/menos
- **Pestaña "Apuestas de valor"**: partidos donde la probabilidad estimada supera a la de la cuota, ordenados por valor y con stake sugerido
- Probabilidades de cada resultado (1X2 en fútbol), nivel de confianza y marcador esperado
- **Calculadora de valor**: metes la cuota de tu casa de apuestas y te dice si tiene valor esperado positivo y qué stake sugerido (¼ de Kelly)
- Pestaña de **resultados** con aciertos/fallos y **rentabilidad real** (ROI) de las apuestas de valor, comparando también con el favorito de la casa
- **Ranking Elo** y rendimiento del modelo

![Captura](docs/captura.png)

Todo funciona gratis en GitHub: un workflow diario descarga los datos, reentrena los
modelos y publica la web en GitHub Pages.

## Cómo funciona

```
ESPN (API pública) ──► data/matches.csv ──► variables ──► modelos ──► site/data/*.json ──► web
                                          (Elo, forma,   (logística + Elo,
                                           descanso,      Poisson para goles,
                                           ataque/def.)   regresión de puntos)
```

| Paso | Archivo | Qué hace |
|---|---|---|
| Datos | `predictor/fetch.py` | Descarga calendario y resultados de ESPN (sin clave) |
| Variables | `predictor/features.py` | Elo (ventaja local, margen, ascensos, vuelta a la media entre temporadas), forma general y en casa/fuera, tendencia del Elo, enfrentamientos directos, descanso, medias de anotación. En tenis, Elo por superficie (`predictor/surface.py`) y partidos a 5 sets. Solo usa información **anterior** a cada partido |
| Ajuste Elo | `predictor/tune.py` | `python -m predictor --tune` busca K, ventaja local y margen óptimos por deporte (se guardan en `data/elo_params.json`) |
| Modelos | `predictor/models.py` | Se comparan Elo, regresión logística, gradient boosting y Poisson (fútbol); por defecto logística 50% + Elo 50%, salvo que otro sea claramente mejor en validación |
| Evaluación | `predictor/models.py` → `backtest` | Walk-forward en 3 cortes: cada bloque reciente se predice entrenando solo con lo anterior; compara con "solo Elo" y "siempre gana el local" |
| Valor | `predictor/pipeline.py` → `_odds_and_value` | Compara con las cuotas. La probabilidad usada es 50% modelo + 50% casa sin margen, y se exige valor ≥ 3%, modelo ≥ 20% y cuota ≤ 5 (ajustable en `config.py`) |
| Historial real | `data/prediction_log.csv` | Guarda pronóstico, cuotas y apuesta de valor **antes** de cada partido para medir acierto y ROI reales |
| Web | `site/` | HTML + JS sin dependencias |

## Probarlo en tu ordenador

```bash
pip install -r requirements.txt
```

```bash
python -m predictor --demo        # datos inventados, no necesita internet
```

```bash
python -m predictor               # datos reales (la 1ª vez descarga ~400 días; tarda unos minutos)
```

```bash
cd site && python -m http.server 8000
```

Abre http://localhost:8000.

Otras opciones: `--full` (redescargar todo), `--history 1100` (ampliar el histórico hasta 1100 días atrás),
`--rebuild nba mlb` (borrar y redescargar ligas), `--tune` (reajustar el Elo), `--sports futbol tenis`,
`--days-ahead 30`, `--skip-fetch`.

## Publicarlo en GitHub

1. Sube este proyecto a un repositorio nuevo.
2. En el repositorio: **Settings → Pages → Build and deployment → Source: GitHub Actions**.
3. **Actions → Actualizar pronósticos → Run workflow** para la primera carga.
4. Desde entonces se actualiza solo dos veces al día (05:17 y 15:17 UTC). La URL aparece en Settings → Pages.

## Añadir ligas

En `predictor/config.py`, añade el código de ESPN de la liga, por ejemplo
`"bel.1": "Pro League"`, `"tur.1": "Süper Lig"`, `"arg.1": "Liga Profesional"`.
En la siguiente actualización se descarga automáticamente su histórico.

## Ideas para mejorar el modelo

- Cuando haya meses de cuotas guardadas en `data/matches.csv`, usarlas como variable del modelo.
- Lesiones y alineaciones, lanzadores abridores en MLB, back-to-backs en NBA.
- Modelos de gradient boosting (LightGBM) cuando haya varias temporadas de datos.

## Aviso

Ningún modelo garantiza ganar apuestas: las casas tienen margen y modelos muy buenos, y a
largo plazo la mayoría de apostantes pierde. Úsalo como herramienta de análisis y apuesta
solo lo que puedas permitirte perder. Ayuda: [jugarbien.es](https://www.jugarbien.es).

La API de ESPN no es oficial: si cambia, hay que ajustar `predictor/fetch.py`.
Respeta sus condiciones de uso; el workflow hace pocas peticiones al día.
