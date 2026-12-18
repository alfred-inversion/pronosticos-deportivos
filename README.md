# Pronósticos deportivos ⚽🏀🎾⚾

App que recoge partidos de **fútbol, baloncesto (NBA), tenis (ATP/WTA) y béisbol (MLB)**,
entrena modelos predictivos y publica una web con:

- **Filtro por deporte** y por liga
- **Calendario** con los próximos partidos por fecha (pulsa un día para filtrarlo)
- **Buscador por equipo o jugador**
- Probabilidades de cada resultado (1X2 en fútbol), nivel de confianza y marcador esperado
- **Calculadora de valor**: metes la cuota de tu casa de apuestas y te dice si tiene valor esperado positivo y qué stake sugerido (¼ de Kelly)
- Pestaña de **resultados** con aciertos/fallos, **ranking Elo** y rendimiento del modelo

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
| Variables | `predictor/features.py` | Elo con ventaja local y margen, forma (últ. 5), descanso, medias de anotación. Solo usa información **anterior** a cada partido |
| Modelos | `predictor/models.py` | Regresión logística mezclada con Elo; Poisson para goles en fútbol; regresión lineal de diferencia/total en NBA y MLB |
| Evaluación | `predictor/models.py` → `backtest` | Entrena con el 80% más antiguo y mide con el 20% más reciente; compara con "solo Elo" y "siempre gana el local" |
| Historial real | `data/prediction_log.csv` | Guarda cada pronóstico **antes** del partido para medir el acierto real con el tiempo |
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

Otras opciones: `--full` (redescargar todo), `--sports futbol tenis`, `--days-ahead 30`, `--skip-fetch`.

## Publicarlo en GitHub

1. Sube este proyecto a un repositorio nuevo.
2. En el repositorio: **Settings → Pages → Build and deployment → Source: GitHub Actions**.
3. **Actions → Actualizar pronósticos → Run workflow** para la primera carga.
4. Desde entonces se actualiza solo cada día a las 05:17 UTC. La URL aparece en Settings → Pages.

## Añadir ligas

En `predictor/config.py`, añade el código de ESPN de la liga, por ejemplo
`"por.1": "Liga Portugal"`, `"mex.1": "Liga MX"`, `"esp.2": "LaLiga Hypermotion"`,
`"uefa.europa": "Europa League"`.

## Ideas para mejorar el modelo

- **Cuotas históricas** (p. ej. football-data.co.uk para fútbol) para medir el ROI real y usar la cuota de cierre como variable: es la mejora más importante para apostar.
- Superficie en tenis (Elo por tierra/hierba/dura).
- Lesiones y alineaciones, lanzadores abridores en MLB, back-to-backs en NBA.
- Modelos de gradient boosting (LightGBM) cuando haya varias temporadas de datos.

## Aviso

Ningún modelo garantiza ganar apuestas: las casas tienen margen y modelos muy buenos, y a
largo plazo la mayoría de apostantes pierde. Úsalo como herramienta de análisis y apuesta
solo lo que puedas permitirte perder. Ayuda: [jugarbien.es](https://www.jugarbien.es).

La API de ESPN no es oficial: si cambia, hay que ajustar `predictor/fetch.py`.
Respeta sus condiciones de uso; el workflow hace pocas peticiones al día.
