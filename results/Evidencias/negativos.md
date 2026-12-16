# Resultados no cumplidos o inconclusos

Regla aplicada: cada experimento tiene N y meta fijados antes de correr. Si agotado N no se
cumple, se publica el resultado real con veredicto `NO CUMPLE` o `INCONCLUSO`. No se repitió
el experimento para forzar un resultado favorable ni se cambiaron las metas a posteriori.

## E5 · Paridad Supervisor vs Plan-and-Execute — NO CUMPLE

- **Criterio:** 3/3 discursos con el mismo dictamen, índice de opacidad, tarjetas sectoriales,
  omisiones y evidencia de prensa.
- **Resultado:** 1/3 discursos cumple todo.

| Discurso | Supervisor (label / índice) | Plan-and-Execute (label / índice) | Diferencias |
| --- | --- | --- | --- |
| `discurso_prueba.srt` | neutral / 45.3 | neutral / 45.3 | Ninguna |
| `Discurso Dina Boluarte 30 de enero de 2023.srt` | neutral / 51.8 | neutral / 54.1 | Opacidad |
| `Francisco Sagasti juró como presidente...srt` | truth / 20.5 | truth / 23.7 | Opacidad y tarjetas sectoriales |

- **Lectura:** el dictamen coincide en los 3 discursos; la diferencia está en el valor continuo
  del índice de opacidad (2/3) y, en Sagasti, en las tarjetas sectoriales. La paridad no se
  declaró cumplida: queda como deuda técnica a resolver unificando cómo cada arquitectura
  federa la evidencia y los pesos del juez.
- **Evidencia:** `experimentos.json` (bloque E5), `experimentos.md`.

## E7 · Clasificador ML — INCONCLUSO

- **Criterio:** Accuracy ≥ 70 %, F1 ≥ 0.65 y AUC ≥ 0.70 con validación agrupada por orador
  (GroupKFold), evaluando Regresión Logística y Random Forest.
- **Motivos para no evaluar:**
  - `datasets/etiquetas_factores.csv` tiene **4 filas** y **2 oradores**, y las cuatro filas
    apuntan al mismo `videos/discurso.mp4`, que **no existe** en el repositorio.
  - Las filas del mismo video y orador tienen etiquetas contradictorias (`truth` y
    `deviation`), por lo que no hay una etiqueta global única que aprender.
  - `datasets/anotacion_independiente.csv` tiene **6 filas / 3 discursos / 3 oradores**, pero
    la etiqueta es **por sector/segmento**, no por discurso; no es la salida que el clasificador
    de `src/training.py` predice.
  - Con 4 filas el tamaño muestral no permite sostener Accuracy/F1/AUC concluyentes.
- **Resultado:** las métricas quedan en **null** y los dos modelos en estado **NO EVALUABLE**.
  No se ejecutó GroupKFold sobre datos inválidos ni se rellenaron valores.
- **Cambio de código asociado:** `src/training.py` ya no inventa un vector de características
  cuando falta video/caché, no fuerza etiquetas sintéticas y no usa métricas de respaldo
  (antes 0.750/0.800/0.780). Si la validación falla, registra el error y, si ningún candidato es
  evaluable, lanza `RuntimeError`. `src/agentes/judge_agent.py` degrada a modo heurístico sin
  romper el pipeline.
- **Evidencia:** `clasificador.json`, `clasificador.md`.

## E10 · Instalación limpia — salvedad documentada

- Python 3.12.16 (scikit-learn 1.7.2): **104 passed**.
- Python 3.11.18 (scikit-learn 1.9.1, entorno nuevo creado con `uv`): **103 passed, 1 skipped**.
  - La omisión es `CB-04` (`_load_trained_classifier_model`): el `models/classifier.joblib`
    versionado no declara `sklearn_version`; los avisos de versión de scikit-learn 1.9.1 hacen
    que exija
    reentrenar y el dataset etiquetado no tiene vectores verificables, por lo que el juez
    devuelve `None` y usa el modo heurístico. No es un fallo de la suite; se documenta como
    limitación del artefacto del clasificador.
  - Se recomienda reentrenar el clasificador con un dataset válido (videos presentes y
    etiquetas coherentes por orador) antes de reportar métricas de Accuracy/F1/AUC.
