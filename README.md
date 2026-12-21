# Analizador Agéntico Multiagente de Discursos Presidenciales con Arquitectura RAG

Sistema avanzado de ingeniería y auditoría forense computacional desarrollado en Python utilizando **LangGraph** y **RAG (Generación Aumentada por Recuperación)** para la verificación automatizada de consistencia socioeconómica y cumplimiento de promesas en discursos presidenciales peruanos (2016 - 2026). El sistema contrasta de forma 100% automatizada las promesas cuantitativas del ejecutivo (Año N) contra la evidencia factual de los reportes oficiales del **MEF** y las memorias del **BCRP** (Año N+1).

> **Descargo de Responsabilidad Metodológica:** Esta plataforma opera como una herramienta algorítmica de auditoría documental. Un índice de opacidad o desviación elevado aísla discrepancias estadísticas entre las metas políticas del orador y la realidad fría de las partidas presupuestales de ejecución del Estado, eliminando cualquier sesgo u opinión humana.

---

## Arquitectura del Sistema

La infraestructura opera de forma asíncrona mediante un grafo de ejecución paralelo gestionado por LangGraph, garantizando un Atributo de Calidad de rendimiento óptimo (Real-Time Factor RTF ≤ 0.5):

┌─> Sentiment Agent ──┐
Ingestion -> Transcription ─> Linguistic Agent ─┤
├─> Promise Agent ────┼─> Factual Agent -> Judge -> Report
└─> Syntactic Agent ──┘

---

## Matriz de Agentes y Stack Tecnológico

| Agente (Nodo) | Responsabilidad / Tarea Forense Computacional | Stack Tecnológico |
| :--- | :--- | :--- |
| **Ingestion** | Validación del archivo multimedia y extracción de la pista de voz limpia en formato PCM mono a 16 kHz. | `ffmpeg` / `ffprobe` / `subprocess` |
| **Transcription** | Segmentación temporal del audio y conversión de voz a texto frase por frase con marcas de tiempo exactas. | `faster-whisper` (CTranslate2) / Subtítulos Locales |
| **Sentiment** | Medición de la polaridad continua segmento por segmento y cálculo de la volatilidad emocional del tono político. | `TextBlob` (Motor ligero de NLP) |
| **Linguistic** | Conteo de categorías semánticas (LIWC), densidad de pronombres en primera persona y sobre-afirmaciones de sinceridad. | Estructura LIWC nativa en Python |
| **Syntactic** | Análisis de la complejidad gramatical y cálculo del Índice de Niebla para evaluar la opacidad en la redacción del mensaje. | `spaCy` / Núcleo de Densidad Sintáctica |
| **Promise** | Aislamiento automatizado y estructuración en JSON de las micro-promesas, cifras, montos y ministerios implicados. | Reconocimiento de Patrones Gramaticales |
| **Factual** | Validación cruzada utilizando RAG para comparar el optimismo del discurso contra las metas macroeconómicas reales del año posterior. | Consultas vectoriales automatizadas |
| **Judge** | Arbitraje final del veredicto (`truth` o `deviation`) mediante un Random Forest clasificador u optimización heurística ponderada. | `scikit-learn` / `RandomForest` / `GroupKFold` |
| **Report** | Compilación de la bitácora del grafo y exportación de la base de datos `result.json` y del dashboard web interactivo `report.html`. | HTML5 / CSS3 variables adaptativas / SVG |

---

## Ejecución del Sistema (Comandos de Consola)

Asegúrate de tener activo tu entorno virtual (`.venv`) en la raíz del proyecto antes de ejecutar la aplicación:

### 1. Ejecutar el Análisis Forense Multiagente sobre un Discurso:
```bash
python main.py analyze videos/discurso.mp4 --output results --speaker "NombrePresidente"
```

### 1.b Ejecutar con la arquitectura Plan-and-Execute:
```bash
python main.py analyze videos/discurso.mp4 --arquitectura plan-and-execute --output results
```
El planner descompone el discurso en pasos de verificación, el executor los resuelve contra los benchmarks documentales y el replanner reformula los pasos sin evidencia. Las métricas del plan (pasos, cobertura, replanificaciones) quedan en `result.json` y en una sección del reporte HTML. Además emite las mismas secciones transversales que el pipeline y el supervisor —`sector_audit_cards` (cumplimiento actual y línea de tiempo por sector), contraste ChromaDB izquierda/derecha y `omitted_topics`—, de modo que el dashboard web y el reporte HTML muestran la información sectorial completa en cualquiera de las arquitecturas.

### 1.c Ejecutar con la arquitectura Multi-Agente Supervisor (Clean Architecture):
```bash
python main.py analyze "videos/Discurso Dina Boluarte 30 de enero de 2023.srt" --arquitectura supervisor --speaker "Dina Boluarte"
```
El Agente Supervisor dirige dinámicamente el grafo en topología en estrella (*Hub-and-Spoke*) bajo separación estricta de capas (`domain` → `application` → `adapters` → `infrastructure`), exportando `supervisor_metrics` y `supervisor_trace` en `result.json` y `report.html`.

### 1.c.b Anclar la evidencia al periodo del discurso (`--periodo`):
```bash
python main.py analyze "videos/discurso_2026.srt" --arquitectura supervisor --speaker "Keiko Fujimori" --periodo 2026
```
La recuperación RAG exige que el benchmark oficial se haya formulado en el año del discurso `N ± 1`; entre los compatibles prefiere el mismo gobierno, luego el año más cercano y finalmente la menor distancia vectorial. Si el corpus no cubre ese periodo, la tarjeta sectorial se marca `estado_actual: "Sin datos"` con `coherencia: "sin_benchmark"` y **no se reutiliza** evidencia de otro gobierno. En la interfaz web el año se deduce del propio origen —fecha de publicación del video de YouTube, año en el título del enlace, nombre del archivo, transcripción o gobierno del orador— y se muestra como una línea discreta bajo la sección de carga, con un ajuste manual opcional. El corpus vectorial actual cubre los gobiernos de 2016 a 2023; para auditar discursos posteriores hay que ingerir sus benchmarks con `ingest_chroma.py`.

### 1.d Ejecutar la Interfaz Web (Framework FastAPI + Jinja2 bajo Clean Architecture — sin Streamlit):
```bash
uvicorn api:app --reload --port 8000
```
Abre `http://localhost:8000` (o `http://localhost:8000/app`) en tu navegador. El servidor FastAPI sirve las plantillas Jinja2 (`templates/`), los activos estáticos (`static/`) y la API REST (`/api/videos`, `/api/upload`, `/api/analizar`, `/api/hitl/decision`, `/api/reporte-html`, `/api/health`) completamente desacoplados de Streamlit.

- **Flujo Human-in-the-Loop (HITL) real:** al seleccionar `Supervisor + Human-in-the-Loop (HITL)`, el análisis pausa en estado `PENDING` (`pre_report_approval`) antes de emitir el reporte oficial y habilita en la interfaz la aprobación o rechazo humano vía `POST /api/hitl/decision`.
- *(Compatibilidad heredada: `streamlit run app.py` sigue disponible únicamente por retrocompatibilidad de pruebas).*

### 1.e Pruebas y evaluación:
```bash
python -m pytest tests -v                        # suite completa
python -m pytest tests/test_api_y_calidad.py -v -s   # suite de 6 tipos con traza en fila
python -m pytest tests --cov=src --cov=api --cov=app --cov-branch --cov-report=term-missing
python scripts/evaluar_plan_and_execute.py       # métricas locales del plan
python scripts/evaluar_plan_and_execute.py --langsmith   # experimento en LangSmith (opcional)
```

### 2. Optimizar y Entrenar las Fronteras de Decisión del Clasificador (Machine Learning):
```bash
python main.py train datasets/etiquetas_factores.csv --model models/classifier.joblib
```

---

## Instalación e Infraestructura Local

Para desplegar el entorno de desarrollo modular en sus computadoras locales, ejecuten la siguiente secuencia en la terminal:

```powershell
# 1. Clonar el repositorio oficial e ingresar a la raíz
git clone <URL_DE_SU_REPOSITORIO>
cd Analisador-de-discursos

# 2. Inicializar y activar el entorno virtual aislado (Windows)
python -m venv .venv
.\.venv\Scripts\activate

# 3. Instalar el stack de dependencias analíticas y de procesamiento
pip install -r requirements.txt
```

> ⚠️ **Requisito del Sistema:** El agente de ingesta necesita **`ffmpeg`**. Si no está instalado en el `PATH` de Windows, el sistema utiliza automáticamente el binario incluido en el paquete `imageio-ffmpeg` del entorno virtual (`ffprobe` es opcional: sin él se leen los metadatos directamente desde `ffmpeg`).

> 🎙️ **Caché del modelo Whisper:** la primera transcripción descarga el modelo (~145 MB) en `.hf_cache/` dentro del proyecto (ignorada por Git). Si Windows bloquea `%USERPROFILE%\.cache` (error `[WinError 5] Acceso denegado`), el sistema elige esa carpeta local automáticamente. Si la transcripción falla del todo, el dictamen se marca como **no concluyente** en lugar de reportar un falso `truth`.

---

## Estructura de Datos y Resultados

Toda la ejecución agéntica genera de forma 100% automatizada una carpeta de resultados estructurada bajo la ruta `results/<nombre_del_video>/`:

*   **`report.html`**: Interfaz web estática e interactiva que despliega el dictamen consolidado, gráficos de líneas de tiempo SVG y la bitácora de ejecución del grafo.
*   **`result.json`**: Base de datos técnica que contiene la matriz completa de indicadores macroeconómicos y desvíos formateados para analistas.

---

## Modelamiento de Decisiones (Criterio Algorítmico)

El sistema procesa la información mediante dos canales paralelos independientes:

1.  **Modo Heurístico Documental (Por Defecto):** Evalúa el texto mediante 5 familias concurrentes (**Sentimiento, Densidad Lingüística, Opacidad Sintáctica, Extracción de Promesas y Auditoría Factual RAG**). Los pesos de análisis ponderan con un **30% de dominancia matemática al nodo `factual_rag`**, cruzando las cifras directamente con ChromaDB.
2.  **Mapeo de Umbrales del Dictamen:** El Índice de Opacidad final se normaliza en una escala estándar de 0 a 100:
    *   **Índice < 40.0** ➔ `truth` (Consistencia Factual demostrada por el RAG).
    *   **Índice > 65.0** ➔ `deviation` (Desviación Detectada / Discrepancia crítica con el MEF y BCRP).
    *   **40.0 ≤ Índice ≤ 65.0** ➔ `neutral` (Evaluación Inconclusa / Falta de datos oficiales en la base vectorial).
3.  **Regla de Reporte (una discrepancia por tema):** Si una misma promesa se repite en varios segmentos, el agente factual la cuenta **una sola vez** (en su primera mención) y marca el resto como `Reitera: <tema>`. Así la sección de discrepancias críticas no muestra nueve veces el mismo hallazgo.

---

## Entrenamiento y Optimización del Clasificador

El sistema permite entrenar un clasificador de Machine Learning para optimizar la toma de decisiones basada en datos históricos de consistencia. El archivo de matriz (`.csv`) debe contener datos estructurados bajo el estándar del proyecto:

```csv
video,speaker,label
videos/mensaje_01.mp4,Presidente_A,truth
videos/mensaje_02.mp4,Presidente_A,deviation
videos/mensaje_03.mp4,Presidente_B,truth
```

La validación cruzada se ejecuta mediante la estrategia **`GroupKFold` agrupada por orador (speaker)**. Esto previene el sobreajuste y garantiza que el modelo aprenda patrones reales de desviación factual en el discurso y no los rasgos particulares de una persona. El pipeline compara automáticamente algoritmos de **Regresión Logística** y **Random Forest**, exportando el modelo con mejor AUC hacia la ruta `models/classifier.joblib`.

---

## Estructura del Repositorio

El árbol de directorios del proyecto sigue una arquitectura limpia y modular en estricto orden de ingeniería de software:

```text
├── api.py                      # Framework Web FastAPI + Jinja2 + REST API (desacoplado de Streamlit)
├── templates/                  # Plantillas Jinja2 (base.html, index.html)
├── static/                     # Activos web estáticos (css/styles.css, js/app.js)
├── main.py                     # Interfaz de Línea de Comandos (CLI Portal)
├── app.py                      # Interfaz heredada Streamlit (compatibilidad de tests)
├── ingest_chroma.py            # Ingesta vectorial ChromaDB + YouTube RAG
└── src/                        # Código fuente del sistema unificado
    ├── domain/                 # Capa Dominio: Entidades, interfaces puras y periodos N ± 1
    ├── application/            # Capa Aplicación: Casos de uso y política del Supervisor/HITL
    ├── adapters/               # Capa Adaptadores: Gateways, workers y media_helpers.py
    ├── infrastructure/         # Capa Infraestructura: Grafo Hub-and-Spoke en LangGraph
    ├── arquitecturas/          # Fachadas de arquitecturas (supervisor, plan-and-execute)
    ├── orchestrator.py         # Orquestador unificado del flujo (LangGraph Core)
    ├── state.py                # Definición del esquema del estado compartido (TypedDict)
    ├── config.py               # Hiperparámetros del sistema y pesos del RAG
    ├── utilities.py            # Funciones auxiliares de cálculo y normalización
    ├── training.py             # Pipeline de entrenamiento y validación cruzada
    └── agentes/                # Nodos especializados del Grafo Multiagente
        ├── ingestion_agent.py      # Extracción de audio PCM con ffmpeg
        ├── transcription_agent.py  # Conversión de voz a texto con faster-whisper
        ├── sentiment_agent.py      # Análisis de trayectoria emocional (TextBlob)
        ├── linguistic_agent.py     # Análisis semántico y marcadores lingüísticos
        ├── syntactic_agent.py      # Medición de opacidad e Índice de Niebla
        ├── promise_agent.py        # Extracción y estructuración JSON de metas
        ├── factual_agent.py        # Validación cruzada contra la base de datos RAG + ChromaDB
        ├── judge_agent.py          # Árbitro de veredicto final e inferencia ML
        └── report_agent.py         # Generación del dashboard analítico interactivo HTML/JSON
```

---

## Calidad, pruebas y evidencia

Cada push o pull request ejecuta dos flujos en GitHub Actions:

* **CI Suite de Calidad (6 tipos de prueba)** (`ci_tests.yml`): ejecuta `tests/test_api_y_calidad.py` con traza línea por línea y publica el artefacto **`evidencia-calidad-suite-<run_id>`** con el log completo, el JUnit, la cobertura (XML/JSON) y `summary.json/md/csv`. El resumen también aparece en la pestaña *Summary* del run.
* **CI Auditoría Forense** (`ci_auditoria.yml`): ejecuta las pruebas completas y publica el artefacto **`evidencia-calidad-completa-<run_id>`** con el mismo esquema.

Los resultados medidos se versionan en [`reports/metrics/`](reports/metrics/README.md), con:

* [`reports/metrics/HISTORIAL.md`](reports/metrics/HISTORIAL.md): resultados E1–E10 y su veredicto.
* [`reports/metrics/negativos.md`](reports/metrics/negativos.md): resultados no cumplidos o inconclusos, documentados sin maquillar.
* `reports/metrics/2026-12-16/`: snapshots de rendimiento, experimentos E4–E6/E8/E9 y evaluación del clasificador E7.

Scripts reutilizables:

```bash
python scripts/resumen_calidad.py --junit reports/junit-calidad.xml --coverage reports/coverage/coverage.json --log reports/logs/calidad.log --output-dir reports/metrics/calidad
python scripts/benchmark_rendimiento.py --repeticiones 6
python scripts/ejecutar_experimentos.py
python scripts/evaluar_clasificador.py
```

El protocolo de cada experimento fija N y metas antes de correr; si no se cumple la meta no se reintenta indefinidamente: el resultado queda registrado como `NO CUMPLE` o `INCONCLUSO`. En particular, `src/training.py` ya no rellena métricas con valores de respaldo ni inventa vectores de características: si los datos no permiten validar, falla de forma explícita.

---

## Referencias

- Bond, C. F., y DePaulo, B. M. (2006). Accuracy of deception judgments. *Personality and Social Psychology Review, 10*(3), 214–234.
- DePaulo, B. M., et al. (2003). Cues to deception. *Psychological Bulletin, 129*(1), 74–118.
- Hauch, V., et al. (2015). Are computers effective lie detectors? A meta-analysis of linguistic cues to deception. *Personality and Social Psychology Review, 19*(4), 307–342.
- Newman, M. L., Pennebaker, J. W., Berry, D. S., y Richards, J. M. (2003). Lying words: Predicting deception from linguistic styles. *Personality and Social Psychology Bulletin, 29*(5), 665–675.
- Vrij, A. (2008). *Detecting lies and deceit: Pitfalls and opportunities* (2.ª ed.). Wiley.

## Licencias

* **Código fuente:** Distribuido bajo la licencia [MIT](LICENSE).
* **Datos y corpus procesados:** Distribuidos bajo la licencia [CC BY 4.0](LICENSE-DATA).
