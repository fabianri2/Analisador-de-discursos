# Matriz de Pruebas y Validación Computacional

## 1. Resumen Ejecutivo
* **Sistema:** Analizador Multi-Agente de Discursos Presidenciales (LangGraph + RAG Sectorial)
* **Fecha de Ejecución:** 2026-12-20
* **Suite Automatizada (`pytest`):** **112 pruebas totales** en la rama `feature/integracion-ui-supervisor` (104 base + 3 de Humo/Carga en `tests/test_humo_y_carga.py` + 1 de pausa real HITL `PENDING` en `tests/test_supervisor.py` + 4 de Framework Web FastAPI + Jinja2 sin Streamlit en `tests/test_web_framework.py`).
* **Concordancia Humana Independiente (Cohen's Kappa):** **κ = 1.0000** (Umbral exigido: > 0.85)
* **Tasa de Error:** **0.00%** (Banda máxima permitida: <= 15.0%)
* **Dictamen Final:** **APROBADO**

---

## 2. Desglose de la Suite Automatizada (112 Pruebas)

| Categoría | Alcance Validado | Casos Ejecutados | Estado |
| :--- | :--- | :---: | :---: |
| **Agentes Individuales** | Ingesta SRT/VTT, extracción de promesas, métricas LIWC, opacidad sintáctica (Niebla) y sentimiento | 45 | PASS |
| **Auditoría Factual RAG** | Detección sectorial (8 sectores), recuperación en ChromaDB (MEF, BCRP, JNE), anclaje temporal `N ± 1` y deduplicación | 22 | PASS |
| **Funcionales, API, HITL y Caja Negra** | Orquestación Supervisor + HITL (`PENDING`/`APPROVED`), `POST /api/analizar`, E2E y reportes HTML/JSON | 21 | PASS |
| **Determinismo, Robustez y Calidad** | Determinismo en 6 corridas, entradas malformadas, evaluación de clasificador (`CB-04`) y agregador de métricas | 17 | PASS |
| **Humo, Carga y Framework Web** | `tests/test_humo_y_carga.py` (API smoke + carga < 1 GB RAM) y `tests/test_web_framework.py` (FastAPI + Jinja2 sin Streamlit) | 7 | PASS |
| **Total General** | **Cobertura completa del pipeline multi-agente y framework web** | **112** | **100% PASS** |

---

## 3. Validación de Concordancia (Cohen's Kappa — 5 Presidentes)

Evaluación sobre corpus independiente verificado con fuentes oficiales (BCRP, MEF, INEI, JNE, ONPE, MINSA, MIDAGRI, Contraloría):

| ID | Orador | Año | Sector | Etiqueta Humana | Predicción Sistema | Índice Opacidad (IOF) | Resultado |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `AP-01` | Dina Boluarte | 2023 | Reforma Constitucional | `deviation` | `deviation` | 73.8 | OK |
| `AP-02` | Dina Boluarte | 2023 | Seguridad | `deviation` | `deviation` | 62.8 | OK |
| `AP-03` | Francisco Sagasti | 2020 | Reforma Constitucional | `truth` | `truth` | 30.3 | OK |
| `AP-04` | Francisco Sagasti | 2020 | Salud | `truth` | `truth` | 23.2 | OK |
| `AP-05` | Martín Vizcarra | 2019 | Reforma Constitucional | `truth` | `truth` | 25.0 | OK |
| `AP-06` | Martín Vizcarra | 2019 | Economía | `deviation` | `deviation` | 40.9 | OK |
| `AP-07` | Pedro Pablo Kuczynski | 2016 | Agua y Saneamiento | `truth` | `truth` | < 40.0 | OK |
| `AP-08` | Pedro Pablo Kuczynski | 2016 | Economía | `deviation` | `deviation` | >= 40.0 | OK |
| `AP-09` | Pedro Castillo | 2021 | Salud | `truth` | `truth` | < 40.0 | OK |
| `AP-10` | Pedro Castillo | 2021 | Agricultura | `deviation` | `deviation` | >= 40.0 | OK |

* **Matriz de Confusión (`['truth', 'neutral', 'deviation']`):** `[[5, 0, 0], [0, 0, 0], [0, 0, 5]]`
* **Concordancia Observada:** 100.00% (10/10)

---

## 4. Trazabilidad de Evidencias en el Repositorio
* **Log de Suite Completa (103 tests):** `results/verificacion_computacional/pytest_suite_103.log`
* **Log y Métricas de Concordancia Kappa:** `results/verificacion_computacional/kappa_concordancia.log` y `results/verificacion_computacional/metricas_kappa_error.json`
* **Historial de Experimentos (`E1`–`E10`):** `reports/metrics/HISTORIAL.md`
