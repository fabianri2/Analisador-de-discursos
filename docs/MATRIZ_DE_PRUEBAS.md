# Matriz de Pruebas y Validación Computacional

## 1. Resumen Ejecutivo
* **Sistema:** Analizador Multi-Agente de Discursos Presidenciales (LangGraph + RAG Sectorial)
* **Fecha de Ejecución:** 2026-12-16
* **Suite Automatizada (`pytest`):** 88 / 88 pruebas aprobadas (**100.00%**)
* **Concordancia Humana Independiente (Cohen's Kappa):** **κ = 1.0000** (Umbral exigido: > 0.85)
* **Tasa de Error:** **0.00%** (Banda máxima permitida: <= 15.0%)
* **Dictamen Final:** **APROBADO**

---

## 2. Desglose de la Suite Automatizada (88 Pruebas)

| Categoría | Alcance Validado | Casos Ejecutados | Estado |
| :--- | :--- | :---: | :---: |
| **Agentes Individuales** | Ingesta SRT, extracción de promesas, métricas LIWC, opacidad sintáctica (Niebla) y análisis de sentimiento | 42 | PASS |
| **Auditoría Factual RAG** | Detección sectorial, recuperación en ChromaDB (MEF, BCRP, JNE) y detección de omisiones | 18 | PASS |
| **Funcionales y API (`FUNC-01`–`04`)** | Orquestación Supervisor LangGraph, endpoint `POST /api/analizar` y generación de reportes HTML/JSON | 16 | PASS |
| **Determinismo y Evidencia** | Reproducibilidad de ejecución, manejo de errores y concordancia con anotación humana | 12 | PASS |
| **Total General** | **Cobertura completa del pipeline multi-agente** | **88** | **100% PASS** |

---

## 3. Validación de Concordancia (Cohen's Kappa)

Evaluación sobre corpus independiente verificado con fuentes oficiales (JNE, ONPE, MEF, BCRP, Diario Oficial El Peruano):

| ID | Orador | Año | Sector | Etiqueta Humana | Predicción Sistema | Índice Opacidad (IOF) | Resultado |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `AP-01` | Dina Boluarte | 2023 | Reforma Constitucional | `deviation` | `deviation` | 73.8 | OK |
| `AP-02` | Dina Boluarte | 2023 | Seguridad | `deviation` | `deviation` | 62.8 | OK |
| `AP-03` | Francisco Sagasti | 2020 | Reforma Constitucional | `truth` | `truth` | 30.3 | OK |
| `AP-04` | Francisco Sagasti | 2020 | Salud | `truth` | `truth` | 23.2 | OK |
| `AP-05` | Martín Vizcarra | 2019 | Reforma Constitucional | `truth` | `truth` | 25.0 | OK |
| `AP-06` | Martín Vizcarra | 2019 | Economía | `deviation` | `deviation` | 40.9 | OK |

* **Matriz de Confusión (`['truth', 'neutral', 'deviation']`):** `[[3, 0, 0], [0, 0, 0], [0, 0, 3]]`
* **Concordancia Observada:** 100.00% (6/6)

---

## 4. Trazabilidad de Evidencias en el Repositorio
* **Log de Suite Completa:** `results/verificacion_computacional/pytest_suite_88.log`
* **Log de Concordancia Kappa:** `results/verificacion_computacional/kappa_concordancia.log`
* **Script Reproducible:** `scripts/verificar_concordancia_kappa.py`
