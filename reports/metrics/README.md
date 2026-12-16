# Evidencia de calidad

Esta carpeta guarda los snapshots versionados de las métricas del proyecto. Los logs crudos
y artefactos de cada ejecución se publican además en GitHub Actions.

## Dónde está cada evidencia

| Evidencia | Ubicación | Vigencia |
| --- | --- | --- |
| Log completo, JUnit, cobertura y `summary.*` del run | Artefactos `evidencia-calidad-suite-<run_id>` y `evidencia-calidad-completa-<run_id>` de cada run de Actions | 90 días |
| Resumen legible del run | Pestaña *Summary* del run (`$GITHUB_STEP_SUMMARY`) | Igual que el run |
| Snapshot de métricas locales | `reports/metrics/<fecha>/` (este repositorio) | Permanente |
| Historial de resultados | [`HISTORIAL.md`](HISTORIAL.md) | Permanente |
| Resultados no cumplidos / inconclusos | [`negativos.md`](negativos.md) | Permanente |

## Scripts

- `scripts/resumen_calidad.py`: agrega JUnit + cobertura + logs + rendimiento en
  `summary.json`, `summary.md` y `summary.csv`.
- `scripts/benchmark_rendimiento.py`: E3 (3 discursos × 6 repeticiones, RTF y memoria).
- `scripts/ejecutar_experimentos.py`: E4 determinismo, E5 paridad, E6 anclaje temporal,
  E8 robustez y E9 concurrencia.
- `scripts/evaluar_clasificador.py`: E7, evaluación honesta del clasificador.

## Regenerar localmente

```bash
python -m pytest tests --cov=src --cov=api --cov=app --cov-branch \
  --cov-report=json:reports/coverage/coverage.json \
  --cov-report=xml:reports/coverage/coverage.xml \
  --junitxml=reports/junit-completa.xml

python scripts/resumen_calidad.py \
  --label "suite completa" \
  --junit reports/junit-completa.xml \
  --coverage reports/coverage/coverage.json \
  --log reports/logs/suite-completa.log \
  --output-dir reports/metrics/calidad

python scripts/benchmark_rendimiento.py --repeticiones 6
python scripts/ejecutar_experimentos.py
python scripts/evaluar_clasificador.py
```

Los snapshots guardan, además de los números, el commit, la rama, la versión de Python y el
sistema operativo desde el que se generaron, de modo que cualquier resultado puede rastrearse.

## Regla de lectura

- `CUMPLE`: se alcanzó la meta pre-registrada tras N corridas.
- `NO CUMPLE`: no se alcanzó tras N corridas; se conserva el resultado real.
- `INCONCLUSO`: los datos no permiten evaluar sin fabricar mediciones.

No se repitió ningún experimento más allá de su N para "buscar" un resultado favorable.
