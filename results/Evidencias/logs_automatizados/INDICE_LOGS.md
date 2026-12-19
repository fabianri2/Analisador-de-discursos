# Logs de pruebas automatizadas

Los archivos de esta carpeta provienen del repositorio `https://github.com/fabianri2/Analisador-de-discursos` (rama `main`, merge del PR #9, commit `9d8d153`) y de la ejecución de verificación local del 19/12/2026.

## Copias en UTF-8

Los logs originales del repositorio están codificados en UTF-16 LE (los archivos de `repositorio/` se conservan tal cual). Para lectura directa se generaron copias equivalentes en UTF-8:

- `suite_completa_104_pytest_utf8.log`
- `suite_detalle_103_pytest_utf8.log`
- `suite_historica_88_pytest_utf8.log`

## Archivos principales

- `repositorio/suite_completa_pytest.log`: log de la suite completa de 104 pruebas ejecutada el 16/12/2026 con Python 3.12.16 en Windows 11. Resultado: `104 passed in 28.65s`. Incluye la tabla de cobertura por archivo.
- `repositorio/suite_completa/junit_full.xml`: reporte JUnit de la misma corrida (104 casos, 0 fallos, 0 errores, 0 omitidos, 28.526 s).
- `repositorio/suite_completa/summary.md`, `summary.json`, `summary.csv`: resumen agregado de la suite completa por tipo de prueba, cobertura y entorno (commit `408146f`, rama `quality/evidencia-ci`).
- `repositorio/suite_completa/cobertura.json`: porcentajes de cobertura de líneas (69.63 %) y ramas (59.12 %).
- `repositorio/verificacion_computacional/pytest_suite_103.log`: log con el nombre y resultado de cada prueba (103 aprobadas, 1 omitida por el clasificador versionado, 3 advertencias, 27.62 s, Python 3.9.7).
- `repositorio/verificacion_computacional/pytest_suite_88.log`: log histórico de una versión previa de la suite (88 aprobadas, 23.67 s).
- `repositorio/HISTORIAL.md` y `repositorio/negativos.md`: historial de experimentos de calidad (E1–E10) y resultados no cumplidos/inconclusos.
- `repositorio/smoke_api.txt`: prueba de humo de la API (3/3 comprobaciones OK).
- `ejecucion_local_2026-12-19.log`: ejecución local de verificación realizada el 19/12/2026 con Python 3.11.9 en un entorno virtual limpio (`pytest -v -s`). Resultado: `103 passed, 1 skipped in 21.34s`; la omitida es `test_cb_04_carga_del_clasificador_ml` por el clasificador versionado. Incluye la traza completa de los agentes y el detalle de cada prueba.
- `junit_local_2026-12-19.xml`: reporte JUnit de la ejecución local (104 casos, 103 aprobados, 1 omitido, 0 fallos, 0 errores, 21.371 s).

## Nota sobre la diferencia 104/103

La suite completa versionada se ejecutó con Python 3.12.16 y scikit-learn 1.7.2 (104 aprobadas). En Python 3.11.9/3.11.18 el artefacto `models/classifier.joblib` no es recargable con los datos disponibles y `CB-04` se omite de forma justificada; por eso quedan 103 aprobadas y 1 omitida. No es un fallo de la suite.

## Ejecuciones en GitHub Actions

- CI Auditoría Forense (suite completa): run `49864922257` — éxito — https://github.com/fabianri2/Analisador-de-discursos/actions/runs/49864922257
- CI Suite de Calidad (6 tipos de prueba): run `49864922229` — éxito — https://github.com/fabianri2/Analisador-de-discursos/actions/runs/49864922229
- Artefactos publicados por esos runs: `evidencia-calidad-completa-49864922257` y `evidencia-calidad-suite-49864922229` (los artefactos de Actions requieren sesión de GitHub para descargarse; los logs principales están versionados en `results/Evidencias/` del repositorio).
