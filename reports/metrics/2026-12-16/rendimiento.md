# E3 · Rendimiento del pipeline completo

- Generado: 2026-12-16T15:17:27+00:00
- Commit: `abe0a2e1b4387454ac87880095a02da78f64a780` · Rama: `quality/evidencia-ci`
- Arquitectura: `supervisor` · Repeticiones por discurso: 6
- Entorno: Python 3.12.16 · Windows

| Discurso | Corridas OK | Mediana tiempo (s) | Mediana RTF | p95 RTF | Memoria pico (MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| discurso_prueba.srt | 6/6 | 1.808 | 0.0251 | 0.0328 | 406.2 |
| Discurso Dina Boluarte 30 de enero de 2023.srt | 6/6 | 1.249 | 0.003 | 0.0031 | 420.9 |
| Francisco Sagasti juró como presidente y estas fueron sus primeras palabras.srt | 6/6 | 3.979 | 0.0017 | 0.0017 | 427.9 |

## Veredicto E3

- Mediana RTF global: **0.003** (umbral ≤ 0.5)
- p95 RTF global: **0.0328** (umbral ≤ 0.8)
- Memoria pico: **427.9 MB** (umbral ≤ 512.0 MB)
- **Resultado: CUMPLE**

Umbrales fijados antes de correr; no se reintentó ni descartó ninguna corrida.
