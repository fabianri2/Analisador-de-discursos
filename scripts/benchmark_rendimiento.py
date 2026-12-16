"""Benchmark de rendimiento del pipeline completo (RTF, memoria y 6 repeticiones).

Protocolo (pre-registrado en el plan de calidad):
  * 3 discursos del corpus × 6 repeticiones = 18 corridas;
  * arquitectura configurable (por defecto supervisor), modo heurístico;
  * se mide tiempo de pared, RTF = tiempo / duración del discurso y memoria pico (RSS);
  * umbrales: mediana global RTF <= 0.5, p95 global RTF <= 0.8, memoria pico <= 512 MB.

No se reintenta ni se descartan corridas: las 6 repeticiones se registran siempre.
Si algún umbral no se cumple, se reporta "NO CUMPLE" con los valores reales.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.config import cargar_config  # noqa: E402
from src.orchestrator import analyze_video_pipeline  # noqa: E402

DISCURSOS_POR_DEFECTO = [
    ("videos/discurso_prueba.srt", "Prueba Institucional", 2023),
    ("videos/Discurso Dina Boluarte 30 de enero de 2023.srt", "Dina Boluarte", 2023),
    ("videos/Francisco Sagasti juró como presidente y estas fueron sus primeras palabras.srt",
     "Francisco Sagasti", 2021),
]

UMBRALES = {
    "mediana_rtf": 0.5,
    "p95_rtf": 0.8,
    "memoria_pico_mb": 512.0,
}


class MonitorMemoria:
    """Muestrea la RSS del proceso mientras corre el pipeline."""

    def __init__(self) -> None:
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._muestrear, daemon=True)
        self.pico_bytes = 0

    def _muestrear(self) -> None:
        proceso = psutil.Process()
        while not self._stop.is_set():
            try:
                self.pico_bytes = max(self.pico_bytes, proceso.memory_info().rss)
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.05)

    def __enter__(self) -> "MonitorMemoria":
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._stop.set()
        self._thread.join(timeout=2)

    @property
    def pico_mb(self) -> float:
        return round(self.pico_bytes / (1024 * 1024), 1)


def _git(args: list[str]) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(REPOSITORY_ROOT), *args],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def percentil(valores: list[float], p: float) -> float:
    """Percentil nearest-rank (sin interpolación); útil para n=6."""
    if not valores:
        return float("nan")
    ordenados = sorted(valores)
    if len(ordenados) == 1:
        return ordenados[0]
    import math

    pos = max(1, math.ceil(p * len(ordenados))) - 1
    return ordenados[pos]


def _config_heuristico(year: int) -> dict:
    config = cargar_config(None)
    config["judge"]["trained_model_path"] = None
    config.setdefault("audit", {})["speech_year"] = int(year)
    return config


def correr_benchmark(
    discursos: list[tuple[str, str, int]],
    repeticiones: int,
    arquitectura: str,
) -> dict[str, Any]:
    resultados = []
    for ruta, speaker, year in discursos:
        ruta_abs = (REPOSITORY_ROOT / ruta) if not Path(ruta).is_absolute() else Path(ruta)
        if not ruta_abs.is_file():
            resultados.append({
                "ruta": ruta, "speaker": speaker, "speech_year": year,
                "error": "archivo no encontrado", "runs": [],
            })
            continue
        runs = []
        for intento in range(1, repeticiones + 1):
            monitor = MonitorMemoria()
            inicio = time.perf_counter()
            try:
                with tempfile.TemporaryDirectory(prefix="bench_") as tmp:
                    with monitor:
                        estado = analyze_video_pipeline(
                            video_path=str(ruta_abs),
                            config=_config_heuristico(year),
                            output_dir=tmp,
                            speaker=speaker,
                            verbose=False,
                            architecture=arquitectura,
                            speech_year=year,
                        )
                transcurrido = time.perf_counter() - inicio
                duracion = float(estado.get("duration", 0.0) or 0.0)
                veredicto = estado.get("verdict") or {}
                runs.append({
                    "intento": intento,
                    "tiempo_s": round(transcurrido, 3),
                    "rtf": round(transcurrido / duracion, 4) if duracion else None,
                    "memoria_pico_mb": monitor.pico_mb,
                    "duracion_s": round(duracion, 2),
                    "dictamen": veredicto.get("label"),
                    "opacidad": veredicto.get("opacity_index"),
                    "error": None,
                })
            except Exception as exc:  # noqa: BLE001
                runs.append({
                    "intento": intento,
                    "tiempo_s": round(time.perf_counter() - inicio, 3),
                    "rtf": None,
                    "memoria_pico_mb": monitor.pico_mb,
                    "error": f"{type(exc).__name__}: {exc}",
                })
        tiempos = [r["tiempo_s"] for r in runs if r.get("error") is None]
        rtfs = [r["rtf"] for r in runs if r.get("rtf") is not None]
        memorias = [r["memoria_pico_mb"] for r in runs if r.get("error") is None]
        errores = [r for r in runs if r.get("error")]
        resultados.append({
            "ruta": ruta,
            "speaker": speaker,
            "speech_year": year,
            "runs": runs,
            "resumen": {
                "corridas_ok": len(tiempos),
                "corridas_error": len(errores),
                "mediana_tiempo_s": round(statistics.median(tiempos), 3) if tiempos else None,
                "mediana_rtf": round(statistics.median(rtfs), 4) if rtfs else None,
                "p95_rtf": round(percentil(rtfs, 0.95), 4) if rtfs else None,
                "memoria_pico_mb": max(memorias) if memorias else None,
            },
        })

    todos_rtf = [r["rtf"] for d in resultados for r in d["runs"] if r.get("rtf") is not None]
    todas_memorias = [r["memoria_pico_mb"] for d in resultados for r in d["runs"]
                      if r.get("error") is None]
    mediana_global = round(statistics.median(todos_rtf), 4) if todos_rtf else None
    p95_global = round(percentil(todos_rtf, 0.95), 4) if todos_rtf else None
    memoria_global = max(todas_memorias) if todas_memorias else None
    cumple = {
        "mediana_rtf": mediana_global is not None and mediana_global <= UMBRALES["mediana_rtf"],
        "p95_rtf": p95_global is not None and p95_global <= UMBRALES["p95_rtf"],
        "memoria_pico_mb": memoria_global is not None
        and memoria_global <= UMBRALES["memoria_pico_mb"],
    }
    summary = {
        "discursos": len(resultados),
        "repeticiones": repeticiones,
        "mediana_rtf_global": mediana_global,
        "p95_rtf_global": p95_global,
        "memoria_pico_mb": memoria_global,
        "umbrales": UMBRALES,
        "cumple": cumple,
        "veredicto": "CUMPLE" if all(cumple.values()) else "NO CUMPLE",
    }
    return {
        "label": "E3 rendimiento",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": {"commit": _git(["rev-parse", "HEAD"]),
                "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"])},
        "environment": {"python": platform.python_version(), "system": platform.system(),
                        "release": platform.release()},
        "architecture": arquitectura,
        "repeticiones": repeticiones,
        "discursos": resultados,
        "summary": summary,
    }


def render_markdown(datos: dict[str, Any]) -> str:
    lineas = [
        "# E3 · Rendimiento del pipeline completo",
        "",
        f"- Generado: {datos['generated_at']}",
        f"- Commit: `{datos['git']['commit']}` · Rama: `{datos['git']['branch']}`",
        f"- Arquitectura: `{datos['architecture']}` · Repeticiones por discurso: {datos['repeticiones']}",
        f"- Entorno: Python {datos['environment']['python']} · {datos['environment']['system']}",
        "",
        "| Discurso | Corridas OK | Mediana tiempo (s) | Mediana RTF | p95 RTF | Memoria pico (MB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for d in datos["discursos"]:
        r = d.get("resumen") or {}
        nombre = Path(d["ruta"]).name
        lineas.append(
            f"| {nombre} | {r.get('corridas_ok', 0)}/{datos['repeticiones']} "
            f"| {r.get('mediana_tiempo_s')} | {r.get('mediana_rtf')} | {r.get('p95_rtf')} "
            f"| {r.get('memoria_pico_mb')} |"
        )
    s = datos["summary"]
    lineas += [
        "",
        "## Veredicto E3",
        "",
        f"- Mediana RTF global: **{s['mediana_rtf_global']}** (umbral ≤ {s['umbrales']['mediana_rtf']})",
        f"- p95 RTF global: **{s['p95_rtf_global']}** (umbral ≤ {s['umbrales']['p95_rtf']})",
        f"- Memoria pico: **{s['memoria_pico_mb']} MB** (umbral ≤ {s['umbrales']['memoria_pico_mb']} MB)",
        f"- **Resultado: {s['veredicto']}**",
        "",
        "Umbrales fijados antes de correr; no se reintentó ni descartó ninguna corrida.",
    ]
    return "\n".join(lineas) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark RTF/memoria con repeticiones fijas")
    parser.add_argument("--repeticiones", type=int, default=6)
    parser.add_argument("--arquitectura", default="supervisor")
    parser.add_argument("--output-json", default="reports/metrics/2026-12-16/rendimiento.json")
    parser.add_argument("--output-md", default="reports/metrics/2026-12-16/rendimiento.md")
    args = parser.parse_args(argv)

    datos = correr_benchmark(DISCURSOS_POR_DEFECTO, args.repeticiones, args.arquitectura)
    out_json = Path(args.output_json)
    out_md = Path(args.output_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(datos, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text(render_markdown(datos), encoding="utf-8")
    print(render_markdown(datos))
    print(f"Escrito en: {out_json} · {out_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
