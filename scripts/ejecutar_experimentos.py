"""Ejecuta y registra los experimentos E4, E5, E6, E8 y E9 del plan de calidad.

E4 · Determinismo: 6 corridas completas del mismo discurso, estado normalizado.
E5 · Paridad: Supervisor vs Plan-and-Execute en 3 discursos.
E6 · Anclaje temporal: 4 casos (gobierno/año) contra la colección real de ChromaDB.
E8 · Robustez: 6 entradas límite; sin excepciones no controladas.
E9 · Concurrencia 6x: 6 hilos sobre el núcleo analítico.

Cada experimento tiene su N y su meta pre-registrados. Si no se cumple, el
resultado queda como "NO CUMPLE" con los valores reales; no se reintenta.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import platform
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.agentes.factual_agent import (  # noqa: E402
    _get_chroma_collection,
    _query_official_sector_benchmark,
)
from src.agentes.ingestion_agent import ingestion_agent  # noqa: E402
from src.agentes.judge_agent import consolidation_judge_agent  # noqa: E402
from src.agentes.linguistic_agent import linguistic_agent  # noqa: E402
from src.agentes.promise_agent import promise_extractor_agent  # noqa: E402
from src.agentes.report_agent import report_generator_agent  # noqa: E402
from src.agentes.sentiment_agent import sentiment_agent  # noqa: E402
from src.agentes.syntactic_agent import text_opacity_analyst_agent  # noqa: E402
from src.agentes.transcription_agent import transcription_agent  # noqa: E402
from src.config import cargar_config  # noqa: E402
from src.orchestrator import analyze_video_pipeline  # noqa: E402

DISCURSOS_PARIDAD = [
    ("videos/discurso_prueba.srt", "Prueba Institucional", 2023),
    ("videos/Discurso Dina Boluarte 30 de enero de 2023.srt", "Dina Boluarte", 2023),
    ("videos/Francisco Sagasti juró como presidente y estas fueron sus primeras palabras.srt",
     "Francisco Sagasti", 2021),
]

CASOS_TEMPORALES = [
    ("Salud", "Martín Vizcarra", 2020, "Martín Vizcarra"),
    ("Economía", "Pedro Castillo", 2021, "Pedro Castillo"),
    ("Seguridad", "Dina Boluarte", 2023, "Dina Boluarte"),
    ("Reforma Constitucional", "Keiko Fujimori", 2026, None),
]

VOLATILES = {"logs", "errors", "report", "working_dir", "supervisor_trace"}


def _config(year: int | None = None) -> dict:
    config = cargar_config(None)
    config["judge"]["trained_model_path"] = None
    if year is not None:
        config.setdefault("audit", {})["speech_year"] = int(year)
    return config


def _sin_volatiles(objeto: Any) -> Any:
    if isinstance(objeto, dict):
        return {k: _sin_volatiles(v) for k, v in objeto.items() if k not in VOLATILES}
    if isinstance(objeto, list):
        return [_sin_volatiles(v) for v in objeto]
    return objeto


def _pipeline(ruta: str, speaker: str, year: int, arquitectura: str) -> dict:
    import os

    ruta_abs = str(REPOSITORY_ROOT / ruta) if not os.path.isabs(ruta) else ruta
    with tempfile.TemporaryDirectory(prefix="exp_") as tmp:
        with contextlib.redirect_stdout(io.StringIO()):
            return analyze_video_pipeline(
                video_path=ruta_abs,
                config=_config(year),
                output_dir=tmp,
                speaker=speaker,
                verbose=False,
                architecture=arquitectura,
                speech_year=year,
            )


# --------------------------------------------------------------------------- E4
def experimento_determinismo(repeticiones: int = 6) -> dict:
    estados = [
        _sin_volatiles(_pipeline("videos/discurso_prueba.srt", "Prueba Institucional", 2023, "supervisor"))
        for _ in range(repeticiones)
    ]
    referencia = estados[0]
    iguales = sum(1 for e in estados if e == referencia)
    veredictos = [
        {"label": e["verdict"].get("label"), "opacity_index": e["verdict"].get("opacity_index")}
        for e in estados
    ]
    return {
        "id": "E4",
        "nombre": "Determinismo en 6 corridas",
        "repeticiones": repeticiones,
        "iguales_al_referente": iguales,
        "veredictos": veredictos,
        "criterio": f"{repeticiones}/{repeticiones} estados normalizados idénticos",
        "veredicto": "CUMPLE" if iguales == repeticiones else "NO CUMPLE",
    }


# --------------------------------------------------------------------------- E5
def experimento_paridad() -> dict:
    casos = []
    for ruta, speaker, year in DISCURSOS_PARIDAD:
        sup = _pipeline(ruta, speaker, year, "supervisor")
        plan = _pipeline(ruta, speaker, year, "plan-and-execute")
        comparaciones = {
            "dictamen": sup["verdict"].get("label") == plan["verdict"].get("label"),
            "opacidad": sup["verdict"].get("opacity_index") == plan["verdict"].get("opacity_index"),
            "tarjetas_sectoriales": sup.get("sector_audit_cards") == plan.get("sector_audit_cards"),
            "omisiones": sup.get("omitted_topics") == plan.get("omitted_topics"),
            "evidencia_izquierda": sup.get("left_wing_evidence") == plan.get("left_wing_evidence"),
            "evidencia_derecha": sup.get("right_wing_evidence") == plan.get("right_wing_evidence"),
        }
        casos.append({
            "discurso": Path(ruta).name,
            "supervisor": {"label": sup["verdict"].get("label"),
                           "opacity_index": sup["verdict"].get("opacity_index")},
            "plan_and_execute": {"label": plan["verdict"].get("label"),
                                 "opacity_index": plan["verdict"].get("opacity_index")},
            "comparaciones": comparaciones,
            "coincide": all(comparaciones.values()),
        })
    coincidencias = sum(1 for c in casos if c["coincide"])
    return {
        "id": "E5",
        "nombre": "Paridad Supervisor vs Plan-and-Execute",
        "casos": casos,
        "coincidencias": coincidencias,
        "total": len(casos),
        "criterio": "3/3 discursos con dictamen, opacidad, tarjetas, omisiones y prensa iguales",
        "veredicto": "CUMPLE" if coincidencias == len(casos) else "NO CUMPLE",
    }


# --------------------------------------------------------------------------- E6
def experimento_anclaje() -> dict:
    coleccion = _get_chroma_collection()
    casos = []
    for sector, speaker, year, esperado in CASOS_TEMPORALES:
        resultado = _query_official_sector_benchmark(
            coleccion, sector, sector, speaker=speaker, speech_year=year,
        )
        obtenido = resultado.get("benchmark_government")
        if esperado is None:
            correcto = resultado.get("coherencia") == "sin_benchmark"
        else:
            correcto = obtenido == esperado
        casos.append({
            "sector": sector,
            "speaker": speaker,
            "speech_year": year,
            "gobierno_esperado": esperado,
            "gobierno_obtenido": obtenido,
            "coherencia": resultado.get("coherencia"),
            "benchmark_period": resultado.get("benchmark_period"),
            "correcto": correcto,
        })
    aciertos = sum(1 for c in casos if c["correcto"])
    return {
        "id": "E6",
        "nombre": "Anclaje temporal del benchmark",
        "casos": casos,
        "aciertos": aciertos,
        "total": len(casos),
        "criterio": "4/4 casos con el benchmark del periodo/gobierno esperado (o sin_benchmark)",
        "veredicto": "CUMPLE" if aciertos == len(casos) else "NO CUMPLE",
    }


# --------------------------------------------------------------------------- E8
def experimento_robustez() -> dict:
    casos: list[dict] = []

    def analizar(contenido: str | None, sufijo: str, nombre: str) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            if contenido is None:
                ruta = base / nombre
            else:
                ruta = base / nombre
                ruta.write_text(contenido, encoding="utf-8")
            estado = {"video": str(ruta), "config": _config(), "working_dir": tmp}
            with contextlib.redirect_stdout(io.StringIO()):
                try:
                    estado.update(ingestion_agent(estado))
                    estado.update(transcription_agent(estado))
                    estado.setdefault("promise_extraction_metrics", {"by_segment": []})
                    estado.setdefault("factual_rag_metrics", {"by_segment": []})
                    estado.update(consolidation_judge_agent(estado))
                except Exception as exc:  # noqa: BLE001
                    return {"caso": nombre, "ok": False, "detalle": f"{type(exc).__name__}: {exc}"}
            return {
                "caso": nombre,
                "ok": True,
                "segmentos": len(estado.get("segments") or []),
                "dictamen": estado["verdict"].get("label"),
                "transcription_missing": estado["verdict"].get("transcription_missing"),
            }

    entradas = {
        "vacio.srt": "",
        "malformado.srt": "esto no es subtitulo\nsin bloques\n",
        "sin_texto.srt": "1\n00:00:00,000 --> 00:00:05,000\n\n",
        "unico.srt": "1\n00:00:00,000 --> 00:00:06,000\nBuenas noches a todos los presentes.\n",
        "valido.vtt": "WEBVTT\n\n00:00:00.000 --> 00:00:04.000\nVamos a garantizar el presupuesto para salud.\n",
    }
    for nombre, contenido in entradas.items():
        casos.append(analizar(contenido, Path(nombre).suffix, nombre))

    with tempfile.TemporaryDirectory() as tmp:
        ruta = Path(tmp) / "no_existe.srt"
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                ingestion_agent({"video": str(ruta)})
            casos.append({"caso": "no_existe.srt", "ok": False, "detalle": "no lanzó FileNotFoundError"})
        except FileNotFoundError:
            casos.append({"caso": "no_existe.srt", "ok": True, "detalle": "FileNotFoundError controlado"})

    # Casos sin texto exigen neutral + transcription_missing; los válidos admiten truth/neutral/deviation
    def aprobado(c: dict) -> bool:
        if not c["ok"]:
            return False
        nombre = c["caso"]
        if nombre in {"vacio.srt", "malformado.srt", "sin_texto.srt"}:
            return c.get("dictamen") == "neutral" and c.get("transcription_missing") is True
        if nombre == "no_existe.srt":
            return True
        return c.get("segmentos", 0) >= 1 and c.get("dictamen") in {"truth", "neutral", "deviation"}

    aciertos = sum(1 for c in casos if aprobado(c))
    return {
        "id": "E8",
        "nombre": "Robustez de entradas",
        "casos": casos,
        "aprobados": aciertos,
        "total": len(casos),
        "criterio": "6/6 entradas con comportamiento controlado (sin excepción no manejada)",
        "veredicto": "CUMPLE" if aciertos == len(casos) else "NO CUMPLE",
    }


# --------------------------------------------------------------------------- E9
def _core_una_corrida(workdir: str) -> dict:
    config = _config(2023)
    estado = {
        "video": str(REPOSITORY_ROOT / "videos/discurso_prueba.srt"),
        "speaker": "Prueba Institucional",
        "working_dir": workdir,
        "config": config,
        "speech_year": 2023,
    }
    with contextlib.redirect_stdout(io.StringIO()):
        estado.update(ingestion_agent(estado))
        estado.update(transcription_agent(estado))
        estado.update(promise_extractor_agent(estado))
        estado.update(sentiment_agent(estado))
        estado.update(linguistic_agent(estado))
        estado.update(text_opacity_analyst_agent(estado))
        estado["factual_rag_metrics"] = {
            "by_segment": [
                {"id": s["id"], "index": 18.0, "topic": "Línea base",
                 "topic_key": f"base-{s['id']}", "is_primary": False}
                for s in estado["segments"]
            ]
        }
        estado.update(consolidation_judge_agent(estado))
        estado.update(report_generator_agent(estado))
    return estado


def experimento_concurrencia(repeticiones: int = 6) -> dict:
    def corrida(i: int) -> dict:
        with tempfile.TemporaryDirectory(prefix=f"conc_{i}_") as tmp:
            return _core_una_corrida(tmp)

    inicio = time.perf_counter()
    with ThreadPoolExecutor(max_workers=repeticiones) as pool:
        resultados = list(pool.map(corrida, range(repeticiones)))
    total = time.perf_counter() - inicio
    veredictos = [
        {"label": r["verdict"].get("label"), "opacity_index": r["verdict"].get("opacity_index")}
        for r in resultados
    ]
    iguales = sum(1 for v in veredictos if v == veredictos[0])
    return {
        "id": "E9",
        "nombre": "Concurrencia 6x sobre el núcleo analítico",
        "hilos": repeticiones,
        "tiempo_total_s": round(total, 3),
        "veredictos": veredictos,
        "veredictos_iguales": iguales,
        "criterio": "6/6 hilos sin errores y con resultados idénticos",
        "veredicto": "CUMPLE" if iguales == repeticiones else "NO CUMPLE",
    }


# --------------------------------------------------------------------------- main
def ejecutar_todos() -> dict:
    return {
        "label": "E4-E6, E8-E9 experimentos",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": {"commit": _git_sha(), "branch": _git_branch()},
        "environment": {"python": platform.python_version(), "system": platform.system(),
                        "release": platform.release()},
        "E4": experimento_determinismo(),
        "E5": experimento_paridad(),
        "E6": experimento_anclaje(),
        "E8": experimento_robustez(),
        "E9": experimento_concurrencia(),
    }


def _git_args(args: list[str]) -> str | None:
    try:
        import subprocess

        return subprocess.run(["git", "-C", str(REPOSITORY_ROOT), *args],
                              capture_output=True, text=True, check=True, timeout=10).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def _git_sha() -> str | None:
    return _git_args(["rev-parse", "HEAD"])


def _git_branch() -> str | None:
    return _git_args(["rev-parse", "--abbrev-ref", "HEAD"])


def render_markdown(datos: dict) -> str:
    lineas = [
        "# Experimentos E4–E6, E8 y E9",
        "",
        f"- Generado: {datos['generated_at']}",
        f"- Commit: `{datos['git']['commit']}` · Rama: `{datos['git']['branch']}`",
        f"- Entorno: Python {datos['environment']['python']} · {datos['environment']['system']}",
        "",
        "| Experimento | Criterio | Resultado | Veredicto |",
        "| --- | --- | --- | --- |",
    ]
    for clave in ("E4", "E5", "E6", "E8", "E9"):
        e = datos[clave]
        if clave == "E4":
            detalle = f"{e['iguales_al_referente']}/{e['repeticiones']} estados idénticos"
        elif clave == "E5":
            detalle = f"{e['coincidencias']}/{e['total']} discursos coinciden"
        elif clave == "E6":
            detalle = f"{e['aciertos']}/{e['total']} casos correctos"
        elif clave == "E8":
            detalle = f"{e['aprobados']}/{e['total']} entradas controladas"
        else:
            detalle = f"{e['veredictos_iguales']}/{e['hilos']} hilos idénticos en {e['tiempo_total_s']} s"
        lineas.append(f"| {e['id']} · {e['nombre']} | {e['criterio']} | {detalle} | **{e['veredicto']}** |")
    lineas += ["", "Cada experimento tiene N y meta fijados antes de correr; no se reintentó ni descartó ninguna corrida."]
    return "\n".join(lineas) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ejecuta E4, E5, E6, E8 y E9")
    parser.add_argument("--output-json", default="reports/metrics/2026-12-16/experimentos.json")
    parser.add_argument("--output-md", default="reports/metrics/2026-12-16/experimentos.md")
    args = parser.parse_args(argv)
    datos = ejecutar_todos()
    for ruta, contenido in ((Path(args.output_json), json.dumps(datos, ensure_ascii=False, indent=2)),
                            (Path(args.output_md), render_markdown(datos))):
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_text(contenido, encoding="utf-8")
    print(render_markdown(datos))
    return 0


if __name__ == "__main__":
    sys.exit(main())
