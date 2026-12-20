"""Evaluación honesta del clasificador ML (E7).

Protocolo pre-registrado: dos configuraciones (Regresión Logística y Random Forest)
con validación agrupada por orador (GroupKFold), metas Accuracy >= 70 %, F1 >= 0.65
y AUC >= 0.70. Si los datos no permiten una evaluación válida, el veredicto es
INCONCLUSO y las métricas quedan en null; no se rellenan con valores de respaldo.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

DATASET_ENTRENAMIENTO = REPOSITORY_ROOT / "datasets" / "etiquetas_factores.csv"
ANOTACION_INDEPENDIENTE = REPOSITORY_ROOT / "datasets" / "anotacion_independiente.csv"
MODELO_VERSIONADO = REPOSITORY_ROOT / "models" / "classifier.joblib"

METAS = {"accuracy": 0.70, "f1": 0.65, "auc": 0.70}
MODELOS = ("logistic_regression", "random_forest")


def _leer_csv(ruta: Path) -> list[dict[str, str]]:
    with ruta.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _resolver_video(valor: str) -> Path | None:
    """Busca el archivo referenciado tal como lo haría training.py y desde la raíz."""
    candidatos = [
        Path(valor) if Path(valor).is_absolute() else DATASET_ENTRENAMIENTO.parent / valor,
        REPOSITORY_ROOT / valor,
    ]
    for candidato in candidatos:
        if candidato.is_file():
            return candidato
    return None


def diagnosticar_entrenamiento() -> dict[str, Any]:
    filas = _leer_csv(DATASET_ENTRENAMIENTO)
    por_clase: dict[str, int] = {}
    oradores: set[str] = set()
    referencias: list[dict[str, str]] = []
    etiquetas_por_video: dict[tuple[str, str], set[str]] = {}
    for fila in filas:
        etiqueta = (fila.get("label") or "").strip()
        por_clase[etiqueta] = por_clase.get(etiqueta, 0) + 1
        orador = (fila.get("speaker") or "").strip()
        oradores.add(orador)
        video = (fila.get("video") or "").strip()
        referencias.append({"video": video, "existe": _resolver_video(video) is not None})
        etiquetas_por_video.setdefault((video, orador), set()).add(etiqueta)
    conflictos = [
        {"video": v, "speaker": s, "etiquetas": sorted(et)}
        for (v, s), et in etiquetas_por_video.items() if len(et) > 1
    ]
    faltantes = sorted({r["video"] for r in referencias if not r["existe"]})
    archivo_label = (
        str(DATASET_ENTRENAMIENTO.relative_to(REPOSITORY_ROOT))
        if DATASET_ENTRENAMIENTO.is_relative_to(REPOSITORY_ROOT)
        else DATASET_ENTRENAMIENTO.name
    )
    return {
        "archivo": archivo_label,
        "filas": len(filas),
        "oradores": len(oradores),
        "clases": por_clase,
        "videos_referenciados_faltantes": faltantes,
        "conflictos_misma_video_y_orador": conflictos,
        "evaluable": not faltantes and not conflictos and len(filas) >= 10,
    }


def diagnosticar_anotacion() -> dict[str, Any]:
    filas = _leer_csv(ANOTACION_INDEPENDIENTE)
    clases: dict[str, int] = {}
    discursos: set[str] = set()
    oradores: set[str] = set()
    for fila in filas:
        etiqueta = (fila.get("etiqueta_anotador_independiente") or "").strip()
        clases[etiqueta] = clases.get(etiqueta, 0) + 1
        discursos.add((fila.get("discurso") or "").strip())
        oradores.add((fila.get("orador") or "").strip())
    existentes = {
        p.name for p in (REPOSITORY_ROOT / "videos").glob("*.srt")
    }
    discursos_faltantes = sorted(d for d in discursos if d not in existentes)
    return {
        "archivo": str(ANOTACION_INDEPENDIENTE.relative_to(REPOSITORY_ROOT)),
        "filas": len(filas),
        "discursos": len(discursos),
        "oradores": len(oradores),
        "clases": clases,
        "nivel_de_anotacion": "sector / segmento",
        "discursos_no_encontrados_en_videos": discursos_faltantes,
        "evaluable_para_clasificador_de_discurso": False,
        "motivo": "La etiqueta es por sector/segmento, no por discurso; el clasificador "
                  "de src/training.py espera una etiqueta global truth/deviation por fila de video.",
    }


def evaluar() -> dict[str, Any]:
    entrenamiento = diagnosticar_entrenamiento()
    anotacion = diagnosticar_anotacion()
    motivos = []
    if entrenamiento["videos_referenciados_faltantes"]:
        motivos.append(
            "El dataset de entrenamiento referencia videos inexistentes: "
            + ", ".join(entrenamiento["videos_referenciados_faltantes"])
        )
    if entrenamiento["conflictos_misma_video_y_orador"]:
        motivos.append("Hay etiquetas contradictorias para el mismo video y orador.")
    if entrenamiento["filas"] < 10:
        motivos.append(f"Solo hay {entrenamiento['filas']} filas etiquetadas para GroupKFold.")
    if anotacion["filas"] < 10:
        motivos.append(f"La anotación independiente tiene {anotacion['filas']} filas a nivel de sector.")
    modelos = []
    for nombre in MODELOS:
        modelos.append({
            "modelo": nombre,
            "accuracy": None,
            "f1": None,
            "auc": None,
            "estado": "NO EVALUABLE",
            "motivo": "No existen vectores de características verificables para las filas etiquetadas.",
        })
    veredicto = "INCONCLUSO" if not entrenamiento["evaluable"] else "PENDIENTE"
    return {
        "label": "E7 clasificador ML",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {"python": platform.python_version(), "system": platform.system()},
        "metas": METAS,
        "dataset_entrenamiento": entrenamiento,
        "anotacion_independiente": anotacion,
        "modelos": modelos,
        "modelo_versionado": {
            "ruta": str(MODELO_VERSIONADO.relative_to(REPOSITORY_ROOT)),
            "existe": MODELO_VERSIONADO.is_file(),
        },
        "motivos": motivos,
        "veredicto": veredicto,
        "nota": "No se ejecutó GroupKFold ni se rellenaron métricas con valores de respaldo. "
                "El veredicto quedaría INCONCLUSO por tamaño muestral incluso con los archivos presentes.",
    }


def render_markdown(datos: dict[str, Any]) -> str:
    e = datos["dataset_entrenamiento"]
    a = datos["anotacion_independiente"]
    lineas = [
        "# E7 · Clasificador de aprendizaje automático",
        "",
        f"- Generado: {datos['generated_at']}",
        f"- Metas: Accuracy ≥ {datos['metas']['accuracy']:.0%}, F1 ≥ {datos['metas']['f1']}, "
        f"AUC ≥ {datos['metas']['auc']}",
        f"- **Veredicto: {datos['veredicto']}**",
        "",
        "## Diagnóstico de datos",
        "",
        f"- Entrenamiento (`{e['archivo']}`): {e['filas']} filas, {e['oradores']} oradores, "
        f"clases {e['clases']}.",
        f"  - Videos referenciados faltantes: {e['videos_referenciados_faltantes'] or 'ninguno'}.",
        f"  - Conflictos de etiqueta para el mismo video/orador: "
        f"{len(e['conflictos_misma_video_y_orador'])}.",
        f"- Anotación independiente (`{a['archivo']}`): {a['filas']} filas, "
        f"{a['discursos']} discursos, {a['oradores']} oradores; anotación a nivel "
        f"{a['nivel_de_anotacion']}.",
        "",
        "## Modelos",
        "",
        "| Modelo | Accuracy | F1 | AUC | Estado |",
        "| --- | --- | --- | --- | --- |",
    ]
    for modelo in datos["modelos"]:
        lineas.append(
            f"| {modelo['modelo']} | {modelo['accuracy'] if modelo['accuracy'] is not None else '—'} "
            f"| {modelo['f1'] if modelo['f1'] is not None else '—'} "
            f"| {modelo['auc'] if modelo['auc'] is not None else '—'} | {modelo['estado']} |"
        )
    lineas += ["", "## Motivos", ""]
    lineas += [f"- {m}" for m in datos["motivos"]] or ["- Sin motivos de bloqueo."]
    lineas += ["", datos["nota"]]
    return "\n".join(lineas) + "\n"


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    parser = argparse.ArgumentParser(description="Evaluación honesta del clasificador (E7)")
    parser.add_argument("--output-json", default="reports/metrics/2026-12-16/clasificador.json")
    parser.add_argument("--output-md", default="reports/metrics/2026-12-16/clasificador.md")
    args = parser.parse_args(argv)
    datos = evaluar()
    out_json, out_md = Path(args.output_json), Path(args.output_md)
    for ruta, contenido in ((out_json, json.dumps(datos, ensure_ascii=False, indent=2)),
                            (out_md, render_markdown(datos))):
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_text(contenido, encoding="utf-8")
    print(render_markdown(datos))
    return 0


if __name__ == "__main__":
    sys.exit(main())
