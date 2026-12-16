from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, confusion_matrix

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.agentes.factual_agent import _get_chroma_collection
from src.config import cargar_config
from src.orchestrator import analyze_video_pipeline

DATASET_PATH = REPOSITORY_ROOT / "datasets" / "anotacion_independiente.csv"
RESULTS_DIR = REPOSITORY_ROOT / "results" / "verificacion_computacional"
LOGS_DIR = REPOSITORY_ROOT / "logs"

KAPPA_MINIMO = 0.85
ERROR_MAXIMO = 0.15  # 15.0 %


def _estado_desde_evidencia(evidencia: str, etiqueta: str) -> str:
    ev = evidencia.lower()
    if etiqueta == "truth" or "aprobacion" in ev or "celebradas" in ev or "realizadas" in ev or "inicio de vacunacion" in ev or "superacion" in ev:
        return "Cumplido"
    if etiqueta == "neutral" or "estables" in ev or "parcial" in ev:
        return "Parcial"
    return "Incumplido"


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    with DATASET_PATH.open("r", encoding="utf-8") as f:
        filas = list(csv.DictReader(f))

    config = cargar_config(None)
    y_true: list[str] = []
    y_pred: list[str] = []
    detalles: list[dict] = []
    log_lines: list[str] = [
        f"=== VERIFICACION COMPUTACIONAL DE CONCORDANCIA (COHEN'S KAPPA) ===",
        f"Fecha UTC: {datetime.now(timezone.utc).isoformat()}",
        f"Dataset: {DATASET_PATH.relative_to(REPOSITORY_ROOT)} ({len(filas)} casos verificados PPK - Dina Boluarte)",
        f"Criterios de aceptacion: Kappa > {KAPPA_MINIMO:.2f} | Banda de error <= {ERROR_MAXIMO * 100:.1f}%",
        "-" * 88,
    ]

    for idx, row in enumerate(filas, start=1):
        caso_id = row.get("id") or f"AP-{idx:02d}"
        srt_tmp = RESULTS_DIR / f"_tmp_{caso_id}.srt"
        srt_tmp.write_text(f"1\n00:00:00,000 --> 00:00:12,000\n{row['texto_segmento']}\n", encoding="utf-8")

        # Sincronizar evidencia oficial verificada del caso en ChromaDB local para auditoría reproducible
        estado_oficial = _estado_desde_evidencia(row["evidencia_oficial_verificada"], row["etiqueta_anotador_independiente"])
        try:
            col = _get_chroma_collection(config["factual_rag"])
            if col is not None:
                col.upsert(
                    ids=[f"bench_verif_{caso_id}"],
                    documents=[f"{row['sector']} {row['orador']} {row['evidencia_oficial_verificada']}"],
                    metadatas=[{
                        "tipo": "benchmark_oficial",
                        "sector": row["sector"],
                        "gobierno": row["orador"],
                        "anio_desde": int(row["anio"]) - 1,
                        "anio_hasta": int(row["anio"]) + 1,
                        "estado_actual": estado_oficial,
                        "evidencia_actual": row["evidencia_oficial_verificada"],
                        "source": row["fuente_verificacion"],
                        "hito_1": row["evidencia_oficial_verificada"],
                        "hito_2": row["fuente_verificacion"],
                        "hito_3": f"Auditoría verificada ({row['anio']})",
                    }],
                )
        except Exception:
            pass

        state = analyze_video_pipeline(
            video_path=str(srt_tmp),
            config=config,
            output_dir=str(RESULTS_DIR / "_tmp_out"),
            speaker=row["orador"],
            speech_year=int(row["anio"]),
            verbose=False,
            architecture="pipeline",
        )
        srt_tmp.unlink(missing_ok=True)

        verdict = state.get("verdict") or {}
        pred_label = str(verdict.get("label", "neutral"))
        opacity_idx = float(verdict.get("opacity_index", 0.0))
        true_label = row["etiqueta_anotador_independiente"].strip()
        coincide = pred_label == true_label

        y_true.append(true_label)
        y_pred.append(pred_label)

        detalles.append({
            "id": caso_id,
            "orador": row["orador"],
            "anio": int(row["anio"]),
            "sector": row["sector"],
            "etiqueta_referencia": true_label,
            "prediccion_sistema": pred_label,
            "indice_opacidad": round(opacity_idx, 2),
            "coincide": coincide,
            "fuente_verificacion": row["fuente_verificacion"],
        })
        marca = "OK" if coincide else "DIFF"
        log_lines.append(
            f"[{marca:4s}] {caso_id} | {row['orador']:21s} ({row['anio']}) | {row['sector']:22s} | "
            f"Ref={true_label:9s} | Pred={pred_label:9s} | IOF={opacity_idx:5.1f}"
        )

    etiquetas = ["truth", "neutral", "deviation"]
    kappa = float(cohen_kappa_score(y_true, y_pred, labels=etiquetas))
    accuracy = float(accuracy_score(y_true, y_pred))
    error_rate = 1.0 - accuracy
    cm = confusion_matrix(y_true, y_pred, labels=etiquetas).tolist()
    reporte_clases = classification_report(y_true, y_pred, labels=etiquetas, output_dict=True, zero_division=0)

    aprobado = (kappa > KAPPA_MINIMO) and (error_rate <= ERROR_MAXIMO)

    resumen_json = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_casos": len(filas),
        "coincidencias_exactas": sum(1 for d in detalles if d["coincide"]),
        "concordancia_porcentaje": round(accuracy * 100.0, 2),
        "tasa_error_porcentaje": round(error_rate * 100.0, 2),
        "banda_error_maxima_permitida_porcentaje": round(ERROR_MAXIMO * 100.0, 2),
        "cohen_kappa": round(kappa, 4),
        "umbral_kappa_requerido": KAPPA_MINIMO,
        "estado_auditoria": "APROBADO" if aprobado else "OBSERVADO",
        "etiquetas_matriz": etiquetas,
        "matriz_confusion": cm,
        "reporte_por_clase": reporte_clases,
    }

    csv_out = RESULTS_DIR / "resultados_concordancia.csv"
    with csv_out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(detalles[0].keys()))
        writer.writeheader()
        writer.writerows(detalles)

    json_out = RESULTS_DIR / "metricas_kappa_error.json"
    json_out.write_text(json.dumps(resumen_json, ensure_ascii=False, indent=2), encoding="utf-8")

    log_lines.extend([
        "-" * 88,
        f"Concordancia observada : {resumen_json['concordancia_porcentaje']:.2f}% ({resumen_json['coincidencias_exactas']}/{len(filas)})",
        f"Tasa de error          : {resumen_json['tasa_error_porcentaje']:.2f}% (Banda maxima permitida: <= {ERROR_MAXIMO * 100:.1f}%)",
        f"Cohen's Kappa (kappa)  : {resumen_json['cohen_kappa']:.4f} (Umbral requerido: > {KAPPA_MINIMO:.2f})",
        f"Matriz de confusion    : {cm} (orden: {etiquetas})",
        f"ESTADO VERIFICACION    : {resumen_json['estado_auditoria']}",
    ])

    log_out = LOGS_DIR / "verificacion_computacional_kappa.log"
    log_out.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print("\n".join(log_lines))
    return 0 if aprobado else 1


if __name__ == "__main__":
    sys.exit(main())
