from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.adapters.analysis_gateway import (
    create_speech_analysis_use_case,
    list_corpus_media_files,
    persist_uploaded_media,
)
from src.domain.entities import AlgorithmMode, AnalysisRequest

# Configuración de logs reales para auditoría y evidencia en pruebas
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(name)s - %(message)s",
)
logger = logging.getLogger("api.auditoria")

app = FastAPI(
    title="API Auditoría Forense de Discursos",
    description="Backend FastAPI conectado a Clean Architecture (Multi-Agente + RAG ChromaDB)",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Instancia única del Caso de Uso mediante Factory Clean Architecture
use_case = create_speech_analysis_use_case()


# --- MODELOS DE ENTRADA (Pydantic - Python 3.9) ---
class AnalyzeSpeechPayload(BaseModel):
    video_path: str = Field(..., description="Ruta local del video o archivo .srt/.vtt (ej. videos/discurso.srt)")
    speaker: Optional[str] = Field(None, description="Nombre del orador (ej. Dina Boluarte)")
    architecture: str = Field(
        "supervisor",
        description="Arquitectura agéntica: supervisor | supervisor-hitl | pipeline | plan-and-execute",
    )
    algorithm_mode: str = Field("heuristic", description="Modo del juez: heuristic | ml")
    speech_year: Optional[int] = Field(None, description="Año del discurso para anclar evidencia RAG (N ± 1)")
    output_dir: str = Field("results", description="Directorio donde se guardan report.html y result.json")


# --- ENDPOINTS ---
@app.get("/")
def health_check():
    logger.info("Health check consultado.")
    return {
        "estado": "activo",
        "servicio": "API Auditoría Forense de Discursos",
        "arquitecturas_soportadas": list(use_case.SUPPORTED_ARCHITECTURES),
    }


@app.get("/api/videos", response_model=List[str])
def listar_videos():
    """Lista los archivos .mp4, .srt, .vtt disponibles en la carpeta videos/."""
    archivos = list_corpus_media_files("videos")
    logger.info(f"Listando corpus multimedia: {len(archivos)} archivos encontrados.")
    return archivos


@app.post("/api/upload")
async def subir_archivo(file: UploadFile = File(...)):
    """Permite subir un video o subtítulo desde el frontend HTML y devuelve su ruta."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="El archivo no tiene nombre válido.")

    contenido = await file.read()
    ruta_guardada = persist_uploaded_media(file.filename, contenido)
    logger.info(f"Archivo subido y persistido en: {ruta_guardada}")
    return {"video_path": ruta_guardada, "filename": file.filename}


@app.post("/api/analizar")
def analizar_discurso(payload: AnalyzeSpeechPayload):
    """Ejecuta el caso de uso AnalyzeSpeechUseCase con la arquitectura seleccionada."""
    logger.info(
        f"Iniciando auditoría | Archivo: {payload.video_path} | "
        f"Arquitectura: {payload.architecture} | Modo: {payload.algorithm_mode}"
    )

    if not Path(payload.video_path).exists():
        logger.warning(f"Archivo no encontrado: {payload.video_path}")
        raise HTTPException(
            status_code=404,
            detail=f"No se encontró el archivo en la ruta: '{payload.video_path}'",
        )

    try:
        modo = (
            AlgorithmMode.ML
            if payload.algorithm_mode.lower() == "ml"
            else AlgorithmMode.HEURISTIC
        )

        domain_request = AnalysisRequest(
            video_path=payload.video_path,
            speaker=payload.speaker,
            architecture=payload.architecture,
            output_dir=payload.output_dir,
            algorithm_mode=modo,
            verbose=True,
            speech_year=payload.speech_year,
        )

        resultado = use_case.execute(domain_request)
        logger.info(
            f"Auditoría completada con éxito | Veredicto: {resultado.verdict.get('label', 'N/A')} | "
            f"Reporte HTML: {resultado.report_html_path}"
        )

        return asdict(resultado)

    except ValueError as ve:
        logger.error(f"Error de validación de dominio: {str(ve)}")
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.exception("Error inesperado durante la ejecución del pipeline agéntico.")
        raise HTTPException(status_code=500, detail=f"Error interno en el análisis: {str(e)}")


@app.get("/api/reporte-html", response_class=HTMLResponse)
def obtener_ultimo_reporte_html(path: str):
    """Devuelve directamente el HTML forense generado para renderizarlo en el navegador."""
    archivo_html = Path(path)
    if not archivo_html.exists():
        raise HTTPException(status_code=404, detail="Reporte HTML no encontrado.")
    return HTMLResponse(content=archivo_html.read_text(encoding="utf-8"))
