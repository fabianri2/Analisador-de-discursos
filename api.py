from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app import (
    _detect_speaker_name,
    _detect_speech_year,
    _fetch_youtube_as_srt_bytes,
    _read_subtitle_text,
)
from src.adapters.analysis_gateway import (
    create_speech_analysis_use_case,
    list_corpus_media_files,
    persist_uploaded_media,
)
from src.domain.entities import AlgorithmMode, AnalysisRequest

logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(name)s - %(message)s")
logger = logging.getLogger("api.auditoria")

app = FastAPI(title="API Auditoría Forense de Discursos", version="1.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
use_case = create_speech_analysis_use_case()


class AnalyzeSpeechPayload(BaseModel):
    video_path: Optional[str] = None
    youtube_url: Optional[str] = None
    speaker: Optional[str] = None
    architecture: str = "supervisor"
    algorithm_mode: str = "heuristic"
    speech_year: Optional[int] = Field(default=None, ge=2016, le=2026)
    output_dir: str = "results"


@app.get("/")
def health_check():
    return {
        "estado": "activo",
        "servicio": "API Auditoría Forense de Discursos",
        "arquitecturas_soportadas": list(use_case.SUPPORTED_ARCHITECTURES),
    }


@app.get("/api/videos", response_model=List[str])
def listar_videos():
    return list_corpus_media_files("videos")


ALLOWED_UPLOAD_EXTENSIONS = {".srt", ".vtt", ".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}
MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB


@app.post("/api/upload")
async def subir_archivo(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Nombre de archivo inválido.")
    safe_name = Path(file.filename).name
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Extensión no permitida ({ext or 'sin extensión'}). Usa: {', '.join(sorted(ALLOWED_UPLOAD_EXTENSIONS))}.",
        )
    content = await file.read()
    if not content or not content.strip():
        raise HTTPException(status_code=400, detail="El archivo está vacío o no contiene texto/datos válidos.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="El archivo excede el tamaño máximo permitido (100 MB).")
    ruta_guardada = persist_uploaded_media(safe_name, content)
    return {"video_path": ruta_guardada, "filename": safe_name}


@app.post("/api/analizar")
def analizar_discurso(payload: AnalyzeSpeechPayload):
    try:
        yt_url = (payload.youtube_url or "").strip()
        if yt_url:
            yt_filename, yt_bytes = _fetch_youtube_as_srt_bytes(yt_url)
            target_path = persist_uploaded_media(yt_filename, yt_bytes)
        elif payload.video_path:
            target_path = payload.video_path
            if not Path(target_path).exists():
                raise HTTPException(status_code=404, detail=f"No se encontró: '{target_path}'")
        else:
            raise HTTPException(status_code=400, detail="Envía 'youtube_url' o 'video_path'.")

        preview = _read_subtitle_text(target_path)
        detected_speaker, _ = _detect_speaker_name(
            youtube_url=yt_url, filename=Path(target_path).name, transcript_text=preview, manual_speaker=payload.speaker or ""
        )
        detected_year, _ = _detect_speech_year(
            youtube_url=yt_url, filename=Path(target_path).name, transcript_text=preview, speaker=detected_speaker or (payload.speaker or "")
        )
        final_year = payload.speech_year if payload.speech_year is not None else detected_year
        modo = AlgorithmMode.ML if payload.algorithm_mode.lower() == "ml" else AlgorithmMode.HEURISTIC

        request = AnalysisRequest(
            video_path=target_path,
            speaker=detected_speaker,
            architecture=payload.architecture,
            output_dir=payload.output_dir,
            algorithm_mode=modo,
            verbose=False,
            speech_year=int(final_year),
        )
        data = asdict(use_case.execute(request))
        data["resolved_year"] = int(final_year)
        return data
    except HTTPException:
        raise
    except (ValueError, RuntimeError) as err:
        raise HTTPException(status_code=400, detail=str(err))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class HitlDecisionPayload(BaseModel):
    video_path: str
    decision: str = "APPROVED"
    reviewer: str = "Auditor Forense"
    comment: str = ""


@app.post("/api/hitl/decision")
def resolver_hitl(payload: HitlDecisionPayload):
    stem = Path(payload.video_path).stem
    pending_file = Path("results") / stem / "hitl_pending.json"
    if not pending_file.exists():
        raise HTTPException(status_code=404, detail="No hay una revisión HITL pendiente para este discurso.")
    import json
    state = json.loads(pending_file.read_text(encoding="utf-8"))
    decision = payload.decision.upper()
    if decision not in ("APPROVED", "REJECTED"):
        raise HTTPException(status_code=400, detail="La decisión HITL debe ser 'APPROVED' o 'REJECTED'.")
    state["hitl_reviewer"] = payload.reviewer.strip() or "Auditor Forense"
    state["hitl_status"] = decision
    state["hitl_approved"] = decision == "APPROVED"
    if decision == "REJECTED":
        pending_file.unlink(missing_ok=True)
        return {
            "architecture": "supervisor-hitl",
            "hitl_approved": False,
            "hitl_status": "REJECTED",
            "hitl_reviewer": state["hitl_reviewer"],
            "verdict": state.get("verdict") or {},
            "errors": [f"Auditoría rechazada por {state['hitl_reviewer']}: {payload.comment or 'Sin observaciones'}"],
        }
    from src.agentes.report_agent import report_generator_agent
    rep = report_generator_agent(state)
    state.update(rep)
    pending_file.unlink(missing_ok=True)
    return {
        "architecture": "supervisor-hitl",
        "hitl_approved": True,
        "hitl_status": "APPROVED",
        "hitl_reviewer": state["hitl_reviewer"],
        "hitl_checkpoint": "pre_report_approval",
        "verdict": state.get("verdict") or {},
        "report_html_path": (state.get("report") or {}).get("html"),
        "report_json_path": (state.get("report") or {}).get("json"),
        "sector_audit_cards": state.get("sector_audit_cards") or [],
        "supervisor_metrics": state.get("supervisor_metrics"),
        "supervisor_trace": state.get("supervisor_trace") or [],
    }


@app.get("/api/reporte-html", response_class=HTMLResponse)
def obtener_ultimo_reporte_html(path: str):
    archivo_html = Path(path)
    if not archivo_html.exists():
        raise HTTPException(status_code=404, detail="Reporte HTML no encontrado.")
    return HTMLResponse(content=archivo_html.read_text(encoding="utf-8"))

