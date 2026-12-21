from __future__ import annotations

import json
import logging
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from src.adapters.media_helpers import (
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

app = FastAPI(title="API Auditoría Forense de Discursos", version="1.2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
use_case = create_speech_analysis_use_case()

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

try:
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR)) if TEMPLATES_DIR.is_dir() else None
except Exception:  # noqa: BLE001 — degradación controlada si jinja2 no está instalado
    templates = None

WEB_ARCHITECTURES = [
    {"key": "supervisor", "label": "Supervisor Multi-Agente (Clean Architecture — Hub & Spoke)"},
    {"key": "supervisor-hitl", "label": "Supervisor + Human-in-the-Loop (HITL)"},
    {"key": "pipeline", "label": "Pipeline Paralelo / Secuencial"},
    {"key": "plan-and-execute", "label": "Plan-and-Execute (Planner / Executor / Replanner)"},
]


def _web_context() -> dict:
    return {
        "architectures": WEB_ARCHITECTURES,
        "corpus_files": list_corpus_media_files("videos"),
        "app_version": app.version,
        "min_year": 2016,
        "max_year": 2026,
    }


class AnalyzeSpeechPayload(BaseModel):
    video_path: Optional[str] = None
    youtube_url: Optional[str] = None
    speaker: Optional[str] = None
    architecture: str = "supervisor"
    algorithm_mode: str = "heuristic"
    speech_year: Optional[int] = Field(default=None, ge=2016, le=2026)
    output_dir: str = "results"


def _health_payload() -> dict:
    return {
        "estado": "activo",
        "servicio": "API Auditoría Forense de Discursos",
        "arquitecturas_soportadas": list(use_case.SUPPORTED_ARCHITECTURES),
    }


@app.get("/", response_model=None)
def health_check(request: Request = None):  # type: ignore[assignment]
    accept = request.headers.get("accept", "") if request is not None else ""
    if request is not None and "text/html" in accept and templates is not None:
        return templates.TemplateResponse(request=request, name="index.html", context=_web_context())
    return _health_payload()


@app.get("/api/health")
def api_health_check():
    return _health_payload()


@app.get("/app", response_class=HTMLResponse)
@app.get("/web", response_class=HTMLResponse)
def web_app(request: Request):
    if templates is None:
        raise HTTPException(status_code=503, detail="Plantillas Jinja2 no disponibles en este entorno.")
    return templates.TemplateResponse(request=request, name="index.html", context=_web_context())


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

        if payload.architecture == "supervisor-hitl":
            from src.config import cargar_config
            from src.orchestrator import analyze_video_pipeline

            cfg = deepcopy(cargar_config(None))
            judge_cfg = cfg.setdefault("judge", {})
            if modo == AlgorithmMode.HEURISTIC:
                judge_cfg["trained_model_path"] = None
            cfg["hitl_pending_mode"] = True
            cfg.setdefault("audit", {})["speech_year"] = int(final_year)

            raw_state = analyze_video_pipeline(
                video_path=target_path,
                config=cfg,
                output_dir=payload.output_dir,
                speaker=detected_speaker,
                verbose=False,
                architecture="supervisor-hitl",
                speech_year=int(final_year),
            )
            pending_file = _pending_file_for(target_path, payload.output_dir)
            pending_file.parent.mkdir(parents=True, exist_ok=True)
            pending_file.write_text(
                json.dumps(dict(raw_state), ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )
            return {
                "architecture": "supervisor-hitl",
                "video_path": raw_state.get("video", target_path),
                "speaker": raw_state.get("speaker") or detected_speaker or "Desconocido",
                "resolved_year": int(final_year),
                "verdict": raw_state.get("verdict") or {},
                "supervisor_metrics": raw_state.get("supervisor_metrics"),
                "supervisor_trace": list(raw_state.get("supervisor_trace") or []),
                "left_wing_evidence": list(raw_state.get("left_wing_evidence") or []),
                "right_wing_evidence": list(raw_state.get("right_wing_evidence") or []),
                "omitted_topics": list(raw_state.get("omitted_topics") or []),
                "sector_audit_cards": list(raw_state.get("sector_audit_cards") or []),
                "hitl_approved": False,
                "hitl_status": raw_state.get("hitl_status") or "PENDING",
                "hitl_checkpoint": raw_state.get("hitl_checkpoint") or "pre_report_approval",
                "hitl_reviewer": None,
                "report_html_path": None,
                "report_json_path": None,
                "report_html_content": "",
                "report_json_data": {},
                "logs": list(raw_state.get("logs") or []),
                "errors": list(raw_state.get("errors") or []),
            }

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


def _pending_file_for(video_path: str, output_dir: str = "results") -> Path:
    stem = Path(video_path).stem
    if not stem or stem in (".", "..") or "/" in stem or "\\" in stem:
        raise HTTPException(status_code=400, detail="Ruta de video inválida para HITL.")
    base_dir = Path(output_dir).resolve()
    target = (base_dir / stem / "hitl_pending.json").resolve()
    if base_dir not in target.parents:
        raise HTTPException(status_code=400, detail="Ruta de checkpoint HITL fuera del directorio permitido.")
    return target


class HitlDecisionPayload(BaseModel):
    video_path: str
    decision: str = "APPROVED"
    reviewer: str = "Auditor Forense"
    comment: str = ""
    output_dir: str = "results"


@app.post("/api/hitl/decision")
def resolver_hitl(payload: HitlDecisionPayload):
    pending_file = _pending_file_for(payload.video_path, payload.output_dir)
    if not pending_file.exists():
        raise HTTPException(status_code=404, detail="No hay una revisión HITL pendiente para este discurso.")
    state = json.loads(pending_file.read_text(encoding="utf-8"))
    decision = payload.decision.upper()
    if decision not in ("APPROVED", "REJECTED"):
        raise HTTPException(status_code=400, detail="La decisión HITL debe ser 'APPROVED' o 'REJECTED'.")
    reviewer = payload.reviewer.strip() or "Auditor Forense"
    comment = payload.comment.strip()
    state["hitl_reviewer"] = reviewer
    state["hitl_status"] = decision
    state["hitl_approved"] = decision == "APPROVED"
    state.setdefault("logs", []).append(
        f"[HITL] Decisión humana '{decision}' registrada por '{reviewer}'"
        + (f" ({comment})" if comment else "")
    )
    if decision == "REJECTED":
        pending_file.unlink(missing_ok=True)
        return {
            "architecture": "supervisor-hitl",
            "video_path": state.get("video", payload.video_path),
            "speaker": state.get("speaker") or "Desconocido",
            "resolved_year": state.get("speech_year"),
            "hitl_approved": False,
            "hitl_status": "REJECTED",
            "hitl_checkpoint": state.get("hitl_checkpoint") or "pre_report_approval",
            "hitl_reviewer": reviewer,
            "verdict": state.get("verdict") or {},
            "sector_audit_cards": state.get("sector_audit_cards") or [],
            "left_wing_evidence": state.get("left_wing_evidence") or [],
            "right_wing_evidence": state.get("right_wing_evidence") or [],
            "omitted_topics": state.get("omitted_topics") or [],
            "supervisor_metrics": state.get("supervisor_metrics"),
            "supervisor_trace": state.get("supervisor_trace") or [],
            "errors": [f"Auditoría rechazada por {reviewer}: {comment or 'Sin observaciones'}"],
        }
    from src.agentes.report_agent import report_generator_agent
    rep = report_generator_agent(state)
    state.update(rep)
    pending_file.unlink(missing_ok=True)
    html_path = (state.get("report") or {}).get("html")
    json_path = (state.get("report") or {}).get("json")
    html_content = Path(html_path).read_text(encoding="utf-8") if html_path and Path(html_path).exists() else ""
    json_data = json.loads(Path(json_path).read_text(encoding="utf-8")) if json_path and Path(json_path).exists() else {}
    return {
        "architecture": "supervisor-hitl",
        "video_path": state.get("video", payload.video_path),
        "speaker": state.get("speaker") or "Desconocido",
        "resolved_year": state.get("speech_year"),
        "hitl_approved": True,
        "hitl_status": "APPROVED",
        "hitl_reviewer": reviewer,
        "hitl_checkpoint": "pre_report_approval",
        "verdict": state.get("verdict") or {},
        "report_html_path": html_path,
        "report_json_path": json_path,
        "report_html_content": html_content,
        "report_json_data": json_data,
        "sector_audit_cards": state.get("sector_audit_cards") or [],
        "left_wing_evidence": state.get("left_wing_evidence") or [],
        "right_wing_evidence": state.get("right_wing_evidence") or [],
        "omitted_topics": state.get("omitted_topics") or [],
        "supervisor_metrics": state.get("supervisor_metrics"),
        "supervisor_trace": state.get("supervisor_trace") or [],
        "errors": list(state.get("errors") or []),
    }


@app.get("/api/reporte-html", response_class=HTMLResponse)
def obtener_ultimo_reporte_html(path: str):
    archivo_html = Path(path)
    if not archivo_html.exists():
        raise HTTPException(status_code=404, detail="Reporte HTML no encontrado.")
    return HTMLResponse(content=archivo_html.read_text(encoding="utf-8"))

