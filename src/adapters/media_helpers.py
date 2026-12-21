"""Adaptadores de utilidades multimedia, subtítulos, YouTube y autodetección.

Desacopla la lógica de extracción de metadatos de YouTube y detección de orador/año
respecto de cualquier framework de presentación (Streamlit o FastAPI).
"""
from __future__ import annotations

import json
import re
import urllib.request
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from youtube_transcript_api import YouTubeTranscriptApi

from src.domain.periods import government_start_year, year_from_text


def _extract_youtube_id(url_or_id: str) -> str | None:
    """Extrae el ID de 11 caracteres desde cualquier URL o ID de YouTube."""
    match = re.search(r"(?:v=|youtu\.be\/|embed\/|shorts\/)([0-9A-Za-z_-]{11})", url_or_id.strip())
    if match:
        return match.group(1)
    cleaned = url_or_id.strip()
    return cleaned if re.fullmatch(r"[0-9A-Za-z_-]{11}", cleaned) else None


@lru_cache(maxsize=64)
def _youtube_metadata(video_id: str) -> dict:
    """Título y año de publicación del video (oEmbed + página del video), con caché."""
    metadata = {"title": "", "upload_year": None}
    try:
        oembed_url = f"https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v={video_id}&format=json"
        with urllib.request.urlopen(oembed_url, timeout=8) as response:
            metadata["title"] = json.loads(response.read().decode("utf-8")).get("title", "")
    except Exception:
        pass
    try:
        request = urllib.request.Request(
            f"https://www.youtube.com/watch?v={video_id}",
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Accept-Language": "es-PE,es;q=0.9"},
        )
        with urllib.request.urlopen(request, timeout=8) as response:
            page = response.read().decode("utf-8", errors="ignore")
        match = re.search(r'"(?:uploadDate|publishDate)":"(\d{4})-\d{2}-\d{2}', page)
        if match:
            metadata["upload_year"] = int(match.group(1))
    except Exception:
        pass
    return metadata


def _detect_speaker_name(
    *,
    youtube_url: str = "",
    filename: str = "",
    transcript_text: str = "",
    manual_speaker: str = "",
    detected_year: int | None = None,
) -> tuple[str | None, str]:
    """Detecta el orador priorizando: manual > título YouTube > archivo > transcripción > año."""
    if manual_speaker and manual_speaker.strip():
        return manual_speaker.strip(), "ingresado manualmente"
    vid = _extract_youtube_id(youtube_url) if youtube_url.strip() else None
    yt_title = _youtube_metadata(vid).get("title", "") if vid else ""
    candidates = [
        ("Dina Boluarte", ["dina boluarte", "boluarte"]),
        ("Pedro Castillo", ["pedro castillo", "castillo"]),
        ("Francisco Sagasti", ["francisco sagasti", "sagasti"]),
        ("Martín Vizcarra", ["martín vizcarra", "martin vizcarra", "vizcarra"]),
        ("Pedro Pablo Kuczynski", ["pedro pablo kuczynski", "kuczynski", "ppk"]),
        ("Keiko Fujimori", ["keiko fujimori", "fujimori"]),
        ("Ollanta Humala", ["ollanta humala", "humala"]),
    ]
    for source_label, text in (
        ("título del enlace de YouTube", yt_title),
        ("nombre del archivo", filename),
        ("transcripción", transcript_text[:4000]),
    ):
        haystack = (text or "").lower()
        if not haystack.strip():
            continue
        for canonical, aliases in candidates:
            if any(re.search(rf"(?<![a-z0-9]){re.escape(a)}(?![a-z0-9])", haystack) for a in aliases):
                return canonical, f"detectado automáticamente ({source_label})"
    if detected_year:
        if detected_year >= 2023:
            return "Dina Boluarte", f"deducido por periodo ({detected_year})"
        if detected_year == 2022:
            return "Pedro Castillo", f"deducido por periodo ({detected_year})"
        if detected_year == 2021:
            return "Francisco Sagasti", f"deducido por periodo ({detected_year})"
        if detected_year in (2019, 2020):
            return "Martín Vizcarra", f"deducido por periodo ({detected_year})"
        if detected_year in (2016, 2017, 2018):
            return "Pedro Pablo Kuczynski", f"deducido por periodo ({detected_year})"
    return None, "no especificado"


def _detect_speech_year(
    *,
    youtube_url: str = "",
    filename: str = "",
    transcript_text: str = "",
    speaker: str = "",
) -> tuple[int, str]:
    """Deduce el año del discurso a partir del origen y, si no hay pistas, usa el año actual."""
    video_id = _extract_youtube_id(youtube_url) if youtube_url else None
    if video_id:
        info = _youtube_metadata(video_id)
        if info["upload_year"]:
            return int(info["upload_year"]), "fecha de publicación del video"
        hinted = year_from_text(youtube_url, info["title"])
        if hinted:
            return hinted, "título del enlace de YouTube"
    hinted = year_from_text(filename)
    if hinted:
        return hinted, "nombre del archivo"
    hinted = year_from_text(transcript_text)
    if hinted:
        return hinted, "transcripción"
    start_year = government_start_year(speaker)
    if start_year:
        return start_year, f"inicio del gobierno de {speaker.strip()}"
    return datetime.now().year, "año actual (sin pistas en el origen)"


def _read_subtitle_text(path: str) -> str:
    """Lee los primeros caracteres de un subtítulo para buscar referencias de año."""
    subtitle = Path(path)
    if subtitle.suffix.lower() not in (".srt", ".vtt"):
        return ""
    try:
        return subtitle.read_text(encoding="utf-8", errors="ignore")[:20_000]
    except OSError:
        return ""


def _seconds_to_srt_time(seconds: float) -> str:
    """Convierte segundos flotantes al formato de tiempo estándar SRT (HH:MM:SS,mmm)."""
    total_ms = int(round(max(0.0, seconds) * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _fetch_youtube_as_srt_bytes(url_or_id: str) -> tuple[str, bytes]:
    """Descarga los subtítulos de YouTube y agrupa fragmentos cortos en bloques con contexto completo."""
    video_id = _extract_youtube_id(url_or_id)
    if not video_id:
        raise ValueError("El enlace de YouTube no tiene un ID de video válido.")

    try:
        ytt_api = YouTubeTranscriptApi()
        transcript = ytt_api.fetch(video_id, languages=["es", "es-419", "es-PE", "en"])
    except Exception as exc:
        err_msg = str(exc)
        if "RequestBlocked" in type(exc).__name__ or "blocking requests" in err_msg:
            raise RuntimeError(
                "YouTube bloqueó temporalmente la descarga directa desde la IP del servidor en la nube. "
                "Para auditar este discurso ahora mismo: selecciona '📂 Corpus local (videos/)' "
                "o sube su archivo de subtítulos (.srt) en '⬆️ Subir archivo (.mp4 / .srt)'."
            ) from exc
        if "TranscriptsDisabled" in type(exc).__name__ or "NoTranscriptFound" in type(exc).__name__:
            raise RuntimeError(
                "Este video de YouTube no tiene subtítulos públicos disponibles en español ni inglés. "
                "Usa el corpus local o sube un archivo .srt."
            ) from exc
        if "VideoUnavailable" in type(exc).__name__ or "InvalidVideoId" in type(exc).__name__:
            raise RuntimeError(
                "El video de YouTube no está disponible o el enlace es inválido. "
                "Verifica la URL, usa el corpus local o sube un archivo .srt."
            ) from exc
        raise RuntimeError(
            "No se pudieron obtener los subtítulos del video de YouTube en este momento. "
            "Para continuar con la auditoría, usa el corpus local o sube un archivo .srt."
        ) from exc

    grouped_blocks: list[tuple[float, float, str]] = []
    buf_texts: list[str] = []
    block_start: float | None = None
    block_end: float = 0.0

    for entry in transcript:
        start_sec = float(getattr(entry, "start", 0.0) if not isinstance(entry, dict) else entry.get("start", 0.0))
        dur_sec = float(getattr(entry, "duration", 3.0) if not isinstance(entry, dict) else entry.get("duration", 3.0))
        raw_text = str(getattr(entry, "text", "") if not isinstance(entry, dict) else entry.get("text", ""))
        clean_text = re.sub(r"\[.*?\]", "", raw_text).replace("\n", " ").strip()
        if not clean_text:
            continue

        if block_start is None:
            block_start = start_sec
        buf_texts.append(clean_text)
        block_end = start_sec + max(dur_sec, 1.0)

        elapsed = block_end - block_start
        ends_sentence = clean_text.endswith((".", "!", "?"))
        if (elapsed >= 22.0 and ends_sentence) or elapsed >= 30.0 or len(" ".join(buf_texts)) >= 320:
            grouped_blocks.append((block_start, block_end, " ".join(buf_texts)))
            buf_texts = []
            block_start = None

    if buf_texts and block_start is not None:
        grouped_blocks.append((block_start, block_end, " ".join(buf_texts)))

    srt_lines = [
        f"{idx}\n{_seconds_to_srt_time(s)} --> {_seconds_to_srt_time(e)}\n{txt}\n"
        for idx, (s, e, txt) in enumerate(grouped_blocks, start=1)
    ]

    if not srt_lines:
        raise ValueError("El video no contiene subtítulos disponibles para extraer.")

    return f"youtube_{video_id}.srt", "\n".join(srt_lines).encode("utf-8")
