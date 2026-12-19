"""Referencia temporal de los gobiernos del Perú (2016 en adelante).

Sirve para anclar la evidencia RAG al periodo del discurso: un benchmark solo es
comparable si se formuló en el año N ± 1, y el orador permite identificar el gobierno.
Vive en la capa de dominio porque es dato de referencia puro, sin dependencias externas.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Optional

# (nombre canónico, año de inicio, año de fin)
GOVERNMENT_WINDOWS = (
    ("PPK", 2016, 2018),
    ("Martín Vizcarra", 2018, 2020),
    ("Francisco Sagasti", 2020, 2021),
    ("Pedro Castillo", 2021, 2022),
    ("Dina Boluarte", 2022, 2026),
    ("Keiko Fujimori", 2026, 2031),
)

SPEAKER_ALIASES = {
    "ppk": "PPK",
    "kuczynski": "PPK",
    "vizcarra": "Martín Vizcarra",
    "sagasti": "Francisco Sagasti",
    "castillo": "Pedro Castillo",
    "boluarte": "Dina Boluarte",
    "fujimori": "Keiko Fujimori",
}

_YEAR_PATTERN = re.compile(r"(?<![0-9])(19\d{2}|20\d{2})(?![0-9])")


def normalize_name(raw_text: Optional[str]) -> str:
    """Normaliza un nombre propio a minúsculas sin tildes ni signos."""
    decomposed = unicodedata.normalize("NFD", (raw_text or "").lower())
    without_accents = "".join(char for char in decomposed if unicodedata.category(char) != "Mn")
    return " ".join(re.findall(r"[a-z0-9]+", without_accents))


def government_for_speaker(speaker: Optional[str]) -> Optional[str]:
    """Gobierno canónico asociado a un orador, tolerante a nombres completos o alias."""
    normalized = normalize_name(speaker)
    if not normalized:
        return None
    for alias, canonical in SPEAKER_ALIASES.items():
        if alias in normalized:
            return canonical
    return None


def government_start_year(speaker: Optional[str]) -> Optional[int]:
    """Año de inicio del gobierno del orador, si se reconoce."""
    government = government_for_speaker(speaker)
    for name, start, _end in GOVERNMENT_WINDOWS:
        if name == government:
            return start
    return None


def year_from_text(*texts: str) -> Optional[int]:
    """Primer año (19xx/20xx) encontrado en los textos, en orden de prioridad."""
    for text in texts:
        match = _YEAR_PATTERN.search(text or "")
        if match:
            return int(match.group(1))
    return None
