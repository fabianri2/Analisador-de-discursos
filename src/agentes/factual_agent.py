"""Agente de Auditoría Factual (RAG Sectorial): cruza afirmaciones del discurso con ChromaDB por sector, cumplimiento actual e hitos."""
from __future__ import annotations

import os
import re
import unicodedata
from collections import Counter
from typing import Dict, List, Any
import numpy as np

try:
    import chromadb
except ImportError:
    chromadb = None

from ..domain.periods import (
    GOVERNMENT_WINDOWS,
    SPEAKER_ALIASES,
    government_for_speaker as _speaker_government,
    normalize_name as _normalize_person_name,
)
from ..state import SpeechAnalysisState

AGENT_NAME = "FactualAlignment"
REITERATION_FACTOR = 0.45
CHROMA_DB_PATH = os.path.join("data_storage", "vector_chroma")
CHROMA_COLLECTION_NAME = "political_discourse_sources"

# Mapeo de palabras clave para clasificar automáticamente el sector de cada segmento del discurso
SECTOR_CLASSIFIERS = [
    {
        "sector": "Reforma Constitucional",
        "fact_target": 0.90,
        "keywords": [
            "adelanto de elecciones", "elecciones generales", "comicios generales",
            "recorte del periodo", "recorto el periodo", "convoque a elecciones",
            "reforma total de la constitucion", "asamblea constituyente",
            "reforma constitucional", "comision de constitucion", "constitucion"
        ],
    },
    {
        "sector": "Seguridad",
        "fact_target": 0.78,
        "keywords": [
            "policia nacional", "paz social", "estado de emergencia", "orden interno",
            "bloqueos", "muertos", "fallecidos", "violencia", "seguridad ciudadana",
            "delincuencia", "fuerzas armadas", "protestas"
        ],
    },
    {
        "sector": "Economía",
        "fact_target": 0.82,
        "keywords": [
            "producto bruto interno", "pbi", "presupuesto publico", "presupuesto nacional",
            "inversion publica", "deficit fiscal", "crecimiento economico", "economia",
            "inflacion", "con punche peru", "reactivacion", "empleo", "millones de soles"
        ],
    },
    {
        "sector": "Salud",
        "fact_target": 0.76,
        "keywords": [
            "salud", "hospital", "hospitales", "posta", "essalud", "minsa",
            "medicamentos", "medicina", "atencion medica", "sis", "medicos"
        ],
    },
    {
        "sector": "Educación",
        "fact_target": 0.75,
        "keywords": [
            "educacion", "colegio", "colegios", "escuela", "escuelas", "universidad",
            "docentes", "maestros", "minedu", "becas", "aulas", "ano escolar"
        ],
    },
    {
        "sector": "Agro",
        "fact_target": 0.77,
        "keywords": [
            "agricultura", "agro", "riego", "sequia", "sequias", "fertilizantes",
            "campesino", "agricultores", "midagri", "cosecha", "hidrico", "heladas"
        ],
    },
    {
        "sector": "Minería e Inversiones",
        "fact_target": 0.74,
        "keywords": [
            "mineria", "minero", "corredor minero", "cobre", "inversion privada",
            "proyectos mineros", "minem", "canon minero", "exploracion"
        ],
    },
    {
        "sector": "Infraestructura y Transportes",
        "fact_target": 0.79,
        "keywords": [
            "infraestructura", "carreteras", "obras publicas", "reconstruccion",
            "fenomeno el nino", "inundaciones", "mtc", "puentes", "ejecucion presupuestal",
            "aeropuerto", "tren", "transporte"
        ],
    },
]

# Alias de compatibilidad retroactiva para el nodo Plan-and-Execute y benchmarks clásicos
FACTUAL_BENCHMARKS = [
    {
        "keywords": [
            "adelanto de elecciones", "elecciones generales", "comicios generales",
            "recorte del periodo", "recorto el periodo", "convoque a elecciones",
        ],
        "topic": "Cronograma Electoral y Mandato Presidencial",
        "fact_target": 0.90,
        "source": "JNE / ONPE / Diario Oficial El Peruano (Registro de Comicios 2023)",
        "audit_note": "La promesa categórica de elecciones generales en 2023 y recorte de mandato no se concretó formalmente en el año fiscal auditado."
    },
    {
        "keywords": [
            "reforma total de la constitucion", "asamblea constituyente",
            "reforma constitucional", "comision de constitucion",
        ],
        "topic": "Reforma Constitucional",
        "fact_target": 0.78,
        "source": "Archivo Digital de la Legislatura del Congreso de la República (2023)",
        "audit_note": "La iniciativa de reforma total de la carta de 1993 no superó las comisiones dictaminadoras ni fue promulgada."
    },
    {
        "keywords": [
            "producto bruto interno", "pbi", "presupuesto publico", "presupuesto nacional",
            "inversion publica", "deficit fiscal", "crecimiento economico",
            "obras publicas", "millones de soles", "ejecucion presupuestal",
        ],
        "topic": "Consistencia Macroeconómica y Presupuestal MEF/BCRP",
        "fact_target": 0.82,
        "source": "BCRP (Memoria Anual 2023) / MEF (Marco Macroeconómico Multianual 2024-2027)",
        "audit_note": "El PBI oficial cerró en recesión (-0.6%), la inversión privada cayó -7.2% y el déficit fiscal (2.8%) perforó el techo de la regla fiscal."
    },
    {
        "keywords": [
            "policia nacional", "paz social", "estado de emergencia", "orden interno",
            "bloqueos", "muertos", "fallecidos", "violencia",
        ],
        "topic": "Seguridad y Paz Social",
        "fact_target": 0.72,
        "source": "Defensoría del Pueblo (Reporte de Conflictos Sociales Enero-Marzo 2023)",
        "audit_note": "Los registros oficiales constataron 49 civiles fallecidos en enfrentamientos y paralización de corredores viales clave."
    },
] + [
    {"topic": f"Sector {item['sector']}", "keywords": item["keywords"], "fact_target": item["fact_target"], "source": f"ChromaDB RAG - {item['sector']}", "audit_note": f"Auditoría sectorial {item['sector']}"}
    for item in SECTOR_CLASSIFIERS
]


# Sectores críticos que se auditan por omisión si no se mencionan en todo el discurso
CRITICAL_OMISSION_SECTORS = {
    "Salud Pública y Hospitales": ["salud", "hospital", "posta", "essalud", "minsa", "medicamentos"],
    "Desarrollo Territorial y Regiones": ["sierra", "andina", "andes", "regiones", "descentralizacion", "provincias", "puno", "cusco", "ayacucho"],
    "Educación e Infraestructura Escolar": ["educacion", "colegio", "escuela", "universidad", "docentes", "minedu"],
    "Reactivación Agraria e Hídrica": ["agricultura", "agro", "riego", "sequia", "fertilizantes", "campesino"],
    "Minería e Inversiones": ["mineria", "minero", "corredor minero", "inversion privada", "minem"],
    "Infraestructura y Prevención Climática": ["infraestructura", "carreteras", "reconstruccion", "fenomeno el nino", "mtc"],
}


def _normalize_for_matching(raw_text: str) -> str:
    decomposed = unicodedata.normalize("NFD", raw_text.lower())
    without_accents = "".join(char for char in decomposed if unicodedata.category(char) != "Mn")
    tokens = re.findall(r"[a-z0-9]+", without_accents)
    return " " + " ".join(tokens) + " "


def _keyword_pattern(keyword: str) -> re.Pattern:
    normalized = _normalize_for_matching(keyword).strip()
    body = r"\s+".join(re.escape(token) for token in normalized.split())
    return re.compile(rf"(?<![a-z0-9]){body}(?:s|es)?(?![a-z0-9])")


SECTOR_PATTERNS = [
    (item, [_keyword_pattern(kw) for kw in item["keywords"]])
    for item in SECTOR_CLASSIFIERS
]


def _slugify_topic(topic: str) -> str:
    return "_".join(_normalize_for_matching(topic).split())


def _classify_segment_sector(segment_text: str) -> Dict[str, Any] | None:
    normalized_text = _normalize_for_matching(segment_text)
    matched = [
        item
        for item, patterns in SECTOR_PATTERNS
        if any(pattern.search(normalized_text) for pattern in patterns)
    ]
    return max(matched, key=lambda x: x["fact_target"]) if matched else None

def _find_matching_benchmarks(segment_text: str) -> List[Dict[str, Any]]:
    """Alias de compatibilidad retroactiva para el nodo Plan-and-Execute."""
    normalized_text = _normalize_for_matching(segment_text)
    return [
        {
            "topic": f"Sector {item['sector']}",
            "keywords": item["keywords"],
            "fact_target": item["fact_target"],
            "source": f"ChromaDB RAG - {item['sector']}",
            "audit_note": f"Auditoría sectorial {item['sector']}",
        }
        for item, patterns in SECTOR_PATTERNS
        if any(pattern.search(normalized_text) for pattern in patterns)
    ]

def _map_segments_by_id(agent_metrics_block: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    if not isinstance(agent_metrics_block, dict):
        return {}
    return {row["id"]: row for row in agent_metrics_block.get("by_segment", [])}


def _get_chroma_collection():
    if chromadb is None or not os.path.exists(CHROMA_DB_PATH):
        return None
    try:
        client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        return client.get_or_create_collection(name=CHROMA_COLLECTION_NAME)
    except Exception:
        return None


_YEAR_PATTERN = re.compile(r"\b(19\d{2}|20\d{2})\b")
_GOVERNMENT_PATTERN = re.compile(r"Gobierno (?:de transici[oó]n )?de ([^:]{3,60}):")


def _benchmark_years(metadata: Dict[str, Any]) -> List[int]:
    """Años de los hitos del benchmark (ancla del periodo auditado)."""
    years: List[int] = []
    for field in ("hito_1", "hito_2", "hito_3"):
        years.extend(int(match.group(1)) for match in _YEAR_PATTERN.finditer(str(metadata.get(field, ""))))
    return sorted(set(years))


def _benchmark_period(metadata: Dict[str, Any]) -> Dict[str, int] | None:
    years = _benchmark_years(metadata)
    return {"from": years[0], "to": years[-1]} if years else None


def _benchmark_government(document: str, metadata: Dict[str, Any]) -> str | None:
    """Gobierno del benchmark: por el nombre en su texto o por el año de sus hitos."""
    match = _GOVERNMENT_PATTERN.search(str(document or ""))
    if match:
        normalized = _normalize_person_name(match.group(1))
        for alias, canonical in SPEAKER_ALIASES.items():
            if alias in normalized:
                return canonical
        return match.group(1).strip()
    period = _benchmark_period(metadata)
    if period:
        for canonical, start, end in GOVERNMENT_WINDOWS:
            if start <= period["to"] <= end:
                return canonical
    return None


def _resolve_speech_year(state: Any) -> int | None:
    """Año del discurso (N): explícito en el estado, en la configuración, o inferido del texto."""
    if not isinstance(state, dict):
        return None
    explicit = state.get("speech_year")
    if explicit:
        try:
            return int(explicit)
        except (TypeError, ValueError):
            pass
    configured = ((state.get("config") or {}).get("audit") or {}).get("speech_year")
    if configured:
        try:
            return int(configured)
        except (TypeError, ValueError):
            pass
    text = state.get("transcribed_text") or " ".join(
        str(segment.get("text", "")) for segment in state.get("segments") or []
    )
    years = [int(match.group(1)) for match in _YEAR_PATTERN.finditer(text)]
    return Counter(years).most_common(1)[0][0] if years else None


BENCHMARK_YEAR_TOLERANCE = 1


def _benchmark_covers_period(period: Dict[str, int] | None, speech_year: int | None) -> bool:
    """El benchmark debe corresponder al año de la promesa (N ± 1), no a cualquier año citado.

    Un hito de "Actualidad ... en 2024" no convierte un benchmark de 2018 en evidencia de 2023:
    lo que ancla la comparación es el año en que se formuló la promesa (primer hito).
    """
    if not period or not speech_year:
        return False
    return abs(period["from"] - speech_year) <= BENCHMARK_YEAR_TOLERANCE


def _select_benchmark(candidates: List[Dict[str, Any]], speaker_government: str | None,
                      speech_year: int | None) -> Dict[str, Any] | None:
    """Elige el benchmark compatible con el gobierno y el periodo del discurso.

    Regla: si se conoce el año del discurso, el benchmark debe formularse en N ± 1;
    entre los compatibles se prefiere el mismo gobierno, luego el año más cercano y
    finalmente la menor distancia vectorial. Sin año, se exige coincidencia de
    gobierno cuando se conoce el orador. Si nada resulta compatible se devuelve
    ``None`` (no se reutiliza evidencia de otro periodo).
    """
    if not candidates:
        return None

    if speech_year:
        compatible = [item for item in candidates if _benchmark_covers_period(item["period"], speech_year)]
        if not compatible:
            return None
        same_government = [
            item for item in compatible if speaker_government and item["government"] == speaker_government
        ]
        pool = same_government or compatible
        return min(
            pool,
            key=lambda item: (abs(item["period"]["from"] - speech_year), item["distance"]),
        )

    if speaker_government:
        same_government = [item for item in candidates if item["government"] == speaker_government]
        return min(same_government, key=lambda item: item["distance"]) if same_government else None

    return min(candidates, key=lambda item: item["distance"])


def _missing_benchmark(sector: str, speech_year: int | None, reason: str) -> Dict[str, Any]:
    """Benchmark vacío explícito: declarar la ausencia es preferible a reutilizar otro periodo."""
    period_label = f"{speech_year}-{speech_year + 1}" if speech_year else "el periodo del discurso"
    note = (
        f"No hay benchmark oficial indexado que cubra {period_label} para el sector {sector}. "
        "El corpus vectorial cubre los gobiernos de 2016 a 2023; no se reutiliza evidencia de otro periodo."
    )
    return {
        "source": "Sin benchmark indexado para el periodo",
        "audit_note": f"{note} ({reason})",
        "estado_actual": "Sin datos",
        "evidencia_actual": note,
        "timeline": [],
        "benchmark_period": None,
        "benchmark_government": None,
        "coherencia": "sin_benchmark",
    }


def _query_official_sector_benchmark(collection, query_text: str, sector: str,
                                     speaker: str | None = None,
                                     speech_year: int | None = None) -> Dict[str, Any]:
    """Recupera el benchmark oficial del sector compatible con el periodo del discurso."""
    if collection is None:
        return _missing_benchmark(sector, speech_year, "sin colección ChromaDB disponible")
    try:
        results = collection.query(
            query_texts=[query_text or sector],
            n_results=min(20, max(1, collection.count())),
            where={"$and": [{"tipo": "benchmark_oficial"}, {"sector": sector}]},
        )
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
    except Exception:
        return _missing_benchmark(sector, speech_year, "consulta vectorial fallida")

    candidates = [
        {
            "document": document,
            "metadata": metadata,
            "distance": float(distances[position]) if position < len(distances) else 0.0,
            "government": _benchmark_government(document, metadata),
            "period": _benchmark_period(metadata),
        }
        for position, (document, metadata) in enumerate(zip(documents, metadatas))
    ]

    selected = _select_benchmark(candidates, _speaker_government(speaker), speech_year)
    if selected is None:
        return _missing_benchmark(sector, speech_year, "ningún benchmark del corpus cubre el periodo")

    metadata = selected["metadata"]
    timeline = [
        hito for hito in (metadata.get("hito_1", ""), metadata.get("hito_2", ""), metadata.get("hito_3", "")) if hito
    ]
    speaker_government = _speaker_government(speaker)
    if speech_year and _benchmark_covers_period(selected["period"], speech_year):
        coherencia = "periodo_verificado"
    elif speaker_government and selected["government"] == speaker_government:
        coherencia = "gobierno_verificado"
    else:
        coherencia = "sin_verificacion_periodo"
    return {
        "source": metadata.get("fuente", f"Registros Oficiales Sector {sector}"),
        "audit_note": f"{selected['document']} — Evidencia: {metadata.get('evidencia_actual', '')}",
        "estado_actual": metadata.get("estado_actual", "Parcial"),
        "evidencia_actual": metadata.get("evidencia_actual", ""),
        "timeline": timeline,
        "benchmark_period": selected["period"],
        "benchmark_government": selected["government"],
        "coherencia": coherencia,
    }


def _query_spectrum_evidence(collection, query_text: str, sector: str, spectrum: str, n_results: int = 1) -> List[Dict[str, Any]]:
    """Consulta en ChromaDB fuentes de prensa filtradas por sector y espectro político ('izquierda' o 'derecha')."""
    if collection is None or not query_text.strip():
        return []
    try:
        results = collection.query(
            query_texts=[query_text],
            n_results=n_results,
            where={"$and": [{"espectro": spectrum}, {"sector": sector}]}
        )
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        if not documents:
            results = collection.query(
                query_texts=[query_text],
                n_results=n_results,
                where={"espectro": spectrum}
            )
            documents = results.get("documents", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]
            distances = results.get("distances", [[]])[0]

        evidence_items = []
        for doc, meta, dist in zip(documents, metadatas, distances):
            evidence_items.append({
                "excerpt": doc,
                "source_channel": meta.get("fuente", "Fuente Web Indexada") if meta else "Fuente Web Indexada",
                "sector": meta.get("sector", sector) if meta else sector,
                "spectrum": spectrum,
                "similarity_score": round(float(1.0 / (1.0 + dist)), 4)
            })
        return evidence_items
    except Exception:
        return []
    

def _detect_omitted_sectors(full_text: str) -> List[str]:
    normalized_full = _normalize_for_matching(full_text)
    omitted = []
    for sector_label, keywords in CRITICAL_OMISSION_SECTORS.items():
        if not any(_keyword_pattern(kw).search(normalized_full) for kw in keywords):
            omitted.append(sector_label)
    return omitted


def build_sector_audit_payload(state: Dict[str, Any], rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Construye las secciones transversales de auditoría sectorial a partir de filas ya puntuadas.

    Es la pieza compartida por el agente factual (pipeline/supervisor) y el ejecutor
    Plan-and-Execute: toma los índices de discrepancia ya calculados por la arquitectura
    activa y deriva de ellos las tarjetas por sector, el contraste de espectro en ChromaDB
    y las omisiones críticas, de modo que cualquier arquitectura alimente el mismo dashboard.

    ``rows`` debe contener al menos ``id`` e ``index`` (0-100) por segmento.
    """
    speech_segments = state.get("segments") or []
    rows_by_id = {row.get("id"): row for row in rows if isinstance(row, dict)}
    chroma_collection = _get_chroma_collection()
    speaker_name = (state.get("speaker") or "").strip()
    speech_year = _resolve_speech_year(state)

    sector_by_segment = {
        segment.get("id"): _classify_segment_sector(str(segment.get("text", "")))
        for segment in speech_segments
    }

    anchor_segment_by_sector: Dict[str, int] = {}
    sector_mentions: Counter = Counter()
    for segment in speech_segments:
        sector_info = sector_by_segment.get(segment.get("id"))
        if not sector_info:
            continue
        sector_mentions[sector_info["sector"]] += 1
        anchor_segment_by_sector.setdefault(sector_info["sector"], segment.get("id"))

    sector_audit_cards: List[Dict[str, Any]] = []
    left_wing_evidence: List[Dict[str, Any]] = []
    right_wing_evidence: List[Dict[str, Any]] = []
    rag_cache_by_sector: Dict[str, Dict[str, Any]] = {}

    for position, segment in enumerate(speech_segments):
        segment_id = segment.get("id")
        sector_info = sector_by_segment.get(segment_id)
        if not sector_info:
            continue

        sector_name = sector_info["sector"]
        if anchor_segment_by_sector.get(sector_name) != segment_id:
            continue

        segment_text = str(segment.get("text", ""))
        if sector_name not in rag_cache_by_sector:
            rag_cache_by_sector[sector_name] = _query_official_sector_benchmark(
                chroma_collection,
                f"{speaker_name} {segment_text}".strip(),
                sector_name,
                speaker=speaker_name,
                speech_year=speech_year,
            )
        rag_data = rag_cache_by_sector[sector_name]

        row = rows_by_id.get(segment_id) or {}
        discrepancy = float(row.get("index", sector_info["fact_target"] * 100.0))

        previous_text = speech_segments[position - 1].get("text", "").strip() if position > 0 else ""
        next_text = (
            speech_segments[position + 1].get("text", "").strip()
            if position + 1 < len(speech_segments)
            else ""
        )
        promise_excerpt = " ".join(part for part in (previous_text, segment_text.strip(), next_text) if part)

        sector_audit_cards.append({
            "sector": sector_name,
            "promise_excerpt": promise_excerpt,
            "timestamp_start": segment.get("start", 0.0),
            "estado_actual": rag_data["estado_actual"],
            "evidencia_actual": rag_data["evidencia_actual"],
            "source": rag_data["source"],
            "timeline": rag_data["timeline"],
            "discrepancy_score": round(discrepancy, 1),
            "mentions": int(sector_mentions[sector_name]),
            "benchmark_period": rag_data.get("benchmark_period"),
            "coherencia": rag_data.get("coherencia", "periodo_verificado"),
        })

        if chroma_collection is not None and rag_data.get("coherencia") != "sin_benchmark":
            for hit in _query_spectrum_evidence(chroma_collection, segment_text, sector_name, "izquierda", n_results=1):
                hit["related_topic"] = f"Sector {sector_name}"
                left_wing_evidence.append(hit)
            for hit in _query_spectrum_evidence(chroma_collection, segment_text, sector_name, "derecha", n_results=1):
                hit["related_topic"] = f"Sector {sector_name}"
                right_wing_evidence.append(hit)

    full_speech_text = state.get("transcribed_text") or " ".join(
        str(segment.get("text", "")) for segment in speech_segments
    )
    omitted_topics = _detect_omitted_sectors(full_speech_text)
    compliance_breakdown = Counter(card["estado_actual"] for card in sector_audit_cards)

    return {
        "sector_audit_cards": sector_audit_cards,
        "left_wing_evidence": left_wing_evidence,
        "right_wing_evidence": right_wing_evidence,
        "omitted_topics": omitted_topics,
        "summary_extras": {
            "chroma_left_hits": len(left_wing_evidence),
            "chroma_right_hits": len(right_wing_evidence),
            "omitted_sectors_count": len(omitted_topics),
            "detected_sectors": list(anchor_segment_by_sector.keys()),
            "compliance_breakdown": dict(compliance_breakdown),
        },
    }


def factual_alignment_agent(state: SpeechAnalysisState) -> dict:
    """
    Nodo principal de auditoría factual RAG: clasifica cada segmento en uno de los 8 sectores,
    consulta ChromaDB para obtener cumplimiento actual, hitos cronológicos y contraste de espectro político.
    """
    linguistic_map = _map_segments_by_id(state.get("linguistic_metrics", {}))
    speech_segments = state.get("segments", [])

    chroma_collection = _get_chroma_collection()
    speaker_name = (state.get("speaker") or "").strip()
    speech_year = _resolve_speech_year(state)

    # 1. Clasificar cada segmento en su sector principal
    primary_sector_by_segment: Dict[int, Dict[str, Any] | None] = {}
    for segment in speech_segments:
        primary_sector_by_segment[segment["id"]] = _classify_segment_sector(segment.get("text", ""))

    # 2. Detectar la primera mención (anchor) de cada sector para consultar ChromaDB sin redundancia
    anchor_segment_by_sector: Dict[str, int] = {}
    for segment in speech_segments:
        sec_info = primary_sector_by_segment[segment["id"]]
        if sec_info and sec_info["sector"] not in anchor_segment_by_sector:
            anchor_segment_by_sector[sec_info["sector"]] = segment["id"]

    sector_mentions = Counter(
        sec_info["sector"] for sec_info in primary_sector_by_segment.values() if sec_info
    )

    # Caché de consultas RAG por sector dentro de la misma ejecución
    rag_cache_by_sector: Dict[str, Dict[str, Any]] = {}

    segments_output = []
    factual_discrepancies_timeline = []

    for segment in speech_segments:
        segment_id = segment["id"]
        segment_text = segment.get("text", "")

        row_result = {
            "id": segment_id,
            "text": segment_text,
            "start": segment.get("start", 0.0),
            "end": segment.get("end", 0.0),
        }

        linguistic_features = linguistic_map.get(segment_id, {})
        hedges_ratio = linguistic_features.get("hedges", 0.0) / 100.0
        assertives_ratio = linguistic_features.get("truth_assertives", 0.0) / 100.0

        sec_info = primary_sector_by_segment.get(segment_id)
        is_anchor = bool(sec_info) and anchor_segment_by_sector.get(sec_info["sector"]) == segment_id

        if sec_info:
            sector_name = sec_info["sector"]
            if sector_name not in rag_cache_by_sector:
                rag_cache_by_sector[sector_name] = _query_official_sector_benchmark(
                    chroma_collection,
                    f"{speaker_name} {segment_text}".strip(),
                    sector_name,
                    speaker=speaker_name,
                    speech_year=speech_year,
                )
            rag_data = rag_cache_by_sector[sector_name]

            estado_evidencia = str(rag_data.get("estado_actual", "")).strip().lower()
            coherencia_evidencia = str(rag_data.get("coherencia", "")).strip().lower()
            if coherencia_evidencia != "sin_benchmark" and _speaker_government(speaker_name):
                if "cumplido" in estado_evidencia and "incumplido" not in estado_evidencia:
                    base_discrepancy = 0.20
                elif "parcial" in estado_evidencia:
                    base_discrepancy = 0.50
                else:
                    base_discrepancy = sec_info["fact_target"]
            else:
                base_discrepancy = sec_info["fact_target"]


            discrepancy_modifier = (assertives_ratio * 0.4) + (hedges_ratio * 0.3)
            raw_discrepancy = float(np.clip(base_discrepancy + discrepancy_modifier, 0.0, 0.98))

            final_segment_discrepancy = raw_discrepancy if is_anchor else float(
                np.clip(raw_discrepancy * REITERATION_FACTOR, 0.05, 0.60)
            )

            row_result["sector"] = sector_name
            row_result["topic"] = f"Sector {sector_name}"
            row_result["topic_key"] = _slugify_topic(sector_name)
            row_result["source"] = rag_data["source"]
            row_result["audit_note"] = rag_data["audit_note"]
            row_result["estado_actual"] = rag_data["estado_actual"]
            row_result["evidencia_actual"] = rag_data["evidencia_actual"]
            row_result["timeline"] = rag_data["timeline"]
            row_result["is_primary"] = is_anchor
            row_result["mention_count"] = int(sector_mentions[sector_name])

            if not is_anchor:
                row_result["reiteration_of"] = anchor_segment_by_sector[sector_name]
        else:
            final_segment_discrepancy = float(np.clip(0.12 + (hedges_ratio * 0.35), 0.05, 0.35))
            row_result["sector"] = "General / Protocolar"
            row_result["topic"] = "Discurso General / Protocolar"
            row_result["topic_key"] = "general_protocolar"
            row_result["source"] = "Archivo Presidencial"
            row_result["audit_note"] = "Afirmación protocolar o descriptiva sin contraste sectorial directo."
            row_result["estado_actual"] = "No aplica"
            row_result["evidencia_actual"] = "Segmento introductorio o protocolar."
            row_result["timeline"] = []
            row_result["is_primary"] = True
            row_result["mention_count"] = 1

        row_result["factual_discrepancy"] = final_segment_discrepancy
        row_result["index"] = float(final_segment_discrepancy * 100.0)
        row_result["families"] = {"factual_rag": row_result["index"]}

        segments_output.append(row_result)
        factual_discrepancies_timeline.append(final_segment_discrepancy)

    # 3. Secciones transversales: tarjetas por sector, contraste de espectro y omisiones
    audit_payload = build_sector_audit_payload(state, segments_output)
    sector_audit_cards = audit_payload["sector_audit_cards"]
    left_wing_evidence = audit_payload["left_wing_evidence"]
    right_wing_evidence = audit_payload["right_wing_evidence"]
    omitted_topics = audit_payload["omitted_topics"]
    summary_extras = audit_payload["summary_extras"]

    discrepancy_array = np.array(factual_discrepancies_timeline, dtype=float)
    evaluated_count = len(discrepancy_array)
    mean_discrepancy = float(discrepancy_array.mean()) if evaluated_count else 0.0
    critical_sectors = [
        sec for sec, anchor_id in anchor_segment_by_sector.items()
        if next(row["index"] for row in segments_output if row["id"] == anchor_id) >= 65.0
    ]

    summary_metrics = {
        "mean_factual_discrepancy": mean_discrepancy,
        "evaluated_segments_count": evaluated_count,
        "critical_segments_count": sum(1 for d in factual_discrepancies_timeline if d >= 0.65),
        "unique_topics_count": len(anchor_segment_by_sector),
        "critical_topics_count": len(critical_sectors),
        "repeated_mentions_count": sum(count - 1 for count in sector_mentions.values() if count > 1),
        "chroma_left_hits": summary_extras["chroma_left_hits"],
        "chroma_right_hits": summary_extras["chroma_right_hits"],
        "omitted_sectors_count": summary_extras["omitted_sectors_count"],
        "detected_sectors": summary_extras["detected_sectors"],
        "compliance_breakdown": summary_extras["compliance_breakdown"],
    }

    print(
        f"  → [{AGENT_NAME} Agent] Auditoría RAG Sectorial completada. Segmentos: {evaluated_count} | "
        f"Sectores detectados: {len(anchor_segment_by_sector)} | Contraste ChromaDB (Izq/Der): "
        f"{len(left_wing_evidence)}/{len(right_wing_evidence)} | Omisiones: {len(omitted_topics)}"
    )

    return {
        "factual_rag_metrics": {
            "by_segment": segments_output,
            "summary": summary_metrics,
            "markers_direction": {"factual_discrepancy": +1},
            "left_wing_evidence": left_wing_evidence,
            "right_wing_evidence": right_wing_evidence,
            "omitted_topics": omitted_topics,
            "sector_audit_cards": sector_audit_cards,
        },
        "left_wing_evidence": left_wing_evidence,
        "right_wing_evidence": right_wing_evidence,
        "omitted_topics": omitted_topics,
        "sector_audit_cards": sector_audit_cards,
        "logs": [
            f"[{AGENT_NAME}] Cruce RAG ChromaDB por Sectores: discrepancia media {mean_discrepancy * 100:.1f}/100, "
            f"sectores evaluados ({', '.join(anchor_segment_by_sector.keys()) or 'Ninguno'}), "
            f"contraste político ({len(left_wing_evidence)} izq / {len(right_wing_evidence)} der), "
            f"sectores omitidos: {', '.join(omitted_topics) if omitted_topics else 'Ninguno'}."
        ]
    }
