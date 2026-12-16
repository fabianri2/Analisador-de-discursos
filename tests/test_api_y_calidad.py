"""Suite integral de calidad del Analizador Agéntico de Discursos (6 tipos de prueba).

Bloques incluidos:

* Unitarias      -> funciones puras de ``src.utilities``, ``src.config``, ``src.domain.periods``
                    y los cálculos internos de cada agente.
* Integración    -> cadena real de agentes (ingesta -> juez -> reporte) y caso de uso con
                    un gateway simulado (Clean Architecture).
* Funcionales    -> comportamiento visible para el usuario sobre la API FastAPI
                    (salud, corpus, subida, análisis, reporte HTML, detección de orador/año).
* Caja Negra     -> contrato HTTP sin conocer internals: códigos, validaciones y mensajes.
* Caja Blanca    -> ramas internas del juez, umbrales, deduplicación por tema, carga del
                    modelo ML y helpers de detección del origen del discurso.
* Rendimiento    -> 6 ejecuciones (6x) secuenciales del pipeline completo y 6 ejecuciones
                    concurrentes del núcleo analítico, con métricas RTF y estabilidad.

Cada caso imprime una sola línea de traza (``[TIPO] ID | detalle | PASS | ms``) para que
GitHub Actions muestre los logs en fila, sin grupos colapsados.
"""
from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agentes.ingestion_agent import ingestion_agent
from src.agentes.judge_agent import (
    _get_categorical_label,
    _load_trained_classifier_model,
    calculate_segment_scores,
    compile_global_features_vector,
    consolidation_judge_agent,
)
from src.agentes.linguistic_agent import analyze_text_markers, linguistic_agent
from src.agentes.promise_agent import promise_extractor_agent
from src.agentes.report_agent import report_generator_agent
from src.agentes.sentiment_agent import _score_spanish_sentiment, sentiment_agent
from src.agentes.syntactic_agent import (
    _calculate_segment_opacity,
    _estimate_syllables_es,
    text_opacity_analyst_agent,
)
from src.agentes.transcription_agent import (
    _convert_timestamp_to_seconds,
    _generate_fallback_windows,
    _read_local_subtitles,
    transcription_agent,
)
from src.application.speech_analysis_use_case import AnalyzeSpeechUseCase
from src.adapters.analysis_gateway import LocalReportRepository
from src.config import DEFAULT_CONFIGURATION, cargar_config
from src.domain.entities import AlgorithmMode, AnalysisRequest
from src.domain.interfaces import ISpeechPipelineGateway
from src.domain.periods import government_start_year, normalize_name, year_from_text
from src.utilities import (
    calculate_factual_deviation_zscore,
    find_speech_segment_id,
    normalize_to_opacity_scale,
    round_nested_data,
    safe_mean,
)

CORPUS_SRT = REPO_ROOT / "videos" / "discurso_prueba.srt"
CORPUS_DURATION_SECONDS = 72.0

#: Resultados de las 6 corridas secuenciales; los consume el caso de estabilidad.
_PERF_RUNS: dict[str, list[float]] = {}


# --------------------------------------------------------------------------------------
# Utilidades de la suite
# --------------------------------------------------------------------------------------
@contextmanager
def _case(case_id: str, category: str, detail: str):
    """Imprime una única línea por caso para que el log de Actions quede legible en fila."""
    started = time.perf_counter()
    try:
        yield
    except Exception:
        elapsed_ms = (time.perf_counter() - started) * 1000
        print(f"[{category:<11}] {case_id:<8} | {detail:<62} | FAIL | {elapsed_ms:9.1f} ms", flush=True)
        raise
    else:
        elapsed_ms = (time.perf_counter() - started) * 1000
        print(f"[{category:<11}] {case_id:<8} | {detail:<62} | PASS | {elapsed_ms:9.1f} ms", flush=True)


@pytest.fixture(autouse=True, scope="module")
def _project_working_directory():
    """El pipeline resuelve rutas relativas (``data_storage/vector_chroma``): fija la raíz."""
    previous = Path.cwd()
    os.chdir(REPO_ROOT)
    yield
    os.chdir(previous)


def _heuristic_config() -> dict:
    """Configuración del proyecto con el clasificador ML desactivado (dictamen determinista)."""
    config = cargar_config()
    config["judge"]["trained_model_path"] = None
    return config


def _format_timestamp(seconds: float) -> str:
    total_ms = int(round(max(0.0, seconds) * 1000))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _write_srt(path: Path, rows: list[tuple[float, float, str]]) -> Path:
    blocks = [
        f"{index}\n{_format_timestamp(start)} --> {_format_timestamp(end)}\n{text}\n"
        for index, (start, end, text) in enumerate(rows, start=1)
    ]
    path.write_text("\n".join(blocks), encoding="utf-8")
    return path


def _baseline_factual_metrics(segments: list[dict]) -> dict:
    """Evidencia factual neutra por segmento: aísla el núcleo analítico de ChromaDB."""
    return {
        "by_segment": [
            {
                "id": segment["id"],
                "index": 18.0,
                "topic": "Línea base presupuestal",
                "topic_key": f"base-{segment['id']}",
                "is_primary": False,
                "mention_count": 1,
            }
            for segment in segments
        ]
    }


def _run_core_pipeline(
    srt_path: Path,
    working_dir: Path,
    *,
    speaker: str = "Prueba Institucional",
    year: int = 2023,
) -> tuple[dict, float]:
    """Ejecuta ingesta + transcripción + 4 analizadores + juez + reporte (sin RAG)."""
    working_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    state: dict = {
        "video": str(srt_path),
        "speaker": speaker,
        "working_dir": str(working_dir),
        "config": _heuristic_config(),
        "speech_year": year,
    }
    state.update(ingestion_agent(state))
    state.update(transcription_agent(state))
    state.update(promise_extractor_agent(state))
    state.update(sentiment_agent(state))
    state.update(linguistic_agent(state))
    state.update(text_opacity_analyst_agent(state))
    state.update({"factual_rag_metrics": _baseline_factual_metrics(state["segments"])})
    state.update(consolidation_judge_agent(state))
    state.update(report_generator_agent(state))
    return state, time.perf_counter() - started


def _judge_state(segments: list[dict], **blocks) -> dict:
    """Estado mínimo y válido para el agente juez, con el modelo ML desactivado."""
    state = {
        "config": _heuristic_config(),
        "segments": segments,
        "sentiment_metrics": {"by_segment": []},
        "linguistic_metrics": {"by_segment": []},
        "syntactic_metrics": {"by_segment": []},
        "promise_extraction_metrics": {"by_segment": []},
        "factual_rag_metrics": {"by_segment": []},
        "extracted_promises": [],
    }
    state.update(blocks)
    return state


@pytest.fixture(scope="module")
def client():
    """Cliente HTTP de la API real; se omite el bloque si faltan dependencias opcionales."""
    pytest.importorskip("fastapi", reason="FastAPI no instalado")
    pytest.importorskip("langgraph", reason="LangGraph no instalado")
    pytest.importorskip("httpx", reason="httpx no instalado")
    from fastapi.testclient import TestClient

    import api  # import perezoso: construye el caso de uso y el grafo

    return TestClient(api.app)


@pytest.fixture(scope="module")
def corpus_analysis(client, tmp_path_factory):
    """Analiza una sola vez el discurso del corpus y reutiliza el resultado en varios casos."""
    output_dir = tmp_path_factory.mktemp("analisis_corpus")
    response = client.post(
        "/api/analizar",
        json={
            "video_path": "videos/discurso_prueba.srt",
            "speaker": "Prueba Institucional",
            "architecture": "supervisor",
            "algorithm_mode": "heuristic",
            "speech_year": 2023,
            "output_dir": str(output_dir),
        },
    )
    return response, output_dir


# ======================================================================================
# 1. PRUEBAS UNITARIAS
# ======================================================================================
class TestUnitarias:
    """Aisladas: sin E/S de red, sin ChromaDB y sin archivos multimedia."""

    def test_unit_01_safe_mean_ignora_nan_y_none(self):
        with _case("UNIT-01", "Unitarias", "safe_mean descarta NaN/None y promedia lo válido"):
            assert safe_mean([1.0, float("nan"), None, 3.0]) == pytest.approx(2.0)
            assert safe_mean([5.0]) == pytest.approx(5.0)
            assert math.isnan(safe_mean([]))
            assert math.isnan(safe_mean([float("nan"), None]))

    def test_unit_02_escala_opacidad_0_100(self):
        with _case("UNIT-02", "Unitarias", "normalize_to_opacity_scale: límites 0/100 y monotonía"):
            assert normalize_to_opacity_scale(0.0) == pytest.approx(0.0)
            assert normalize_to_opacity_scale(-3.0) == pytest.approx(0.0)
            assert normalize_to_opacity_scale(3.0) == pytest.approx(84.43, abs=0.01)
            escalones = [normalize_to_opacity_scale(z) for z in (0.5, 1.0, 2.0, 3.0)]
            assert escalones == sorted(escalones)
            assert all(0.0 <= value < 100.0 for value in escalones)

    def test_unit_03_zscore_desviacion_factual(self):
        with _case("UNIT-03", "Unitarias", "z-score factual: baseline insuficiente y caso calculable"):
            assert calculate_factual_deviation_zscore(10.0, []) == pytest.approx(0.0)
            assert calculate_factual_deviation_zscore(10.0, [12.0]) == pytest.approx(0.0)
            assert calculate_factual_deviation_zscore(10.0, [12.0, 12.0, 12.0]) == pytest.approx(0.0)
            assert calculate_factual_deviation_zscore(16.0, [10.0, 12.0, 14.0]) == pytest.approx(2.0)
            assert calculate_factual_deviation_zscore(float("nan"), [10.0, 12.0, 14.0]) == pytest.approx(0.0)

    def test_unit_04_redondeo_anidado_json_seguro(self):
        with _case("UNIT-04", "Unitarias", "round_nested_data: NaN->None, numpy->nativo, 3 decimales"):
            payload = {
                "a": [0.123456, float("nan"), np.float64(1.23456), np.int64(7)],
                "b": {"c": 2.0, "d": [np.float32(3.14159)]},
            }
            resultado = round_nested_data(payload)
            assert resultado["a"][0] == pytest.approx(0.123)
            assert resultado["a"][1] is None
            assert resultado["a"][2] == pytest.approx(1.235)
            assert resultado["a"][3] == 7 and isinstance(resultado["a"][3], int)
            assert resultado["b"]["c"] == pytest.approx(2.0)
            assert isinstance(json.dumps(resultado), str)

    def test_unit_05_busqueda_de_segmento_por_timestamp(self):
        with _case("UNIT-05", "Unitarias", "find_speech_segment_id respeta [start, end)"):
            segments = [
                {"id": 0, "start": 0.0, "end": 5.0},
                {"id": 1, "start": 5.0, "end": 10.0},
            ]
            assert find_speech_segment_id(0.0, segments) == 0
            assert find_speech_segment_id(4.999, segments) == 0
            assert find_speech_segment_id(5.0, segments) == 1
            assert find_speech_segment_id(10.0, segments) is None
            assert find_speech_segment_id(-1.0, segments) is None

    def test_unit_06_configuracion_por_defecto_y_mezcla(self, tmp_path):
        with _case("UNIT-06", "Unitarias", "cargar_config: pesos normalizados y merge de JSON externo"):
            config = cargar_config()
            pesos = config["judge"]["agent_weights"]
            assert sum(pesos.values()) == pytest.approx(1.0, abs=1e-9)
            assert pesos["factual_rag"] == pytest.approx(0.30)
            assert config["judge"]["truth_threshold"] == pytest.approx(40.0)
            assert config["judge"]["deviation_threshold"] == pytest.approx(65.0)
            assert config["audio"]["sampling_rate"] == 16000

            override = tmp_path / "config_parcial.json"
            override.write_text(
                json.dumps({"judge": {"truth_threshold": 30.0}, "audio": {"sampling_rate": 8000}}),
                encoding="utf-8",
            )
            mezclada = cargar_config(str(override))
            assert mezclada["judge"]["truth_threshold"] == pytest.approx(30.0)
            assert mezclada["judge"]["deviation_threshold"] == pytest.approx(65.0)
            assert mezclada["audio"]["sampling_rate"] == 8000
            assert DEFAULT_CONFIGURATION["judge"]["truth_threshold"] == pytest.approx(40.0)
            assert DEFAULT_CONFIGURATION["audio"]["sampling_rate"] == 16000

    def test_unit_07_periodos_presidenciales_y_normalizacion(self):
        with _case("UNIT-07", "Unitarias", "periodos: año desde texto, inicio de gobierno y alias"):
            assert year_from_text("discurso de 2019", "2021") == 2019
            assert year_from_text("sin año", "mensaje 2026") == 2026
            assert year_from_text("") is None
            assert government_start_year("Dina Boluarte") == 2022
            assert government_start_year("PPK") == 2016
            assert government_start_year("Pedro Castillo") == 2021
            assert government_start_year("persona desconocida") is None
            assert normalize_name("Martín Vizcarra") == "martin vizcarra"

    def test_unit_08_extraccion_de_promesas_y_densidad(self):
        with _case("UNIT-08", "Unitarias", "promises: 3 disparadores -> score 100 y catálogo JSON"):
            segments = [
                {"id": 0, "start": 0.0, "end": 5.0, "text": "Vamos a garantizar el presupuesto para salud."},
                {"id": 1, "start": 5.0, "end": 8.0, "text": "El informe anual fue presentado."},
            ]
            out = promise_extractor_agent({"segments": segments})
            promesas = out["extracted_promises"]
            por_segmento = out["promise_extraction_metrics"]["by_segment"]
            assert len(promesas) == 3
            assert {p["category"] for p in promesas} == {
                "Compromiso de Gestión",
                "Económico / Presupuestal",
                "Paz Social y Seguridad",
            }
            assert por_segmento[0]["promise_score"] == pytest.approx(100.0)
            assert por_segmento[1]["promise_score"] == pytest.approx(0.0)
            assert out["promise_extraction_metrics"]["summary"]["high_commitment_segments"] == 1
            assert all({"promise_id", "segment_id", "quote"} <= set(p) for p in promesas)

    def test_unit_09_opacidad_sintactica_y_silabas(self):
        with _case("UNIT-09", "Unitarias", "Fog Index: sílabas, texto vacío y clip 12-95"):
            assert _estimate_syllables_es("hospital") == 3
            assert _estimate_syllables_es("sí") == 1
            assert _estimate_syllables_es("") == 0
            assert _calculate_segment_opacity("") == pytest.approx(0.0)
            assert _calculate_segment_opacity("sí") == pytest.approx(12.0)
            larga = "La consolidación institucional requiere sostenibilidad fiscal y gobernanza."
            valor = _calculate_segment_opacity(larga)
            assert 12.0 <= valor <= 95.0

    def test_unit_10_marcadores_liwc_y_polaridad_espanola(self):
        with _case("UNIT-10", "Unitarias", "LIWC por 100 palabras y polaridad léxica ES"):
            texto = "Quizás sinceramente creo que hubo errores, tal vez."
            marcadores = analyze_text_markers(texto, 10.0)
            assert marcadores["total_words"] == pytest.approx(8.0)
            assert marcadores["hedges"] == pytest.approx(37.5)
            assert marcadores["truth_assertives"] == pytest.approx(12.5)
            assert marcadores["words_per_second"] == pytest.approx(0.8)
            vacio = analyze_text_markers("", 0.0)
            assert vacio["total_words"] == 0 and vacio["words_per_second"] == 0

            assert _score_spanish_sentiment("la corrupción y la crisis son inaceptables") < 0
            assert _score_spanish_sentiment("paz, tranquilidad y progreso para todos") > 0
            assert _score_spanish_sentiment("") == pytest.approx(0.0)


# ======================================================================================
# 2. PRUEBAS DE INTEGRACIÓN
# ======================================================================================
class TestIntegracion:
    """Verifican que las piezas reales encajan: agentes, caso de uso y adaptadores."""

    def test_int_01_cadena_de_agentes_coherente(self, tmp_path):
        with _case("INT-01", "Integración", "ingesta->transcripción->analizadores->juez comparten IDs"):
            estado, _ = _run_core_pipeline(CORPUS_SRT, tmp_path / "trabajo")
            segments = estado["segments"]
            ids = [s["id"] for s in segments]
            assert len(segments) == 12
            assert estado["duration"] == pytest.approx(CORPUS_DURATION_SECONDS)
            assert "subtitles" in estado["transcription_source"]
            for bloque in ("sentiment_metrics", "linguistic_metrics", "syntactic_metrics",
                           "promise_extraction_metrics"):
                assert [fila["id"] for fila in estado[bloque]["by_segment"]] == ids
            veredicto = estado["verdict"]
            assert len(veredicto["by_segment"]) == 12
            assert veredicto["label"] in {"truth", "neutral", "deviation"}
            assert math.isfinite(veredicto["opacity_index"])

    def test_int_02_artefactos_json_y_html(self, tmp_path):
        with _case("INT-02", "Integración", "result.json parseable y report.html autocontenido"):
            trabajo = tmp_path / "reporte"
            estado, _ = _run_core_pipeline(CORPUS_SRT, trabajo)
            json_path = Path(estado["report"]["json"])
            html_path = Path(estado["report"]["html"])
            assert json_path.is_file() and html_path.is_file()

            datos = json.loads(json_path.read_text(encoding="utf-8"))
            assert datos["speaker"] == "Prueba Institucional"
            assert datos["architecture"]
            assert len(datos["segments"]) == 12
            assert datos["verdict"]["label"] in {"truth", "neutral", "deviation"}

            html = html_path.read_text(encoding="utf-8")
            assert "<html" in html.lower()
            assert datos["verdict"]["label"] in html
            assert "Prueba Institucional" in html

    def test_int_03_caso_de_uso_con_gateway_simulado(self, tmp_path):
        with _case("INT-03", "Integración", "AnalyzeSpeechUseCase inyecta gateway y repositorio reales"):

            class GatewayFalso(ISpeechPipelineGateway):
                def __init__(self, respuesta):
                    self.respuesta = respuesta
                    self.llamadas: list[dict] = []

                def run_pipeline(self, video_path, config, output_dir, speaker, verbose, architecture):
                    self.llamadas.append(
                        {"video_path": video_path, "config": config, "architecture": architecture}
                    )
                    return dict(self.respuesta)

            trabajo = tmp_path / "caso_de_uso"
            trabajo.mkdir()
            (trabajo / "result.json").write_text(json.dumps({"verdict": {"label": "truth"}}), encoding="utf-8")
            (trabajo / "report.html").write_text("<html><body>ok</body></html>", encoding="utf-8")
            respuesta = {
                "video": "videos/discurso_prueba.srt",
                "speaker": "Orador Simulado",
                "verdict": {"label": "truth", "opacity_index": 12.0},
                "architecture": "supervisor",
                "report": {"json": str(trabajo / "result.json"), "html": str(trabajo / "report.html")},
                "logs": ["ok"],
            }
            gateway = GatewayFalso(respuesta)
            caso = AnalyzeSpeechUseCase(
                pipeline_gateway=gateway,
                report_repository=LocalReportRepository(),
                config_loader=cargar_config,
            )
            request = AnalysisRequest(
                video_path="videos/discurso_prueba.srt",
                speaker="Orador Simulado",
                architecture="supervisor",
                output_dir=str(trabajo),
                algorithm_mode=AlgorithmMode.HEURISTIC,
                speech_year=2023,
            )
            resultado = caso.execute(request)

            assert resultado.architecture == "supervisor"
            assert resultado.verdict["label"] == "truth"
            assert resultado.report_json_data == {"verdict": {"label": "truth"}}
            assert "ok" in resultado.report_html_content
            assert gateway.llamadas[0]["config"]["judge"]["trained_model_path"] is None
            assert gateway.llamadas[0]["config"]["audit"]["speech_year"] == 2023

    def test_int_04_arquitectura_invalida_y_repositorio_tolerante(self, tmp_path):
        with _case("INT-04", "Integración", "ValueError por arquitectura y artefactos ausentes tolerados"):

            class GatewayVacio(ISpeechPipelineGateway):
                def run_pipeline(self, **kwargs):
                    return {"verdict": {"label": "neutral"}, "report": {}}

            caso = AnalyzeSpeechUseCase(
                pipeline_gateway=GatewayVacio(),
                report_repository=LocalReportRepository(),
                config_loader=cargar_config,
            )
            with pytest.raises(ValueError, match="Arquitectura no soportada"):
                caso.execute(AnalysisRequest(video_path="x.srt", architecture="arquitectura-inventada"))

            datos, html = LocalReportRepository().load_artifacts(str(tmp_path / "no_existe.json"), None)
            assert datos == {} and html == ""

    def test_int_05_fabrica_api_expone_arquitecturas(self):
        with _case("INT-05", "Integración", "create_speech_analysis_use_case coincide con la API"):
            pytest.importorskip("langgraph", reason="LangGraph no instalado")
            from src.adapters.analysis_gateway import create_speech_analysis_use_case

            caso = create_speech_analysis_use_case()
            assert caso.SUPPORTED_ARCHITECTURES == (
                "supervisor", "supervisor-hitl", "pipeline", "plan-and-execute"
            )

    def test_int_06_transcripcion_de_subtitulos_y_ventanas(self, tmp_path):
        with _case("INT-06", "Integración", "SRT -> segmentos y degradación por ventanas fijas"):
            srt = _write_srt(
                tmp_path / "breve.srt",
                [(0.0, 4.5, "Construiremos tres hospitales regionales."),
                 (4.5, 9.0, "Garantizamos agua potable para la región.")],
            )
            segmentos = _read_local_subtitles(srt)
            assert [s["id"] for s in segmentos] == [0, 1]
            assert segmentos[0]["start"] == pytest.approx(0.0)
            assert segmentos[0]["end"] == pytest.approx(4.5)
            assert _convert_timestamp_to_seconds("00:01:02,500") == pytest.approx(62.5)

            ventanas = _generate_fallback_windows(20.0, 8.0)
            assert len(ventanas) == 3
            assert ventanas[-1]["end"] == pytest.approx(20.0)
            assert all(v["start"] < v["end"] for v in ventanas)


# ======================================================================================
# 3. PRUEBAS FUNCIONALES
# ======================================================================================
class TestFuncionales:
    """Comportamiento observable del servicio HTTP y de la detección automática del origen."""

    def test_func_01_health_check(self, client):
        with _case("FUNC-01", "Funcionales", "GET / informa estado y arquitecturas soportadas"):
            respuesta = client.get("/")
            assert respuesta.status_code == 200
            cuerpo = respuesta.json()
            assert cuerpo["estado"] == "activo"
            assert "Auditoría" in cuerpo["servicio"]
            assert set(cuerpo["arquitecturas_soportadas"]) == {
                "supervisor", "supervisor-hitl", "pipeline", "plan-and-execute"
            }

    def test_func_02_corpus_disponible(self, client):
        with _case("FUNC-02", "Funcionales", "GET /api/videos lista el corpus .srt local"):
            respuesta = client.get("/api/videos")
            assert respuesta.status_code == 200
            videos = respuesta.json()
            assert isinstance(videos, list)
            assert any(video.endswith("discurso_prueba.srt") for video in videos)

    def test_func_03_subida_de_archivo(self, client):
        with _case("FUNC-03", "Funcionales", "POST /api/upload persiste el archivo con nombre saneado"):
            contenido = (
                "1\n00:00:00,000 --> 00:00:03,000\n"
                "Mensaje de prueba para la carga de archivos.\n"
            )
            respuesta = client.post(
                "/api/upload",
                files={"file": ("Carga 2024?.srt", contenido.encode("utf-8"), "text/plain")},
            )
            assert respuesta.status_code == 200
            cuerpo = respuesta.json()
            assert cuerpo["filename"] == "Carga 2024?.srt"
            ruta = Path(cuerpo["video_path"])
            try:
                assert ruta.is_file()
                assert ruta.parent.name == "_uploads"
                assert ruta.read_text(encoding="utf-8") == contenido
            finally:
                ruta.unlink(missing_ok=True)

    def test_func_04_analisis_completo_de_discurso(self, corpus_analysis):
        with _case("FUNC-04", "Funcionales", "POST /api/analizar audita el corpus y fija el año"):
            respuesta, output_dir = corpus_analysis
            assert respuesta.status_code == 200
            cuerpo = respuesta.json()
            assert cuerpo["architecture"] == "supervisor"
            assert cuerpo["speaker"] == "Prueba Institucional"
            assert cuerpo["resolved_year"] == 2023
            veredicto = cuerpo["verdict"]
            assert veredicto["label"] == "neutral"
            assert 40.0 <= veredicto["opacity_index"] <= 65.0
            assert len(veredicto["critical_segments"]) == 3

            carpeta = output_dir / "discurso_prueba"
            assert (carpeta / "result.json").is_file()
            assert (carpeta / "report.html").is_file()
            datos = json.loads((carpeta / "result.json").read_text(encoding="utf-8"))
            assert datos["verdict"]["label"] == "neutral"
            assert datos["speech_year"] == 2023

    def test_func_05_reporte_html_generado(self, client, corpus_analysis):
        with _case("FUNC-05", "Funcionales", "GET /api/reporte-html sirve el HTML del análisis"):
            _, output_dir = corpus_analysis
            ruta = output_dir / "discurso_prueba" / "report.html"
            respuesta = client.get("/api/reporte-html", params={"path": str(ruta)})
            assert respuesta.status_code == 200
            assert respuesta.headers["content-type"].startswith("text/html")
            assert "Auditoría" in respuesta.text or "<html" in respuesta.text.lower()

    def test_func_06_deteccion_de_orador_y_anio(self):
        with _case("FUNC-06", "Funcionales", "detección de orador y año desde archivo/origen"):
            pytest.importorskip("youtube_transcript_api", reason="Dependencia de app.py ausente")
            from app import _detect_speaker_name, _detect_speech_year

            orador, fuente = _detect_speaker_name(manual_speaker="  Keiko Fujimori  ")
            assert orador == "Keiko Fujimori" and fuente == "ingresado manualmente"

            orador, _ = _detect_speaker_name(
                filename="Discurso Dina Boluarte 30 de enero de 2023.srt"
            )
            assert orador == "Dina Boluarte"

            orador, fuente = _detect_speaker_name(detected_year=2019)
            assert orador == "Martín Vizcarra" and "periodo" in fuente

            assert _detect_speech_year(filename="Discurso 30 de enero de 2023.srt")[0] == 2023
            assert _detect_speech_year(speaker="Pedro Castillo")[0] == 2021
            assert _detect_speech_year()[0] >= 2024


# ======================================================================================
# 4. PRUEBAS DE CAJA NEGRA
# ======================================================================================
class TestCajaNegra:
    """Solo entrada/salida del servicio: estados HTTP, validaciones y contrato de respuesta."""

    def test_cn_01_ruta_inexistente(self, client):
        with _case("CN-01", "Caja Negra", "ruta desconocida -> 404 JSON"):
            respuesta = client.get("/api/ruta-que-no-existe")
            assert respuesta.status_code == 404
            assert respuesta.json()["detail"] == "Not Found"

    def test_cn_02_payload_sin_origen(self, client):
        with _case("CN-02", "Caja Negra", "POST /api/analizar {} -> 400 con guía de campos"):
            respuesta = client.post("/api/analizar", json={})
            assert respuesta.status_code == 400
            detalle = respuesta.json()["detail"]
            assert "youtube_url" in detalle and "video_path" in detalle

    def test_cn_03_archivo_inexistente(self, client):
        with _case("CN-03", "Caja Negra", "video_path inexistente -> 404 citando la ruta"):
            ruta = "videos/no_existe_este_discursos_xyz.srt"
            respuesta = client.post("/api/analizar", json={"video_path": ruta})
            assert respuesta.status_code == 404
            assert ruta in respuesta.json()["detail"]

    def test_cn_04_cuerpo_no_objeto(self, client):
        with _case("CN-04", "Caja Negra", "cuerpo JSON no objeto -> 422"):
            respuesta = client.post("/api/analizar", json=["no", "es", "un", "payload"])
            assert respuesta.status_code == 422

    def test_cn_05_tipo_de_dato_invalido(self, client):
        with _case("CN-05", "Caja Negra", "speech_year no numérico -> 422"):
            respuesta = client.post(
                "/api/analizar",
                json={"video_path": "videos/discurso_prueba.srt", "speech_year": "dos mil veintitrés"},
            )
            assert respuesta.status_code == 422

    def test_cn_06_parametro_obligatorio_ausente(self, client):
        with _case("CN-06", "Caja Negra", "GET /api/reporte-html sin path -> 422"):
            assert client.get("/api/reporte-html").status_code == 422

    def test_cn_07_upload_sin_archivo(self, client):
        with _case("CN-07", "Caja Negra", "POST /api/upload sin file -> 422"):
            assert client.post("/api/upload").status_code == 422

    def test_cn_08_contrato_de_salud_y_cors(self, client):
        with _case("CN-08", "Caja Negra", "contrato de / y cabecera CORS abierta"):
            respuesta = client.get("/", headers={"Origin": "http://origen-externo.test"})
            cuerpo = respuesta.json()
            assert set(cuerpo) == {"estado", "servicio", "arquitecturas_soportadas"}
            assert isinstance(cuerpo["estado"], str)
            assert isinstance(cuerpo["servicio"], str)
            assert isinstance(cuerpo["arquitecturas_soportadas"], list)
            assert respuesta.headers.get("access-control-allow-origin") in {"*", "http://origen-externo.test"}
            assert respuesta.headers.get("access-control-allow-credentials") == "true"

    def test_cn_09_url_de_youtube_invalida(self, client):
        with _case("CN-09", "Caja Negra", "youtube_url sin ID válido -> 400"):
            respuesta = client.post("/api/analizar", json={"youtube_url": "esto-no-es-un-enlace"})
            assert respuesta.status_code == 400
            assert "ID" in respuesta.json()["detail"]


# ======================================================================================
# 5. PRUEBAS DE CAJA BLANCA
# ======================================================================================
class TestCajaBlanca:
    """Ramificación interna: umbrales, deduplicación, modelo ML y helpers de detección."""

    def test_cb_01_umbrales_del_veredicto(self):
        with _case("CB-01", "Caja Blanca", "fronteras 40.0/65.0 de _get_categorical_label"):
            config = {}
            assert _get_categorical_label(0.0, config) == "truth"
            assert _get_categorical_label(39.999, config) == "truth"
            assert _get_categorical_label(40.0, config) == "neutral"
            assert _get_categorical_label(65.0, config) == "neutral"
            assert _get_categorical_label(65.001, config) == "deviation"
            assert _get_categorical_label(100.0, config) == "deviation"

    def test_cb_02_deduplicacion_por_tema(self):
        with _case("CB-02", "Caja Blanca", "una discrepancia por tema: 2 menciones -> 1 hallazgo"):
            estado = _judge_state(
                [
                    {"id": 0, "start": 0.0, "end": 5.0, "text": "Prometemos salud para todos."},
                    {"id": 1, "start": 5.0, "end": 9.0, "text": "Reiteramos salud para todos."},
                ],
                factual_rag_metrics={
                    "by_segment": [
                        {"id": 0, "index": 80.0, "topic": "Salud", "topic_key": "salud",
                         "is_primary": True, "mention_count": 2, "audit_note": "n1", "source": "s1"},
                        {"id": 1, "index": 78.0, "topic": "Salud", "topic_key": "salud",
                         "is_primary": True, "mention_count": 2, "audit_note": "n2", "source": "s1"},
                    ]
                },
            )
            veredicto = consolidation_judge_agent(estado)["verdict"]
            assert len(veredicto["critical_findings"]) == 1
            assert veredicto["critical_segments"] == [0]
            assert veredicto["critical_findings"][0]["mentions"] == 2
            assert veredicto["critical_findings"][0]["factual_score"] == pytest.approx(80.0)

    def test_cb_03_sin_transcripcion_no_concluyente(self):
        with _case("CB-03", "Caja Blanca", "sin texto: neutral, transcription_missing y confianza 0"):
            veredicto = consolidation_judge_agent(_judge_state([]))["verdict"]
            assert veredicto["label"] == "neutral"
            assert veredicto["transcription_missing"] is True
            assert veredicto["opacity_index"] == pytest.approx(0.0)
            assert veredicto["confidence"] == pytest.approx(0.0)

    def test_cb_04_carga_del_clasificador_ml(self):
        with _case("CB-04", "Caja Blanca", "_load_trained_classifier_model: rutas vacías vs joblib real"):
            assert _load_trained_classifier_model({"trained_model_path": None}) is None
            assert _load_trained_classifier_model({"trained_model_path": ""}) is None
            assert _load_trained_classifier_model({"trained_model_path": "models/no_existe.joblib"}) is None
            ruta = Path("models/classifier.joblib")
            if not ruta.is_file():
                pytest.skip("models/classifier.joblib no está en el checkout")
            try:
                modelo = _load_trained_classifier_model({"trained_model_path": "models/classifier.joblib"})
            except Exception as exc:  # noqa: BLE001 - artefacto versionado, puede ser incompatible
                pytest.skip(f"joblib incompatible con este entorno: {exc}")
            if modelo is None:
                pytest.skip("el clasificador versionado no es recargable con los datos disponibles en este entorno")
            assert {"pipeline", "classes", "columns"} <= set(modelo)
            assert "deviation" in list(modelo["classes"])

    def test_cb_05_promedio_ponderado_por_segmento(self):
        with _case("CB-05", "Caja Blanca", "índice ponderado 0.15/0.15/0.20/0.20/0.30 = 34.5"):
            estado = {
                "segments": [{"id": 0, "start": 0.0, "end": 1.0, "text": "x"}],
                "sentiment_metrics": {"by_segment": [{"id": 0, "sentiment_risk": 50.0}]},
                "linguistic_metrics": {"by_segment": [{"id": 0, "hedges": 0.0,
                                                       "truth_assertives": 0.0,
                                                       "negative_emotion": 0.0}]},
                "syntactic_metrics": {"by_segment": [{"id": 0, "opacity_score": 60.0}]},
                "promise_extraction_metrics": {"by_segment": [{"id": 0, "promise_score": 30.0}]},
                "factual_rag_metrics": {"by_segment": [{"id": 0, "index": 20.0}]},
            }
            filas = calculate_segment_scores(estado)
            assert filas[0]["index"] == pytest.approx(34.5)
            assert filas[0]["families"] == {
                "factual_rag": 20.0,
                "syntactic": 60.0,
                "promise_extraction": 30.0,
                "linguistic": 20.0,
                "sentiment": 50.0,
            }

    def test_cb_06_vector_global_de_features(self):
        with _case("CB-06", "Caja Blanca", "compile_global_features_vector expone medias y p90"):
            estado = _judge_state(
                [{"id": 0, "start": 0.0, "end": 2.0, "text": "Compromiso de gestión."}],
                factual_rag_metrics={"by_segment": [{"id": 0, "index": 30.0}]},
            )
            vector = compile_global_features_vector(estado)
            for familia in ("sentiment", "linguistic", "syntactic", "promise_extraction", "factual_rag"):
                assert f"{familia}_mean" in vector
                assert f"{familia}_p90" in vector
            assert vector["mean_opacity_index"] == pytest.approx(30.0, abs=6.0)

    def test_cb_07_rama_de_inferencia_ml(self, monkeypatch):
        with _case("CB-07", "Caja Blanca", "rama ML del juez con clasificador inyectado"):
            import src.agentes.judge_agent as judge_module

            class PipelineFalso:
                def predict_proba(self, matrix):
                    return np.array([[0.1, 0.1, 0.8]])

            modelo_falso = {
                "name": "RandomForest Falso",
                "columns": ["mean_opacity_index"],
                "classes": ["truth", "neutral", "deviation"],
                "pipeline": PipelineFalso(),
                "metrics": {"auc": 0.9},
            }
            monkeypatch.setattr(judge_module, "_load_trained_classifier_model", lambda config: modelo_falso)

            estado = _judge_state(
                [{"id": 0, "start": 0.0, "end": 3.0, "text": "Vamos a garantizar el presupuesto."}],
                factual_rag_metrics={"by_segment": [{"id": 0, "index": 10.0}]},
            )
            veredicto = consolidation_judge_agent(estado)["verdict"]
            assert "Modelo Inteligente Optimizado" in veredicto["method"]
            assert veredicto["deviation_probability"] == pytest.approx(0.8)
            assert veredicto["label"] == "deviation"
            assert veredicto["confidence"] == pytest.approx(0.6)
            assert veredicto["model_metrics"] == {"auc": 0.9}

    def test_cb_08_helpers_de_origen_y_metadatos(self):
        with _case("CB-08", "Caja Blanca", "extract_youtube_id / speaker / year: ramas internas"):
            pytest.importorskip("youtube_transcript_api", reason="Dependencia de app.py ausente")
            from app import _detect_speaker_name, _detect_speech_year, _extract_youtube_id

            assert _extract_youtube_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
            assert _extract_youtube_id("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
            assert _extract_youtube_id("dQw4w9WgXcQ") == "dQw4w9WgXcQ"
            assert _extract_youtube_id("esto-no-es-un-id-valido") is None

            assert _detect_speaker_name(manual_speaker="X") == ("X", "ingresado manualmente")
            assert _detect_speaker_name()[0] is None
            assert _detect_speaker_name(filename="mensaje de PPK 2017.srt")[0] == "Pedro Pablo Kuczynski"

            assert _detect_speech_year(filename="discurso 2019.srt")[0] == 2019
            assert _detect_speech_year(speaker="Dina Boluarte", filename="mensaje.srt")[0] == 2022
            assert _detect_speech_year(speaker="", filename="mensaje.srt")[0] == _detect_speech_year()[0]


# ======================================================================================
# 6. PRUEBAS DE RENDIMIENTO (6x)
# ======================================================================================
class TestRendimiento:
    """Seis ejecuciones por escenario: RTF del corpus y estabilidad bajo carga concurrente."""

    def test_perf_01_seis_ejecuciones_secuenciales_api(self, client, tmp_path):
        with _case("PERF-01", "Rendimiento", "6 ejecuciones del pipeline completo (RTF <= 0.5)"):
            duraciones: list[float] = []
            veredictos: list[tuple[str, float]] = []
            print("\n  #  |  segundos |    RTF | veredicto/índice", flush=True)
            for corrida in range(1, 7):
                carpeta = tmp_path / f"corrida_{corrida}"
                inicio = time.perf_counter()
                respuesta = client.post(
                    "/api/analizar",
                    json={
                        "video_path": "videos/discurso_prueba.srt",
                        "speaker": "Prueba Institucional",
                        "architecture": "supervisor",
                        "algorithm_mode": "heuristic",
                        "speech_year": 2023,
                        "output_dir": str(carpeta),
                    },
                )
                duracion = time.perf_counter() - inicio
                assert respuesta.status_code == 200, respuesta.text
                cuerpo = respuesta.json()
                rtf = duracion / CORPUS_DURATION_SECONDS
                duraciones.append(duracion)
                veredictos.append((cuerpo["verdict"]["label"], cuerpo["verdict"]["opacity_index"]))
                print(
                    f"  {corrida:>2} | {duracion:9.2f} | {rtf:6.3f} | "
                    f"{cuerpo['verdict']['label']}/{cuerpo['verdict']['opacity_index']}",
                    flush=True,
                )

            _PERF_RUNS["secuencial"] = duraciones
            assert all(d < 120.0 for d in duraciones)
            assert statistics.median(duraciones) / CORPUS_DURATION_SECONDS <= 0.5
            assert len(set(veredictos)) == 1, f"veredictos inestables: {veredictos}"

    def test_perf_02_seis_ejecuciones_concurrentes(self, tmp_path):
        with _case("PERF-02", "Rendimiento", "6 hilos concurrentes sobre el núcleo analítico"):
            def corrida(indice: int) -> dict:
                estado, _ = _run_core_pipeline(
                    CORPUS_SRT, tmp_path / f"concurrente_{indice}", speaker=f"Hilo {indice}"
                )
                return estado["verdict"]

            inicio = time.perf_counter()
            with ThreadPoolExecutor(max_workers=6) as pool:
                veredictos = list(pool.map(corrida, range(6)))
            total = time.perf_counter() - inicio

            assert len(veredictos) == 6
            assert all(v["label"] in {"truth", "neutral", "deviation"} for v in veredictos)
            assert len({v["label"] for v in veredictos}) == 1
            assert total < 120.0
            print(f"  6 hilos | {total:8.2f} s total | {total / 6:.2f} s/corrida", flush=True)

    def test_perf_03_estabilidad_sin_degradacion(self):
        with _case("PERF-03", "Rendimiento", "sin degradación: máx/mín <= 4 y sin tendencia alcista"):
            duraciones = _PERF_RUNS.get("secuencial")
            if not duraciones or len(duraciones) != 6:
                pytest.skip("PERF-01 no dejó métricas disponibles")
            ratio = max(duraciones) / min(duraciones)
            assert ratio <= 4.0, f"dispersión excesiva: {duraciones}"
            assert duraciones[-1] <= duraciones[0] * 2.5, f"degradación sostenida: {duraciones}"
            print(
                f"  media {statistics.mean(duraciones):.2f} s | desvío {statistics.stdev(duraciones):.3f} s"
                f" | máx/mín {ratio:.2f}",
                flush=True,
            )
