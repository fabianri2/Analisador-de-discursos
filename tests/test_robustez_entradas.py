"""Matriz de robustez de entradas (E8): casos límite de subtítulos y archivos.

Criterio: las entradas inválidas o vacías no deben lanzar excepciones no
controladas; el juicio debe quedar en ``neutral`` y marcado como no auditable
cuando no hay texto. Un archivo inexistente sí debe fallar explícitamente.
"""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.agentes.ingestion_agent import ingestion_agent  # noqa: E402
from src.agentes.judge_agent import consolidation_judge_agent  # noqa: E402
from src.agentes.transcription_agent import transcription_agent  # noqa: E402
from src.config import cargar_config  # noqa: E402

CASOS_SIN_TEXTO = {
    "vacio.srt": "",
    "malformado.srt": "esto no es subtitulo\nsin bloques\n",
    "sin_texto.srt": "1\n00:00:00,000 --> 00:00:05,000\n\n",
}


def _config_heuristico() -> dict:
    config = cargar_config()
    config["judge"]["trained_model_path"] = None
    return config


def _analizar_core(ruta: Path, workdir: Path) -> dict:
    estado = {"video": str(ruta), "config": _config_heuristico(), "working_dir": str(workdir)}
    with contextlib.redirect_stdout(io.StringIO()):
        estado.update(ingestion_agent(estado))
        estado.update(transcription_agent(estado))
        estado.setdefault("promise_extraction_metrics", {"by_segment": []})
        estado.setdefault("factual_rag_metrics", {"by_segment": []})
        estado.update(consolidation_judge_agent(estado))
    return estado


class RobustezEntradasTest(unittest.TestCase):
    def test_srt_vacio_es_controlado(self):
        with tempfile.TemporaryDirectory() as td:
            ruta = Path(td) / "vacio.srt"
            ruta.write_text("", encoding="utf-8")
            estado = _analizar_core(ruta, Path(td))
        self.assertEqual(len(estado.get("segments") or []), 0)
        veredicto = estado["verdict"]
        self.assertEqual(veredicto["label"], "neutral")
        self.assertTrue(veredicto.get("transcription_missing"))

    def test_srt_malformado_es_controlado(self):
        with tempfile.TemporaryDirectory() as td:
            ruta = Path(td) / "malformado.srt"
            ruta.write_text(CASOS_SIN_TEXTO["malformado.srt"], encoding="utf-8")
            estado = _analizar_core(ruta, Path(td))
        self.assertEqual(len(estado.get("segments") or []), 0)
        self.assertEqual(estado["verdict"]["label"], "neutral")
        self.assertTrue(estado["verdict"].get("transcription_missing"))

    def test_srt_sin_texto_es_controlado(self):
        with tempfile.TemporaryDirectory() as td:
            ruta = Path(td) / "sin_texto.srt"
            ruta.write_text(CASOS_SIN_TEXTO["sin_texto.srt"], encoding="utf-8")
            estado = _analizar_core(ruta, Path(td))
        self.assertEqual(len(estado.get("segments") or []), 0)
        self.assertEqual(estado["verdict"]["label"], "neutral")

    def test_archivo_inexistente_lanza_filenotfound(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                with contextlib.redirect_stdout(io.StringIO()):
                    ingestion_agent({"video": str(Path(td) / "no_existe.srt")})

    def test_vtt_valido_se_procesa(self):
        contenido = (
            "WEBVTT\n\n00:00:00.000 --> 00:00:04.000\n"
            "Vamos a garantizar el presupuesto para salud.\n"
        )
        with tempfile.TemporaryDirectory() as td:
            ruta = Path(td) / "valido.vtt"
            ruta.write_text(contenido, encoding="utf-8")
            estado = _analizar_core(ruta, Path(td))
        self.assertEqual(len(estado.get("segments") or []), 1)
        self.assertEqual(estado["segments"][0]["text"], "Vamos a garantizar el presupuesto para salud.")
        self.assertIn(estado["verdict"]["label"], {"truth", "neutral", "deviation"})

    def test_segmento_unico_no_rompe_el_juicio(self):
        contenido = (
            "1\n00:00:00,000 --> 00:00:06,000\n"
            "Buenas noches a todos los presentes.\n"
        )
        with tempfile.TemporaryDirectory() as td:
            ruta = Path(td) / "unico.srt"
            ruta.write_text(contenido, encoding="utf-8")
            estado = _analizar_core(ruta, Path(td))
        self.assertEqual(len(estado.get("segments") or []), 1)
        veredicto = estado["verdict"]
        self.assertEqual(len(veredicto["by_segment"]), 1)
        self.assertIn(veredicto["label"], {"truth", "neutral", "deviation"})


if __name__ == "__main__":
    unittest.main()
