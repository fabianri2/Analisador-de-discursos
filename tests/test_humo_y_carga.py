"""Pruebas automatizadas de Humo (Smoke) y Carga básica (Load) del sistema."""
from __future__ import annotations

import asyncio
import io
import sys
import time
import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

try:
    import api  # type: ignore
    from fastapi import HTTPException, UploadFile  # type: ignore

    HAS_FASTAPI = True
except ImportError:
    api = None
    HTTPException = Exception
    UploadFile = None
    HAS_FASTAPI = False

from src.adapters.analysis_gateway import create_speech_analysis_use_case
from src.domain.entities import AlgorithmMode, AnalysisRequest


class HumoYCargaTest(unittest.TestCase):
    """Suite dedicada para Pruebas de Humo (API) y Carga (latencia/memoria)."""

    @unittest.skipUnless(HAS_FASTAPI, "fastapi no instalado en este entorno")
    def test_humo_health_y_listado_corpus(self):
        health = api.health_check()
        self.assertEqual(health.get("estado"), "activo")
        self.assertIn("supervisor", health.get("arquitecturas_soportadas", []))
        self.assertIn("supervisor-hitl", health.get("arquitecturas_soportadas", []))

        videos = api.listar_videos()
        self.assertIsInstance(videos, list)
        self.assertGreater(len(videos), 0)

    @unittest.skipUnless(HAS_FASTAPI, "fastapi no instalado en este entorno")
    def test_humo_upload_rechaza_extension_invalida_y_vacio(self):
        invalid_file = UploadFile(filename="malicioso.txt", file=io.BytesIO(b"hola mundo"))
        with self.assertRaises(HTTPException) as ctx_ext:
            asyncio.run(api.subir_archivo(invalid_file))
        self.assertEqual(ctx_ext.exception.status_code, 400)

        empty_srt = UploadFile(filename="vacio.srt", file=io.BytesIO(b"   \n  "))
        with self.assertRaises(HTTPException) as ctx_empty:
            asyncio.run(api.subir_archivo(empty_srt))
        self.assertEqual(ctx_empty.exception.status_code, 400)

    def test_carga_repetida_supervisor_bajo_1gb(self):
        use_case = create_speech_analysis_use_case()
        srt_path = str(REPOSITORY_ROOT / "videos" / "discurso_prueba.srt")
        t0 = time.perf_counter()
        for idx in range(3):
            req = AnalysisRequest(
                video_path=srt_path,
                speaker="Dina Boluarte",
                architecture="supervisor",
                output_dir=f"results/_prueba_carga_{idx}",
                algorithm_mode=AlgorithmMode.HEURISTIC,
                verbose=False,
                speech_year=2023,
            )
            res = use_case.execute(req)
            self.assertIn(res.verdict.get("label"), ("truth", "neutral", "deviation"))
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 60.0)

        try:
            import psutil

            rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)
            self.assertLess(rss_mb, 1024.0)
        except ImportError:
            pass


if __name__ == "__main__":
    unittest.main()
