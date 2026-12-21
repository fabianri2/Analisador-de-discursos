"""Pruebas del framework web FastAPI + Jinja2 y desacoplamiento de Streamlit."""
from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.adapters.media_helpers import (
    _detect_speaker_name,
    _detect_speech_year,
    _extract_youtube_id,
)

try:
    from fastapi.testclient import TestClient  # type: ignore
    import api as api_module  # type: ignore

    HAS_FASTAPI = True
except ImportError:
    TestClient = None
    api_module = None
    HAS_FASTAPI = False


class WebFrameworkTest(unittest.TestCase):
    """Valida que la aplicación web FastAPI + Jinja2 opere sin depender de Streamlit."""

    def test_api_y_media_helpers_no_importan_streamlit_ni_app(self):
        for rel_path in ("api.py", "src/adapters/media_helpers.py"):
            source = (REPOSITORY_ROOT / rel_path).read_text(encoding="utf-8")
            tree = ast.parse(source)
            imported: list[str] = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom):
                    imported.append(node.module or "")
            for mod in imported:
                self.assertNotIn("streamlit", mod, f"{rel_path} no debe importar streamlit ({mod})")
                self.assertNotEqual(mod, "app", f"{rel_path} no debe acoplarse a app.py")

    def test_templates_y_estaticos_existen(self):
        for rel in (
            "templates/base.html",
            "templates/index.html",
            "static/css/styles.css",
            "static/js/app.js",
        ):
            path = REPOSITORY_ROOT / rel
            self.assertTrue(path.is_file(), f"Falta archivo del framework web: {rel}")
            self.assertGreater(path.stat().st_size, 100)

    def test_media_helpers_autodetect_sin_streamlit(self):
        sp, _ = _detect_speaker_name(
            filename="sagasti_2020_11_17_asuncion.srt",
            transcript_text="Mencionan a castillo en el texto.",
        )
        yr, _ = _detect_speech_year(
            filename="sagasti_2020_11_17_asuncion.srt",
            speaker=sp or "",
        )
        self.assertEqual(sp, "Francisco Sagasti")
        self.assertEqual(yr, 2020)
        self.assertEqual(_extract_youtube_id("https://youtu.be/dQw4w9WgXcQ"), "dQw4w9WgXcQ")

    @unittest.skipUnless(HAS_FASTAPI, "fastapi no instalado en este entorno")
    def test_rutas_fastapi_jinja2_y_estaticos(self):
        client = TestClient(api_module.app)

        # GET / sin Accept: text/html conserva el contrato JSON de salud
        res_json = client.get("/")
        self.assertEqual(res_json.status_code, 200)
        self.assertEqual(res_json.json()["estado"], "activo")

        # GET / con Accept: text/html sirve la aplicación web Jinja2
        res_html = client.get("/", headers={"Accept": "text/html"})
        self.assertEqual(res_html.status_code, 200)
        self.assertIn("FastAPI + Jinja2", res_html.text)
        self.assertIn("/static/js/app.js", res_html.text)

        # GET /app y activos estáticos
        self.assertEqual(client.get("/app").status_code, 200)
        self.assertEqual(client.get("/api/health").status_code, 200)
        self.assertEqual(client.get("/static/css/styles.css").status_code, 200)
        self.assertEqual(client.get("/static/js/app.js").status_code, 200)


if __name__ == "__main__":
    unittest.main()
