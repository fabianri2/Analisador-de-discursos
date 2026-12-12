import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.agentes.ingestion_agent import ingestion_agent
from src.agentes.judge_agent import consolidation_judge_agent, normalize_to_opacity_scale


class CajaNegraTest(unittest.TestCase):
    """Pruebas de Caja Negra (Casos 2.1 - 2.5): Partición Equivalente y Valores Límite."""

    def test_2_1_archivo_inexistente_particion_invalida(self):
        """Caso 2.1: Ruta de archivo local que no existe lanza FileNotFoundError controlado."""
        state = {"video": "ruta/inexistente/discurso_fantasma_2026.mp4"}
        with self.assertRaises(FileNotFoundError):
            ingestion_agent(state)

    def test_2_2_url_externa_sin_archivo_local_particion_invalida(self):
        """Caso 2.2: URL directa sin descarga previa es rechazada por ingestion_agent."""
        state = {"video": "https://sitio-falso-sin-video.com"}
        with self.assertRaises(FileNotFoundError):
            ingestion_agent(state)

    def test_2_3_umbral_juez_limite_inferior_truth(self):
        """Caso 2.3 (Valor límite < 40.0): Puntaje bajo debe emitir etiqueta 'truth'."""
        state = {
            "segments": [{"id": 0, "start": 0.0, "end": 5.0, "text": "Informe técnico anual."}],
            "sentiment_metrics": {"by_segment": [{"id": 0, "z_score": 0.1}]},
            "linguistic_metrics": {"by_segment": [{"id": 0, "z_score": 0.1}]},
            "syntactic_metrics": {"by_segment": [{"id": 0, "z_score": 0.1}]},
            "promise_extraction_metrics": {"by_segment": [{"id": 0, "z_score": 0.1}]},
            "factual_rag_metrics": {"by_segment": [{"id": 0, "z_score": 0.1}]},
            "extracted_promises": [],
            "audit_results": [],
        }
        out = consolidation_judge_agent(state)
        verdict = out.get("verdict") or out.get("final_verdict") or {}
        label = str(verdict.get("label", verdict.get("verdict", ""))).lower()
        self.assertEqual(label, "truth")

    def test_2_4_escala_opacidad_y_umbral_critico(self):
        """Caso 2.4 (Valor límite superior > 65.0): z_score=3.0 supera el umbral crítico de 65.0."""
        self.assertLess(normalize_to_opacity_scale(0.0), 40.0)
        self.assertGreater(normalize_to_opacity_scale(3.0), 65.0)
        self.assertAlmostEqual(normalize_to_opacity_scale(3.0), 84.43, places=1)

    def test_2_5_archivo_srt_valido_particion_equivalente(self):
        """Caso 2.5 (Partición válida): Archivo .srt bien formado calcula duración exacta y sin errores."""
        contenido_srt = (
            "1\n"
            "00:00:01,000 --> 00:00:04,500\n"
            "Construiremos tres hospitales regionales este año.\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".srt", delete=False, encoding="utf-8") as f:
            f.write(contenido_srt)
            ruta_srt = f.name
        try:
            out = ingestion_agent({"video": ruta_srt})
            self.assertEqual(len(out.get("errors", [])), 0)
            self.assertAlmostEqual(out.get("duration", 0.0), 4.5, places=1)
        finally:
            if os.path.exists(ruta_srt):
                os.remove(ruta_srt)


if __name__ == "__main__":
    unittest.main()


