import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.agentes.linguistic_agent import linguistic_agent
from src.agentes.promise_agent import promise_extractor_agent
from src.agentes.report_agent import report_generator_agent
from src.agentes.sentiment_agent import sentiment_agent
from src.agentes.syntactic_agent import text_opacity_analyst_agent


class FuncionalesTest(unittest.TestCase):
    """Pruebas Funcionales (Casos 3.1 - 3.5): Historias de Usuario y Capacidades del Sistema."""

    def setUp(self):
        self.base_state = {
            "speaker": "Presidente de la República",
            "duration": 12.0,
            "transcribed_text": (
                "Me comprometo a construir cinco hospitales modernos y garantizar el 100% de cobertura en salud este año. "
                "Sin embargo, diversas variables macroeconómicas coyunturales podrían condicionar los plazos."
            ),
            "segments": [
                {
                    "id": 0,
                    "start": 0.0,
                    "end": 6.0,
                    "text": "Me comprometo a construir cinco hospitales modernos y garantizar el 100% de cobertura en salud este año.",
                },
                {
                    "id": 1,
                    "start": 6.0,
                    "end": 12.0,
                    "text": "Sin embargo, diversas variables macroeconómicas coyunturales podrían condicionar los plazos.",
                },
            ],
        }

    def test_3_1_extraccion_promesas_de_gestion(self):
        """Caso 3.1 (RF-01): El sistema identifica y aísla compromisos gubernamentales en el discurso."""
        out = promise_extractor_agent(self.base_state)
        promises = out.get("extracted_promises", [])
        self.assertGreaterEqual(len(promises), 1)
        self.assertIn("hospitales", str(promises).lower())

    def test_3_2_analisis_polaridad_sentimiento(self):
        """Caso 3.2 (RF-02): El agente de sentimiento calcula métricas por segmento."""
        out = sentiment_agent(self.base_state)
        metrics = out.get("sentiment_metrics", {})
        self.assertIn("by_segment", metrics)
        self.assertEqual(len(metrics["by_segment"]), 2)

    def test_3_3_conteo_y_metricas_linguisticas(self):
        """Caso 3.3 (RF-03): El agente lingüístico audita palabras totales y rasgos discursivos."""
        out = linguistic_agent(self.base_state)
        metrics = out.get("linguistic_metrics", {})
        self.assertIn("by_segment", metrics)
        self.assertEqual(len(metrics["by_segment"]), 2)
        self.assertTrue(len(str(metrics)) > 20)

    def test_3_4_calculo_opacidad_sintactica(self):
        """Caso 3.4 (RF-04): El agente sintáctico detecta ambigüedad y calcula índice de opacidad."""
        out = text_opacity_analyst_agent(self.base_state)
        metrics = out.get("syntactic_metrics", {})
        self.assertIn("by_segment", metrics)
        self.assertEqual(len(metrics["by_segment"]), 2)

    def test_3_5_generacion_reporte_auditoria(self):
        """Caso 3.5 (RF-05): El agente de reporte consolida el veredicto y genera salida estructurada."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = {
                **self.base_state,
                "working_dir": tmpdir,
                "sentiment_metrics": {"by_segment": [{"id": 0, "polarity": 0.2}, {"id": 1, "polarity": -0.1}]},
                "linguistic_metrics": {"total_words": 28, "by_segment": [{"id": 0}, {"id": 1}]},
                "syntactic_metrics": {"by_segment": [{"id": 0, "opacity_index": 25.0}, {"id": 1, "opacity_index": 60.0}]},
                "promise_extraction_metrics": {"by_segment": [{"id": 0}, {"id": 1}]},
                "factual_rag_metrics": {"by_segment": [{"id": 0}, {"id": 1}]},
                "extracted_promises": [{"id": 0, "text": "Me comprometo a construir cinco hospitales modernos"}],
                "audit_results": [],
                "verdict": {"label": "neutral", "global_score": 45.0, "critical_findings": 0},
            }
            out = report_generator_agent(state)
            self.assertTrue("report" in out or len(os.listdir(tmpdir)) >= 1)


if __name__ == "__main__":
    unittest.main()

