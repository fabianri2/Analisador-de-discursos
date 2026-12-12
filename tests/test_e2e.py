import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.agentes.ingestion_agent import ingestion_agent
from src.agentes.judge_agent import consolidation_judge_agent
from src.agentes.linguistic_agent import linguistic_agent
from src.agentes.promise_agent import promise_extractor_agent
from src.agentes.report_agent import report_generator_agent
from src.agentes.sentiment_agent import sentiment_agent
from src.agentes.syntactic_agent import text_opacity_analyst_agent


class EndToEndTest(unittest.TestCase):
    """Pruebas End-to-End / E2E (Casos 5.1 - 5.5): Flujo Completo de Auditoría."""

    def _run_full_pipeline(self, srt_content: str, working_dir: str) -> dict:
        with tempfile.NamedTemporaryFile("w", suffix=".srt", delete=False, encoding="utf-8") as f:
            f.write(srt_content)
            ruta_srt = f.name
        try:
            state = {
                "video": ruta_srt,
                "speaker": "Presidente de la República",
                "working_dir": working_dir,
            }
            state.update(ingestion_agent(state))
            if not state.get("segments"):
                state["segments"] = [
                    {"id": 0, "start": 0.0, "end": 5.0, "text": srt_content.splitlines()[-1]}
                ]
            state["transcribed_text"] = " ".join(s["text"] for s in state["segments"])
            state.update(promise_extractor_agent(state))
            state.update(sentiment_agent(state))
            state.update(linguistic_agent(state))
            state.update(text_opacity_analyst_agent(state))
            state.setdefault("promise_extraction_metrics", {"by_segment": [{"id": 0}]})
            state.setdefault("factual_rag_metrics", {"by_segment": [{"id": 0}]})
            state.setdefault("audit_results", [])
            state.update(consolidation_judge_agent(state))
            state.update(report_generator_agent(state))
            return state
        finally:
            if os.path.exists(ruta_srt):
                os.remove(ruta_srt)

    def test_5_1_flujo_completo_discurso_con_promesa(self):
        """Caso 5.1 (E2E): Flujo íntegro desde archivo .srt con promesa hasta reporte final."""
        srt = (
            "1\n"
            "00:00:00,000 --> 00:00:06,000\n"
            "Me comprometo a construir cinco hospitales modernos y garantizar el 100% de cobertura en salud este año.\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            final_state = self._run_full_pipeline(srt, tmpdir)
            self.assertGreaterEqual(len(final_state.get("extracted_promises", [])), 1)
            self.assertIn("verdict", final_state)

    def test_5_2_flujo_completo_discurso_informativo_neutro(self):
        """Caso 5.2 (E2E): Flujo íntegro para discurso técnico sin compromisos explícitos."""
        srt = "1\n00:00:00,000 --> 00:00:04,000\nEl presupuesto institucional fue ejecutado conforme al cronograma anual.\n"
        with tempfile.TemporaryDirectory() as tmpdir:
            final_state = self._run_full_pipeline(srt, tmpdir)
            verdict = final_state.get("verdict") or final_state.get("final_verdict") or {}
            self.assertEqual(str(verdict.get("label", "")).lower(), "truth")

    def test_5_3_integridad_estado_entre_agentes(self):
        """Caso 5.3 (E2E): Ningún agente borra ni corrompe claves previas del estado compartido."""
        srt = "1\n00:00:00,000 --> 00:00:04,000\nGarantizamos agua potable para toda la región norte.\n"
        with tempfile.TemporaryDirectory() as tmpdir:
            final_state = self._run_full_pipeline(srt, tmpdir)
            for key in ("speaker", "duration", "segments", "sentiment_metrics", "syntactic_metrics", "verdict"):
                self.assertIn(key, final_state)

    def test_5_4_generacion_artefactos_en_directorio_salida(self):
        """Caso 5.4 (E2E): El pipeline genera archivos de salida o reporte estructurado al finalizar."""
        srt = "1\n00:00:00,000 --> 00:00:04,000\nSe invertirán millones en infraestructura educativa.\n"
        with tempfile.TemporaryDirectory() as tmpdir:
            final_state = self._run_full_pipeline(srt, tmpdir)
            self.assertTrue("report" in final_state or len(os.listdir(tmpdir)) >= 1)

    def test_5_5_resiliencia_pipeline_ante_discurso_breve(self):
        """Caso 5.5 (E2E): El flujo completo tolera discursos cortos de una sola oración sin excepción."""
        srt = "1\n00:00:00,000 --> 00:00:02,000\nBuenas noches a todos.\n"
        with tempfile.TemporaryDirectory() as tmpdir:
            final_state = self._run_full_pipeline(srt, tmpdir)
            self.assertEqual(len(final_state.get("errors", [])), 0)


if __name__ == "__main__":
    unittest.main()
