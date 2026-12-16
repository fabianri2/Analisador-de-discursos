"""Pruebas del evaluador honesto del clasificador (E7)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from scripts.evaluar_clasificador import evaluar, render_markdown  # noqa: E402


class EvaluarClasificadorTest(unittest.TestCase):
    def test_diagnostica_dataset_incompleto_sin_fabricar_metricas(self):
        datos = evaluar()
        self.assertEqual(datos["veredicto"], "INCONCLUSO")
        self.assertEqual(datos["dataset_entrenamiento"]["filas"], 4)
        self.assertIn("videos/discurso.mp4", datos["dataset_entrenamiento"]["videos_referenciados_faltantes"])
        self.assertTrue(datos["dataset_entrenamiento"]["conflictos_misma_video_y_orador"])
        self.assertEqual(datos["anotacion_independiente"]["filas"], 10)
        for modelo in datos["modelos"]:
            self.assertIsNone(modelo["accuracy"])
            self.assertIsNone(modelo["f1"])
            self.assertIsNone(modelo["auc"])
            self.assertEqual(modelo["estado"], "NO EVALUABLE")

    def test_markdown_declara_inconcluso_y_modelos_no_evaluables(self):
        md = render_markdown(evaluar())
        self.assertIn("Veredicto: INCONCLUSO", md)
        self.assertIn("| logistic_regression | — | — | — | NO EVALUABLE |", md)
        self.assertIn("| random_forest | — | — | — | NO EVALUABLE |", md)


if __name__ == "__main__":
    unittest.main()
