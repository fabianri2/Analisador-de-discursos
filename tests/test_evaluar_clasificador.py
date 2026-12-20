"""Pruebas del evaluador honesto del clasificador (E7)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import scripts.evaluar_clasificador as eval_mod  # noqa: E402
from scripts.evaluar_clasificador import evaluar, render_markdown  # noqa: E402

INVALID_CSV = (
    "video,speaker,label\n"
    "videos/discurso.mp4,Presidente_A,truth\n"
    "videos/discurso.mp4,Presidente_A,deviation\n"
    "videos/discurso.mp4,Presidente_B,truth\n"
    "videos/discurso.mp4,Presidente_B,deviation\n"
)


class EvaluarClasificadorTest(unittest.TestCase):
    def _evaluar_con_csv_invalido(self) -> dict:
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_csv = Path(tmpdir) / "etiquetas_invalido.csv"
            fake_csv.write_text(INVALID_CSV, encoding="utf-8")
            with patch.object(eval_mod, "DATASET_ENTRENAMIENTO", fake_csv):
                return evaluar()

    def test_diagnostica_dataset_incompleto_sin_fabricar_metricas(self):
        datos = self._evaluar_con_csv_invalido()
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
        md = render_markdown(self._evaluar_con_csv_invalido())
        self.assertIn("Veredicto: INCONCLUSO", md)
        self.assertIn("| logistic_regression | — | — | — | NO EVALUABLE |", md)
        self.assertIn("| random_forest | — | — | — | NO EVALUABLE |", md)


if __name__ == "__main__":
    unittest.main()
