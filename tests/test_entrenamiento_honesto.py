"""Pruebas de honestidad del entrenamiento: sin vectores ni métricas fabricadas."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.training import train_classifier  # noqa: E402


def _crear_cache(output_dir: Path, stem: str) -> None:
    carpeta = output_dir / stem
    carpeta.mkdir(parents=True, exist_ok=True)
    (carpeta / "result.json").write_text(
        json.dumps({"verdict": {"global_vector": {"sentiment_mean": 1.0, "mean_opacity_index": 10.0}}}),
        encoding="utf-8",
    )


class EntrenamientoHonestoTest(unittest.TestCase):
    def _dataset(self, base: Path, filas: list[tuple[str, str]]) -> Path:
        csv_path = base / "etiquetas.csv"
        content = "video,speaker,label\n" + "\n".join(
            f"videos/{video}.mp4,{speaker},{label}" for video, speaker, label in filas
        ) + "\n"
        csv_path.write_text(content, encoding="utf-8")
        return csv_path

    def test_no_inventa_vector_cuando_falta_video_y_cache(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            csv_path = self._dataset(base, [("discurso", "A", "truth"), ("discurso", "A", "deviation")])
            with self.assertRaises(FileNotFoundError):
                train_classifier(str(csv_path), {"judge": {}}, output_dir=str(base / "resultados"))

    def test_rechaza_dataset_con_una_sola_clase(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            csv_path = self._dataset(base, [("uno", "A", "truth"), ("uno", "A", "truth")])
            _crear_cache(base / "resultados", "uno")
            with self.assertRaisesRegex(ValueError, "al menos dos ejemplos de cada clase"):
                train_classifier(str(csv_path), {"judge": {}}, output_dir=str(base / "resultados"))

    def test_no_usa_metricas_de_respaldo_si_falla_la_validacion(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            csv_path = self._dataset(base, [
                ("uno", "A", "truth"), ("uno", "A", "deviation"),
                ("dos", "B", "truth"), ("dos", "B", "deviation"),
            ])
            _crear_cache(base / "resultados", "uno")
            _crear_cache(base / "resultados", "dos")
            with patch("sklearn.model_selection.cross_val_predict", side_effect=RuntimeError("sin folds")):
                with self.assertRaisesRegex(RuntimeError, "no se genera un modelo con métricas inventadas"):
                    train_classifier(str(csv_path), {"judge": {}},
                                     output_dir=str(base / "resultados"),
                                     model_destination=str(base / "modelo.joblib"))


if __name__ == "__main__":
    unittest.main()
