"""Pruebas del anclaje temporal de los benchmarks sectoriales (año N contra N+1).

Objetivo: un discurso no debe recibir la línea de tiempo ni la evidencia de otro
gobierno o de un periodo anterior. Si el corpus no cubre el periodo, debe declararlo.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.agentes.factual_agent import (
    _benchmark_covers_period,
    _benchmark_government,
    _benchmark_period,
    _resolve_speech_year,
    _select_benchmark,
    _speaker_government,
)

SAGASTI_METADATA = {
    "hito_1": "17 Nov 2020 | Discurso de asunción comprometiendo reforma policial.",
    "hito_2": "Abr-Jun 2021 | Despliegue conjunto de PNP y Fuerzas Armadas.",
    "hito_3": "28 Jul 2021 | Cierre de gestión de transición.",
    "fuente": "Diario Oficial El Peruano (Discurso de Investidura 17 Nov 2020)",
}

BOLUARTE_METADATA = {
    "hito_1": "Ene 2023 | Anuncio de pacificación nacional.",
    "hito_2": "Mar 2023 | Reporte Defensorial confirma 49 fallecidos.",
    "hito_3": "Actualidad | Procesos fiscales abiertos.",
    "fuente": "Defensoría del Pueblo / Ministerio del Interior",
}


def _candidate(government: str, period: dict, distance: float, metadata: dict | None = None) -> dict:
    return {
        "document": "",
        "metadata": metadata or {},
        "distance": distance,
        "government": government,
        "period": period,
    }


class BenchmarkPeriodTest(unittest.TestCase):
    def test_period_is_parsed_from_hitos(self):
        self.assertEqual(_benchmark_period(SAGASTI_METADATA), {"from": 2020, "to": 2021})
        self.assertEqual(_benchmark_period(BOLUARTE_METADATA), {"from": 2023, "to": 2023})
        self.assertIsNone(_benchmark_period({"hito_1": "Actualidad | sin año"}))

    def test_government_is_parsed_from_document_text(self):
        self.assertEqual(
            _benchmark_government("Gobierno de transición de Francisco Sagasti: vacunas y elecciones.", {}),
            "Francisco Sagasti",
        )
        self.assertEqual(
            _benchmark_government("Gobierno de Pedro Castillo: Asamblea Constituyente.", {}),
            "Pedro Castillo",
        )

    def test_period_coverage_uses_n_and_n_plus_one(self):
        period_2023 = {"from": 2023, "to": 2023}
        self.assertTrue(_benchmark_covers_period(period_2023, 2023))
        self.assertFalse(_benchmark_covers_period(period_2023, 2026))
        self.assertFalse(_benchmark_covers_period({"from": 2020, "to": 2021}, 2023))

    def test_speaker_aliases_resolve_to_canonical_government(self):
        self.assertEqual(_speaker_government("Dina Boluarte Zegarra"), "Dina Boluarte")
        self.assertEqual(_speaker_government("Keiko Fujimori"), "Keiko Fujimori")
        self.assertEqual(_speaker_government("Pedro Pablo Kuczynski (PPK)"), "PPK")
        self.assertIsNone(_speaker_government(""))

    def test_old_benchmark_is_rejected_for_a_2026_speech(self):
        candidates = [
            _candidate("Francisco Sagasti", {"from": 2020, "to": 2021}, 0.05),
            _candidate("Dina Boluarte", {"from": 2023, "to": 2023}, 0.30),
        ]
        self.assertIsNone(_select_benchmark(candidates, "Keiko Fujimori", 2026))

    def test_matching_period_and_government_wins(self):
        candidates = [
            _candidate("Francisco Sagasti", {"from": 2020, "to": 2021}, 0.05),
            _candidate("Dina Boluarte", {"from": 2023, "to": 2023}, 0.30),
        ]
        selected = _select_benchmark(candidates, "Dina Boluarte", 2023)
        self.assertIsNotNone(selected)
        self.assertEqual(selected["government"], "Dina Boluarte")

    def test_speaker_year_is_inferred_when_not_explicit(self):
        state = {"transcribed_text": "En este año 2026 iniciamos la reconstrucción nacional."}
        self.assertEqual(_resolve_speech_year(state), 2026)
        self.assertEqual(_resolve_speech_year({"speech_year": 2023}), 2023)
        self.assertEqual(_resolve_speech_year({"config": {"audit": {"speech_year": 2022}}}), 2022)
        self.assertIsNone(_resolve_speech_year({"transcribed_text": "Sin referencias temporales."}))


if __name__ == "__main__":
    unittest.main()
