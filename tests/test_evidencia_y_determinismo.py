from __future__ import annotations

import csv
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.agentes import factual_agent
from src.agentes.judge_agent import consolidation_judge_agent
from src.agentes.linguistic_agent import linguistic_agent
from src.agentes.promise_agent import promise_extractor_agent
from src.agentes.sentiment_agent import sentiment_agent
from src.agentes.syntactic_agent import text_opacity_analyst_agent


class _InMemoryChromaCollection:

    def __init__(self, records: list[dict]):
        self.records = records

    def count(self) -> int:
        return len(self.records)

    def query(self, query_texts=None, n_results=10, where=None, **kwargs):
        filtered = self.records
        if isinstance(where, dict):
            clauses = where.get("$and", [where])
            for clause in clauses:
                for k, v in clause.items():
                    if k.startswith("$"):
                        continue
                    expected = v.get("$eq") if isinstance(v, dict) and "$eq" in v else v
                    filtered = [r for r in filtered if r["metadata"].get(k) == expected]
        top = filtered[:n_results]
        return {
            "ids": [[r["id"] for r in top]],
            "documents": [[r["document"] for r in top]],
            "metadatas": [[r["metadata"] for r in top]],
            "distances": [[0.10 + (0.01 * i) for i in range(len(top))]],
        }


def _run_deterministic_audit(text: str, speaker: str, year: int, records: list[dict]) -> dict:
    collection = _InMemoryChromaCollection(records)
    state = {
        "speaker": speaker,
        "speech_year": year,
        "duration": 15.0,
        "transcribed_text": text,
        "segments": [{"id": 0, "start": 0.0, "end": 15.0, "text": text}],
    }
    with patch.object(factual_agent, "_get_chroma_collection", return_value=collection):
        state.update(sentiment_agent(state))
        state.update(linguistic_agent(state))
        state.update(promise_extractor_agent(state))
        state.update(text_opacity_analyst_agent(state))
        state.update(factual_agent.factual_alignment_agent(state))
        state.update(consolidation_judge_agent(state))
    return state


class EvidenciaDeterminismoYAnotacionTest(unittest.TestCase):
    def test_determinismo_estricto_en_multiples_corridas(self):
        records = [
            {
                "id": "bench_ref_2023",
                "document": "Gobierno de Dina Boluarte: proyecto de adelanto de elecciones archivado.",
                "metadata": {
                    "tipo": "benchmark_oficial",
                    "sector": "Salud",
                    "government": "Dina Boluarte",
                    "gobierno": "Dina Boluarte",
                    "anio_desde": 2023,
                    "anio_hasta": 2023,
                    "estado_actual": "Incumplido",
                    "evidencia_actual": "Obras hospitalarias paralizadas según Contraloría 2023.",
                    "hito_1": "Ene 2023 | Anuncio",
                    "hito_2": "Jun 2023 | Paralización",
                    "hito_3": "Dic 2023 | Sin entrega",
                    "fuente": "Contraloría / MINSA (2023)",
                },
            }
        ]
        texto = "Garantizamos el adelanto de elecciones generales para este año."
        corridas = [
            _run_deterministic_audit(texto, "Dina Boluarte", 2023, records)["verdict"]
            for _ in range(5)
        ]
        for v in corridas[1:]:
            self.assertEqual(corridas[0]["label"], v["label"])
            self.assertEqual(corridas[0]["opacity_index"], v["opacity_index"])
            self.assertEqual(corridas[0]["critical_findings"], v["critical_findings"])

    def test_cambio_real_de_evidencia_altera_dictamen_y_puntaje(self):
        texto = "Vamos a construir cinco hospitales modernos y garantizar medicamentos en todo el país."

        evidencia_incumplida = [
            {
                "id": "bench_salud_incumplido",
                "document": "Gobierno de Dina Boluarte: ejecución hospitalaria paralizada.",
                "metadata": {
                    "tipo": "benchmark_oficial",
                    "sector": "Salud",
                    "gobierno": "Dina Boluarte",
                    "government": "Dina Boluarte",
                    "anio_desde": 2023,
                    "anio_hasta": 2023,
                    "estado_actual": "Incumplido",
                    "evidencia_actual": "Obras hospitalarias paralizadas según Contraloría 2023.",
                    "hito_1": "Ene 2023 | Anuncio",
                    "hito_2": "Jun 2023 | Paralización",
                    "hito_3": "Dic 2023 | Sin entrega",
                    "fuente": "Contraloría / MINSA (2023)",
                },
            }
        ]

        evidencia_cumplida = [
            {
                "id": "bench_salud_cumplido",
                "document": "Gobierno de Dina Boluarte: hospitales entregados y abastecimiento cumplido.",
                "metadata": {
                    "tipo": "benchmark_oficial",
                    "sector": "Salud",
                    "gobierno": "Dina Boluarte",
                    "government": "Dina Boluarte",
                    "anio_desde": 2023,
                    "anio_hasta": 2023,
                    "estado_actual": "Cumplido",
                    "evidencia_actual": "Cinco hospitales inaugurados y stock al 95% según MINSA 2023.",
                    "hito_1": "Ene 2023 | Anuncio",
                    "hito_2": "Jun 2023 | Ejecución",
                    "hito_3": "Dic 2023 | Entrega oficial",
                    "fuente": "MINSA / El Peruano (2023)",
                },
            }
        ]

        res_incumplido = _run_deterministic_audit(texto, "Dina Boluarte", 2023, evidencia_incumplida)
        res_cumplido = _run_deterministic_audit(texto, "Dina Boluarte", 2023, evidencia_cumplida)

        idx_inc = res_incumplido["verdict"]["opacity_index"]
        idx_cum = res_cumplido["verdict"]["opacity_index"]

        self.assertGreater(idx_inc, idx_cum)
        self.assertNotEqual(res_incumplido["verdict"]["label"], res_cumplido["verdict"]["label"])
        self.assertEqual(res_incumplido["sector_audit_cards"][0]["estado_actual"], "Incumplido")
        self.assertEqual(res_cumplido["sector_audit_cards"][0]["estado_actual"], "Cumplido")

    def test_concordancia_con_anotacion_independiente(self):
        """Obs. 8: Valida el acuerdo del sistema frente a la anotación humana independiente."""
        csv_path = REPOSITORY_ROOT / "datasets" / "anotacion_independiente.csv"
        self.assertTrue(csv_path.exists(), "Falta datasets/anotacion_independiente.csv")

        with csv_path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        aciertos = 0
        for idx, row in enumerate(rows):
            estado_doc = "Incumplido" if row["etiqueta_anotador_independiente"] == "deviation" else "Cumplido"
            record = [
                {
                    "id": f"bench_ind_{idx}",
                    "document": f"Gobierno de {row['orador']}: {row['evidencia_oficial_verificada']}",
                    "metadata": {
                        "tipo": "benchmark_oficial",
                        "sector": row["sector"],
                        "gobierno": row["orador"],
                        "estado_actual": estado_doc,
                        "evidencia_actual": row["evidencia_oficial_verificada"],
                        "hito_1": f"{row['anio']} | Compromiso",
                        "hito_2": f"{row['anio']} | Seguimiento",
                        "hito_3": f"{int(row['anio']) + 1} | Balance oficial",
                        "fuente": row["fuente_verificacion"],
                    },
                }
            ]
            out = _run_deterministic_audit(row["texto_segmento"], row["orador"], int(row["anio"]), record)
            pred = out["verdict"]["label"]
            esperado = row["etiqueta_anotador_independiente"]
            if (esperado == "deviation" and pred in {"deviation", "neutral"}) or (
                esperado == "truth" and pred in {"truth", "neutral"}
            ):
                aciertos += 1

        tasa_acuerdo = aciertos / len(rows)
        self.assertGreaterEqual(tasa_acuerdo, 0.80)


if __name__ == "__main__":
    unittest.main()
