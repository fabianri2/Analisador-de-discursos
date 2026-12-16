"""Determinismo de la cadena de análisis en seis corridas consecutivas (E4).

Se ejecuta la cadena de agentes (ingesta, transcripción, promesas, sentimiento,
lingüístico, sintáctico y juez) seis veces sobre el mismo subtítulo y se exige
que las métricas de cada familia y el veredicto sean idénticos.
"""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.agentes.ingestion_agent import ingestion_agent  # noqa: E402
from src.agentes.judge_agent import consolidation_judge_agent  # noqa: E402
from src.agentes.linguistic_agent import linguistic_agent  # noqa: E402
from src.agentes.promise_agent import promise_extractor_agent  # noqa: E402
from src.agentes.sentiment_agent import sentiment_agent  # noqa: E402
from src.agentes.syntactic_agent import text_opacity_analyst_agent  # noqa: E402
from src.agentes.transcription_agent import transcription_agent  # noqa: E402
from src.config import cargar_config  # noqa: E402

SEGMENTOS = [
    (0.0, 6.0, "Vamos a garantizar el presupuesto para salud y educación este año."),
    (6.0, 12.0, "Sinceramente, creo que hubo errores, pero todo fue transparente."),
    (12.0, 18.0, "El crecimiento económico fue moderado y la inflación se mantuvo estable."),
]


def _escribir_srt(ruta: Path) -> None:
    def ts(segundos: float) -> str:
        ms = int(round(segundos * 1000))
        h, rem = divmod(ms, 3_600_000)
        m, rem = divmod(rem, 60_000)
        s, ms = divmod(rem, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    bloques = [
        f"{idx}\n{ts(ini)} --> {ts(fin)}\n{texto}\n"
        for idx, (ini, fin, texto) in enumerate(SEGMENTOS, start=1)
    ]
    ruta.write_text("\n".join(bloques), encoding="utf-8")


def _una_corrida(srt: Path, workdir: Path) -> dict:
    config = cargar_config()
    config["judge"]["trained_model_path"] = None
    estado = {"video": str(srt), "config": config, "working_dir": str(workdir)}
    with contextlib.redirect_stdout(io.StringIO()):
        estado.update(ingestion_agent(estado))
        estado.update(transcription_agent(estado))
        estado.update(promise_extractor_agent(estado))
        estado.update(sentiment_agent(estado))
        estado.update(linguistic_agent(estado))
        estado.update(text_opacity_analyst_agent(estado))
        estado["factual_rag_metrics"] = {
            "by_segment": [
                {"id": s["id"], "index": 18.0, "topic_key": f"base-{s['id']}", "is_primary": False}
                for s in estado["segments"]
            ]
        }
        estado.update(consolidation_judge_agent(estado))
    return estado


class DeterminismoCorridasTest(unittest.TestCase):
    def test_seis_corridas_producen_el_mismo_veredicto_y_metricas(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            srt = base / "discurso.srt"
            _escribir_srt(srt)
            corridas = []
            for i in range(6):
                directorio = base / f"corrida_{i}"
                directorio.mkdir()
                corridas.append(_una_corrida(srt, directorio))

        referencia = corridas[0]
        for estado in corridas[1:]:
            self.assertEqual(referencia["verdict"]["label"], estado["verdict"]["label"])
            self.assertEqual(referencia["verdict"]["opacity_index"], estado["verdict"]["opacity_index"])
            self.assertEqual(referencia["verdict"]["critical_findings"], estado["verdict"]["critical_findings"])
            self.assertEqual(referencia["verdict"]["by_segment"], estado["verdict"]["by_segment"])
            self.assertEqual(referencia["sentiment_metrics"], estado["sentiment_metrics"])
            self.assertEqual(referencia["linguistic_metrics"], estado["linguistic_metrics"])
            self.assertEqual(referencia["syntactic_metrics"], estado["syntactic_metrics"])


if __name__ == "__main__":
    unittest.main()
