"""Pruebas del agregador de evidencia de calidad (scripts/resumen_calidad.py)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from scripts.resumen_calidad import build_summary, main, render_markdown  # noqa: E402

JUNIT_XML = """<?xml version="1.0" encoding="utf-8"?>
<testsuites>
  <testsuite name="pytest" tests="4">
    <testcase classname="tests.test_api_y_calidad.TestUnitarias" name="test_uno" time="0.25"/>
    <testcase classname="tests.test_api_y_calidad.TestFuncionales" name="test_dos" time="1.50">
      <failure message="fallo simulado">trace</failure>
    </testcase>
    <testcase classname="tests.test_api_y_calidad.TestFuncionales" name="test_tres" time="0.75">
      <skipped message="no aplica"/>
    </testcase>
    <testcase classname="tests.test_supervisor.SupervisorArchitectureTest" name="test_cuatro" time="0.50"/>
  </testsuite>
</testsuites>
"""


class ResumenCalidadTest(unittest.TestCase):
    def _fixture(self, tmp: Path) -> dict[str, Path]:
        junit = tmp / "junit.xml"
        junit.write_text(JUNIT_XML, encoding="utf-8")
        coverage = tmp / "coverage.json"
        coverage.write_text(json.dumps({"totals": {
            "percent_covered": 61.5,
            "covered_lines": 123,
            "num_statements": 200,
            "covered_branches": 4,
            "num_branches": 10,
        }}), encoding="utf-8")
        log = tmp / "calidad.log"
        log.write_text("[Unitarias] UNIT-01 | PASS | 0.2 ms\n42 passed in 1.0s\n", encoding="utf-8")
        perf = tmp / "rendimiento.json"
        perf.write_text(json.dumps({"summary": {"mediana_rtf": 0.041}}), encoding="utf-8")
        return {"junit": junit, "coverage": coverage, "log": log, "perf": perf}

    def test_agrega_suites_fallos_omitidos_y_totales(self):
        with tempfile.TemporaryDirectory() as tmp_raw:
            files = self._fixture(Path(tmp_raw))
            summary = build_summary(
                label="prueba",
                junits=[files["junit"]],
                coverage=files["coverage"],
                logs=[files["log"]],
                performance=files["perf"],
            )
            log_size = files["log"].stat().st_size

        suites = {row["suite"]: row for row in summary["suites"]}
        self.assertEqual(suites["Unitarias"]["cases"], 1)
        self.assertEqual(suites["Funcionales"]["cases"], 2)
        self.assertEqual(suites["Funcionales"]["failures"], 1)
        self.assertEqual(suites["Funcionales"]["skipped"], 1)
        self.assertEqual(summary["totals"], {
            "cases": 4, "failures": 1, "errors": 0, "skipped": 1, "time_s": 3.0,
        })
        self.assertEqual(summary["coverage"]["percent_covered"], 61.5)
        self.assertEqual(summary["logs"][0]["bytes"], log_size)
        self.assertEqual(len(summary["logs"][0]["sha256"]), 64)
        self.assertEqual(summary["performance"]["summary"]["mediana_rtf"], 0.041)
        self.assertIsNone(summary["github_run"])

    def test_ignora_junit_inexistente_y_sin_ficheros(self):
        summary = build_summary(label="vacio", junits=["no_existe.xml"])
        self.assertEqual(summary["suites"], [])
        self.assertEqual(summary["totals"]["cases"], 0)
        self.assertIsNone(summary["coverage"])
        self.assertIsNone(summary["performance"])

    def test_markdown_contiene_suites_cobertura_y_logs(self):
        with tempfile.TemporaryDirectory() as tmp_raw:
            files = self._fixture(Path(tmp_raw))
            summary = build_summary(
                label="suite local", junits=[files["junit"]],
                coverage=files["coverage"], logs=[files["log"]], performance=files["perf"],
            )
            log_text = files["log"].read_text(encoding="utf-8")
        md = render_markdown(summary)
        self.assertIn("# Evidencia de calidad — suite local", md)
        self.assertIn("| Unitarias | 1 | 0 |", md)
        self.assertIn("**61.50 %**", md)
        self.assertIn("Ramas: **40.00 %**", md)
        self.assertIn("42 passed in 1.0s", log_text)
        self.assertIn("## Rendimiento", md)

    def test_cli_escribe_json_md_csv(self):
        with tempfile.TemporaryDirectory() as tmp_raw:
            tmp = Path(tmp_raw)
            files = self._fixture(tmp)
            out = tmp / "salida"
            code = main([
                "--label", "cli", "--junit", str(files["junit"]),
                "--coverage", str(files["coverage"]), "--log", str(files["log"]),
                "--output-dir", str(out), "--run-id", "123", "--commit", "abc123",
                "--branch", "main",
            ])
            self.assertEqual(code, 0)
            self.assertTrue((out / "summary.json").is_file())
            self.assertTrue((out / "summary.md").is_file())
            self.assertTrue((out / "summary.csv").is_file())
            datos = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(datos["github_run"]["id"], "123")
            self.assertEqual(datos["git"], {"commit": "abc123", "branch": "main"})
            csv_text = (out / "summary.csv").read_text(encoding="utf-8")
            self.assertIn("suite,cases,failures", csv_text)
            self.assertIn("Unitarias,1,0,0,0,0.25", csv_text)


if __name__ == "__main__":
    unittest.main()
