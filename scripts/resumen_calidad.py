"""Agrega evidencia de calidad del proyecto en JSON, CSV y Markdown.

Entradas:
  * uno o varios XML de JUnit generados por pytest;
  * opcionalmente el JSON de cobertura de coverage.py;
  * opcionalmente logs de ejecución (se registrar tamaño y SHA-256);
  * opcionalmente el JSON de un benchmark de rendimiento.

Salida (en --output-dir):
  summary.json  -> datos estructurados para trazabilidad
  summary.md    -> tabla legible (también se usa en GitHub Actions)
  summary.csv   -> una fila por suite

Uso:
    python scripts/resumen_calidad.py \
        --junit reports/junit-calidad.xml \
        --coverage reports/coverage/coverage.json \
        --log reports/logs/calidad.log \
        --output-dir reports/metrics/calidad
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]

#: Etiquetas legibles para las clases de la suite de 6 tipos.
SUITE_LABELS = {
    "TestUnitarias": "Unitarias",
    "TestIntegracion": "Integración",
    "TestFuncionales": "Funcionales",
    "TestCajaNegra": "Caja Negra",
    "TestCajaBlanca": "Caja Blanca",
    "TestRendimiento": "Rendimiento 6x",
}


def _git(args: list[str]) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPOSITORY_ROOT), *args],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip()
        return out or None
    except Exception:  # noqa: BLE001 - la evidencia debe generarse aunque no haya git
        return None


def git_metadata(commit: str | None = None, branch: str | None = None) -> dict[str, Any]:
    return {
        "commit": commit or _git(["rev-parse", "HEAD"]),
        "branch": branch or _git(["rev-parse", "--abbrev-ref", "HEAD"]),
    }


def environment_metadata() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
    }


def _suite_label(classname: str) -> str:
    last = (classname or "").split(".")[-1]
    return SUITE_LABELS.get(last, last or "sin-clase")


def summarize_junit(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    """Lee XML de JUnit y devuelve una fila por suite encontrada."""
    suite_rows: list[dict[str, Any]] = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            continue
        root = ET.parse(path).getroot()
        grouped: dict[str, dict[str, Any]] = {}
        for case in root.iter("testcase"):
            classname = case.get("classname") or ""
            label = _suite_label(classname)
            row = grouped.setdefault(
                label,
                {
                    "suite": label,
                    "source": str(path),
                    "cases": 0,
                    "failures": 0,
                    "errors": 0,
                    "skipped": 0,
                    "time_s": 0.0,
                },
            )
            row["cases"] += 1
            row["time_s"] += float(case.get("time") or 0.0)
            if case.find("failure") is not None:
                row["failures"] += 1
            if case.find("error") is not None:
                row["errors"] += 1
            if case.find("skipped") is not None:
                row["skipped"] += 1
        for row in grouped.values():
            row["time_s"] = round(row["time_s"], 3)
        suite_rows.extend(grouped.values())
    return suite_rows


def totals_from_suites(suites: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "cases": sum(s["cases"] for s in suites),
        "failures": sum(s["failures"] for s in suites),
        "errors": sum(s["errors"] for s in suites),
        "skipped": sum(s["skipped"] for s in suites),
        "time_s": round(sum(s["time_s"] for s in suites), 3),
    }


def parse_coverage(path: str | Path | None) -> dict[str, Any] | None:
    """Soporta el JSON de coverage.py y, como respaldo, su XML."""
    if not path:
        return None
    cov_path = Path(path)
    if not cov_path.is_file():
        return None
    if cov_path.suffix.lower() == ".json":
        data = json.loads(cov_path.read_text(encoding="utf-8"))
        totals = data.get("totals") or {}
        return {
            "source": str(cov_path),
            "percent_covered": totals.get("percent_covered"),
            "lines": totals.get("covered_lines"),
            "statements": totals.get("num_statements"),
            "percent_covered_display": totals.get("percent_covered_display"),
            "branches": totals.get("covered_branches"),
            "num_branches": totals.get("num_branches"),
        }
    root = ET.parse(cov_path).getroot()
    return {
        "source": str(cov_path),
        "line_rate": float(root.get("line-rate") or 0.0),
        "branch_rate": float(root.get("branch-rate") or 0.0),
    }


def log_metadata(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    logs = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            continue
        blob = path.read_bytes()
        logs.append({
            "path": str(path),
            "bytes": len(blob),
            "sha256": hashlib.sha256(blob).hexdigest(),
            "lines": blob.count(b"\n") + (1 if blob and not blob.endswith(b"\n") else 0),
        })
    return logs


def performance_summary(path: str | Path | None) -> dict[str, Any] | None:
    if not path:
        return None
    perf_path = Path(path)
    if not perf_path.is_file():
        return None
    data = json.loads(perf_path.read_text(encoding="utf-8"))
    summary = data.get("summary") if isinstance(data, dict) else None
    return {"source": str(perf_path), "summary": summary}


def build_summary(
    *,
    label: str,
    junits: Iterable[str | Path] = (),
    coverage: str | Path | None = None,
    logs: Iterable[str | Path] = (),
    performance: str | Path | None = None,
    run_id: str | None = None,
    run_url: str | None = None,
    commit: str | None = None,
    branch: str | None = None,
) -> dict[str, Any]:
    suites = summarize_junit(junits)
    totals = totals_from_suites(suites)
    junit_paths = [str(p) for p in junits]
    summary: dict[str, Any] = {
        "label": label,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_metadata(commit, branch),
        "environment": environment_metadata(),
        "junit_files": junit_paths,
        "suites": suites,
        "totals": totals,
        "coverage": parse_coverage(coverage),
        "logs": log_metadata(logs),
        "performance": performance_summary(performance),
        "github_run": {"id": run_id, "url": run_url} if run_id or run_url else None,
    }
    return summary


def _fmt(value: Any, digits: int = 1) -> str:
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return "—"


def render_markdown(summary: dict[str, Any]) -> str:
    lines: list[str] = [f"# Evidencia de calidad — {summary['label']}", ""]
    git = summary.get("git") or {}
    env = summary.get("environment") or {}
    run = summary.get("github_run")
    lines.append(f"- Generado: {summary['generated_at']}")
    lines.append(f"- Commit: `{git.get('commit') or 'n/d'}` · Rama: `{git.get('branch') or 'n/d'}`")
    lines.append(f"- Entorno: Python {env.get('python')} · {env.get('system')} {env.get('release')}")
    if run and run.get("url"):
        lines.append(f"- Run de GitHub Actions: {run['url']}")
    lines.append("")

    lines.append("## Suites")
    lines.append("")
    lines.append("| Suite | Casos | Fallos | Errores | Omitidos | Tiempo (s) |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for row in summary.get("suites") or []:
        lines.append(
            f"| {row['suite']} | {row['cases']} | {row['failures']} | {row['errors']} "
            f"| {row['skipped']} | {row['time_s']:.2f} |"
        )
    totals = summary.get("totals") or {}
    lines.append(
        f"| **Total** | **{totals.get('cases', 0)}** | **{totals.get('failures', 0)}** "
        f"| **{totals.get('errors', 0)}** | **{totals.get('skipped', 0)}** "
        f"| **{totals.get('time_s', 0):.2f}** |"
    )
    lines.append("")

    coverage = summary.get("coverage")
    if coverage:
        lines.append("## Cobertura")
        lines.append("")
        if "percent_covered" in coverage:
            lines.append(
                f"- Líneas: **{_fmt(coverage.get('percent_covered'), 2)} %** "
                f"({coverage.get('lines')}/{coverage.get('statements')} sentencias)"
            )
            if coverage.get("num_branches"):
                branches_pct = 100.0 * (coverage.get("branches") or 0) / coverage["num_branches"]
                lines.append(
                    f"- Ramas: **{branches_pct:.2f} %** "
                    f"({coverage.get('branches')}/{coverage['num_branches']})"
                )
        else:
            lines.append(
                f"- Líneas: **{100 * float(coverage.get('line_rate', 0)):.2f} %** · "
                f"Ramas: **{100 * float(coverage.get('branch_rate', 0)):.2f} %**"
            )
        lines.append("")

    performance = summary.get("performance")
    if performance:
        lines.append("## Rendimiento")
        lines.append("")
        perf = performance.get("summary") or {}
        if perf:
            lines.append("```json")
            lines.append(json.dumps(perf, ensure_ascii=False, indent=2))
            lines.append("```")
        lines.append(f"Detalle: `{performance.get('source')}`")
        lines.append("")

    logs = summary.get("logs") or []
    if logs:
        lines.append("## Logs")
        lines.append("")
        for log in logs:
            lines.append(
                f"- `{log['path']}` — {log['bytes']} bytes, {log['lines']} líneas, "
                f"sha256 `{log['sha256'][:12]}…`"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_outputs(summary: dict[str, Any], output_dir: str | Path) -> dict[str, Path]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "summary.json"
    md_path = out_dir / "summary.md"
    csv_path = out_dir / "summary.csv"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(summary), encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["suite", "cases", "failures", "errors", "skipped", "time_s", "source"]
        )
        writer.writeheader()
        for row in summary.get("suites") or []:
            writer.writerow({k: row.get(k) for k in writer.fieldnames})
    return {"json": json_path, "md": md_path, "csv": csv_path}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Agrega evidencia de calidad en JSON/CSV/Markdown")
    parser.add_argument("--label", default="calidad", help="Etiqueta del conjunto de evidencia")
    parser.add_argument("--junit", action="append", default=[], help="XML de JUnit (repetible)")
    parser.add_argument("--coverage", default=None, help="coverage.json o coverage.xml")
    parser.add_argument("--log", action="append", default=[], help="Log de ejecución (repetible)")
    parser.add_argument("--performance", default=None, help="JSON de benchmark de rendimiento")
    parser.add_argument("--output-dir", default="reports/metrics/calidad")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--run-url", default=None)
    parser.add_argument("--commit", default=None)
    parser.add_argument("--branch", default=None)
    args = parser.parse_args(argv)

    summary = build_summary(
        label=args.label,
        junits=args.junit,
        coverage=args.coverage,
        logs=args.log,
        performance=args.performance,
        run_id=args.run_id,
        run_url=args.run_url,
        commit=args.commit,
        branch=args.branch,
    )
    paths = write_outputs(summary, args.output_dir)
    print(render_markdown(summary))
    print(f"Escrito en: {paths['json']} · {paths['md']} · {paths['csv']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
