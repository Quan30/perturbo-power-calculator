"""Shared helpers for the vignette scripts: repository path, output folder, writing tables and figures."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def out_dir(path: str | Path) -> Path:
    folder = Path(path).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def write_table(frame, folder: Path, name: str) -> Path:
    path = folder / f"{name}.csv"
    frame.to_csv(path, index=False)
    return path


def write_figure(fig, folder: Path, name: str) -> Path:
    """Interactive HTML (plotly.js from the CDN, so files stay small); the same figure as the web page."""
    path = folder / f"{name}.html"
    fig.write_html(path, include_plotlyjs="cdn", full_html=True)
    return path


def file_sha256(path: str | Path) -> str | None:
    import hashlib
    path = Path(path)
    if path.is_dir():
        digest = hashlib.sha256()
        for item in sorted(path.iterdir()):
            if item.is_file():
                digest.update(item.name.encode()); digest.update(item.read_bytes())
        return digest.hexdigest()
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def baseline_provenance(path: str | Path) -> dict:
    """The fit behind the numbers: path, PerTurbo version recorded by the fit, checksum."""
    from utils_analysis.perturbo_bundle import read_perturbo_bundle
    fit = read_perturbo_bundle(path)
    return {"baseline": Path(path).name, "fit_perturbo_version": fit.perturbo_version, "version_source": fit.version_source,
            "n_genes": fit.n_genes, "n_baseline_cells": fit.n_fit_cells, "sha256": file_sha256(path)}


def write_summary(summary: dict, folder: Path, *, vignette: str, settings: dict, provenance: dict | None = None) -> Path:
    """summary.json: settings, results and what produced them (fits, model tables, simulation artifacts)."""
    from utils_analysis.perturbo_bundle import PINNED_PERTURBO_VERSION
    record = {"vignette": vignette, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "calculator_pins_perturbo": PINNED_PERTURBO_VERSION, "settings": settings,
              "provenance": provenance or {}, "results": summary}
    path = folder / "summary.json"
    path.write_text(json.dumps(record, indent=1, default=str))
    return path


def report(folder: Path, lines: list[str]) -> None:
    print("\n".join(lines))
    print(f"\nOutputs in {folder}:")
    for item in sorted(folder.iterdir()):
        print(f"  {item.name}")
