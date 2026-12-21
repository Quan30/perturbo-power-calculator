"""Report export (meeting 2 Dec 2026, D14): the plots, tables and settings a page shows, in one zip.

A page creates one :class:`Report`, registers what it draws (``figure``, ``table``) and the settings that define it
(``settings``), and ends with :func:`download_box`. The zip holds

* ``settings.json`` - every setting needed to interpret the results (and to regenerate them), plus the app commit;
* ``tables/NN_name.csv`` - each table as shown, full precision;
* ``figures/NN_name.html`` - each plot, interactive, offline (``figures/plotly.min.js`` is shared);
* ``figures/NN_name.json`` - each plot as a Plotly figure spec, to render to SVG/PDF elsewhere
  (``plotly.io.read_json(path).write_image("x.svg")`` with kaleido installed);
* ``README.md`` - the list of files with their captions.

Vector images straight from the app: every chart's camera button saves an SVG (charts.PLOT_CONFIG).
The zip is built only when asked ("Prepare a report"), and it is offered for download only while the settings it
was built with are still the page's settings.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

APP_ROOT = Path(__file__).resolve().parents[1]


def app_commit() -> str:
    """The git commit the app runs from (read from .git without running git), or 'unknown'."""
    git = APP_ROOT / ".git"
    try:
        head = (git / "HEAD").read_text().strip()
        if not head.startswith("ref:"):
            return head[:12]
        ref = head.split(" ", 1)[1]
        if (git / ref).is_file():
            return (git / ref).read_text().strip()[:12]
        for line in (git / "packed-refs").read_text().splitlines():
            if line.endswith(" " + ref):
                return line.split()[0][:12]
    except OSError:
        pass
    return "unknown"


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")[:60] or "item"


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


class Report:
    """Collects what one page shows."""

    def __init__(self, page: str, title: str):
        self.page, self.title = page, title
        self.figures: list[tuple[str, object, str]] = []
        self.tables: list[tuple[str, pd.DataFrame, str]] = []
        self._settings: dict = {}

    def settings(self, **values) -> None:
        self._settings.update(_jsonable(values))

    def figure(self, fig, name: str | None = None, caption: str = "") -> None:
        if name is None:
            title = getattr(getattr(fig.layout, "title", None), "text", None)
            axes = [getattr(fig.layout.yaxis.title, "text", None), getattr(fig.layout.xaxis.title, "text", None)]
            name = title or " vs ".join(a for a in axes if a) or "figure"
        self.figures.append((name, fig, caption))

    def table(self, frame: pd.DataFrame, name: str, caption: str = "") -> None:
        data = frame.data if hasattr(frame, "data") and not isinstance(frame, pd.DataFrame) else frame  # a Styler
        self.tables.append((name, pd.DataFrame(data).copy(), caption))

    def signature(self) -> str:
        """Changes whenever a setting changes (the zip is offered only for the settings it was built with)."""
        return hashlib.sha256(json.dumps(self._settings, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def to_zip(self) -> bytes:
        from plotly.offline import get_plotlyjs
        created = datetime.now(timezone.utc).isoformat(timespec="seconds")
        buffer = io.BytesIO()
        lines = [f"# {self.title}", "", f"Saved from the PerTurbo Power Calculator on {created} (app commit "
                 f"{app_commit()}).", "", "`settings.json` holds every setting behind these results.", ""]
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("settings.json", json.dumps({"page": self.title, "created_utc": created, "app_commit": app_commit(),
                                                     **self._settings}, indent=1, default=str))
            if self.tables:
                lines += ["## Tables", ""]
            for i, (name, frame, caption) in enumerate(self.tables, 1):
                path = f"tables/{i:02d}_{_slug(name)}.csv"
                zf.writestr(path, frame.to_csv(index=not isinstance(frame.index, pd.RangeIndex)))
                lines.append(f"- `{path}`: {name}" + (f". {caption}" if caption else ""))
            if self.figures:
                zf.writestr("figures/plotly.min.js", get_plotlyjs())
                lines += ["", "## Figures", "", "Each figure as `.html` (interactive, offline) and `.json` (Plotly spec; "
                          "render to SVG/PDF with `plotly.io.read_json(path).write_image('figure.svg')`).", ""]
            for i, (name, fig, caption) in enumerate(self.figures, 1):
                stem = f"figures/{i:02d}_{_slug(name)}"
                zf.writestr(f"{stem}.html", fig.to_html(include_plotlyjs="directory", full_html=True))
                zf.writestr(f"{stem}.json", fig.to_json())
                lines.append(f"- `{stem}.html` / `.json`: {name}" + (f". {caption}" if caption else ""))
            zf.writestr("README.md", "\n".join(lines) + "\n")
        return buffer.getvalue()


def download_box(report: Report, file_stem: str) -> None:
    """Sidebar box at the end of the page: prepare the zip, then download it (while the settings are unchanged)."""
    state = st.session_state
    key = f"report_zip_{report.page}"
    st.sidebar.header("Save this analysis")
    st.sidebar.caption(f"A zip with the {len(report.figures)} plots, {len(report.tables)} tables and every setting of "
                       "this page. Single plots: the camera button on each chart saves an SVG.")
    if st.sidebar.button("Prepare a report", key=f"report_prepare_{report.page}"):
        with st.spinner("Writing the report..."):
            state[key] = (report.signature(), report.to_zip())
    stored = state.get(key)
    if stored and stored[0] == report.signature():
        st.sidebar.download_button("Download the report (zip)", stored[1], file_name=f"{file_stem}.zip",
                                   mime="application/zip", key=f"report_download_{report.page}")
    elif stored:
        st.sidebar.caption("The settings changed since the report was prepared; prepare it again.")
