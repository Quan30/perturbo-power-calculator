"""Locate and validate fitted baselines on the app server.

A baseline is a fitted PerTurbo `.h5mu` (the handoff format, utils_analysis.perturbo_fitted), a
PerTurbo model bundle folder (`metadata.json` + `control_fit.npz`, written by
`perturbo --save-model-params`), or a baseline `.npz` file with `beta_0`, `theta` and `gene_names`
(older calculator baselines and fit jobs).
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from utils_analysis.perturbo_bundle import (
    CONTROL_FIT_FILE,
    METADATA_FILE,
    bundle_root,
    describe_bundle,
    is_perturbo_bundle,
    read_perturbo_bundle,
)


@dataclass(frozen=True)
class BaselineInfo:
    path: Path
    n_genes: int
    has_gene_ids: bool
    kind: str = "npz"                      # "perturbo_bundle" or "npz"
    perturbo_version: str | None = None    # bundles only; recorded by the PerTurbo run
    description: str | None = None         # one-line summary for the UI (bundles only)
    matches_pinned_version: bool | None = None


def source_signature(path: Path) -> tuple[str, int, int]:
    """Cache key for a baseline file or bundle folder: path, newest mtime, total size."""
    resolved = Path(path).expanduser().resolve(strict=True)
    if resolved.is_dir():
        files = [resolved / METADATA_FILE, resolved / CONTROL_FIT_FILE]
        stats = [f.stat() for f in files if f.is_file()]
        if not stats:
            raise OSError(f"Not a baseline folder: {resolved}")
        return str(resolved), max(s.st_mtime_ns for s in stats), sum(s.st_size for s in stats)
    stat = resolved.stat()
    return str(resolved), stat.st_mtime_ns, stat.st_size


def baseline_catalog_signature(root: Path) -> tuple[tuple[str, int, int], ...]:
    """Build a cheap cache key without opening any baseline arrays."""
    root = Path(root).expanduser()
    if not root.is_dir():
        return ()
    signatures = []
    for path in sorted([*root.rglob("*.npz"), *root.rglob(METADATA_FILE), *root.rglob("*.h5mu")]):
        try:
            signatures.append(source_signature(path))
        except OSError:
            continue
    return tuple(signatures)


def order_baseline_choices(
    preferred: Path | None,
    discovered: list[Path],
    default: Path | None = None,
) -> list[Path]:
    """Return unique baseline choices without overriding the user's selection."""
    ordered: list[Path] = []
    for candidate in [preferred, *discovered, default]:
        if candidate is None:
            continue
        path = Path(candidate)
        if path not in ordered:
            ordered.append(path)
    return ordered


def _validate_bundle(path: Path) -> BaselineInfo:
    bundle = read_perturbo_bundle(path)
    return BaselineInfo(
        bundle.path, bundle.n_genes, True, kind="perturbo_bundle",
        perturbo_version=bundle.perturbo_version, description=describe_bundle(bundle),
        matches_pinned_version=bundle.matches_pinned_version,
    )


def validate_baseline(path: Path) -> BaselineInfo:
    path = Path(path).expanduser().resolve(strict=True)
    if is_perturbo_bundle(path):
        return _validate_bundle(path)
    if path.is_dir():
        raise ValueError(
            f"{path.name} is a folder but not a PerTurbo model bundle "
            f"(expected {METADATA_FILE} and {CONTROL_FIT_FILE})"
        )
    with np.load(path, allow_pickle=False) as params:
        missing = {"beta_0", "theta", "gene_names"} - set(params.files)
        if missing:
            raise ValueError("Baseline is missing: " + ", ".join(sorted(missing)))
        beta = np.asarray(params["beta_0"], dtype=float).reshape(-1)
        theta = np.asarray(params["theta"], dtype=float).reshape(-1)
        names = np.asarray(params["gene_names"]).astype(str).reshape(-1)
        ids = np.asarray(params["gene_ids"]).astype(str).reshape(-1) if "gene_ids" in params.files else names
        if not len(beta) or len({len(beta), len(theta), len(names), len(ids)}) != 1:
            raise ValueError("Baseline gene arrays have inconsistent length")
        if not np.isfinite(beta).all() or not np.isfinite(theta).all() or (theta <= 0).any():
            raise ValueError("Baseline beta_0 or theta has invalid values")
        if any(not value or value.lower() == "nan" for value in ids) or len(set(ids)) != len(ids):
            raise ValueError("Baseline stable gene identifiers must be unique and nonempty")
        if "size_factors" in params.files and not np.isfinite(np.asarray(params["size_factors"], dtype=float)).all():
            raise ValueError("Baseline size_factors must be finite")
    return BaselineInfo(path, len(beta), "gene_ids" in params.files)


def discover_baselines(root: Path) -> list[Path]:
    """Valid baselines under `root`: PerTurbo bundle folders, fitted `.h5mu` files and baseline `.npz` files."""
    root = Path(root).expanduser()
    if not root.is_dir():
        return []
    valid: list[Path] = []
    for path in sorted(root.rglob("*.h5mu")):
        if is_perturbo_bundle(path):
            try:
                _validate_bundle(path)
            except (OSError, ValueError, KeyError, TypeError):
                continue
            valid.append(path)
    for path in sorted(root.rglob("*.npz")):
        folder = bundle_root(path)
        if folder is not None:
            if path.name == CONTROL_FIT_FILE and folder not in valid:
                try:
                    _validate_bundle(folder)
                except (OSError, ValueError, KeyError, TypeError):
                    continue
                valid.append(folder)
            continue  # other arrays in a bundle (beta_fit.npz, ...) are not baselines
        try:
            validate_baseline(path)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        valid.append(path)
    return valid
