"""User-facing dataset names while preserving stable internal identifiers."""

_DATASET_LABELS = {
    "Gasperini": "Enhancer screen — high MOI (Gasperini)",
    "Replogle": "Genome-wide screen — low MOI (Replogle)",
    "Replogle K562 essential": "Comparison: K562 essential-gene screen — low MOI (Replogle; not the main vignette)",
    "Custom": "Custom",
}

# Design-grid simulations are keyed by the longer artifact dataset names.
_PREFIX_LABELS = (
    ("gasperini-like", "Enhancer screen — high MOI (Gasperini-like simulation)"),
    ("replogle-like", "Genome-wide screen — low MOI (Replogle-like simulation)"),
)


def dataset_label(dataset: str) -> str:
    if dataset in _DATASET_LABELS:
        return _DATASET_LABELS[dataset]
    low = str(dataset).lower()
    for prefix, label in _PREFIX_LABELS:
        if low.startswith(prefix):
            return label
    return dataset


def cells_unit(dataset: str) -> str:
    """Low-MOI Replogle-style screens count cells per target; Gasperini-style per guide."""
    return "target" if str(dataset).lower().startswith("replogle") else "guide"


def cells_label(dataset: str, *, capitalize: bool = True) -> str:
    text = f"cells per {cells_unit(dataset)}"
    return text.capitalize() if capitalize else text
