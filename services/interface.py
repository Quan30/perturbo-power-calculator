"""Shared user-facing source summaries and setup navigation."""
from pathlib import Path

import streamlit as st

from services.baseline_catalog import validate_baseline
from services.dataset_labels import dataset_label
from services.file_selection import file_label


def _display_path(path: Path) -> str:
    """Show a file relative to the app folder when it lives inside it; never a bare absolute path from this machine."""
    app_root = Path(__file__).resolve().parent.parent
    try:
        return str(path.expanduser().resolve().relative_to(app_root))
    except ValueError:
        return path.expanduser().name


@st.cache_data(show_spinner=False)
def _baseline_info(path: str, signature: tuple):
    return validate_baseline(Path(path))


def show_baseline_summary(path, dataset, *, n_genes=None, container=None):
    from services.baseline_catalog import source_signature
    from utils_analysis.perturbo_bundle import PINNED_PERTURBO_VERSION, is_perturbo_bundle

    ui = container if container is not None else st
    try:
        bundle = is_perturbo_bundle(path)
        info = _baseline_info(str(path), source_signature(Path(path))) if (n_genes is None or bundle) else None
        n_genes = info.n_genes if info is not None else n_genes
        shown = _display_path(Path(path))
        built_in = shown.startswith("baselines/") and not any(part in shown for part in ("uploads", "baseline_jobs"))
        version = getattr(info, "perturbo_version", None) if info is not None else None
        fit = "PerTurbo fit" if version else file_label(Path(path))
        if built_in:
            ui.caption(f"**Reference data:** {dataset_label(dataset)} · {fit} of the full screen · {n_genes:,} genes.")
        else:
            ui.info(f"Active baseline · {dataset_label(dataset)} · {file_label(Path(path))} · {n_genes:,} genes")
            ui.caption(
                "**Approximation for your own fit.** Power is predicted from simulations of the reference screens "
                "(Gasperini, Replogle), using your fit's gene expression, cells, depth and effect size. It does not use "
                "your fit's gene-specific dispersion or covariates, so treat it as a guide. For power simulated from your "
                "own fit, run the local screen simulation (see the README, *Simulate your own screen*).")
        if info is not None and info.kind == "perturbo_bundle" and not info.matches_pinned_version:
            ui.warning(
                "This fit was made with a different PerTurbo version than the one the calculator uses; results may "
                "differ slightly (the versions are listed under *Baseline source details*)."
            )
        with ui.expander('Baseline source details'):
            if built_in:
                st.write(f"The fitted model of the full {dataset_label(dataset)} that the paper uses, included with the app "
                         f"({n_genes:,} genes). It gives each gene's expression and variability in control cells.")
                return
            st.write('Baseline:', _display_path(Path(path)))
            if info is not None and info.description:
                st.write(info.description)
            elif info is None or info.kind == "npz":
                st.caption('Calculator baseline file (.npz). PerTurbo fit folders record the PerTurbo '
                           'version and fit settings; .npz files may not.')
            st.caption('This is the baseline used for this calculation. Selecting another file changes the results on this page.')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        ui.warning(f'The selected baseline is unavailable or invalid: {exc}')


def show_analysis_support(dataset):
    if dataset == 'Custom':
        st.info('Custom baselines support Analysis 2 with your target-gene list. Analysis 1 requires Gasperini genomic annotations. Analysis 3 requires a separate precomputed simulation file; fitting a baseline does not create simulations.')
    elif dataset == 'Replogle':
        st.caption('Use this baseline in Analysis 2. Analysis 1 uses Gasperini genomic annotations; Analysis 3 uses its own simulation file.')
    else:
        st.caption('Use this baseline in Analyses 1–2 with the required annotations or target list. Analysis 3 uses its own simulation file.')


def reset_setup():
    """Clear session inputs only; saved files and worker processes are preserved."""
    prefixes = ('setup_', 'gpu_', 'modality_', 'matrix_', 'perturbation_', 'rule_', 'control_', 'expression_', 'ids_', 'symbols_', 'totals_', 'program_file_', 'program_baseline_', 'cis_baseline_', 'custom_fit_', 'shared_dataset')
    for key in list(st.session_state):
        if str(key).startswith(prefixes):
            del st.session_state[key]


def show_next_analysis(dataset):
    if st.button('Continue to Analysis 2'):
        st.switch_page('pages/analysis2_target_program.py')
    if dataset == 'Gasperini' and st.button('Continue to Analysis 1'):
        st.switch_page('pages/analysis1_cis_power.py')


# ---- empirical-engine controls shared by Analyses 1 and 2 -------------------
def select_simulation_reference(baseline_hint, fallback_family, *, key=None, container=None):
    """The power model for this page: Gasperini simulations on the locus page, Replogle on the TF page.

    (Until 2 Dec this was a sidebar box; it only switched between the two internal models, so it was removed.)
    """
    from utils_analysis.engines import default_engine
    return fallback_family, default_engine(fallback_family)


def show_engine_caption(model, effect_percent, cells, depth, *, container=None):
    """One-line provenance caption, and a warning when the design lies outside the simulated range."""
    from utils_analysis.engines import support_description
    ui = container if container is not None else st
    ui.caption(support_description(model))
    support = getattr(model, "support", None) or {}
    notes = []
    if "cells" in support and not support["cells"][0] <= cells <= support["cells"][1]:
        notes.append(f"cells outside the simulated range {support['cells'][0]:g}-{support['cells'][1]:g}")
    if "depth" in support and not support["depth"][0] <= depth <= support["depth"][1]:
        notes.append(f"depth outside the simulated range {support['depth'][0]:g}x-{support['depth'][1]:g}x")
    if notes:
        ui.warning("No power estimate: " + "; ".join(notes) + ". The calculator does not extrapolate.")


def preferred_simulation_dataset(datasets):
    """Prefer Replogle only when its simulations are actually available."""
    return next((d for d in datasets if str(d).lower().startswith('replogle')), datasets[0])


def median_design_value(values):
    """Nearest available design to the median; ties use the smaller design."""
    import statistics
    ordered = sorted(set(values))
    median = statistics.median(ordered)
    return min(ordered, key=lambda value: (abs(value - median), value))


def show_navigation(default: str = "Gasperini") -> str:
    """Sidebar links to the three analyses and the shared Dataset box (services/navigation.py)."""
    from services.navigation import sidebar
    return sidebar(default)


def method_text() -> str:
    """How power is computed, in plain words (shown on every page)."""
    return ('PerTurbo was fitted to real screens (the Gasperini enhancer screen; the Replogle genome-wide and '
            'essential-gene screens). From these fits, new screens were simulated with known true effects and analysed '
            'with PerTurbo as real screens are; power is the share of simulated screens in which a true effect was found. '
            '*Compare screen designs* shows these simulations directly (20 simulated screens per design). *Estimate '
            'cis power for nearby genes* and *Estimate trans power for a gene set* predict power for any gene from its '
            'expression, the cells, the depth and the effect, with models learned from simulations: for cis, '
            'simulations of every Gasperini gene (a hit at the real screen\'s 10 % FDR cutoff); for '
            'gene sets, simulations of CollecTRI regulons in the genome-wide Replogle screen (hits '
            'at 10 % FDR within the gene set). Settings are limited to the simulated ranges, and a gene outside the '
            'simulated expression range gets no estimate rather than an extrapolated one. Power assumes the effect is '
            'real and the guide works; high predicted power with no observed hit does not prove there is no effect.')


def show_method_status():
    st.caption('Power = the chance that PerTurbo detects an assumed effect (10 % FDR), learned from simulated screens.')
    with st.expander('How power is computed, and its limits', expanded=False):
        st.write(method_text())
