"""Readable file choices shared by the app's data controls."""
from pathlib import Path

import streamlit as st

from services.uploads import save_uploaded_dataset


# Readable names for the fits that come with the app (their folder names carry version tags).
BUILT_IN_NAMES = {"gasperini_atscale_rc13": "Gasperini K562 enhancer screen (built in)",
                  "replogle_gwps_rc13": "Replogle K562 genome-wide screen (built in)",
                  "replogle_k562_essential_rc13": "Replogle K562 essential-gene screen (built in)"}


def file_label(path: Path) -> str:
    path = Path(path)
    if path.name in BUILT_IN_NAMES:
        return BUILT_IN_NAMES[path.name]
    if path.is_dir():
        from utils_analysis.perturbo_bundle import is_perturbo_bundle
        if is_perturbo_bundle(path):
            return f'PerTurbo fit · {path.name}'
    if path.name == 'baseline_params.npz':
        from services.baseline_jobs import job_source_name, read_job
        try:
            job = read_job(path.parent)
            if job.input_path:
                return f'{job_source_name(job)} · {job.dataset.title()} reference · #{path.parent.name[-6:]}'
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return f'Custom reference · {path.parent.name}' if path.parent.name.startswith('custom_') else f'{path.parent.name} · reference'
    return path.name


def _display_default(default: str) -> str:
    """The default path as the user should see it: relative to the app folder when it lives there."""
    if not default:
        return default
    app_root = Path(__file__).resolve().parent.parent
    try:
        return str(Path(default).expanduser().resolve().relative_to(app_root))
    except (ValueError, OSError):
        return default


def choose_file(label: str, default: str, suffixes: set[str], upload_dir: Path, *, key: str, container=None,
                accept_bundle: bool = False) -> str:
    """Pick a file by upload or server path. With `accept_bundle`, a PerTurbo model bundle folder
    (from `perturbo --save-model-params`) is also a valid choice, entered as a server path."""
    ui = container if container is not None else st

    def usable(value: str) -> bool:
        if not value:
            return False
        if Path(value).is_file():
            return True
        if accept_bundle and Path(value).is_dir():
            from utils_analysis.perturbo_bundle import is_perturbo_bundle
            return is_perturbo_bundle(value)
        return False

    selected = default
    if usable(default):
        ui.caption(f'{label}: {file_label(Path(default))}')
    else:
        ui.info(f'Choose a file for {label.lower()}.')
    with ui.expander(f'Change {label.lower()}', expanded=not usable(default)):
        uploaded = st.file_uploader(f'Upload {label.lower()}', type=sorted(s.lstrip('.') for s in suffixes), key=f'{key}_upload')
        if uploaded is not None:
            signature = (uploaded.name, uploaded.size, getattr(uploaded, 'file_id', None))
            if st.session_state.get(f'{key}_signature') != signature:
                try:
                    saved = save_uploaded_dataset(uploaded, upload_dir, allowed_suffixes=suffixes, prefix=key)
                    st.session_state[f'{key}_saved'] = str(saved)
                    st.session_state[f'{key}_signature'] = signature
                except Exception as exc:
                    st.error(f'Could not read uploaded file: {exc}')
            if st.session_state.get(f'{key}_signature') == signature:
                selected = st.session_state[f'{key}_saved']
        with st.expander('Advanced: server file path'):
            shown = _display_default(default)
            override = st.text_input(f'{label} server path', value=shown, key=f'{key}_path_{default}',
                                     help='Relative to the app folder, or an absolute path on the server.'
                                     + (' A PerTurbo output folder (with metadata.json and control_fit.npz) also works.'
                                        if accept_bundle else ''))
            if override not in (shown, default):
                selected = override
    return selected
