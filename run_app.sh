#!/usr/bin/env bash
set -euo pipefail

# Resolve paths relative to this script so it works from any current directory.
app_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$app_dir"

# Keep user-provided paths if these variables have already been set (PERTURBO_CALC_*, or the earlier CORTADO_* names).
setting() {  # setting NAME DEFAULT
    local new="PERTURBO_CALC_$1" old="CORTADO_$1"
    export "$new"="${!new:-${!old:-$2}}"
}
setting DATA_ROOT "$app_dir/baselines"
setting GASPERINI_BASELINE "$app_dir/baselines/gasperini_atscale_rc13"
setting REPLOGLE_BASELINE "$app_dir/baselines/replogle_gwps_rc13"
setting GASPERINI_PAIR_TABLE "$app_dir/artifacts/GSE120861_gene_gRNAgroup_pair_table.at_scale.txt.gz"
setting GASPERINI_DETECTION_SUMMARY "$app_dir/artifacts/gene_detection_summary.parquet"

exec python -m streamlit run "$app_dir/app.py" "$@"
