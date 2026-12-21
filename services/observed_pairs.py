"""Validate compact observed cis results; never infer significance from power."""
import pandas as pd

from utils_analysis.observed import standardize_observed_results


def observed_significance_by_gene(candidates, observed, fdr_threshold):
    """Per gene: candidate pairs with an observed result, and those at q <= ``fdr_threshold``.

    ``observed`` may be PerTurbo rc12 output (``element_effects``: ``crt_saddlepoint_q_value`` or
    ``crt_q_value``) or an older table with ``empirical_fdr`` (audit L3). Pairs without a q-value
    count as not observed.
    """
    if not 0 <= fdr_threshold <= 1:
        raise ValueError('FDR threshold must be in [0, 1]')
    frame = standardize_observed_results(observed)
    pairs = candidates[['element', 'gene']].drop_duplicates().copy()
    pairs[['element', 'gene']] = pairs[['element', 'gene']].astype(str)
    joined = pairs.merge(frame[['element', 'gene', 'q_value']], on=['element', 'gene'], how='left', validate='one_to_one')
    joined['observed'] = joined.q_value.notna()
    joined['significant'] = joined.q_value.le(fdr_threshold)
    out = joined.groupby('gene', as_index=False).agg(
        observed_pairs=('observed', 'sum'), significant_pairs=('significant', 'sum'))
    out.attrs['q_source'] = frame['q_source'].iloc[0] if len(frame) else ''
    return out
