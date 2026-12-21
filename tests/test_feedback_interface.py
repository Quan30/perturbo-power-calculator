from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from utils_analysis.analysis1 import evaluate_all_pairs, evaluate_cis_element
from utils_analysis.analysis3 import summarize_power_by_expression_decile
from services.interface import preferred_simulation_dataset, median_design_value


def test_expression_quantiles_keep_ties_together():
    frame = pd.DataFrame({'baseline_expression': [1.] * 15 + [2.] * 10 + [3.] * 10,
                          'empirical_power': [.8] * 35})
    bins = summarize_power_by_expression_decile(frame, .8)
    assert bins.n_pairs.sum() == 35
    assert len(bins) < 10
    assert bins.expression_label.notna().all()
    for expression in [1., 2., 3.]:
        assert ((bins.expression_min <= expression) & (bins.expression_max >= expression)).sum() == 1


def test_constant_expression_is_one_bin():
    bins = summarize_power_by_expression_decile(pd.DataFrame({
        'baseline_expression': [2.] * 20, 'empirical_power': [.5] * 20}), .8)
    assert len(bins) == 1
    assert bins.n_pairs.iloc[0] == 20


def test_dataset_evaluation_matches_each_eligible_element():
    reference = pd.DataFrame({'element': ['A', 'B', 'NTC'], 'gene': ['G1', 'G2', 'G3'],
        'element_chr': ['chr1'] * 3, 'gene_chr': ['chr1'] * 3,
        'distance_bp': [10., 20., 30.], 'fraction_cells_detected': [1.] * 3,
        'reference_expression': [1., 2., 3.], 'theta': [5.] * 3})
    kwargs = dict(window_bp=100., effect_percent=50., cells_per_guide=200,
                  depth_multiplier=1., target_power=.8)
    eligible = reference.loc[reference.element.isin(['A', 'B'])]  # as the Analysis 1 overview does
    all_pairs = evaluate_all_pairs(eligible, **kwargs)
    separate = pd.concat([evaluate_cis_element(reference, e, **kwargs) for e in ['A', 'B']])
    assert set(all_pairs.element) == {'A', 'B'}
    assert np.allclose(all_pairs.sort_values('element').power,
                       separate.sort_values('element').power)


def test_defaults_use_available_dataset_and_design_median():
    assert preferred_simulation_dataset(['Gasperini', 'Replogle']) == 'Replogle'
    assert preferred_simulation_dataset(['Gasperini']) == 'Gasperini'
    assert median_design_value([100, 200, 300, 500, 900]) == 300
    assert median_design_value([100, 200, 500, 900]) == 200


def test_observed_significance_counts_only_joined_unique_pairs():
    from services.observed_pairs import observed_significance_by_gene
    candidates = pd.DataFrame({'element': ['A', 'B', 'C'], 'gene': ['G1', 'G1', 'G2']})
    observed = pd.DataFrame({'element': ['A', 'B', 'D'], 'gene': ['G1', 'G1', 'G9'],
                             'empirical_fdr': [.01, .2, .01]})
    counts = observed_significance_by_gene(candidates, observed, .1).set_index('gene')
    assert counts.loc['G1', 'observed_pairs'] == 2
    assert counts.loc['G1', 'significant_pairs'] == 1
    assert counts.loc['G2', 'observed_pairs'] == 0
    assert 'G9' not in counts.index
    with pytest.raises(ValueError, match='duplicate'):
        observed_significance_by_gene(candidates, pd.concat([observed, observed]), .1)
    observed.loc[0, 'empirical_fdr'] = -1
    with pytest.raises(ValueError, match=r'\[0, 1\]'):
        observed_significance_by_gene(candidates, observed, .1)


def test_home_cards_and_analysis2_defaults():
    from streamlit.testing.v1 import AppTest
    root = Path(__file__).resolve().parents[1]
    home = AppTest.from_file(str(root / 'app.py')).run()
    assert not home.exception
    assert [s.value for s in home.subheader] == ['Compare screen designs for power and cost', 'Estimate cis power for an enhancer or variant on nearby genes',
                                                 'Estimate trans power for a perturbation on a gene set']
    assert [w.label for w in home.button] == ['Open', 'Open', 'Open', 'Use my data: import or fit']
    assert not home.expander
    app = AppTest.from_file(str(root / 'pages/analysis2_target_program.py'), default_timeout=60).run()
    assert not app.exception
    assert next(w for w in app.selectbox if w.label == 'Assumed expression change (%)').value == 20   # trans, Figure 5
    assert next(w for w in app.number_input if w.label == 'Minimum expression (mean UMI/cell)').value == .1
    assert next(w for w in app.radio if w.label == 'Gene set source').value == 'CollecTRI curated regulon'   # as in Figure 6
    # One shared Dataset box in the sidebar (Replogle genome-wide by default on this page)
    assert next(w for w in app.sidebar.radio if w.label == "Fitted screen").value == 'Replogle'
    assert not any(w.label == 'Baseline dataset' for w in app.selectbox)
    assert any(m.value.startswith('**Power of each gene in the set**') for m in app.markdown)


def test_analysis1_detail_gene_defaults_to_the_observed_hit_and_survives_a_design_change():
    from streamlit.testing.v1 import AppTest
    root = Path(__file__).resolve().parents[1]
    app = AppTest.from_file(str(root / 'pages/analysis1_cis_power.py'), default_timeout=120).run()
    assert not app.exception
    gene = next(w for w in app.selectbox if w.label == 'Gene')
    assert gene.value == 'ENSG00000066027'                       # PPP2R5A, the real screen's hit at this enhancer
    gene.set_value(next(g for g in gene.options if g.startswith('NENF')).split('(')[-1].rstrip(')')).run()
    next(w for w in app.sidebar.radio if w.label == 'Start from').set_value('manual').run()
    next(w for w in app.sidebar.number_input if w.label == 'Cells per guide').set_value(1000).run()
    assert not app.exception
    assert next(w for w in app.selectbox if w.label == 'Gene').value.startswith('ENSG')
    assert labels_of(app, next(w for w in app.selectbox if w.label == 'Gene').value) == 'NENF'


def labels_of(app, gene_id):
    return next(o for o in next(w for w in app.selectbox if w.label == 'Gene').options if o.endswith(f'({gene_id})')).split(' (')[0]
