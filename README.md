# PerTurbo Power Calculator

An app for planning and interpreting **Perturb-seq / single-cell CRISPR screens** with
[PerTurbo](https://github.com/pinellolab/PerTurbo). It estimates the power to detect a change in gene expression after
a perturbation, and how that power depends on **cells per guide**, **sequencing depth**, **effect size** and the
gene's **baseline expression**. Power is the power of PerTurbo's own test, measured on screens simulated from PerTurbo
fits of real data.

It answers three questions (Figure 5 of the PerTurbo manuscript shows each on the Gasperini K562 enhancer screen):

| Application | Question |
|---|---|
| **Compare screen designs for power and cost** | Across a whole screen, what share of true effects would each design find, what does it cost, and which design is best for my budget? |
| **Estimate cis power for an enhancer or variant on nearby genes** | Which genes near this enhancer or variant could the screen detect, if the element changed them? |
| **Estimate trans power for a perturbation on a gene set** | Could the screen detect a perturbation's effect on each gene of a set (a regulon, pathway or my own list), and on the set as a whole? |

It ships with PerTurbo fits of three public K562 screens, so **everything works right after installation**, offline,
on a CPU:

* **Enhancer screen, high MOI:** Gasperini *et al.*, *Cell* 2019 (GEO GSE120861, at-scale)
* **Genome-wide and essential-gene screens, low MOI:** Replogle *et al.*, *Cell* 2022

Your own screen comes in as PerTurbo's `fitted.h5mu`.

---

## Install and run

Requires Python 3.12 (tested) and `git`; Linux or macOS (Windows via WSL).

```bash
git clone https://github.com/Quan30/perturbo-power-calculator.git
cd perturbo-power-calculator
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt      # installs PerTurbo 2.0.0rc13 from PyPI (CPU)
bash run_app.sh                      # then open http://localhost:8501
```

On a remote server: `bash run_app.sh --server.address 0.0.0.0 --server.port 8501`, and forward the port with
`ssh -N -L 8501:localhost:8501 user@server`. A GPU is needed only to fit new screens or simulate your own screen
(`pip install "perturbo[cuda]==2.0.0rc13"` on an NVIDIA CUDA 12 machine). The three applications run on a CPU.

The defaults are the worked example of the manuscript: a 35 % decrease for cis effects, 20 % for trans effects, a
target power of 80 % and a budget of $50,000.

---

## How power is computed

**Power** of a true effect = the share of simulated screens in which PerTurbo's conditional randomization test calls
it. **Average power** = the mean over many true effects = the share of true effects one screen finds.

* **Compare screen designs** shows repeated simulations directly. For the Gasperini screen: 42 designs (25–1,000 cells
  per guide × 5K–100K UMIs per cell), each simulated 20 times; every simulated screen has 1,250 enhancers from the
  real candidate map and **500 planted true effects among 17,156 tested enhancer–gene pairs**, a 35 % decrease each;
  hits at Benjamini–Hochberg q < 0.1 over the tested pairs. Cost covers the full library (13,189 guides for
  Gasperini): whole 10x kits and sequencing flow cells (scPower cost function; prices editable). The recommended design
  is the affordable design with the highest average power. For the Replogle genome-wide screen: 31 designs, 200
  simulated perturbations.
* **Estimate cis power** uses a power model trained on simulations of every Gasperini gene (one enhancer with two
  guides; 50–2,000 cells per guide, 0.5–2× depth, 10–50 % effects); a gene counts as found at the real screen's
  significance cutoff (p ≤ 8.4 × 10⁻⁴, its 10 % FDR among candidate pairs).
* **Estimate trans power** uses a power model trained on simulations of CollecTRI regulons in the genome-wide screen
  (every target changed together; 50–800 cells per perturbation, 0.5–2× depth; hits at q < 0.1 within the set). For
  the set as a whole, a one-sided Fisher test compares the **proportion of the set that is DE** with the **proportion
  of the background that is DE** (you set the assumed background proportion); where the real screen's calls are
  available, a check on matched comparison sets is shown too.

Both models only interpolate between simulated designs and effects. A gene whose expression lies outside the simulated
range gets **"No estimate"**, never an extrapolated number. Expression is each gene's mean UMIs per cell in the screen.

---

## Use your own screen

* **Give its fit.** Fit your screen with PerTurbo (2.0.0rc13 or later) and select its `fitted.h5mu` in any application
  or in Data Setup (*Import a PerTurbo fit*). The app reads only the stored fit, not the count matrix. Power then comes
  from the calculator's models with your genes' expression, cells, depth and effect; the models were learned on the
  reference screens and do not see your fit's gene-specific dispersion or covariates.
* **Or fit raw data in the app** (Data Setup → *Compute from raw data*) or on the command line:
  `python scripts/fit_baseline.py --help`. Genome-wide screens need a GPU.
* **Simulate your own screen** for screen-wide power from your own fit (heavy runs want a GPU):

  ```bash
  python scripts/simulate_screen.py --fitted run/fitted.h5mu --pairs candidate_pairs.csv --out my_power \
      --cells 50 100 200 500 --depths 0.5 1 2 --replicates 10 --n-elements 300 --n-planted 60 --device gpu
  ```

  then *Compare screen designs → Simulation results → Your own screen*, with `my_power/calculator`. The fit, the
  simulator and the PerTurbo CLI must be the same version; all three are recorded in `run/runtime.json`.

| Your screen | Cis and trans applications | Simulate your own screen (screen-wide power, best design) |
|---|---|---|
| **High MOI, cis** (enhancer screens) | yes, from its `fitted.h5mu` | **yes** (`scripts/simulate_screen.py`) |
| **Low MOI, trans** (one perturbation per cell) | yes, from its `fitted.h5mu` | **not yet**: the command stops with a message; the built-in genome-wide grid was made with research scripts, not a tested user workflow |

**End-to-end example:** `bash examples/user_screen/run_example.sh example_user_screen` fits PerTurbo's teaching subset of
the Gasperini screen, runs the cis and trans applications on that fit, simulates it at 5 designs and recommends a design
(CPU only, about an hour; each step writes tables, figures and a `summary.json`).

---

## Reproduce Figure 5

Every panel of Figure 5 and its supplement is drawn from the tables in this repository by the calculator's own
functions, and the three walkthrough scripts give the same tables as the app:

```bash
bash scripts/vignettes/run_figure5.sh figure5_check       # the three walkthroughs + Figure 5 + a table-by-table check
python scripts/figure5/make_figure5_supplement.py --out figure5_check/figure \
    --x952 artifacts/gasperini_rc13_x952_effects.csv.gz    # the supplement
```

The output folder must be new or empty. Optional extras:

* `scripts/figure5/igv_locus.py` draws panel e with IGV.js (needs `igv.min.js`, Playwright with Chromium, and internet
  for the hg19 reference); without it, `make_figure5.py` draws its own locus view.
* `scripts/figure5/luca_layout/` assembles the two Letter pages (needs `pymupdf`, `reportlab`, and Arial or the free
  Liberation Sans fonts; see its README).
* `scripts/figure5/cis_model_validation.py`, `cis_model_same_rule.py` and `gene_set_model_check.py` re-check the power
  models against the simulations; they read the simulation runs, which are not in the repository (they are large);
  their results are summarised in the tables and legends.

The simulations themselves (hundreds of GPU-hours) are not rerun here: the repository ships their results.

---

## Versions behind the results

| Result | PerTurbo | Record |
|---|---|---|
| Reference fits (Gasperini at-scale, Replogle genome-wide, K562 essential) | 2.0.0rc13 (commit `39462f9`) | `baselines/*_rc13/provenance.json` |
| Screen-design simulations (Compare screen designs; Figure 5b–d grid and circles; supplement a–c) | 2.0.0rc12 (`503a97a`) | `artifacts/fig6_rc12_provenance.json` |
| Cis power model (Figure 5d curves, e–f) | rc13 all-gene simulations | `artifacts/engine_rc12_gasperini_provenance.json` |
| Gene-set power model (Figure 5g–i; supplement d–h) | rc12 regulon simulations, rc13 expression | `artifacts/engine_rc12_replogle_provenance.json` |

The same 40 simulated screens analysed with rc12 and with the 2.0.0rc13 release gave near-identical calls (average power
73.44 vs 73.45 % and 82.06 vs 82.05 %; 2 of 20,000 planted calls differ). `requirements.txt` pins the 2.0.0rc13
release. [`data/README.md`](data/README.md) describes every bundled file.

---

## Settings

`run_app.sh` points the app at the bundled files. To use others, set these environment variables before launching
(the earlier names `CORTADO_*` still work):

| Variable | Purpose |
|---|---|
| `PERTURBO_CALC_DATA_ROOT` | Folder scanned for fits; fit jobs are written here (default `baselines/`) |
| `PERTURBO_CALC_GASPERINI_BASELINE`, `PERTURBO_CALC_REPLOGLE_BASELINE`, `PERTURBO_CALC_K562_ESSENTIAL_BASELINE` | Default fits of the built-in screens |
| `PERTURBO_CALC_GASPERINI_PAIR_TABLE`, `PERTURBO_CALC_GASPERINI_DETECTION_SUMMARY` | Element–gene pairs and per-gene detection for the cis application |
| `PERTURBO_CALC_GASPERINI_GENOME_BUILD` | Genome build of the pair-table coordinates (needed for variant input) |
| `PERTURBO_CALC_K562_M2KB_PROGRAMS` | K562 TF program table for the trans application |
| `PERTURBO_CALC_FIG6_ARTIFACTS` | Folder with the screen-design simulation tables (default `artifacts/`) |
| `PERTURBO_CALC_SCREEN_SIMULATION` | Folder of your own screen's simulation results |
| `PERTURBO_CALC_EMPIRICAL_PAIRS_GASPERINI`, `PERTURBO_CALC_EMPIRICAL_PAIRS_REPLOGLE` | Replacement training tables for the two power models |

---

## Run the tests

```bash
pip install pytest
python -m pytest -q tests
```

---

## Limitations

Power is conditional: it assumes the stated effect occurs and the guides are active. A gene with high predicted power
and no observed hit is not proof of no effect, and annotated gene sets (regulons, nearby genes) are candidates, not
confirmed targets. A variant window is a hypothetical locus, not an allele-specific effect.

* **Interpolation.** The cis and trans models interpolate simulated outcomes over expression, cells, depth and effect;
  dispersion, size-factor spread, MOI, number of controls and the size of the testing family are not inputs. Held-out
  error per design: about 2.4 points (trans), 1.2–1.7 points (cis). Checked directly on the Gasperini screen, the trans
  model is conservative (it predicts lower power than direct simulation).
* **Simulated range.** Inputs are limited to the simulated designs: 50–2,000 cells per guide (cis) and 50–800 cells
  per perturbation (trans), at most 2× the real depth; genes outside the simulated expression range get "No estimate".
* **Screen-wide denominators.** Compare screen designs reports a declared sample of true effects (500 planted cis pairs
  among 1,250 Gasperini enhancers; 13,489 trans pairs for the genome-wide screen) at one effect size (35 % decrease),
  not every pair of the real screen. The budget optimum is the best of the simulated designs.
* **Gene-set test.** The test of a set as a whole assumes genes are called independently. Real responses are
  correlated, so on real calls a plain Fisher test flags unrelated sets more often than it assumes; the app's check on
  matched comparison sets shows this where real calls are available.
* **Own screens.** Simulating your own screen supports high-MOI cis screens only (see above).
* **Observed calls** come from each screen's own testing family and are shown beside predicted power, not as its
  calibration.

---

## Citation

If you use this calculator, please cite the PerTurbo manuscript (in preparation):

> Blaine L.\*, Lu J.\*, Jankowiak M., Ryu J., Ferreira da Silva L., Heinig M., Pinello L.
> *Robust differential expression and power analysis for genome-scale Perturb-seq with PerTurbo.*

## License

GPL-3.0-or-later, the same as PerTurbo (see `LICENSE` and `NOTICE`). The earlier public release (November 2026) was
MIT-licensed; that notice is kept in `LICENSES/MIT.txt` and still applies to that release.
