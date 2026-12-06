# Fading fuzzy sets — code and results

Code accompanying the article
**"Fading fuzzy sets: an axiomatic model of membership aging under quasi-arithmetic pooling, with sharp bounds on temporal rank exchange"**
by Rahib Imamguluyev (Department of Information Technologies, Baku Business University, Baku, Azerbaijan; rahib.aydinoglu@gmail.com, rahib.imamguluyev@bbu.edu.az).

The scripts reproduce or verify every number, table and figure in the article and its Supplementary material. All random seeds are fixed (20261023).

Version 2.0 corresponds to the revised article (Sections 6–9, Appendix A, Supplementary Tables S1–S7, Fig. S1 and Section S2). Version 1.0 corresponds to an earlier version of the manuscript and is superseded.

Archived copy of version 2.0: https://doi.org/10.6084/m9.figshare.35234263

## Contents

| File | Reproduces | Output |
|---|---|---|
| `fading_supplement.py` | Table 3 and crossing times (Section 8), sharpness of Theorems 4 and 5, random checks of Theorem 4 (Appendix A), Remark 4 values, Example S1 (Supplementary Section S2) | `results.json` |
| `theory_checks.py` | search for the n = 3 example of Corollary 3; frequencies of rank exchanges for linear pairs and for linear-vs-logarithmic pairs (Remark 8, Appendix A) | `theory_checks.json` |
| `examples.py` | Proposition 1(b) and 1(f), construction of the Theorem 7 example, exact verification of the Corollary 3 examples (n = 3 and n = 4) | `examples.json`, `agg_example.json` |
| `certify.py` | certified (interval-arithmetic) sign changes for all sharpness examples (Appendix A) | `certify.json` |
| `experiment.py` | empirical illustration of Section 9: model fits, Table 4, Friedman test, ablation and sensitivity of FADE-LOG (Table S3, Fig. S1) | `exp_results.json` |
| `post_analysis.py` | Wilcoxon tests against FADE-LIN (Table S1), strata by user activity (Table S2), bootstrap AUC intervals (Table 4), half-lives | `post_analysis.json` |
| `robustness.py` | ablation and sensitivity of FADE-LIN (Table S3), robustness to the rating-to-evidence mapping (Table S4) | `robustness_results.json` |
| `bootstrap_losses.py` | paired cluster-bootstrap intervals for log-loss and Brier differences (Table S5) | `bootstrap_losses.json` |
| `extra_analyses.py` | baselines EWMA-T and LR-REC with bootstrap intervals (Table S6); FADE-LIN with user-specific priors (free pseudo-count) and its rank exchanges (Section 9.2) | `extra_analyses.json` |
| `rank_exchanges_rp.py` | rank exchanges and bound checks with the pseudo-count fixed at 10 and 2 (Section 9.2, Table S7; imports `extra_analyses.py`) | `rank_exchanges_rp.json` |
| `figures.py` | Fig. 1 and Fig. 2 of the article and Fig. S1 of the Supplementary material (written as `Fig3.*`) | figure files |
| `n4.json` | the n = 4 example of Corollary 3 (found by a random search over 500 000 quadruples of linear relaxations; the search script is not included, and the example is verified exactly by `examples.py`) | — |

## Data

The empirical illustration uses the public Bitcoin OTC and Bitcoin Alpha trust networks of the Stanford Network Analysis Project
(https://snap.stanford.edu/data/soc-sign-bitcoinotc.html, https://snap.stanford.edu/data/soc-sign-bitcoinalpha.html;
Kumar et al., 2016). The data are not redistributed here. Download them with `python download_data.py`, or place the
decompressed files in `./data/` as `soc-sign-bitcoinotc.csv` and `soc-sign-bitcoinalpha.csv`.

The files used in the article have SHA-256 checksums
`76bd9d8f1d3ff9a1813d9fc8e6902a0ee4d0a2f8c1003842dbc9ec79149ab60c` (OTC) and
`1b2a970f327d0ceba0c57bd5919670257cbe4cc0704e2ddac09abc4b08e2ca4d` (Alpha).

## Running

```
pip install -r requirements.txt
python download_data.py
python fading_supplement.py
python theory_checks.py
python examples.py
python certify.py
python experiment.py        # model fits; the slowest step
python post_analysis.py
python robustness.py
python bootstrap_losses.py
python extra_analyses.py
python rank_exchanges_rp.py
python figures.py
```

Requirements: Python 3 with NumPy, SciPy, pandas, mpmath and Matplotlib.

## Citation

If you use this code, please cite the article (full reference to be added after publication).

## License

MIT License (see `LICENSE`).
