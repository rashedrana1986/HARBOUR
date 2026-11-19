# HARBOUR — code and results

Code and results for the article
**"HARBOUR: A Graph-Based Classifier for Tabular Data That Explains Predictions with Past Cases and Declines to Answer on Unfamiliar Records"**
(Md. Rashedul Islam — Department of CSE, IUBAT, Dhaka, Bangladesh; contact: rashed@iubat.edu).

## Contents

| Path | Description |
|---|---|
| `harbour/core.py` | The HARBOUR model. Class `HARBOUR2` is the model described in the article. Class `HARBOUR` has the same classifier with the earlier depth-based rejection rule, used as a comparison. |
| `harbour/neural.py` | MLP, ResNet and FT-Transformer baselines |
| `harbour/datasets.py`, `harbour/evaluation.py` | Data loading, preprocessing, splits and metrics |
| `scripts/get_data.py` | Downloads all datasets from public mirrors and checks SHA-256 |
| `scripts/run_round2.py` | Runs every experiment (see the table below); finished runs are skipped |
| `scripts/synthetic_suite.py` | Synthetic study used to choose the combination rule of the rejection layer |
| `notebook/HARBOUR_reproduce.ipynb` | Google Colab notebook that runs everything in order |
| `results/` | Raw results of every run (one JSON line per run), tuned hyperparameters, synthetic-study results, and the Diabetes predictions used for the fairness analysis |
| `analysis/` | Scripts that produce every table and figure of the article from `results/` |

## Experiments and article sections

| Code | Article | Content |
|---|---|---|
| `E1E2`, `E1E2v2` | Sections 7.1 and 7.3 (RQ1, RQ3) | Main benchmark (six datasets): accuracy, population-change and unseen-class splits |
| `E2C` | Sections 7.1 and 7.3 (RQ1, RQ3), Appendix B.2 | Five confirmation datasets |
| `E4` | Section 7.2 (RQ2) | Explanations: exactness, removal test, cost |
| `E3` | Section 7.4 (RQ4) | Label selection and Theorem 1 constants |
| `E5`, `E8` | Section 7.5 (RQ5) | Ablations and training time on Covertype |
| synthetic suite | Appendix B.1 | Choice of the combination rule of the rejection layer |
| `analysis/new_figures/case_study_heart.py` | Section 7.2, Table 7 | Worked example on the Cleveland heart disease data |
| `analysis/new_figures/fig_problem.py` | Figure 1 | MLP confidence against HARBOUR's acceptance region |
| `analysis/new_figures/fig_cd.py` | Figure 6 | Critical-difference diagram of macro-F1 ranks |

## Checking the article's numbers (no re-run needed, a few minutes on a laptop)

```bash
pip install -r requirements.txt
mkdir -p out/main out/rejection out/tables out/figs
python analysis/analyse_main.py results out/main
python analysis/analyse_rejection.py results out/rejection
python analysis/make_tables.py out/main out/rejection results out/tables
python analysis/fig_confirmation.py out/rejection
python analysis/make_figures.py out/main out/figs
python analysis/fig_labels_runtime.py out/main out/figs
```
`out/tables` then contains the LaTeX tables of the article, and `out/main/numbers.json` and `out/rejection/numbers_h2.json` contain the statistics quoted in the text. The two model diagrams (Figs. 1–2) are drawn by the scripts in `analysis/model_figures/` (`toy.py`, then `draw_toy.py`; `arch.py`).

## Re-running the experiments

Open `notebook/HARBOUR_reproduce.ipynb` in Google Colab with a T4 GPU, or run:
```bash
pip install -r requirements.txt torch
python scripts/get_data.py --dest data/raw
export HARBOUR_DATA=data/raw
python scripts/run_round2.py --exp E1E2 --out results_new      # then E1E2v2, E3, E4, E5, E8
python scripts/run_round2.py --exp E2C --datasets dermatology soybean ann_thyroid satimage pendigits --out results_new
python scripts/synthetic_suite.py --out results_new
```
All experiments together take about 10–12 hours on a Colab T4 GPU.

## Data
All datasets are public: NSL-KDD, UNSW-NB15, Heart disease (UCI, four hospitals), Diabetes 130-US hospitals, Dry Bean, Covertype, and the PMLB versions of Dermatology, Soybean, ann-thyroid, Satimage and Pendigits. Sources are cited in the article. `get_data.py` downloads them and verifies their checksums.

## Licence
Code: MIT. Results: CC BY 4.0.
