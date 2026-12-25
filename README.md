# Predicting Subjective Readiness in Sports Participants with Personalized Baselines and Explainable AI

Code and results for paper HC0167, accepted at the 12th International Conference on Intelligent Information
Technology (ICIIT 2027).

Minh-Triet Nguyen, Phuc Thien Trinh, Hung Trong Nguyen (FPT University HCM City, Viet Nam) and Thu Le (PKTmode LAB, FPT
University HCM City, Viet Nam).

The task is to forecast a person's self-reported readiness to train (0 to 10) for the next day from Fitbit data,
wellness surveys and training logs. The data are [PMData](https://datasets.simula.no/pmdata/): 16 adults, 152 days,
1,324 usable day-to-day transitions and 22 predictors that use past information only.

## Main results

Mean absolute error (MAE) in readiness points; lower is better.

| Method | Known participants, chronological 70/30 split (404 test transitions) | Unseen participants, leave-one-person-out (mean of 16) |
|---|---:|---:|
| Persistence (tomorrow = today) | 1.082 | 1.108 |
| Equal blend of today and personal mean | 1.037 | 1.038 |
| Participant-specific AR(1) | 0.976 | n/a |
| Exponential smoothing | **0.932** | **0.984** |
| Extra Trees, generic | n/a | 1.238 |
| Extra Trees, with personal baselines | 0.984 | 1.185 |
| Extra Trees, three readiness features only | 0.995 | 1.149 |

n/a: AR(1) is fitted to each participant's own earlier days, so it cannot be trained for an unseen participant. The
generic Extra Trees model, which omits the personal baselines, is evaluated only on unseen participants.

- Extra Trees is the most accurate of ten learning algorithms, but its advantage over persistence is not established
  (participant-clustered 95% CI of the difference: -0.231 to +0.046), and AR(1) is on par with it.
- Exponential smoothing of a person's own reports has the lowest error in both settings. Its advantage over Extra Trees
  is not established on the chronological split (95% CI of the difference: -0.149 to +0.047). The comparisons with the
  simple references are exploratory.
- Personal baselines help 11 of 16 unseen participants (sign test p = 0.210). An untrained equal blend is more accurate
  on average than every learned model.
- The readiness baseline and prior-day readiness carry 70.6% of the top-ten TreeSHAP attribution. We find no measurable
  gain from wearable or workload data in this cohort.

## Where to find each result of the paper

| Paper | File |
|---|---|
| Figure 1, pipeline | `paper/figures/fig_pipeline.pdf` |
| Section 4.1, training load | `results/descriptive/training_day_type.csv`, `results/robustness/training_load_per_person.csv` |
| Table 2, five simple references and ten models on the holdout | `results/holdout_models.csv` |
| Section 4.2, statistical tests | `results/holdout_statistics.json` |
| Table 3, five explainers | `results/explain_methods.csv`; the rank stability column is in `results/robustness/stability_summary.csv` |
| Figure 2, TreeSHAP importance | `paper/figures/fig_shap.pdf`, from `results/explain_importance.csv` |
| Section 4.3, feature subsets | `results/robustness/feature_groups.csv` |
| Table 4, leave-one-person-out | `results/lopo_per_person.csv`, `results/lopo_summary.csv` |
| Figure 3, error per participant | `paper/figures/fig_lopo.pdf`, from `results/lopo_per_person.csv` |
| Section 4.4, statistical tests | `results/lopo_statistics.json` |
| Section 4.4, limits of the post-hoc subgroup | `results/lopo_threshold_sweep.csv` |

Day-level forecasts of every method are in `results/holdout_predictions.csv` and
`results/lopo_predictions.csv`.

## Reproducing the results

Python 3.12 is required.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download PMData as described in [data/README.md](data/README.md), then run:

```bash
python run.py all      # every step
python run.py lopo     # one step
python -m pytest
```

| Step | What it does | Output in `results/` |
|---|---|---|
| `ingest` | Builds the daily and hourly tables from the raw files | (`data/processed/`) |
| `describe` | Descriptive statistics in SQL | `descriptive/` |
| `holdout` | Ten models and five simple references, chronological 70/30 split | `holdout_*` |
| `explain` | Five explainers, progressive feature deletion | `explain_*` |
| `lopo` | Leave-one-person-out validation, limits of the post-hoc subgroup | `lopo_*` |
| `robustness` | Feature subsets, 20 stability splits, training load within participants | `robustness/` |
| `figures` | Draws Figures 2 and 3 from the result files | (`paper/figures/`) |

All settings, including hyperparameters and seeds, are in `config.yaml`. The committed results were produced on Windows
with the versions in `results/environment.json`, except exponential smoothing and the subgroup limits, which were computed
on Linux and do not depend on the platform. XGBoost, the sampling-based explainers and all run times vary slightly
between platforms.

## Repository layout

```text
run.py                  command line entry point
config.yaml             paths, hyperparameters, seeds
readiness/              ingestion, features, models, evaluation, explainers, statistics, figures
sql/                    the queries that build the 22 predictors and the descriptive statistics (DuckDB)
tests/                  checks for leakage, windows, splits and metrics
paper/                  LaTeX source and figures of the paper (ACM template)
data/                   download instructions (no data included)
results/                committed results
```

## License and citation

The code is released under the [MIT License](LICENSE). The license does not cover `paper/`: the text and figures belong
to the authors, and the ACM template files keep their own license. To cite the paper, see [CITATION.cff](CITATION.cff); the DOI will
be added after publication.

The files in `results/` are derived from PMData (Thambawita et al.),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please also cite the dataset:

> V. Thambawita et al. 2020. PMData: A Sports Logging Dataset. In Proceedings of the 11th ACM Multimedia Systems
> Conference (MMSys '20), 231-236. https://doi.org/10.1145/3339825.3394926
