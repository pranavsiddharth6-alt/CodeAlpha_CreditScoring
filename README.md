# CreditLens — Credit Default Prediction & Analytics

CreditLens is a local Streamlit dashboard for exploring next-month credit card default. Enter a six-month financial history, load a fictional profile, or upload a batch CSV to obtain a model score and a binary prediction. The analytics pages display published evaluation results. The saved model and dashboard run independently of the original workbook.

## Quick start

From the project root in WSL Ubuntu, use Python 3.14 and the pinned dependencies used by the saved pipeline.

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open the loopback URL printed in the terminal. Start with **Single prediction → Load lower-score example → Calculate prediction**. The five pages cover the overview, individual predictions, CSV batches, model analytics and project information. The batch page offers a synthetic template and downloadable results in input order, with a limit of 5,000 records or 2 MiB. For a terminal-only demo, run `.venv/bin/python -m src.predict`. [Application guide](reports/application/usage.md)

## Architecture

| Component | Responsibility |
|---|---|
| `src/load_data.py`, `src/data_split.py`, `src/eda.py` | Read the workbook with calamine, isolate matching financial histories in the split, and explore training records. |
| `src/features.py`, `src/preprocessing.py` | Transform 19 raw financial fields into a configured feature set and apply fold-fitted preprocessing. |
| `src/model_training.py`, `src/logistic_numpy.py`, `src/evaluation.py` | Compare candidates with grouped validation and select a threshold using training out-of-fold scores. |
| `models/`, `src/predict.py` | Validate the input contract and trusted bundle, run the complete fitted pipeline and classify scores at the saved cutoff. |
| `app.py`, `reports/`, `tests/` | Provide the local interface, aggregate evidence and automated verification. |

## Dataset and attribution

I-Cheng Yeh (2009), *Default of Credit Card Clients*, UCI Machine Learning Repository, DOI 10.24432/C55S3H. The dataset contains 30,000 Taiwanese credit card accounts with financial histories from April–September 2005. UCI publishes the data under CC BY 4.0. This project derives statistical summaries, engineered features and a fitted model from those data. [UCI dataset and download](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) · [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/)

For dataset-dependent tests or research scripts, select **Download** on the UCI page, extract the original workbook and place it at `data/raw/default of credit card clients.xls`. Its expected SHA-256 is `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`. The public inventory excludes the workbook, private uploads and per-record out-of-fold scores.

## Training evidence

The split reserved 6,000 records and used 24,000 for development. Matching original financial histories stayed together in the partition and cross-validation folds. The training default rate was 22.12%. All 15 monthly bill pairs had Pearson correlation above 0.80. Negative bills and zero payments were retained. [EDA report](reports/eda/eda_summary.md)

The development study compared 19 original predictors (A), 30 expanded predictors (B) and 14 compact predictors (C). B adds bill-to-limit ratio, monthly averages and variability, delay counts, zero-payment and negative-bill counts, and September-minus-April changes. The fitted tree pipeline uses numeric median imputation and one-hot repayment codes. IDs, outcomes and demographic fields are excluded from predictors. [Preprocessing report](reports/preprocessing/phase6.md)

| Model | Best tested feature set | Mean five-fold average precision |
|---|---|---:|
| Majority baseline | A/B/C tied | 0.2212 |
| NumPy logistic regression | A tested | 0.5349 |
| scikit-learn logistic regression | B | 0.5420 |
| Decision tree | B | 0.5263 |
| Random forest | B | 0.5580 |

Average precision selected the unweighted 100-tree forest. The classification cutoff **0.3137497667775002** maximized development out-of-fold F1. Reuse of development folds for selection can make those estimates optimistic. [Model comparison and validation](reports/model_development/model_development.md)

## Final held-out results

| Cutoff | Accuracy | Precision | Default recall | F1 | False positives | True positives |
|---|---:|---:|---:|---:|---:|---:|
| 0.5 | 82.22% | 69.29% | 35.19% | 0.4668 | 207 | 467 |
| Frozen operating cutoff | 79.88% | 54.38% | 56.14% | 0.5525 | 625 | 745 |

On the 6,000 reserved records, ROC-AUC was **0.7835**, average precision **0.5564** and Brier score **0.1338**. The frozen cutoff found 278 additional defaults at the cost of 418 additional false positives compared with 0.5. [Final evaluation and calibration](reports/final_evaluation/final_evaluation.md)

## Testing and limitations

Run the dashboard checks with `.venv/bin/python -m unittest discover -s tests -p test_dashboard.py -v`. After placing the original workbook at the path above, run the full suite with `.venv/bin/python -m unittest discover -s tests -v`. Phase 13 verified 27 tests.

CreditLens is an educational classifier. A score has limited evidence for individual calibration. The historical cohort limits generalization across periods and populations; financial variables may proxy demographic attributes. Lending use would require external validation, subgroup analysis and an explicit error-cost policy. Load only a trusted joblib bundle because deserialization can execute code. [Feature contract](models/feature_contract.json) · [Artifact metadata and checksum](models/model_metadata.json)
