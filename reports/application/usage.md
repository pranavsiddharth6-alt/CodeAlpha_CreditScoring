# CreditLens — Credit Default Prediction & Analytics

## Run locally

From the project root in WSL Ubuntu, use the existing Python 3.14 environment.

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open the local address printed by Streamlit (normally http://127.0.0.1:8501). The project configuration binds to loopback, disables usage telemetry and sets a 2 MiB upload limit. The verified application version is Streamlit 1.68.0.

## Using the dashboard

- **Overview** shows the architecture, training size and final held-out performance. The majority baseline gives context for accuracy on an imbalanced outcome.
- **Single prediction** accepts all 19 financial fields. Load either fictional example, edit the form, then select **Calculate prediction**. Results refer to the last submitted form. The saved model returned 0.114213 (predicted no default) for the lower-score example and 0.729009 (predicted default) for the higher-score example.
- **Batch prediction** provides a downloadable two-row synthetic CSV. Edit or reorder its columns, upload it, review the counts and scores, then download the results. The output contains a one-based input row, score and binary class in the original order. Limits are 5,000 records and 2 MiB per upload.
- **Model analytics** displays archived charts and tables. Development metrics come from training-fold validation and reflect candidate selection. Final evaluation metrics come from the previously reserved 6,000 records. Opening a chart only reads the published outputs.
- **Project information** explains the source, feature preparation, candidate comparisons, group-aware validation and intended use.

## Financial fields

`LIMIT_BAL` is the credit limit in New Taiwan dollars. Each month has three additional fields.

| Month (2005) | Repayment code | Statement (NT$) | Payment (NT$) |
|---|---|---|---|
| September | PAY_0 | BILL_AMT1 | PAY_AMT1 |
| August | PAY_2 | BILL_AMT2 | PAY_AMT2 |
| July | PAY_3 | BILL_AMT3 | PAY_AMT3 |
| June | PAY_4 | BILL_AMT4 | PAY_AMT4 |
| May | PAY_5 | BILL_AMT5 | PAY_AMT5 |
| April | PAY_6 | BILL_AMT6 | PAY_AMT6 |

Use integer repayment codes. Codes −2 and 0 retain their unresolved meanings. The form accepts amounts in whole NT dollars; CSVs can include real-valued amounts. Signed statements and zero payments retain their recorded values. In CSVs, use blank cells for missing values. Numeric measures use training-fitted missing-value handling; missing or unseen status codes produce an all-zero categorical block. A missing required column, duplicate or extra header, malformed row, nonnumeric value, infinity or fractional status code produces a validation error.

## Inference, privacy and scope

The application caches the trusted local `Predictor` resource. Its loader checks model metadata, the feature contract and the artifact checksum. Each prediction uses the persisted preprocessing and classifier. A score at or above **0.3137497667775002** produces class 1. Scores have limited evidence for individual calibration.

Upload only the template's financial columns. The application processes input for the local session, excludes identifying fields, and writes no upload or prediction file on the server. Downloads are user-initiated. No external prediction or analytics service receives the inputs. Load only trusted local model artifacts because joblib deserialization can execute code.

This educational classifier uses historical Taiwanese credit card data. Current populations, subgroup fairness and use in lending decisions require independent validation. Excluding demographics cannot remove socioeconomic proxies.

## Phase 13 verification

Run the full suite with `.venv/bin/python -m unittest discover -s tests -v`. All 27 tests passed, including the 21 existing tests and six dashboard tests. AppTest covered both fictional profiles, the frozen cutoff, valid and invalid uploads, and archived analytics. CSV checks covered malformed or duplicate headers, missing fields, nonnumeric and infinite values, fractional repayment codes, blank numeric cells, row and byte limits, signed bills and month ordering. Dashboard workflow tests disabled pipeline fitting and workbook reads.

The WSL server started on http://localhost:8513 using `.venv/bin/python -m streamlit run app.py --server.port 8513`. Desktop Chrome rendered all five pages. The overview and six-month form were visually inspected. Chrome downloaded the synthetic template, uploaded it and downloaded the two classified rows in order. Mobile and cross-browser rendering have not been independently checked.

All 77 pre-existing source, test, learning, report, data and model files matched their pre-implementation SHA-256 checksums. The workbook digest is `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`; the pipeline digest is `d9f5428246f21b6bba019d62a425089c09b333dd521264560038b35c5c4da2ac`. The frozen cutoff remains `0.3137497667775002`. No training or new held-out evaluation was part of the dashboard workflow.
