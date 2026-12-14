"""CreditLens · run locally with .venv/bin/python -m streamlit run app.py."""
import json
from pathlib import Path
import warnings

import pandas as pd
import streamlit as st
from sklearn.exceptions import InconsistentVersionWarning

from src.dashboard_csv import csv_bytes, read_batch
from src.features import BILLS, PAYMENTS, STATUS
from src.predict import Predictor, synthetic_records

ROOT = Path(__file__).resolve().parent
DEV = ROOT / "reports/model_development"
FINAL = ROOT / "reports/final_evaluation"
PAGES = ("Overview", "Single prediction", "Batch prediction", "Model analytics", "Project information")
MONTH_GRID = tuple(zip(("September", "August", "July", "June", "May", "April"),
                       reversed(STATUS), reversed(BILLS), reversed(PAYMENTS)))


@st.cache_resource(show_spinner="Loading verified model…")
def bundle():
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        predictor = Predictor.load(ROOT / "models")
    metadata = json.loads((ROOT / "models/model_metadata.json").read_text())
    return predictor, metadata


def go(page):
    st.session_state["page"] = page


def heading(title, description):
    st.title(title)
    st.write(description)


def cards(items):
    cols = st.columns(len(items))
    for col, (label, value) in zip(cols, items):
        col.metric(label, value, border=True)


def overview(meta):
    rows = pd.DataFrame(meta["held_out_results"]).set_index("rule")
    frozen = rows.loc["frozen"]
    st.html("""<div class="mast"><h1>CreditLens</h1>
        <p>Credit Default Prediction &amp; Analytics</p></div>""")
    st.write("Estimate next-month credit card default from six months of statement balances, payments and repayment history.")
    a, b = st.columns([2, 1])
    with a:
        st.subheader("Held-out performance")
        st.caption(f"Final evaluation · {int(frozen[['tn','fp','fn','tp']].sum()):,} records · development-selected cutoff")
        cards([("ROC-AUC", f"{frozen.roc_auc:.4f}"), ("Average precision", f"{frozen.average_precision:.4f}"),
               ("Accuracy", f"{frozen.accuracy:.2%}")])
        cards([("Precision", f"{frozen.precision:.2%}"), ("Default recall", f"{frozen.recall:.2%}"),
               ("F1 score", f"{frozen.f1:.4f}")])
    with b:
        with st.container(border=True):
            st.subheader("Model profile")
            c = meta["candidate"]
            st.write(f"**Random Forest** · {c['hyperparameters']['n_estimators']} trees")
            st.write(f"Configuration **{c['feature_configuration']}** · 19 raw fields → 30 financial predictors")
            st.write(f"Training partition · **{meta['training_rows']:,} records**")
            st.caption(f"Operating threshold · {c['proposed_threshold']}")
            st.caption("Phase 13 verification · 27 automated tests passed")
    st.subheader("Reading the baseline")
    st.write(f"Always predicting no default achieves {rows.loc['majority','accuracy']:.2%} accuracy on the held-out set "
             f"and misses every default. At the frozen cutoff, the forest identified {int(frozen.tp):,} of "
             f"{int(frozen.actual_positive):,} defaults. Precision measures how often its default flags were correct.")
    a, b = st.columns(2)
    a.button("Open single prediction", on_click=go, args=(PAGES[1],), type="primary")
    b.button("Explore model analytics", on_click=go, args=(PAGES[3],))


def load_profile(index):
    for field, value in synthetic_records().iloc[index].items():
        st.session_state[field] = int(value)
    st.session_state.pop("single_result", None)


def single(model):
    heading("Single prediction", "Enter a six-month financial history, or load a fictional example.")
    a, b = st.columns(2)
    a.button("Load lower-score example", on_click=load_profile, args=(0,))
    b.button("Load higher-score example", on_click=load_profile, args=(1,))
    if "LIMIT_BAL" not in st.session_state:
        load_profile(0)
    with st.form("financial_history"):
        amount = st.number_input("Credit limit (NT$)", key="LIMIT_BAL", step=1)
        st.subheader("Monthly history")
        st.caption("Codes −2 and 0 have unresolved meanings. Enter recorded codes as integers.")
        fields = {"LIMIT_BAL": amount}
        for month, status, bill, paid in MONTH_GRID:
            m, s, b, p = st.columns([1, 1.4, 2, 2], vertical_alignment="bottom")
            m.write(f"**{month}**")
            fields[status] = s.number_input("Repayment code", key=status, step=1, help=f"{month} · {status}")
            fields[bill] = b.number_input("Statement (NT$)", key=bill, step=1, help=f"{month} · {bill}")
            fields[paid] = p.number_input("Payment (NT$)", key=paid, step=1, help=f"{month} · {paid}")
        submitted = st.form_submit_button("Calculate prediction", type="primary")
    if submitted:
        st.session_state.pop("single_result", None)
        try:
            st.session_state.single_result = model.predict(pd.DataFrame([fields])).iloc[0].to_dict()
        except ValueError as exc:
            st.error(str(exc))
    if "single_result" in st.session_state:
        row = st.session_state.single_result
        score = row["default_score"]
        label = "Predicted default" if row["predicted_class"] else "Predicted no default"
        st.subheader("Last submitted prediction")
        cards([("Model score", f"{score:.6f}"), ("Classification", label),
               ("Class", str(int(row["predicted_class"])))])
        st.progress(float(score), text="Model score on a 0–1 scale")
        st.caption(f"A score at or above {model.threshold!r} produces predicted default. "
                   "Individual outcomes and calibration can vary.")


def batch(model):
    heading("Batch prediction", "Upload financial fields only. Use fictional records for demonstrations.")
    st.download_button("Download synthetic template", csv_bytes(synthetic_records()), "creditlens_template.csv", "text/csv")
    st.caption("UTF-8 CSV · 19 columns · up to 5,000 rows and 2 MiB. Blank numeric cells use the saved pipeline’s missing-value rules.")
    file = st.file_uploader("Financial records", type=["csv"])
    if file is None:
        return
    try:
        frame = read_batch(file.getvalue())
        results = model.predict(frame)
    except (ValueError, OverflowError) as exc:
        st.error(str(exc))
        return
    n = len(results)
    defaults = int(results.predicted_class.sum())
    cards([("Rows processed", f"{n:,}"), ("Predicted default", f"{defaults:,}"),
           ("Predicted no default", f"{n-defaults:,}")])
    st.write(f"**Mean score** {results.default_score.mean():.4f} · **Range** "
             f"{results.default_score.min():.4f}–{results.default_score.max():.4f}")
    results.insert(0, "input_row", range(1, n+1))
    st.dataframe(results, hide_index=True)
    st.download_button("Download predictions", csv_bytes(results), "creditlens_predictions.csv", "text/csv")


def analytics():
    heading("Model analytics", "Archived development and final evaluation results.")
    view = st.radio("Analysis", ["Held-out evaluation", "Development", "Development vs held-out"], horizontal=True)
    if view == "Held-out evaluation":
        st.caption("Final evaluation · 6,000 reserved records, scored once after candidate selection.")
        for file, title in [("ranking", "ROC and precision–recall"), ("confusion_matrices", "Threshold trade-offs"),
                            ("reliability", "Reliability by score decile")]:
            st.subheader(title)
            st.image(str(FINAL / "figures" / f"{file}.png"), width="stretch")
        data = pd.read_csv(FINAL / "tables/held_out_metrics.csv")
        st.dataframe(data[["rule", "threshold", "precision", "recall", "f1", "fp", "fn"]], hide_index=True)
    elif view == "Development":
        st.caption("Development · 24,000 training records · five grouped folds. Reusing folds for "
                   "candidate selection and threshold optimization can make these estimates optimistic.")
        st.image(str(DEV / "figures/comparison.png"), caption="Mean fold average precision", width="stretch")
        st.image(str(DEV / "figures/threshold.png"), caption="Training out-of-fold threshold analysis", width="stretch")
    else:
        st.image(str(FINAL / "figures/comparison.png"), caption="Selected forest · development and final evaluation", width="stretch")
        st.dataframe(pd.read_csv(FINAL / "tables/development_comparison.csv"), hide_index=True)
        st.caption("Ranking metrics and Brier use development fold means. Precision, recall and F1 use "
                   "pooled out-of-fold development predictions at the frozen threshold.")


def project():
    heading("Project information", "Historical Taiwanese credit card accounts · April–September 2005")
    st.subheader("Dataset and exploratory findings")
    st.write("The dataset contains 30,000 accounts with a binary next-month default outcome. "
             "Training EDA found correlated monthly statements, negative bill balances and months with zero payments. "
             "[UCI dataset and codebook](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)")
    st.subheader("From raw statements to predictions")
    st.write("Configuration B combines the 19 financial fields with 11 summaries of delays, payments, "
             "balances, variability and chronological changes. The saved tree pipeline uses training medians "
             "for missing numeric measures and one-hot encoding for repayment codes. Missing or unseen codes "
             "produce an all-zero categorical block.")
    st.write("A majority baseline, NumPy and scikit-learn logistic regression, a decision tree and random forests "
             "were compared. Mean grouped-fold average precision selected the forest. Matching original financial "
             "histories stayed together in splitting and validation. Preprocessing was fitted inside each fold, "
             "and the cutoff was selected from training out-of-fold scores.")
    st.subheader("Scope and responsible use")
    st.write("CreditLens is an educational binary classifier. Commercial scoring or automated lending decisions "
             "would require independent validation. This historical cohort provides limited evidence for current "
             "or international populations. Excluding demographics cannot establish fairness because financial "
             "variables may encode socioeconomic information. Scores describe model estimates, with limited evidence "
             "for individual calibration.")
    st.caption("Built with Streamlit, pandas, NumPy, scikit-learn and joblib. Archived figures use Matplotlib.")


def main():
    st.set_page_config(page_title="CreditLens — Credit Default Prediction & Analytics", layout="wide")
    st.html("""<style>
    .mast{background:#142e46;border-left:5px solid #60beb4;border-radius:10px;padding:25px 32px;color:white}
    .mast h1{color:white;margin:0;padding:0;letter-spacing:-1.8px;font-size:2.8rem}
    .mast p{color:#e0ecf2;margin:4px 0 0;font-size:1.15rem}
    [data-testid="stMetricValue"]{font-variant-numeric:tabular-nums;font-size:clamp(1.05rem,2.1vw,2rem)}
    </style>""")
    with st.sidebar:
        st.title("CreditLens")
        st.caption("Credit Default Prediction & Analytics")
        st.divider()
        page = st.radio("Workspace", PAGES, key="page")
        st.divider()
        st.caption("Educational use only. Historical Taiwanese credit card data.")
    try:
        model, meta = bundle()
    except Exception as exc:
        st.error(f"Unable to load the trusted model bundle ({type(exc).__name__}). Restore the three "
                 "matching files in models/ and use the project’s pinned Python environment.")
        return
    if page == PAGES[0]:
        overview(meta)
    elif page == PAGES[1]:
        single(model)
    elif page == PAGES[2]:
        batch(model)
    elif page == PAGES[3]:
        try:
            analytics()
        except (OSError, ValueError, KeyError) as exc:
            st.error(f"Archived analytics could not be loaded. Check the reports folders ({type(exc).__name__}).")
    else:
        project()


if __name__ == "__main__":
    main()
