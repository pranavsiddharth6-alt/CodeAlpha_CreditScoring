"""Phase 5: descriptive analysis of the fixed Phase 4 training partition."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__:
    from .features import BILLS, FINANCIAL, MONTHS, PAYMENTS, STATUS, financial_behaviour
    from .data_split import split_dataset
    from .load_data import BASE_DIR, TARGET_COLUMN, load_dataset
else:
    from features import BILLS, FINANCIAL, MONTHS, PAYMENTS, STATUS, financial_behaviour
    from data_split import split_dataset
    from load_data import BASE_DIR, TARGET_COLUMN, load_dataset

MEASURES = ["AGE", "LIMIT_BAL", *BILLS, *PAYMENTS]
DEMOGRAPHICS = {
    "SEX": {1: "Male", 2: "Female"},
    "EDUCATION": {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"},
    "MARRIAGE": {1: "Married", 2: "Single", 3: "Other"},
}
DELAY_CODES = {-1: "Paid duly", **{i: f"{i} month delay" for i in range(1, 9)},
               9: "9 or more months delayed"}
SMALL_GROUP = 30
STRONG = 0.8
REPORT_DIR = BASE_DIR / "reports" / "eda"


def load_training():
    """The existing splitter alone handles the full workbook and overlap checks."""
    train = split_dataset(load_dataset())[0]
    counts = train[TARGET_COLUMN].value_counts().to_dict()
    if train.shape != (24000, 25) or counts != {0: 18691, 1: 5309}:
        raise ValueError("Training partition differs from the expected Phase 4 split")
    return train


def statistics(frame):
    summary = frame.describe().T.rename(columns={"50%": "median", "25%": "q1", "75%": "q3"})
    summary["variance"] = frame.var()
    summary["iqr"] = summary.q3 - summary.q1
    summary["skewness"] = frame.skew()
    summary["excess_kurtosis"] = frame.kurt()
    return summary.rename_axis("feature").reset_index()


def dataset_overview(train):
    roles = {name: "measurement" for name in MEASURES}
    roles.update(dict.fromkeys([*DEMOGRAPHICS, *STATUS], "categorical code"))
    roles.update({"ID": "identifier", TARGET_COLUMN: "binary outcome"})
    return pd.DataFrame({"role": pd.Series(roles), "dtype": train.dtypes.astype(str),
                         "missing": train.isna().sum(), "unique": train.nunique()}
                        ).reindex(train.columns).rename_axis("feature").reset_index()


def category_frequencies(train):
    rows = []
    for name in [*DEMOGRAPHICS, *STATUS]:
        mapping = DEMOGRAPHICS.get(name, DELAY_CODES)
        for code, count in train[name].value_counts().sort_index().items():
            rows.append((name, code, mapping.get(code, "Meaning unverified"),
                         code in mapping, count, 100 * count / len(train)))
    return pd.DataFrame(rows, columns=["feature", "code", "meaning", "documented", "count", "pct"])


def outlier_audit(train, stats):
    rows = []
    for row in stats.itertuples():
        values = train[row.feature]
        low, high = row.q1 - 1.5 * row.iqr, row.q3 + 1.5 * row.iqr
        rows.append((row.feature, low, high, (values < low).sum(), (values > high).sum(),
                     values.min(), values.max(), values.lt(0).sum(), values.eq(0).sum()))
    return pd.DataFrame(rows, columns=["feature", "lower_fence", "upper_fence", "below",
                                       "above", "min", "max", "negative", "zero"])


def duplicate_audit(train):
    rows = []
    for key, columns in [
        ("exact", list(train)), ("excluding_id", list(train.drop(columns="ID"))),
        ("all_inputs", list(train.drop(columns=["ID", TARGET_COLUMN]))),
        ("financial_inputs", FINANCIAL),
    ]:
        groups = train.groupby(columns, dropna=False)[TARGET_COLUMN].agg(["size", "sum"])
        repeated = groups.loc[groups["size"] > 1, "size"]
        mixed = groups.loc[groups["sum"].between(1, groups["size"] - 1), "size"]
        rows.append((key, len(groups), len(repeated), repeated.sum(),
                     (repeated - 1).sum(), len(mixed), mixed.sum()))
    return pd.DataFrame(rows, columns=["key", "distinct_groups", "repeated_groups",
                        "records_in_repeated", "excess_rows", "mixed_groups", "records_in_mixed"])


def outcome_rates(target, **keys):
    frame = pd.DataFrame(keys, index=target.index)
    rates = frame.assign(outcome=target).groupby(list(keys), observed=True, dropna=False,
                                                 sort=True).outcome.agg(n="size", defaults="sum")
    rates["default_pct"] = 100 * rates.defaults / rates.n
    rates["small_group"] = rates.n < SMALL_GROUP
    return rates.reset_index()


def grouped_analyses(train, behaviour):
    target = train[TARGET_COLUMN]
    quantities = pd.concat([train[["LIMIT_BAL", *BILLS, *PAYMENTS]], behaviour], axis=1)
    rows = []
    bands = {}
    for name, values in quantities.items():
        if name in ("delayed_months", "max_positive_delay"):
            band = values
        else:
            band = pd.qcut(values, 4, duplicates="drop")
        bands[name] = band
        rows.append(outcome_rates(target, band=band).assign(feature=name))
    for name in STATUS:
        rows.append(outcome_rates(target, band=train[name]).assign(feature=name))
    grids = {
        "limit_and_bill": outcome_rates(target, limit= bands["LIMIT_BAL"], bill=bands["average_bill"]),
        "delay_and_ratio": outcome_rates(target, delayed_months=behaviour.delayed_months,
                                        sept_ratio=bands["bill_to_limit_Sep"]),
        "bill_and_payment": outcome_rates(target, bill=bands["average_bill"],
                                          payment=bands["average_payment"]),
    }
    return pd.concat(rows, ignore_index=True), grids


def correlations(train):
    amounts = train[["LIMIT_BAL", *BILLS, *PAYMENTS]]
    matrices = {method: amounts.corr(method=method) for method in ("pearson", "spearman")}
    pairs = []
    for i, first in enumerate(amounts):
        for second in amounts.columns[i + 1:]:
            p, s = (matrix.loc[first, second] for matrix in matrices.values())
            if max(abs(p), abs(s)) >= STRONG:
                pairs.append((first, second, p, s))
    return matrices, pd.DataFrame(pairs, columns=["first", "second", "pearson", "spearman"])


def save_figure(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def distribution_plots(train, categories, target, folder):
    fig, ax = plt.subplots(figsize=(5, 3.3), layout="constrained")
    bars = ax.bar(["No default", "Default"], target["count"], color=["steelblue", "darkorange"])
    ax.bar_label(bars, labels=[f"{n:,} ({p:.1f}%)" for n, p in zip(target["count"], target.pct)])
    ax.set(ylabel="Training records", title="Next-month payment outcome", ylim=(0, target["count"].max()*1.16))
    save_figure(fig, folder, "target")

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, name in zip(axes.flat, ["LIMIT_BAL", "BILL_AMT1", "PAY_AMT1", "AGE"]):
        ax.hist(train[name], bins=45, color="steelblue")
        ax.set(xlabel="Years" if name == "AGE" else "NT dollars", ylabel="Records (log scale)",
               yscale="log", title=name)
        ax.ticklabel_format(axis="x", style="plain")
        ax.tick_params(axis="x", labelrotation=20)
    fig.suptitle("Credit limit, September statement and payment, and age")
    save_figure(fig, folder, "distributions")

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), layout="constrained")
    for ax, name in zip(axes, DEMOGRAPHICS):
        group = categories[categories.feature == name]
        ax.bar(group.code.astype(str), group.pct)
        ax.set(title=name, xlabel="Recorded code", ylabel="Training records (%)")
    save_figure(fig, folder, "demographics")

    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    statuses = categories[categories.feature.isin(STATUS)].pivot(index="code", columns="feature", values="pct")
    statuses[STATUS].set_axis(MONTHS, axis=1).T.plot.bar(stacked=True, ax=ax, colormap="tab20", rot=0)
    ax.set(title="Repayment status by statement month", ylabel="Training records (%)", xlabel="2005")
    ax.legend(title="Code", bbox_to_anchor=(1, 1), ncol=2)
    save_figure(fig, folder, "repayment_status")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, names, labels, title in zip(axes, [["LIMIT_BAL"], BILLS, PAYMENTS],
                                       [["Limit"], MONTHS, MONTHS], ["Credit limit", "Bills", "Payments"]):
        ax.boxplot(train[names].to_numpy(), tick_labels=labels,
                   flierprops={"markersize": 2, "alpha": .3})
        ax.set(yscale="symlog", ylabel="NT dollars (symmetric log)", title=title)
    fig.suptitle("Training distributions with 1.5 × IQR whiskers")
    save_figure(fig, folder, "financial_boxplots")


def association_plots(rates, grids, matrices, folder):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, name in zip(axes, ["LIMIT_BAL", "PAY_0"]):
        sub = rates[rates.feature == name]
        labels = [f"{band}{'*' if small else ''}" for band, small in zip(sub.band, sub.small_group)]
        ax.bar(labels, sub.default_pct)
        ax.tick_params(axis="x", labelrotation=35)
        ax.set(title=name, ylabel="Observed default (%)")
    fig.suptitle("Default by credit limit (NT$) and September repayment code   •   * n < 30")
    save_figure(fig, folder, "bivariate_rates")

    fig, axes = plt.subplots(1, 3, figsize=(16, 6), layout="constrained")
    for ax, (name, grid) in zip(axes, grids.items()):
        y, x = grid.columns[:2]
        pct = grid.pivot(index=y, columns=x, values="default_pct")
        ns = grid.pivot(index=y, columns=x, values="n")
        im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for (i, j), value in np.ndenumerate(pct.to_numpy()):
            if np.isfinite(value):
                ax.text(j, i, f"{value:.1f}%\nn={ns.iloc[i,j]:.0f}", ha="center", va="center",
                        fontsize=8, color="white" if value > 60 else "black")
        ax.set(xticks=range(len(pct.columns)), xticklabels=pct.columns.astype(str),
               yticks=range(len(pct)), yticklabels=pct.index.astype(str),
               xlabel=x.replace("_", " "), ylabel=y.replace("_", " "), title=name.replace("_", " "))
        ax.tick_params(axis="x", labelrotation=65)
    fig.colorbar(im, ax=axes, label="Observed default (%)", shrink=.65)
    fig.suptitle("Joint training groups • bill and payment are six-month averages (NT$)")
    save_figure(fig, folder, "joint_default_rates")

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
    for ax, (method, matrix) in zip(axes, matrices.items()):
        im = ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set(xticks=range(len(matrix)), xticklabels=matrix.columns,
               yticks=range(len(matrix)), yticklabels=matrix.index, title=method.title())
        ax.tick_params(axis="both", labelsize=8)
        ax.tick_params(axis="x", labelrotation=90)
    fig.colorbar(im, ax=axes, shrink=.7, label="Correlation")
    save_figure(fig, folder, "correlations")


def write_summary(train, tables, folder):
    target = tables["target"].set_index("label")
    stats = tables["measurement_statistics"].set_index("feature")
    derived = tables["behaviour_statistics"].set_index("feature")
    dup = tables["duplicate_audit"].set_index("key")
    cats = tables["category_frequencies"]
    rates = tables["bivariate_rates"]
    pairs = tables["strong_correlations"]
    top = pairs.loc[pairs.pearson.abs().idxmax()]
    audit = tables["outlier_audit"].set_index("feature")
    unusual = cats[~cats.documented]
    text = [
        "# Phase 5 · Credit scoring exploratory analysis",
        "## Population and outcome",
        f"The existing group-aware, stratified split (seed 42) supplied {len(train):,} training "
        f"records with {train.shape[1]} columns and {train.ID.nunique():,} unique IDs. "
        f"The training frame contains {train.isna().sum().sum()} missing cells. "
        "All statistics and plot inputs come from this partition. The splitter checks ID and financial-group isolation.",
        f"Next-month default occurred in {target.loc[1, 'count']:,} records ({target.loc[1, 'pct']:.2f}%). "
        f"Always predicting class 0 would classify {target.loc[0, 'count']:,} correctly "
        f"({target.loc[0, 'pct']:.2f}% training baseline accuracy) and miss every default.",
        "## Balances, payments and tails",
        f"The median credit limit was NT${stats.loc['LIMIT_BAL','median']:,.0f} "
        f"(middle half NT${stats.loc['LIMIT_BAL','q1']:,.0f}–{stats.loc['LIMIT_BAL','q3']:,.0f}). "
        f"September statements ranged from NT${audit.loc['BILL_AMT1','min']:,.0f} to "
        f"NT${audit.loc['BILL_AMT1','max']:,.0f}. September payments had median "
        f"NT${stats.loc['PAY_AMT1','median']:,.0f}, maximum NT${audit.loc['PAY_AMT1','max']:,.0f} "
        f"and skewness {stats.loc['PAY_AMT1','skewness']:.2f}. "
        f"{audit.loc['PAY_AMT1','above']:,} payments exceeded the September upper IQR fence.",
        f"Across April–September, {train[BILLS].lt(0).any(axis=1).sum():,} clients had a negative "
        f"statement and {train[PAYMENTS].eq(0).any(axis=1).sum():,} made at least one zero payment. "
        "A credit balance is one possible explanation for a negative statement. The reason for any "
        "individual balance or zero payment is unknown. IQR flags describe tails. All observations were retained.",
        "## Financial behaviour and default",
        f"Across clients, the medians of six-month average bills and payments were "
        f"NT${derived.loc['average_bill','median']:,.2f} and NT${derived.loc['average_payment','median']:,.2f}. "
        f"The median September-minus-April change in statement balance was "
        f"NT${derived.loc['bill_change_Apr_Sep','median']:,.0f}. Each monthly change uses newer minus older. "
        f"The median September bill-to-limit ratio was {derived.loc['bill_to_limit_Sep','median']:.3f}. "
        f"{len(train)-derived.loc['bill_to_limit_Sep','count']:.0f} September ratios were undefined. "
        "Ratios require a positive limit and preserve negative and above-limit balances. Income is unavailable.",
        "Delayed months count strictly positive status observations. Maximum delay takes the largest "
        "positive code or zero if none was recorded. A zero derived count establishes only the absence "
        "of a positive code. Each month contributes once, even when a reported delay spans several months.",
    ]

    def describe_rate(row):
        return f"{int(row.defaults):,}/{int(row.n):,} ({row.default_pct:.2f}%)"

    for name in ["LIMIT_BAL", "delayed_months"]:
        sub = rates[rates.feature == name]
        lo, hi = sub.iloc[0], sub.iloc[-1]
        text.append(f"For {name}, observed defaults were {describe_rate(lo)} in group {lo.band} "
                    f"and {describe_rate(hi)} in group {hi.band}.")
    for name in ["limit_and_bill", "delay_and_ratio", "bill_and_payment"]:
        grid = tables[name]
        stable = grid[~grid.small_group]
        row = stable.loc[stable.default_pct.idxmax()]
        a, b = grid.columns[:2]
        text.append(f"For {name.replace('_', ' ')}, the highest observed rate among cells with "
                    f"at least {SMALL_GROUP} records was {describe_rate(row)} "
                    f"({a} {row[a]}, {b} {row[b]}).")
    text.extend([
        "Amount and ratio bands use training quartiles with tied boundaries collapsed. "
        "Interval labels show rounded boundaries. Bill and payment in joint groups are per-client six-month "
        "averages. Cells with fewer than 30 observations are flagged in the rate tables. "
        "This descriptive threshold does not guarantee precision for larger groups.",
        "## Codebook and limitations",
        "The source covers Taiwanese credit card clients over April–September 2005. "
        "PAY_6 denotes April and PAY_0 September. Documented codes and frequencies appear in "
        "the category table. Undocumented values retain their original identities. "
        "[UCI dataset and variable dictionary](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)",
    ])
    for name in ["EDUCATION", "MARRIAGE", "repayment status"]:
        sub = unusual[unusual.feature.isin(STATUS) if name == "repayment status" else unusual.feature == name]
        counts = sub.groupby("code")["count"].sum()
        detail = ", ".join(f"{code} ({count:,})" for code, count in counts.items())
        unit = "client-months" if name == "repayment status" else "clients"
        text.append(f"Undocumented {name} codes and counts in {unit}: {detail}.")
    text.extend([
        "Demographic distributions describe the sample only. The data provide no basis here for "
        "recommending demographic attributes in lending decisions. Observed associations cannot establish causality "
        "or generalization to other periods or populations.",
        "## Correlation and repeated records",
        f"Of the 78 distinct monetary-feature pairs, {len(pairs)} reached |r| or |ρ| ≥ {STRONG:.1f}. "
        f"The largest absolute Pearson correlation was between {top['first']} and {top.second} "
        f"(r = {top.pearson:.3f}, Spearman ρ = {top.spearman:.3f}). "
        "Pearson measures linear association and Spearman measures rank association. Both matrices "
        "use credit limit, bills and payments. IDs, labels and status or demographic codes are excluded.",
        f"There were {dup.loc['exact','excess_rows']:,} exact repeats beyond the first and "
        f"{dup.loc['excluding_id','excess_rows']:,} when excluding ID but retaining the target. "
        f"{dup.loc['financial_inputs','records_in_repeated']:,} clients shared financial inputs "
        f"across {dup.loc['financial_inputs','repeated_groups']:,} repeated groups. "
        f"{dup.loc['financial_inputs','mixed_groups']:,} financial groups contained both outcomes "
        f"({dup.loc['financial_inputs','records_in_mixed']:,} records). Matching balances and histories "
        "alone cannot establish duplicate identities.",
        "## Recommendations for Phase 6",
        "- Keep the held-out fold sealed. Fit any imputer, transformation or feature selection inside "
        "training folds with the same financial-group isolation. Exclude ID from predictors.",
        "- Preserve signed balances and zero payments. Compare robust scaling or signed transforms "
        "inside training folds before considering tail treatment. Keep the raw amounts for traceability.",
        "- Keep uncertain repayment codes explicit. Evaluate positive-delay summaries independently from "
        "undocumented-code indicators. Preserve the month order and denominator checks in any feature pipeline.",
        "- Examine whether monthly averages or changes retain information from highly correlated bill amounts. "
        "Compare candidate representations within grouped training validation.",
        "- Preserve repeated clients and mixed-label groups. For later evaluation, report default recall, "
        "precision and precision–recall performance alongside accuracy and its majority baseline.",
        "## Figures",
    ])
    for path in sorted((folder / "figures").glob("*.png")):
        text.append(f"- [{path.stem.replace('_', ' ')}](figures/{path.name})")
    text.append("## Tables")
    for name in tables:
        text.append(f"- [{name.replace('_', ' ')}](tables/{name}.csv)")
    text.append("Measurement and behaviour statistics use sample variance and standard deviation "
                "(n − 1), quartiles, sample skewness and excess kurtosis. Monthly aggregates "
                "describe this training sample. A rate is defaults divided by the cell count.")
    # Keep each list together and separate prose paragraphs.
    markdown = "\n\n".join(text).replace("\n\n- ", "\n- ")
    for heading in ["## Figures", "## Tables", "## Recommendations for Phase 6"]:
        markdown = markdown.replace(heading + "\n-", heading + "\n\n-")
    (folder / "eda_summary.md").write_text(markdown + "\n", encoding="utf-8")


def main():
    train = load_training()
    behaviour = financial_behaviour(train)
    stats = statistics(train[MEASURES])
    counts = train[TARGET_COLUMN].value_counts().sort_index()
    target = counts.rename("count").to_frame().assign(pct=100 * counts / len(train))
    target = target.rename_axis("label").reset_index()
    categories = category_frequencies(train)
    rates, grids = grouped_analyses(train, behaviour)
    matrices, strong = correlations(train)
    tables = {
        "dataset_overview": dataset_overview(train), "measurement_statistics": stats,
        "target": target, "category_frequencies": categories, "outlier_audit": outlier_audit(train, stats),
        "behaviour_statistics": statistics(behaviour), "bivariate_rates": rates, **grids,
        "duplicate_audit": duplicate_audit(train), "strong_correlations": strong,
    }
    for name, matrix in matrices.items():
        tables[name] = matrix.rename_axis("feature").reset_index()
    figures = REPORT_DIR / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    csv_dir = REPORT_DIR / "tables"
    csv_dir.mkdir(exist_ok=True)
    for name, table in tables.items():
        table.to_csv(csv_dir / f"{name}.csv", index=False)
    distribution_plots(train, categories, target, figures)
    association_plots(rates, grids, matrices, figures)
    write_summary(train, tables, REPORT_DIR)
    print(f"EDA complete for training shape {train.shape}. Report: {REPORT_DIR / 'eda_summary.md'}")


if __name__ == "__main__":
    main()
