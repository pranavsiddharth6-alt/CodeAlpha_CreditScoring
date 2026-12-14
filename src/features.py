"""Row-local features from the six April–September 2005 statements."""
import pandas as pd

MONTHS = ["Apr", "May", "Jun", "Jul", "Aug", "Sep"]
BILLS = [f"BILL_AMT{i}" for i in range(6, 0, -1)]
PAYMENTS = [f"PAY_AMT{i}" for i in range(6, 0, -1)]
STATUS = ["PAY_6", "PAY_5", "PAY_4", "PAY_3", "PAY_2", "PAY_0"]
FINANCIAL = ["LIMIT_BAL", *STATUS, *BILLS, *PAYMENTS]


def financial_behaviour(train):
    """Ephemeral per-record summaries, oldest to newest. Preserve signed bills."""
    bills = train[BILLS].set_axis(MONTHS, axis=1)
    limit = train["LIMIT_BAL"].where(train["LIMIT_BAL"] > 0)
    ratios = bills.div(limit, axis=0).add_prefix("bill_to_limit_")
    result = ratios.copy()
    result["average_bill"] = bills.mean(axis=1, skipna=False)
    result["average_payment"] = train[PAYMENTS].mean(axis=1, skipna=False)
    delays = train[STATUS].clip(lower=0)
    result["max_positive_delay"] = delays.max(axis=1, skipna=False)
    result["delayed_months"] = delays.gt(0).sum(axis=1).where(delays.notna().all(axis=1))
    for older, newer in zip(MONTHS, MONTHS[1:]):
        result[f"bill_change_{older}_{newer}"] = bills[newer] - bills[older]
    result["bill_change_Apr_Sep"] = bills["Sep"] - bills["Apr"]
    return result


ORIGINAL = ("LIMIT_BAL", *reversed(STATUS), *reversed(BILLS), *reversed(PAYMENTS))
ENGINEERED = (
    "bill_to_limit_Sep", "average_bill", "average_payment", "max_positive_delay",
    "delayed_months", "zero_payment_months", "negative_bill_months", "bill_change_Apr_Sep",
    "payment_change_Apr_Sep", "bill_std", "payment_std",
)
COMPACT = (
    "LIMIT_BAL", "PAY_0", "BILL_AMT1", "PAY_AMT1", "average_bill", "average_payment",
    "max_positive_delay", "delayed_months", "zero_payment_months", "negative_bill_months",
    "bill_change_Apr_Sep", "payment_change_Apr_Sep", "bill_std", "payment_std",
)
CONFIGURATIONS = {"A": ORIGINAL, "B": ORIGINAL + ENGINEERED, "C": COMPACT}


def build_features(frame, configuration="A"):
    """Select a fixed financial schema and preserve the input row index."""
    names = CONFIGURATIONS[configuration]
    raw = frame.loc[:, list(ORIGINAL)].copy()
    if configuration == "A":
        return raw
    summaries = financial_behaviour(raw)
    bills, payments = raw[BILLS], raw[PAYMENTS]
    summaries["zero_payment_months"] = payments.eq(0).sum(axis=1).where(payments.notna().all(axis=1))
    summaries["negative_bill_months"] = bills.lt(0).sum(axis=1).where(bills.notna().all(axis=1))
    summaries["payment_change_Apr_Sep"] = payments["PAY_AMT1"] - payments["PAY_AMT6"]
    summaries["bill_std"] = bills.std(axis=1, ddof=0, skipna=False)
    summaries["payment_std"] = payments.std(axis=1, ddof=0, skipna=False)
    return pd.concat([raw, summaries], axis=1).loc[:, list(names)]
