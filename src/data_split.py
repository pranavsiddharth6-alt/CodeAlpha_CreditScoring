"""Create a reproducible held-out partition for the credit scoring data."""

from sklearn.model_selection import StratifiedGroupKFold

if __package__:
    from .features import ORIGINAL
    from .load_data import TARGET_COLUMN, load_dataset
else:
    from features import ORIGINAL
    from load_data import TARGET_COLUMN, load_dataset


def financial_groups(frame):
    """Group identical original financial histories. IDs are local to this frame."""
    return frame.groupby(list(ORIGINAL), sort=False, dropna=False).ngroup()


def group_cv():
    """Return a fresh five-fold splitter for either partitioning or development."""
    return StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)


def split_dataset(df):
    """Return training and test frames, keeping identical financial inputs together."""
    inputs = df.drop(columns=["ID", TARGET_COLUMN])
    groups = financial_groups(df)
    y = df[TARGET_COLUMN]
    counts = y.value_counts().sort_index()
    if y.isna().any() or set(counts.index) != {0, 1}:
        raise ValueError("Expected both binary target classes and no missing labels.")

    print("Repeated full input rows beyond the first:", inputs.duplicated().sum())
    sizes = groups.value_counts()
    print("Distinct financial feature groups:", len(sizes))
    print("Financial groups with multiple records:", (sizes > 1).sum())
    print("Records in repeated financial groups:", sizes[sizes > 1].sum())
    print("Financial groups with both labels:", (y.groupby(groups).nunique() > 1).sum())

    # Choose the fold closest to holding out one fifth of each class.
    splitter = group_cv()
    best_error = float("inf")
    best_split = None
    for train_idx, test_idx in splitter.split(inputs, y, groups):
        test_counts = y.iloc[test_idx].value_counts().reindex(counts.index, fill_value=0)
        if (test_counts == 0).any() or (test_counts == counts).any():
            continue
        error = (test_counts / counts - 0.2).abs().max()
        if error < best_error:
            best_split = train_idx, test_idx
            best_error = error

    if best_split is None:
        raise ValueError("No candidate partition contained both classes on each side.")
    train_idx, test_idx = best_split
    train, test = df.iloc[train_idx].copy(), df.iloc[test_idx].copy()
    if train["ID"].isin(test["ID"]).any():
        raise ValueError("Customer IDs overlap between partitions.")
    if groups.iloc[train_idx].isin(groups.iloc[test_idx]).any():
        raise ValueError("Financial feature groups overlap between partitions.")
    return train, test


def main():
    df = load_dataset()
    train, test = split_dataset(df)
    print("Customer ID overlap: 0")
    print("Financial feature group overlap: 0")
    for name, partition in [("Training", train), ("Held-out test", test)]:
        print(f"\n{name}: {len(partition)} records ({len(partition) / len(df):.2%})")
        for label, count in partition[TARGET_COLUMN].value_counts().sort_index().items():
            print(f"  Class {label}: {count} ({count / len(partition):.2%})")


if __name__ == "__main__":
    main()
