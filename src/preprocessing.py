"""Factories for fold-local preprocessing and future default-class evaluation."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .features import CONFIGURATIONS, STATUS, build_features

# Scorer names accepted by sklearn.model_selection.cross_validate.
SCORING = ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision")


def _feature_names(transformer, input_features):
    return list(CONFIGURATIONS[transformer.kw_args["configuration"]])


def make_preprocessor(configuration="A", family="linear"):
    """Return an unfitted Pipeline accepting raw financial columns in a DataFrame."""
    if family not in ("linear", "tree"):
        raise ValueError("family must be 'linear' or 'tree'")
    names = CONFIGURATIONS[configuration]
    statuses = [name for name in names if name in STATUS]
    measures = [name for name in names if name not in STATUS]
    feature_step = FunctionTransformer(
        build_features, kw_args={"configuration": configuration}, feature_names_out=_feature_names
    )
    steps = [("median", SimpleImputer(strategy="median", keep_empty_features=True))]
    if family == "linear":
        steps.append(("scale", StandardScaler()))
    # Fixed dictionary includes undocumented -2 and 0 plus documented codes -1, 1..9.
    encoder = OneHotEncoder(categories=[list(range(-2, 10)) for _ in statuses],
                            handle_unknown="ignore", sparse_output=False)
    columns = ColumnTransformer(
        [("numeric", Pipeline(steps), measures), ("status", encoder, statuses)],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    return Pipeline([("features", feature_step), ("columns", columns)])
