import functools

import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectPercentile, chi2
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, OrdinalEncoder
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import ThreadpoolController

# Created on first use, once the BLAS libraries it controls are loaded.
_blas_controller = None


def single_threaded_blas(func):
    """
    Decorator that runs `func` with BLAS limited to one thread.

    Fairness Reward Weight Optimization's weight search and policy computation
    interleave many small HiGHS solves with vector operations over every
    state. OpenBLAS splits even those small operations across every core, and
    waking its threads (while HiGHS' own threads compete for the cores) costs
    far more than the arithmetic: on Adult, one thread made a whole trial
    about twice as fast, with identical results. It also makes those results
    independent of the machine's core count. The limit is scoped to `func`
    rather than global, so that techniques doing large matrix operations keep
    their threads.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        global _blas_controller
        if _blas_controller is None:
            _blas_controller = ThreadpoolController()
        with _blas_controller.limit(limits=1, user_api="blas"):
            return func(*args, **kwargs)

    return wrapper


def single_threaded_torch(func):
    """
    Decorator that runs `func` with torch limited to one thread, then puts the
    thread count back.

    For Fairness Reward Weight Optimization's weight search, whose GP
    optimizer (optuna's GPSampler) runs on torch. One thread was faster than
    torch's default of every core even on an idle machine (300 GP steps: 96 s
    rather than 157 s, with identical weights), and more so when several
    searches run at once, as a sweep's trials do. As with
    `single_threaded_blas()`, it also makes the results independent of the
    machine's core count.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        import torch

        n_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            return func(*args, **kwargs)
        finally:
            torch.set_num_threads(n_threads)

    return wrapper


class ManualClassifier:
    """
    A Scikit-Learn compatible classifier that allows for manual predictions.

    Parameters
    ----------
    pred_lambda : lambda
        Lambda that takes in an input `X` row and returns a prediction. E.g.
        ```
        lambda row: int(row['gender'] == 'Female')
        ```

    Attributes
    ----------
    is_fitted_ : bool
        Used so that downstream apps can determine if this is a fitted
        classifier.
    """

    def __init__(self, pred_lambda):
        self.pred_lambda = pred_lambda
        self.is_fitted_ = True

    def fit(self, X, y):
        """
        Pass through. Doesn't do anything.

        Parameters
        ----------
        X : pandas.DataFrame
            Classification input.
        y : pandas.Series<int>
            Binary target variable.

        Returns
        -------
        None
        """
        pass

    def predict(self, X):
        """
        Selects target variable.
            ```
        Parameters
        ---------
        X : pandas.DataFrame
            Input data.

        Returns
        -------
        predictions : numpy.array<int>, len(len(X))
            The "predictions".
        """
        X = pd.DataFrame(X)
        actions = X.apply(self.pred_lambda, axis=1)
        return actions

    def predict(self, X):
        """
        Selects target variable.
            ```
        Parameters
        ---------
        X : pandas.DataFrame
            Input data.

        Returns
        -------
        predictions : numpy.array<int>, len(len(X))
            The "predictions".
        """
        X = pd.DataFrame(X)
        actions = X.apply(self.pred_lambda, axis=1)
        return actions


def is_clf_fitted(clf_inst):
    """
    Checks if a sklearn-like classifier is already fitted.

    Parameters
    ----------
    clf_inst : <sklearn.base.ClassifierMixin>
        Classifier to check wheither it's fitted.

    Returns
    -------
    is_fitted : bool
        True if clf_inst fitted. False if not fitted..
    """
    is_fitted = [
        v for v in vars(clf_inst) if (v.endswith("_") and not v.startswith("__"))
    ]
    return is_fitted


def use_legacy_str_dtype(df):
    """
    Convert any columns using pandas >= 3.0's default "str" extension dtype
    back to the legacy "object" dtype, in-place.

    Pandas >= 3.0 infers a strict "str" dtype for string-like columns (e.g.
    from `pd.read_csv` or `.astype(str)`), which rejects assigning
    non-string values (unlike the "object" dtype used by default in
    Pandas < 3). Calling this right after a DataFrame is loaded/created
    keeps string columns behaving like they did in Pandas < 3.

    Parameters
    ----------
    df : pandas.DataFrame

    Returns
    -------
    df : pandas.DataFrame
        The same DataFrame, mutated in-place.
    """
    str_cols = df.select_dtypes(include="str").columns
    if len(str_cols):
        df[str_cols] = df[str_cols].astype(object)
    return df


def df_to_log(df, title="", tab_level=1):
    tab_prefix = tab_level * "\t"
    str_out = (
        title
        + "\n"
        + tab_prefix
        + df.to_string().replace("\n", "\n" + tab_prefix)
        + "\n"
    )
    return str_out


def input_columns(feature_types):
    """
    The columns of `X` every model and MDP is built from, `z` included.

    These are the 'boolean', 'categoric' and 'continuous' columns. A new list
    is returned on every call, so callers may modify it.

    Parameters
    ----------
    feature_types : dict<str, list>
        Mapping of column names to their type of feature.

    Returns
    -------
    cols : list<str>
    """
    return (
        feature_types["boolean"]
        + feature_types["categoric"]
        + feature_types["continuous"]
    )


def sklearn_clf_pipeline(feature_types, clf_inst):
    """
    Utility method with injectable boilerplate code for constructing a sklearn
    classifier pipeline. The input `clf_inst` doesn't need to be a sklearn
    classifier, but does need to adhere to the
    sklearn.base.BaseEstimator/ClassifierMixin paradigm.

    Parameters
    ----------
    feature_types : dict<str, list>
        Specifies which type of feature each column is; used for feature
        engineering. Keys are feature types ('boolean', 'categoric',
        'continuous', 'meta'). Values are lists of the columns with that
        feature type.
    clf_inst : sklearn.base.BaseEstimator, ClassifierMixin
        Sklearn classifier instance. E.g. `RandomForestClassifier()`.

    Returns
    -------
    pipe : sklearn.pipeilne.Pipeline
        scikit-learn pipeline.
    """
    numeric_trf = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "kbins",
                KBinsDiscretizer(n_bins=10, encode="ordinal", strategy="uniform"),
            ),
        ]
    )
    categoric_trf = Pipeline(
        steps=[
            (
                "encoder",
                # OneHotEncoder(
                #     handle_unknown="ignore",
                #     min_frequency=None,
                # ),
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    min_frequency=0.2,
                ),
            ),
            # ("selector", SelectPercentile(chi2, percentile=50)),
        ]
    )
    transformers = []

    if len(feature_types["continuous"]) > 0:
        transformers.append(("num", numeric_trf, feature_types["continuous"]))

    if len(feature_types["categoric"]) > 0:
        transformers.append(("cat", categoric_trf, feature_types["categoric"]))

    if len(feature_types["boolean"]) > 0:
        transformers.append(("bool", categoric_trf, feature_types["boolean"]))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        sparse_threshold=0.000001,
    )
    pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", clf_inst),
        ],
    )
    return pipe


def construct_feature_importances(clf_inst, feature_types, should_plot=False):
    """
    Constructs feat imp dataframe and optionally plots. Requires that the
    `clf_inst` have a `feature_importances_` attribute.

    Parameters
    ----------
    clf_inst : sklearn.base.BaseEstimator, ClassifierMixin
        Sklearn classifier instance. E.g. `RandomForestClassifier()`.
    feature_types : dict<str, list>
        Specifies which type of feature each column is; used for feature
        engineering. Keys are feature types ('boolean', 'categoric',
        'continuous', 'meta'). Values are lists of the columns with that
        feature type.
    should_plot : bool, default False
        If true, displays a bar chart of feature importances.

    Returns
    -------
    feat_imp : pandas.DataFrame
        Feature importance dataframe.
    """

    # Construct feature importances
    feat_imp = pd.DataFrame()
    feat_imp["feature"] = (
        feature_types["boolean"]
        + feature_types["continuous"]
        + feature_types["categoric"]
    )
    feat_imp["importance"] = clf_inst.feature_importances_
    feat_imp = feat_imp.sort_values("importance", ascending=False).reset_index(
        drop=True
    )

    fig, ax = None, None

    # Plot feature importances
    if should_plot:
        fig, ax = plt.subplots(1, 1, figsize=(7, 5))
        ax.bar(feat_imp["feature"].str[:8], feat_imp["importance"])
        ax.set_ylabel("Importance")
        ax.set_title("Feature Importances")
        plt.xticks(rotation=90)
        plt.show()

    return feat_imp
