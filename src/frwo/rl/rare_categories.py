"""
Merging the rare categories of a `ClassificationMDP`'s state columns.

A policy of the MDP takes one action per unit: per combination of its state
columns (`x_cols`) and `z` (see `frwo.rl.state_lookup`). A category that only
a few training rows of a protected group have splits the group into units too
small to learn a decision from that holds up on new data. So, before the MDP
is fit, each categorical state column's rare categories can be merged into a
single one, `OTHER_CATEGORY`, separately for each value of `z`: a category is
kept for a group only if the group's training rows with it number at least
`min_freq` percent of all the training rows. Every row looked up in the MDP
goes through the same mapping, so a category the group's training rows don't
have at all is looked up as `OTHER_CATEGORY` too.

Counting each category's rows within each `z` group, rather than over all the
rows, keeps a category that is common in a small protected group but rare
overall, and merges, for that group only, one that is common overall but rare
in it. Every group needs the same number of rows, because what makes a unit's
decision unreliable is how few rows it has, not how small a share of its group
they are: a share of each group's own rows would merge a large group's
categories far more than a small one's. That number is a percentage of all
the training rows, rather than a fixed count, so that it scales with the size
of the training set.

The categorical state columns are those holding strings (object or string
dtype), which is how every experiment stores every 'categoric' feature (see
`frwo.experiment_utils.load_experiment_dataset()`). Boolean and numeric
columns are left as they are.
"""

import logging
import numbers

import numpy as np
import pandas as pd

# The category every merged category becomes.
OTHER_CATEGORY = "<other>"


def check_min_category_freq(min_freq):
    """
    Raises a ValueError unless `min_freq` is a valid minimum category
    frequency: a percentage from 0 to 100, 0 meaning that nothing is merged.
    """
    if (
        isinstance(min_freq, bool)
        or not isinstance(min_freq, numbers.Real)
        or not 0 <= min_freq <= 100
    ):
        raise ValueError(
            "The minimum category frequency must be a percentage from 0 to 100"
            f" (0: merge nothing), not {min_freq!r}."
        )


def is_categorical(column):
    """Whether `column` (a pandas Series) is a categorical state column."""
    return pd.api.types.is_object_dtype(column.dtype) or pd.api.types.is_string_dtype(
        column.dtype
    )


class RareCategoryMerger:
    """
    Merges the rare categories of the categorical state columns, per value of
    `z` (see the module docstring).

    Parameters
    ----------
    min_freq : float, (0, 100]
        How many of a `z` group's training rows a category needs to be kept
        for that group, as a percentage of all the training rows.

    Attributes
    ----------
    min_rows_ : float
        That number of rows: `min_freq` percent of the rows `fit()` was given.
    columns_ : list<str>
        The categorical state columns, the only ones that are merged.
    kept_ : dict<str, dict<object, frozenset>>
        By column, then by value of `z`, the categories that group keeps.
    """

    def __init__(self, min_freq):
        check_min_category_freq(min_freq)
        if min_freq == 0:
            raise ValueError("A RareCategoryMerger needs a positive minimum frequency.")
        self.min_freq = float(min_freq)
        self.min_rows_ = None
        self.columns_ = None
        self.kept_ = None

    def fit(self, df, columns):
        """
        Learns which categories each `z` group keeps.

        Parameters
        ----------
        df : pandas.DataFrame
            The training rows, with a `z` column and every column of `columns`.
        columns : list<str>
            The state columns. Only the categorical ones are merged.

        Returns
        -------
        self
        """
        n_rows = len(df)
        self.min_rows_ = self.min_freq * n_rows / 100
        self.columns_ = [col for col in columns if is_categorical(df[col])]
        self.kept_ = {}
        for col in self.columns_:
            if (df[col] == OTHER_CATEGORY).any():
                raise ValueError(
                    f"State column {col!r} already has the category {OTHER_CATEGORY!r},"
                    " which merged categories are replaced by."
                )
            kept = {}
            for (z, category), count in df.groupby(["z", col], sort=False).size().items():
                # count >= min_rows_, without the rounding of its division.
                if 100 * count >= self.min_freq * n_rows:
                    kept.setdefault(z, set()).add(category)
            self.kept_[col] = {z: frozenset(categories) for z, categories in kept.items()}
            if logging.getLogger().isEnabledFor(logging.DEBUG):
                for z in sorted(df["z"].unique()):
                    n_categories = df.loc[df["z"] == z, col].nunique()
                    n_kept = len(self.kept_[col].get(z, ()))
                    logging.debug(
                        f"Rare categories of {col!r}, z={z} (under {self.min_rows_:.1f}"
                        f" rows, {self.min_freq}% of {n_rows}): {n_categories - n_kept}"
                        f" of {n_categories} merged into {OTHER_CATEGORY!r}."
                    )
        return self

    def transform(self, df):
        """
        A copy of `df` in which every category of a categorical state column
        that the row's `z` group doesn't keep (a rare one, or one its
        training rows don't have) is replaced by `OTHER_CATEGORY`.

        Parameters
        ----------
        df : pandas.DataFrame
            Rows with a `z` column and every column of `columns_`.

        Returns
        -------
        merged : pandas.DataFrame
        """
        merged = df.copy()
        z = df["z"].to_numpy()
        for col in self.columns_:
            values = df[col]
            keep = np.zeros(len(df), dtype=bool)
            for group, categories in self.kept_[col].items():
                rows = z == group
                keep[rows] = values[rows].isin(list(categories)).to_numpy()
            merged[col] = values.where(keep, OTHER_CATEGORY)
        return merged
