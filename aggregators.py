"""Statistical aggregators for tabular benchmark datasets.

The functions in this module are read-only: they summarize a pandas
DataFrame and never modify it.

Conventions
-----------
- NULL values are excluded from most statistics unless an option says otherwise.
- Join match rate follows SQL-style equality semantics: NULL keys do not match.
- Join fan-out assumes a conventional many-to-one relationship where the
  right-hand key is unique.
- Mutual information is empirical, categorical/discrete mutual information,
  measured in nats (natural logarithm).
"""

from __future__ import annotations

from typing import Hashable, Optional

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_complex_dtype,
    is_numeric_dtype,
)


__all__ = [
    "get_null_ratio",
    "count_distinct_values",
    "count_entries",
    "get_value_range",
    "get_average",
    "get_variance",
    "get_top_mcv",
    "get_entry_size_stats",
    "get_correlation",
    "get_frequency_distribution",
    "get_join_match_rate",
    "get_join_fanout",
    "get_group_sizes",
    "get_group_size_distribution",
    "get_mutual_information",
]


def _require_column(df: pd.DataFrame, column: Hashable) -> None:
    """Raise a consistent error if a column is missing."""
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found")


def _require_real_numeric(df: pd.DataFrame, column: Hashable) -> None:
    """Require a real numeric column; booleans and complex values are excluded."""
    _require_column(df, column)
    dtype = df[column].dtype
    if (
        not is_numeric_dtype(dtype)
        or is_bool_dtype(dtype)
        or is_complex_dtype(dtype)
    ):
        raise TypeError(f"Column '{column}' must contain real numeric values")


def _require_unique_non_null_key(
    df: pd.DataFrame,
    key: Hashable,
    table_label: str,
) -> pd.Series:
    """Return non-NULL key values, requiring uniqueness."""
    _require_column(df, key)
    values = df[key].dropna()
    if values.duplicated().any():
        raise ValueError(
            f"{table_label} key '{key}' must be unique for a foreign-key/primary-key join"
        )
    return values


# ---------------------------------------------------------------------------
# Existing column-level and dataset-level aggregators
# ---------------------------------------------------------------------------


def get_null_ratio(df: pd.DataFrame, column: Hashable) -> float:
    """Return the fraction of rows whose value in ``column`` is NULL."""
    _require_column(df, column)
    if df.empty:
        raise ValueError("Cannot calculate NULL ratio of an empty DataFrame")
    return float(df[column].isna().mean())


def count_distinct_values(
    df: pd.DataFrame,
    column: Hashable,
    include_null: bool = False,
) -> int:
    """Count distinct values, optionally counting NULL as one value."""
    _require_column(df, column)
    return int(df[column].nunique(dropna=not include_null))


def count_entries(df: pd.DataFrame) -> int:
    """Return the number of rows in a DataFrame, including rows with NULLs."""
    return int(len(df))


def get_value_range(
    df: pd.DataFrame,
    column: Hashable,
) -> tuple[Optional[float], Optional[float]]:
    """Return (minimum, maximum) for a real numeric column.

    Integer and floating-point columns are supported. Boolean and complex
    columns are intentionally excluded. An all-NULL column returns (None, None).
    """
    _require_real_numeric(df, column)
    values = df[column].dropna()
    if values.empty:
        return None, None
    minimum = values.min()
    maximum = values.max()
    return minimum, maximum


def get_average(df: pd.DataFrame, column: Hashable) -> Optional[float]:
    """Return the arithmetic mean of a real numeric column, ignoring NULLs."""
    _require_real_numeric(df, column)
    values = df[column].dropna()
    if values.empty:
        return None
    return float(values.mean())


def get_variance(
    df: pd.DataFrame,
    column: Hashable,
    ddof: int = 1,
) -> Optional[float]:
    """Return variance, ignoring NULLs.

    ``ddof=1`` gives sample variance (the pandas default); ``ddof=0`` gives
    population variance. Returns None when there are not more observations
    than ``ddof``.
    """
    _require_real_numeric(df, column)
    if isinstance(ddof, bool) or not isinstance(ddof, (int, np.integer)) or ddof < 0:
        raise ValueError("ddof must be a non-negative integer")

    values = df[column].dropna()
    if len(values) <= ddof:
        return None
    return float(values.var(ddof=int(ddof)))


def get_top_mcv(
    df: pd.DataFrame,
    column: Hashable,
    n: int = 10,
    include_null: bool = False,
    normalize: bool = False,
) -> pd.Series:
    """Return the ``n`` most common values (MCVs).

    By default, returns absolute counts and excludes NULLs, matching the
    original function's behavior. Set ``normalize=True`` for proportions and
    ``include_null=True`` to include NULL as a category.
    """
    _require_column(df, column)
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0:
        raise ValueError("n must be a non-negative integer")
    return df[column].value_counts(
        dropna=not include_null,
        normalize=normalize,
    ).head(int(n))


def get_entry_size_stats(
    df: pd.DataFrame,
    column: Hashable,
    encoding: str = "utf-8",
) -> tuple[Optional[int], Optional[float]]:
    """Return maximum and mean encoded byte lengths of stringified values.

    This measures ``len(str(value).encode(encoding))``. It is not a measure
    of the in-memory pandas footprint or the physical storage size in a DBMS.
    NULL values are excluded.
    """
    _require_column(df, column)
    values = df[column].dropna()
    if values.empty:
        return None, None

    try:
        sizes = values.map(lambda value: len(str(value).encode(encoding)))
    except LookupError as exc:
        raise ValueError(f"Unknown text encoding: {encoding}") from exc

    return int(sizes.max()), float(sizes.mean())


def get_correlation(
    df: pd.DataFrame,
    column1: Hashable,
    column2: Hashable,
    method: str = "pearson",
) -> float:
    """Return pairwise Pearson, Spearman, or Kendall correlation.

    Uses pairwise complete observations; NULL-containing pairs are excluded.
    Returns NaN when the correlation is undefined (for example, too few
    observations or a constant input column).
    """
    _require_real_numeric(df, column1)
    _require_real_numeric(df, column2)

    if method not in {"pearson", "spearman", "kendall"}:
        raise ValueError("method must be 'pearson', 'spearman', or 'kendall'")

    return float(df[column1].corr(df[column2], method=method))


# ---------------------------------------------------------------------------
# Additional distribution and relationship aggregators
# ---------------------------------------------------------------------------


def get_frequency_distribution(
    df: pd.DataFrame,
    column: Hashable,
    include_null: bool = False,
    normalize: bool = True,
    sort: bool = False,
) -> pd.Series:
    """Return the full empirical frequency distribution of a column.

    The returned Series is indexed by observed values. By default it returns
    relative frequencies over non-NULL observations, making it directly useful
    for constructing a FrequencyDistributionTarget. Set ``normalize=False``
    for counts. NULL is excluded by default.
    """
    _require_column(df, column)
    frequencies = df[column].value_counts(
        dropna=not include_null,
        normalize=normalize,
        sort=sort,
    )
    # Categorical columns can expose unused categories with zero counts.
    return frequencies[frequencies != 0]


def get_join_match_rate(
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    left_key: Hashable,
    right_key: Hashable,
    require_unique_right: bool = True,
) -> Optional[float]:
    """Return the fraction of non-NULL left keys found on the right.

    This uses existence semantics: each left row counts as matched if its key
    occurs on the right at least once. NULL keys are excluded from the
    denominator and never match (SQL-style equality semantics).

    By default, the right key must be unique, matching a conventional
    foreign-key-to-primary-key relationship. Returns None if the left table
    has no non-NULL join keys.
    """
    _require_column(left_df, left_key)
    _require_column(right_df, right_key)

    right_values = right_df[right_key].dropna()
    if require_unique_right and right_values.duplicated().any():
        raise ValueError(
            f"Right join key '{right_key}' contains duplicates; expected a unique key"
        )

    left_values = left_df[left_key]
    non_null_left = left_values.dropna()
    if non_null_left.empty:
        return None

    right_domain = right_values.drop_duplicates()
    matched_count = int(non_null_left.isin(right_domain).sum())
    return float(matched_count / len(non_null_left))


def get_join_fanout(
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    left_key: Hashable,
    right_key: Hashable,
    require_unique_right: bool = True,
) -> pd.Series:
    """Return the number of matching left rows for each non-NULL right key.

    The result is a Series indexed by right-side key values, including right
    keys with zero matches. NULL right keys are excluded. By default, right
    keys must be unique. This is the per-key fan-out for a many-to-one
    foreign-key-to-primary-key relationship.
    """
    _require_column(left_df, left_key)
    right_values = right_df[right_key].dropna() if right_key in right_df.columns else None
    if right_values is None:
        raise KeyError(f"Column '{right_key}' not found")

    if require_unique_right and right_values.duplicated().any():
        raise ValueError(
            f"Right join key '{right_key}' contains duplicates; expected a unique key"
        )

    right_domain = right_values.drop_duplicates()
    left_values = left_df[left_key].dropna()
    counts = left_values.value_counts(sort=False, dropna=True)

    result = counts.reindex(pd.Index(right_domain), fill_value=0).astype("int64")
    result.index.name = right_key
    result.name = "fanout"
    return result


def get_group_sizes(
    df: pd.DataFrame,
    group_column: Hashable,
    include_null_group: bool = False,
) -> pd.Series:
    """Return the row count for each observed group.

    NULL group keys are excluded by default. With ``include_null_group=True``,
    all rows with a NULL group key are treated as one additional group.
    """
    _require_column(df, group_column)
    return df.groupby(
        group_column,
        dropna=not include_null_group,
        sort=False,
        observed=True,
    ).size().rename("group_size")


def get_group_size_distribution(
    df: pd.DataFrame,
    group_column: Hashable,
    include_null_group: bool = False,
    normalize: bool = False,
) -> pd.Series:
    """Return a histogram of group sizes.

    The returned Series is indexed by group size; each value is the number of
    groups having that size. This matches the target representation used by
    GroupSizeTarget. With ``normalize=True``, values are proportions of groups.
    """
    group_sizes = get_group_sizes(
        df,
        group_column,
        include_null_group=include_null_group,
    )

    if group_sizes.empty:
        dtype = float if normalize else "int64"
        return pd.Series(dtype=dtype, name="group_count", index=pd.Index([], name="group_size"))

    distribution = group_sizes.value_counts(sort=False).sort_index()
    distribution.index.name = "group_size"
    distribution.name = "group_count"

    if normalize:
        distribution = distribution.astype(float) / float(distribution.sum())
        distribution.name = "group_proportion"

    return distribution


def get_mutual_information(
    df: pd.DataFrame,
    column1: Hashable,
    column2: Hashable,
) -> Optional[float]:
    """Return empirical mutual information for two discrete/categorical columns.

    Uses pairwise complete observations and natural logarithms, so the result
    is measured in nats. This implementation treats each distinct value as a
    category; it is appropriate for nominal/categorical or discrete variables.
    It is not a suitable continuous-variable MI estimator without prior
    discretization. Returns None if there are no complete pairs.
    """
    _require_column(df, column1)
    _require_column(df, column2)

    valid = df[column1].notna() & df[column2].notna()
    if not bool(valid.any()):
        return None

    x_codes, x_values = pd.factorize(df.loc[valid, column1], sort=False)
    y_codes, y_values = pd.factorize(df.loc[valid, column2], sort=False)

    n = len(x_codes)
    if n == 0:
        return None

    n_x = len(x_values)
    n_y = len(y_values)

    # Count only observed pairs, avoiding allocation of a dense n_x * n_y table.
    pair_ids = x_codes.astype(np.int64) * np.int64(n_y) + y_codes.astype(np.int64)
    observed_pair_ids, pair_counts = np.unique(pair_ids, return_counts=True)

    x_marginal = np.bincount(x_codes, minlength=n_x).astype(float)
    y_marginal = np.bincount(y_codes, minlength=n_y).astype(float)

    p_xy = pair_counts.astype(float) / n
    pair_x = observed_pair_ids // n_y
    pair_y = observed_pair_ids % n_y
    p_x = x_marginal[pair_x] / n
    p_y = y_marginal[pair_y] / n

    return float(np.sum(p_xy * np.log(p_xy / (p_x * p_y))))
