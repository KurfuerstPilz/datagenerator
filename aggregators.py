"""Statistical aggregators for tabular benchmark datasets.

The functions in this module are read-only: they summarize a pandas
DataFrame and never modify it.

NULL handling
-------------
- Numeric summaries (range, mean, variance, and numeric correlation) exclude
  NULL observations. NULL is not a numeric value, so it cannot meaningfully be
  included in those calculations.
- Categorical summaries can optionally treat NULL as its own category.
- Join match rate supports SQL semantics, counting NULL foreign keys as
  unmatched, or NULL-safe matching where NULL matches NULL.
- Join fan-out can optionally expose a NULL group when NULL-safe matching is
  enabled.
- Mutual information can optionally treat NULL as a discrete category.

Mutual information is empirical categorical/discrete mutual information,
measured in nats (natural logarithm).
"""

from __future__ import annotations

from typing import Hashable, Optional, Sequence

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
    "get_quantile",
    "get_quantiles",
    "get_interquartile_range",
    "get_top_mcv",
    "get_entry_size_stats",
    "get_correlation",
    "get_null_correlation",
    "get_frequency_distribution",
    "get_join_match_rate",
    "get_join_fanout",
    "get_group_size_distribution",
    "get_mutual_information",
    "get_referential_integrity",
    "get_histogram",
    "count_distinct_combinations",
    "get_top_mcv_combinations",
]


def _require_column(df: pd.DataFrame, column: Hashable) -> None:
    """Raise a consistent error if a column is missing."""
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found")

def _normalize_stat_columns(
    columns: Hashable | Sequence[Hashable],
) -> list[Hashable]:
    """Normalize one column or a sequence of columns into a list."""
    if isinstance(columns, (str, bytes)):
        result = [columns]
    elif isinstance(columns, (list, tuple, pd.Index, np.ndarray)):
        result = list(columns)
    else:
        result = [columns]

    if not result:
        raise ValueError("columns must contain at least one column")
    if len(set(result)) != len(result):
        raise ValueError("columns must not contain duplicates")

    return result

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


def _validate_correlation_method(method: str) -> None:
    if method not in {"pearson", "spearman", "kendall"}:
        raise ValueError("method must be 'pearson', 'spearman', or 'kendall'")


# ---------------------------------------------------------------------------
# Column-level and dataset-level aggregators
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
    """Return (minimum, maximum) for a real numeric column, ignoring NULLs.

    Integer and floating-point columns are supported. Boolean and complex
    columns are excluded. An all-NULL column returns ``(None, None)`` because
    NULL has no meaningful numerical ordering.
    """
    _require_real_numeric(df, column)
    values = df[column].dropna()
    if values.empty:
        return None, None
    return values.min(), values.max()

def get_top_mcv(
    df: pd.DataFrame,
    column: Hashable,
    n: int = 10,
    include_null: bool = False,
    normalize: bool = False,
) -> pd.Series:
    """Return the ``n`` most common values (MCVs).

    Set ``include_null=True`` to count NULL as one category and
    ``normalize=True`` to return proportions instead of absolute counts.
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
    include_null: bool = False,
    null_representation: str = "NULL",
) -> tuple[Optional[int], Optional[float]]:
    """Return maximum and mean encoded byte lengths of stringified values.

    Measures ``len(str(value).encode(encoding))``; it is not a measure of
    pandas memory use or physical DBMS storage. By default NULL values are
    excluded. With ``include_null=True``, each NULL is measured using the
    supplied ``null_representation`` (default: ``"NULL"``). This is an
    explicit serialization assumption, not the physical size of a database
    NULL marker.
    """
    _require_column(df, column)
    values = df[column].dropna()
    try:
        sizes = values.map(lambda value: len(str(value).encode(encoding))).tolist()
        if include_null:
            null_size = len(null_representation.encode(encoding))
            sizes.extend([null_size] * int(df[column].isna().sum()))
    except LookupError as exc:
        raise ValueError(f"Unknown text encoding: {encoding}") from exc

    if not sizes:
        return None, None
    return int(max(sizes)), float(sum(sizes) / len(sizes))


def get_correlation(
    df: pd.DataFrame,
    column1: Hashable,
    column2: Hashable,
    method: str = "pearson",
) -> float:
    """Return numeric correlation using pairwise complete observations.

    Rows with NULL in either column are excluded. This is the standard
    pairwise-complete definition; NULL cannot be treated as a numeric value.
    Returns NaN if the correlation is undefined (for example, too few valid
    pairs or a constant input column).
    """
    _require_real_numeric(df, column1)
    _require_real_numeric(df, column2)
    _validate_correlation_method(method)
    return float(df[column1].corr(df[column2], method=method))


def get_null_correlation(
    df: pd.DataFrame,
    column1: Hashable,
    column2: Hashable,
    method: str = "pearson",
) -> float:
    """Correlate the NULL/non-NULL patterns of two columns.

    Each column is converted to a binary indicator (1 = NULL, 0 = non-NULL),
    then correlated using Pearson, Spearman, or Kendall. This measures whether
    missingness in the columns co-occurs; it does not measure correlation
    between their non-NULL values. Returns NaN when the result is undefined.
    """
    _require_column(df, column1)
    _require_column(df, column2)
    _validate_correlation_method(method)

    null_indicators = pd.DataFrame(
        {
            "column1_null": df[column1].isna().astype("int8"),
            "column2_null": df[column2].isna().astype("int8"),
        },
        index=df.index,
    )
    return float(
        null_indicators["column1_null"].corr(
            null_indicators["column2_null"], method=method
        )
    )


# ---------------------------------------------------------------------------
# Distribution and relationship aggregators
# ---------------------------------------------------------------------------


def get_frequency_distribution(
    df: pd.DataFrame,
    column: Hashable,
    include_null: bool = False,
    normalize: bool = True,
    sort: bool = False,
) -> pd.Series:
    """Return the empirical frequency distribution of a column.

    Set ``include_null=True`` to include NULL as a distinct category.
    Normalized frequencies sum to one over the included observations.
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
    null_policy: str = "sql",
) -> Optional[float]:
    """Return the fraction of left-side keys considered matched on the right.

    ``null_policy`` controls NULL handling:

    - ``"sql"`` (default): NULL left keys are excluded from the denominator
      and NULL never matches NULL, following SQL equality semantics.
    - ``"unmatched"``: NULL left keys are included in the denominator but
      count as unmatched.
    - ``"match"``: NULL left keys are included in the denominator and count
      as matched when the right key column contains at least one NULL.

    Non-NULL right keys must be unique when ``require_unique_right=True``.
    Returns ``None`` when the selected denominator contains no rows.
    """
    _require_column(left_df, left_key)
    _require_column(right_df, right_key)
    if null_policy not in {"sql", "unmatched", "match"}:
        raise ValueError("null_policy must be 'sql', 'unmatched', or 'match'")

    right_values = right_df[right_key]
    right_non_null = right_values.dropna()
    if require_unique_right and right_non_null.duplicated().any():
        raise ValueError(
            f"Right join key '{right_key}' contains duplicates; expected a unique key"
        )

    left_values = left_df[left_key]
    left_non_null = left_values.dropna()
    matched_non_null = int(left_non_null.isin(right_non_null).sum())

    if null_policy == "sql":
        denominator = len(left_non_null)
        matched_count = matched_non_null
    else:
        denominator = len(left_values)
        matched_count = matched_non_null
        if null_policy == "match" and bool(right_values.isna().any()):
            matched_count += int(left_values.isna().sum())

    if denominator == 0:
        return None
    return float(matched_count / denominator)


def get_join_fanout(
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    left_key: Hashable,
    right_key: Hashable,
    require_unique_right: bool = True,
    nulls_match: bool = False,
) -> pd.Series:
    """Return the number of matching left rows for each right-side key.

    Includes right-side keys with zero matches. By default, NULL keys are
    excluded and never match. With ``nulls_match=True``, all NULLs are treated
    as one logical key: a NULL entry is included in the result if the right
    table contains NULL, and its fan-out is the number of NULL left keys.

    Non-NULL right keys must be unique when ``require_unique_right=True``.
    Multiple NULLs on the right are allowed and represented as one NULL group
    when ``nulls_match=True``.
    """
    _require_column(left_df, left_key)
    _require_column(right_df, right_key)

    right_values = right_df[right_key]
    right_non_null = right_values.dropna()
    if require_unique_right and right_non_null.duplicated().any():
        raise ValueError(
            f"Right join key '{right_key}' contains duplicates; expected a unique key"
        )

    right_domain = right_non_null.drop_duplicates()
    left_values = left_df[left_key]
    left_non_null = left_values.dropna()
    counts = left_non_null.value_counts(sort=False, dropna=True)
    result = counts.reindex(pd.Index(right_domain), fill_value=0).astype("int64")

    if nulls_match and bool(right_values.isna().any()):
        # Use an object index so pd.NA can coexist with arbitrary key dtypes.
        keys = right_domain.astype(object).tolist() + [pd.NA]
        values = result.tolist() + [int(left_values.isna().sum())]
        result = pd.Series(values, index=pd.Index(keys, dtype=object), dtype="int64")

    result.index.name = right_key
    result.name = "fanout"
    return result


def get_group_size_distribution(
    df: pd.DataFrame,
    group_column: Hashable,
    include_null_group: bool = False,
    normalize: bool = False,
    return_group_sizes: bool = False,
) -> pd.Series | tuple[pd.Series, pd.Series]:
    """Return a histogram of group sizes, optionally counting the NULL group.

    The result is indexed by group size; each value is the number of groups
    having that size. With ``normalize=True``, values are proportions of groups.

    With ``return_group_sizes=True``, also return the size of each individual
    group, indexed by its group identifier.

    Returns
    -------
    pd.Series
        Group size distribution.
    tuple[pd.Series, pd.Series]
        Group size distribution and individual group sizes, when
        ``return_group_sizes=True``.
    """
    if group_column not in df.columns:
        raise KeyError(group_column)

    group_sizes = (
        df.groupby(
            group_column,
            dropna=not include_null_group,
            sort=False,
            observed=True,
        )
        .size()
        .rename("group_size")
    )

    if group_sizes.empty:
        distribution = pd.Series(
            dtype=float if normalize else "int64",
            name="group_proportion" if normalize else "group_count",
            index=pd.Index([], name="group_size"),
        )
    else:
        distribution = group_sizes.value_counts(sort=False).sort_index()
        distribution.index.name = "group_size"
        distribution.name = "group_count"

        if normalize:
            distribution = distribution.astype(float) / float(distribution.sum())
            distribution.name = "group_proportion"

    if return_group_sizes:
        return distribution, group_sizes

    return distribution


def get_mutual_information(
    df: pd.DataFrame,
    column1: Hashable,
    column2: Hashable,
    include_null: bool = False,
) -> Optional[float]:
    """Return empirical mutual information for two discrete/categorical columns.

    Uses pairwise complete observations by default. With ``include_null=True``,
    NULL is treated as an additional category independently in either column.
    The result is measured in nats. This is not a suitable continuous-variable
    MI estimator without prior discretization. Returns ``None`` if there are no
    usable pairs under the selected NULL policy.
    """
    _require_column(df, column1)
    _require_column(df, column2)

    if include_null:
        valid = pd.Series(True, index=df.index)
        x_values = df[column1]
        y_values = df[column2]
    else:
        valid = df[column1].notna() & df[column2].notna()
        x_values = df.loc[valid, column1]
        y_values = df.loc[valid, column2]

    if not bool(valid.any()):
        return None

    # use_na_sentinel=False assigns missing values their own factorized code.
    x_codes, x_categories = pd.factorize(x_values, sort=False, use_na_sentinel=not include_null)
    y_codes, y_categories = pd.factorize(y_values, sort=False, use_na_sentinel=not include_null)

    n = len(x_codes)
    if n == 0:
        return None

    n_x = len(x_categories)
    n_y = len(y_categories)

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

def get_histogram(
    df: pd.DataFrame,
    column: Hashable,
    bins: int | Sequence[float] = 10,
    normalize: bool = False,
) -> pd.Series:
    """Return a histogram of a real numeric column.

    NULL observations are excluded.

    ``bins`` can either be:
    - An integer specifying the number of equally spaced bins.
    - A sequence specifying explicit bin edges.

    Bin intervals are left-closed and right-open, except that the
    final bin also includes its rightmost edge (NumPy convention).

    Values outside explicitly supplied bin edges are ignored.

    With ``normalize=True``, return proportions instead of counts.
    If no observations fall within the bins, proportions are NaN.

    Infinite values are rejected.

    Returns
    -------
    pd.Series
        Histogram indexed by numerical intervals.
    """
    _require_real_numeric(df, column)

    if isinstance(bins, (bool, np.bool_)):
        raise ValueError("bins must be a positive integer or a sequence of bin edges")

    if isinstance(bins, (int, np.integer)):
        if bins < 1:
            raise ValueError("bins must be a positive integer")
        bin_spec = int(bins)
        infer_bins = True
    else:
        if isinstance(bins, (str, bytes)):
            raise ValueError("bins must be a positive integer or a sequence of bin edges")

        try:
            edges = np.asarray(list(bins), dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid bin specification") from exc

        if edges.ndim != 1 or edges.size < 2:
            raise ValueError("Explicit bins must contain at least two edges")

        if not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
            raise ValueError("Bin edges must be finite and strictly increasing")

        bin_spec = edges
        infer_bins = False

    values = df[column].dropna().to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Histogram requires finite numeric observations")

    if infer_bins and values.size == 0:
        raise ValueError(
            "Cannot infer bins from an all-NULL column; provide explicit bin edges"
        )

    counts, edges = np.histogram(values, bins=bin_spec)

    intervals = pd.IntervalIndex.from_breaks(
        edges,
        closed="left",
        name="bin",
    )

    histogram = pd.Series(
        counts,
        index=intervals,
        dtype="int64",
        name="count",
    )

    if normalize:
        total = int(histogram.sum())
        histogram = histogram.astype(float)

        if total > 0:
            histogram /= total
        else:
            histogram[:] = np.nan

        histogram.name = "proportion"

    return histogram

def count_distinct_combinations(
    df: pd.DataFrame,
    columns: Hashable | Sequence[Hashable],
    include_null: bool = False,
) -> int:
    """Count distinct combinations of values across multiple columns.

    By default, rows containing NULL in any selected column are excluded.

    With ``include_null=True``, NULL is treated as a distinct value
    in each column.

    Returns
    -------
    int
        Number of distinct combinations.
    """
    selected = _normalize_stat_columns(columns)

    for column in selected:
        _require_column(df, column)

    values = df.loc[:, selected]

    if not include_null:
        values = values.dropna(axis=0, how="any")

    return int(len(values.drop_duplicates()))

def get_top_mcv_combinations(
    df: pd.DataFrame,
    columns: Hashable | Sequence[Hashable],
    n: int = 10,
    include_null: bool = False,
    normalize: bool = False,
) -> pd.Series:
    """Return the n most common combinations of values across columns.

    By default, rows containing NULL in any selected column are excluded.

    With ``include_null=True``, NULL is treated as a distinct value.

    With ``normalize=True``, return proportions instead of absolute counts.

    The returned Series uses a MultiIndex corresponding to the selected
    columns.
    """
    selected = _normalize_stat_columns(columns)

    for column in selected:
        _require_column(df, column)

    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0:
        raise ValueError("n must be a non-negative integer")

    result = df.loc[:, selected].value_counts(
        dropna=not include_null,
        normalize=normalize,
        sort=True,
    ).head(int(n))

    result.index.names = selected
    result.name = "proportion" if normalize else "count"

    return result

# ---------------------------------------------------------------------------
# Quantiles
# ---------------------------------------------------------------------------


def get_quantiles(
    df: pd.DataFrame,
    column: Hashable,
    quantiles: Sequence[float] = (0.25, 0.5, 0.75),
    interpolation: str = "linear",
) -> pd.Series:
    """Return requested quantiles of a real numeric column.

    NULL observations are ignored, as they have no numeric order statistic.
    ``quantiles`` contains probabilities in [0, 1]. The returned Series is
    indexed by the requested probabilities. If the column is all NULL, the
    returned values are NaN. Supported interpolation methods are those of
    pandas: ``linear``, ``lower``, ``higher``, ``midpoint`` and ``nearest``.
    """
    _require_real_numeric(df, column)

    try:
        q_values = [float(q) for q in quantiles]
    except (TypeError, ValueError) as exc:
        raise ValueError("quantiles must be an iterable of numbers in [0, 1]") from exc

    if not q_values:
        raise ValueError("quantiles must contain at least one probability")
    if any(not np.isfinite(q) or q < 0.0 or q > 1.0 for q in q_values):
        raise ValueError("each quantile probability must be between 0 and 1")
    if interpolation not in {"linear", "lower", "higher", "midpoint", "nearest"}:
        raise ValueError(
            "interpolation must be 'linear', 'lower', 'higher', 'midpoint', or 'nearest'"
        )

    result = df[column].quantile(q_values, interpolation=interpolation)
    result.index.name = "quantile"
    result.name = column
    return result


def get_quantile(
    df: pd.DataFrame,
    column: Hashable,
    quantile: float,
    interpolation: str = "linear",
) -> Optional[float]:
    """Return one quantile of a real numeric column, ignoring NULLs.

    Returns ``None`` if the column contains no non-NULL observations.
    """
    result = get_quantiles(
        df, column, quantiles=(quantile,), interpolation=interpolation
    )
    value = result.iloc[0]
    return None if pd.isna(value) else float(value)


def get_interquartile_range(
    df: pd.DataFrame,
    column: Hashable,
    interpolation: str = "linear",
) -> Optional[float]:
    """Return Q3 - Q1 for a real numeric column, ignoring NULLs.

    Returns ``None`` when the column has no non-NULL observations.
    """
    quartiles = get_quantiles(
        df, column, quantiles=(0.25, 0.75), interpolation=interpolation
    )
    if quartiles.isna().any():
        return None
    return float(quartiles.iloc[1] - quartiles.iloc[0])

# ---------------------------------------------------------------------------
# Referential integrity and inclusion dependencies
# ---------------------------------------------------------------------------

def _normalize_key_columns(
    columns: Hashable | Sequence[Hashable],
) -> list[Hashable]:
    """Normalize one key column or a composite key into a list."""
    if isinstance(columns, (str, bytes)):
        result = [columns]
    elif isinstance(columns, (list, tuple, pd.Index, np.ndarray)):
        result = list(columns)
    else:
        result = [columns]
    if not result:
        raise ValueError("key columns must not be empty")
    if len(set(result)) != len(result):
        raise ValueError("key columns must not contain duplicates")
    return result


def _key_tuples(
    df: pd.DataFrame,
    columns: list[Hashable],
    null_policy: str,
    null_sentinel: object,
) -> tuple[list[tuple], np.ndarray]:
    """Build hashable key tuples and a row-validity mask for key comparisons."""
    missing = df.loc[:, columns].isna().any(axis=1).to_numpy()
    if null_policy == "raise" and missing.any():
        raise ValueError(f"key columns {columns!r} contain NULL values")

    if null_policy in {"ignore", "unmatched", "raise"}:
        valid = ~missing
    elif null_policy == "match":
        valid = np.ones(len(df), dtype=bool)
    else:
        raise ValueError("null_policy must be 'ignore', 'unmatched', 'match', or 'raise'")

    tuples: list[tuple] = []
    key_values = df.loc[:, columns]
    for row, is_valid in zip(key_values.itertuples(index=False, name=None), valid):
        if not is_valid:
            continue
        if null_policy == "match":
            row = tuple(null_sentinel if pd.isna(value) else value for value in row)
        else:
            row = tuple(row)
        try:
            hash(row)
        except TypeError as exc:
            raise TypeError("key values must be hashable scalar values") from exc
        tuples.append(row)
    return tuples, valid


def get_referential_integrity(
    source_df: pd.DataFrame,
    source_columns: Hashable | Sequence[Hashable],
    target_df: pd.DataFrame,
    target_columns: Hashable | Sequence[Hashable],
    null_policy: str = "ignore",
) -> Optional[float]:
    """Return the row-weighted fraction of source keys found in the target.

    This is a referential-integrity / foreign-key coverage rate and supports
    both single-column and composite keys. ``source_columns`` and
    ``target_columns`` must have the same number of columns and corresponding
    columns must have comparable values. Duplicate source keys count once per
    source row, so frequent keys carry more weight.

    NULL policies:
    - ``'ignore'`` (default): rows with any NULL in the source key are exempt
      from the denominator, like nullable SQL foreign keys (MATCH SIMPLE).
    - ``'unmatched'``: such source rows count in the denominator as unmatched.
    - ``'match'``: NULL is treated as a value and matches NULL in the same
      component of the target key (NULL-safe equality; not standard SQL =).
    - ``'raise'``: reject NULLs in either key.

    Returns ``None`` if the selected source denominator is empty.
    """
    source_cols = _normalize_key_columns(source_columns)
    target_cols = _normalize_key_columns(target_columns)
    if len(source_cols) != len(target_cols):
        raise ValueError("source_columns and target_columns must have equal lengths")
    for column in source_cols:
        _require_column(source_df, column)
    for column in target_cols:
        _require_column(target_df, column)

    sentinel = object()
    target_keys, _ = _key_tuples(target_df, target_cols, null_policy, sentinel)
    source_keys, source_valid = _key_tuples(source_df, source_cols, null_policy, sentinel)
    target_key_set = set(target_keys)

    if null_policy == "unmatched":
        denominator = len(source_df)
        matched = sum(key in target_key_set for key in source_keys)
    else:
        denominator = len(source_keys)
        matched = sum(key in target_key_set for key in source_keys)

    if denominator == 0:
        return None
    return float(matched / denominator)
