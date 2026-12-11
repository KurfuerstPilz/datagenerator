"""High-level helpers for collecting and displaying dataset metrics.

The statistical calculations live in :mod:`aggregators`; this module only
orchestrates them, serializes the results, and presents compact tables.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Hashable, Iterable, Mapping, Sequence
import json
import shutil

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype
from IPython.display import display, Markdown

from aggregators import (
    count_entries,
    count_distinct_values,
    get_top_mcv,
    get_entry_size_stats,
    get_value_range,
    get_average,
    get_variance,
    get_quantiles,
    get_interquartile_range,
    get_correlation,
    get_null_correlation,
    get_frequency_distribution,
    get_mutual_information,
    get_group_sizes,
    get_group_size_distribution,
    get_empirical_copula,
    get_referential_integrity,
    get_inclusion_dependency,
)


def _json_default(value: Any) -> Any:
    """Convert common NumPy/pandas values into JSON-compatible values."""
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return value.isoformat()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _json_value(value: Any) -> Any:
    """Convert a scalar value, including pandas/NumPy NULLs, for JSON lists."""
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    try:
        missing = pd.isna(value)
        if isinstance(missing, (bool, np.bool_)) and missing:
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return value.isoformat()
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    return value


def _is_real_numeric(series: pd.Series) -> bool:
    return (
        is_numeric_dtype(series.dtype)
        and not is_bool_dtype(series.dtype)
        and not is_complex_dtype(series.dtype)
    )


def _normalize_pairs(
    pairs: Iterable[Sequence[Hashable]] | None,
    *,
    argument_name: str,
    available_columns: pd.Index,
) -> list[tuple[Hashable, Hashable]]:
    """Validate and normalize an iterable of two-column specifications."""
    if pairs is None:
        return []
    normalized: list[tuple[Hashable, Hashable]] = []
    for pair in pairs:
        if isinstance(pair, (str, bytes)) or len(pair) != 2:
            raise ValueError(f"Each entry in {argument_name} must contain exactly two columns")
        column1, column2 = pair
        for column in (column1, column2):
            if column not in available_columns:
                raise KeyError(f"Column '{column}' in {argument_name} not found")
        normalized.append((column1, column2))
    return normalized


def collect_dataset_metrics(
    df: pd.DataFrame,
    *,
    columns: Sequence[Hashable] | None = None,
    correlation_pairs: Iterable[Sequence[Hashable]] | None = None,
    mutual_information_pairs: Iterable[Sequence[Hashable]] | None = None,
    copula_pairs: Iterable[Sequence[Hashable]] | None = None,
    group_columns: Sequence[Hashable] | None = None,
    relationships: Sequence[Mapping[str, Any]] | None = None,
    quantiles: Sequence[float] = (0.25, 0.5, 0.75),
    mcv_n: int = 10,
    correlation_methods: Sequence[str] = ("pearson", "spearman", "kendall"),
    include_null_category: bool = True,
    include_frequency_distributions: bool = False,
    include_entry_size: bool = True,
    include_null_in_entry_size: bool = False,
    null_representation: str = "NULL",
    encoding: str = "utf-8",
    include_null_group: bool = True,
    copula_grid_size: int = 11,
    stat_file: str | Path | None = None,
) -> dict[str, Any]:
    """Collect column, pairwise, group, copula and table-relationship metrics.

    Parameters
    ----------
    df:
        Main DataFrame to summarize.
    columns:
        Columns for univariate metrics; defaults to all columns.
    correlation_pairs:
        Numeric column pairs for ordinary correlations and missingness
        correlations. NULL observations are handled by the underlying
        aggregators (pairwise-complete for value correlations).
    mutual_information_pairs:
        Discrete/categorical column pairs for empirical mutual information.
        Do not use continuous columns without discretizing them first.
    copula_pairs:
        Numeric column pairs for empirical bivariate copulas. Each copula is
        stored as a compact grid, not as one pseudo-observation per input row.
    group_columns:
        Columns to group by for group-size metrics.
    relationships:
        Optional table relationships. Each entry is a mapping with
        ``source_df``, ``source_columns``, ``target_df``, and ``target_columns``.
        Optional keys are ``name`` and ``null_policy``. Single and composite
        keys are supported by the referential-integrity aggregators.
    quantiles:
        Quantile probabilities calculated for every real numeric column.
    include_null_category:
        Whether NULL is included as a category in distinct counts, MCVs,
        frequency distributions, and mutual information.
    include_frequency_distributions:
        Store the complete marginal frequency distribution for every selected
        column. Defaults to False because high-cardinality columns can produce
        very large JSON files. MCVs are always collected.
    include_null_in_entry_size:
        Whether NULLs contribute to encoded value-size statistics, using
        ``null_representation`` as their explicit serialized representation.
    stat_file:
        Optional JSON output path. If omitted, no file is written.

    Returns
    -------
    dict
        JSON-compatible nested metrics dictionary.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if df.empty:
        raise ValueError("DataFrame is empty")
    if not df.columns.is_unique:
        raise ValueError("DataFrame column names must be unique")

    selected_columns = list(df.columns) if columns is None else list(columns)
    if not selected_columns:
        raise ValueError("columns must contain at least one column")
    if len(set(selected_columns)) != len(selected_columns):
        raise ValueError("columns must not contain duplicates")
    for column in selected_columns:
        if column not in df.columns:
            raise KeyError(f"Column '{column}' not found")

    grouped_columns = [] if group_columns is None else list(group_columns)
    for column in grouped_columns:
        if column not in df.columns:
            raise KeyError(f"Group column '{column}' not found")

    if isinstance(mcv_n, bool) or not isinstance(mcv_n, (int, np.integer)) or mcv_n < 1:
        raise ValueError("mcv_n must be a positive integer")
    if (
        isinstance(copula_grid_size, bool)
        or not isinstance(copula_grid_size, (int, np.integer))
        or copula_grid_size < 2
    ):
        raise ValueError("copula_grid_size must be an integer of at least 2")

    allowed_methods = {"pearson", "spearman", "kendall"}
    methods = tuple(correlation_methods)
    if not set(methods).issubset(allowed_methods):
        raise ValueError("correlation_methods must contain only pearson, spearman, or kendall")

    corr_pairs = _normalize_pairs(
        correlation_pairs, argument_name="correlation_pairs", available_columns=df.columns
    )
    mi_pairs = _normalize_pairs(
        mutual_information_pairs,
        argument_name="mutual_information_pairs",
        available_columns=df.columns,
    )
    cop_pairs = _normalize_pairs(
        copula_pairs, argument_name="copula_pairs", available_columns=df.columns
    )

    # Dataset-level overview.
    total_nulls = int(df.isna().sum().sum())
    metrics: dict[str, Any] = {
        "dataset": {
            "row_count": count_entries(df),
            "column_count": int(len(df.columns)),
            "total_null_count": total_nulls,
            "overall_null_ratio": float(total_nulls / df.size) if df.size else 0.0,
        },
        "columns": {},
        "correlations": {},
        "mutual_information": {},
        "copulas": {},
        "groups": {},
        "relationships": {},
    }

    # One consistent pass over each selected column.
    for column in selected_columns:
        series = df[column]
        column_metrics: dict[str, Any] = {
            "dtype": str(series.dtype),
            "null_count": int(series.isna().sum()),
            "null_ratio": float(series.isna().mean()),
            "distinct_values": count_distinct_values(
                df, column, include_null=include_null_category
            ),
            "most_common_values": [
                {"value": _json_value(value), "count": int(count)}
                for value, count in get_top_mcv(
                    df,
                    column,
                    n=mcv_n,
                    include_null=include_null_category,
                ).items()
            ],
        }

        if include_frequency_distributions:
            distribution = get_frequency_distribution(
                df,
                column,
                include_null=include_null_category,
                normalize=True,
                sort=True,
            )
            column_metrics["frequency_distribution"] = [
                {"value": _json_value(value), "frequency": float(frequency)}
                for value, frequency in distribution.items()
            ]

        if include_entry_size:
            max_size, avg_size = get_entry_size_stats(
                df,
                column,
                encoding=encoding,
                include_null=include_null_in_entry_size,
                null_representation=null_representation,
            )
            column_metrics["entry_size"] = {
                "maximum_bytes": max_size,
                "average_bytes": avg_size,
                "nulls_included": bool(include_null_in_entry_size),
                "null_representation": null_representation if include_null_in_entry_size else None,
            }

        if _is_real_numeric(series):
            minimum, maximum = get_value_range(df, column)
            quantile_values = get_quantiles(df, column, quantiles=quantiles)
            column_metrics.update(
                {
                    "range": {"minimum": _json_value(minimum), "maximum": _json_value(maximum)},
                    "average": _json_value(get_average(df, column)),
                    "variance": _json_value(get_variance(df, column)),
                    "quantiles": {
                        str(float(probability)): _json_value(value)
                        for probability, value in quantile_values.items()
                    },
                    "interquartile_range": _json_value(get_interquartile_range(df, column)),
                }
            )
        else:
            column_metrics.update(
                {
                    "range": None,
                    "average": None,
                    "variance": None,
                    "quantiles": None,
                    "interquartile_range": None,
                }
            )

        metrics["columns"][str(column)] = column_metrics

    # Pairwise dependence: numeric value correlations plus missingness patterns.
    for column1, column2 in corr_pairs:
        pair_name = f"{column1}__{column2}"
        metrics["correlations"][pair_name] = {
            "value_correlation": {},
            "null_pattern_correlation": {},
        }
        for method in methods:
            value = get_correlation(df, column1, column2, method=method)
            metrics["correlations"][pair_name]["value_correlation"][method] = (
                float(value) if pd.notna(value) else None
            )
        # Missingness correlation is well-defined for any pair of columns.
        metrics["correlations"][pair_name]["null_pattern_correlation"] = {}
        for method in methods:
            value = get_null_correlation(df, column1, column2, method=method)
            metrics["correlations"][pair_name]["null_pattern_correlation"][method] = (
                float(value) if pd.notna(value) else None
            )

    # MI is explicit because this estimator is for discrete/categorical data.
    for column1, column2 in mi_pairs:
        pair_name = f"{column1}__{column2}"
        value = get_mutual_information(
            df, column1, column2, include_null=include_null_category
        )
        metrics["mutual_information"][pair_name] = _json_value(value)

    # Empirical copulas are compact grid summaries, not row-sized pseudo-data.
    grid = np.linspace(0.0, 1.0, int(copula_grid_size))
    for column1, column2 in cop_pairs:
        if not (_is_real_numeric(df[column1]) and _is_real_numeric(df[column2])):
            raise TypeError(f"Copula columns must be real numeric: {column1}, {column2}")
        pair_name = f"{column1}__{column2}"
        copula = get_empirical_copula(
            df,
            column1,
            column2,
            u_values=grid,
            v_values=grid,
            null_policy="complete",
        )
        metrics["copulas"][pair_name] = [
            {"u": float(row.u), "v": float(row.v), "copula": _json_value(row.copula)}
            for row in copula.itertuples(index=False)
        ]

    # Group-size metrics for selected categorical or identifier columns.
    for column in grouped_columns:
        sizes = get_group_sizes(df, column, include_null_group=include_null_group)
        distribution = get_group_size_distribution(
            df, column, include_null_group=include_null_group, normalize=False
        )
        metrics["groups"][str(column)] = {
            "group_sizes": [
                {"group": _json_value(group), "row_count": int(size)}
                for group, size in sizes.items()
            ],
            "group_size_distribution": [
                {"group_size": int(size), "group_count": int(count)}
                for size, count in distribution.items()
            ],
        }

    # Table relationships can describe simple or composite foreign keys.
    for index, relationship in enumerate(relationships or []):
        required = {"source_df", "source_columns", "target_df", "target_columns"}
        missing = required.difference(relationship)
        if missing:
            raise ValueError(
                f"Relationship {index} is missing required fields: {sorted(missing)}"
            )
        source_df = relationship["source_df"]
        target_df = relationship["target_df"]
        if not isinstance(source_df, pd.DataFrame) or not isinstance(target_df, pd.DataFrame):
            raise TypeError("source_df and target_df in relationships must be DataFrames")
        name = str(relationship.get("name", f"relationship_{index + 1}"))
        if name in metrics["relationships"]:
            raise ValueError(f"Duplicate relationship name: {name}")
        source_columns = relationship["source_columns"]
        target_columns = relationship["target_columns"]
        null_policy = relationship.get("null_policy", "ignore")
        metrics["relationships"][name] = {
            "source_columns": list(source_columns) if isinstance(source_columns, (list, tuple)) else [source_columns],
            "target_columns": list(target_columns) if isinstance(target_columns, (list, tuple)) else [target_columns],
            "source_row_count": int(len(source_df)),
            "target_row_count": int(len(target_df)),
            "null_policy": null_policy,
            "referential_integrity": _json_value(get_referential_integrity(
                source_df, source_columns, target_df, target_columns, null_policy=null_policy
            )),
            "inclusion_dependency": get_inclusion_dependency(
                source_df, source_columns, target_df, target_columns, null_policy=null_policy
            ),
        }

    # Optional persistent output.
    if stat_file is not None:
        output_path = Path(stat_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(
                metrics,
                file,
                indent=4,
                ensure_ascii=False,
                default=_json_default,
                allow_nan=False,
            )

    return metrics


def display_dataset_metrics(metrics: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """Display collected metrics as a small set of consistent notebook tables.

    The function does no statistical calculations; it only reshapes the
    dictionary returned by :func:`collect_dataset_metrics` into DataFrames.
    The returned dictionary contains the same tables that are displayed.
    """
    if not isinstance(metrics, Mapping):
        raise TypeError("metrics must be a mapping")

    tables: dict[str, pd.DataFrame] = {}

    def show_table(title: str, name: str, frame: pd.DataFrame) -> None:
        display(Markdown(f"## {title}"))
        tables[name] = frame
        display(frame)

    # Dataset overview.
    dataset = metrics.get("dataset", {})
    show_table(
        "Dataset overview",
        "dataset",
        pd.DataFrame([dataset]).T.rename(columns={0: "Value"}),
    )

    # One row per column; nested values are rendered compactly.
    column_rows = []
    for column, values in metrics.get("columns", {}).items():
        value_range = values.get("range") or {}
        entry_size = values.get("entry_size") or {}
        quantile_values = values.get("quantiles") or {}
        quantile_text = ", ".join(
            f"q{float(probability) * 100:g}: {value}"
            for probability, value in quantile_values.items()
        )
        mcv_text = ", ".join(
            f"{item.get('value')} (n={item.get('count')})"
            for item in values.get("most_common_values", [])
        )
        column_rows.append(
            {
                "Column": column,
                "Data type": values.get("dtype"),
                "NULL count": values.get("null_count"),
                "NULL ratio": values.get("null_ratio"),
                "Distinct values": values.get("distinct_values"),
                "Minimum": value_range.get("minimum"),
                "Maximum": value_range.get("maximum"),
                "Mean": values.get("average"),
                "Variance": values.get("variance"),
                "Quantiles": quantile_text or None,
                "IQR": values.get("interquartile_range"),
                "Max bytes": entry_size.get("maximum_bytes"),
                "Avg bytes": entry_size.get("average_bytes"),
                "Most common values": mcv_text,
            }
        )
    show_table("Column metrics", "columns", pd.DataFrame(column_rows).set_index("Column") if column_rows else pd.DataFrame())

    # Pairwise correlations and missingness correlations.
    pair_rows = []
    for pair, sections in metrics.get("correlations", {}).items():
        value_corr = sections.get("value_correlation", {})
        null_corr = sections.get("null_pattern_correlation", {})
        for method in sorted(set(value_corr) | set(null_corr)):
            pair_rows.append(
                {
                    "Column pair": pair,
                    "Method": method,
                    "Value correlation": value_corr.get(method),
                    "NULL-pattern correlation": null_corr.get(method),
                }
            )
    show_table("Pairwise correlations", "correlations", pd.DataFrame(pair_rows))

    # Mutual information.
    mi_rows = [
        {"Column pair": pair, "Mutual information (nats)": value}
        for pair, value in metrics.get("mutual_information", {}).items()
    ]
    show_table("Mutual information", "mutual_information", pd.DataFrame(mi_rows))

    # Frequency distributions, included only when requested during collection.
    frequency_rows = []
    for column, values in metrics.get("columns", {}).items():
        for item in values.get("frequency_distribution", []):
            frequency_rows.append(
                {"Column": column, "Value": item.get("value"), "Frequency": item.get("frequency")}
            )
    if frequency_rows:
        show_table("Empirical frequency distributions", "frequency_distributions", pd.DataFrame(frequency_rows))

    # Copula grid values.
    copula_rows = []
    for pair, grid_values in metrics.get("copulas", {}).items():
        for item in grid_values:
            copula_rows.append(
                {
                    "Column pair": pair,
                    "u": item.get("u"),
                    "v": item.get("v"),
                    "Copula": item.get("copula"),
                }
            )
    if copula_rows:
        show_table("Empirical copulas", "copulas", pd.DataFrame(copula_rows))

    # Group-size summaries.
    group_rows = []
    for column, group_metrics in metrics.get("groups", {}).items():
        for item in group_metrics.get("group_size_distribution", []):
            group_rows.append(
                {
                    "Group column": column,
                    "Group size": item.get("group_size"),
                    "Number of groups": item.get("group_count"),
                }
            )
    if group_rows:
        show_table("Group-size distributions", "groups", pd.DataFrame(group_rows))

    # Referential integrity and inclusion dependencies.
    relationship_rows = []
    for name, result in metrics.get("relationships", {}).items():
        relationship_rows.append(
            {
                "Relationship": name,
                "Source columns": ", ".join(map(str, result.get("source_columns", []))),
                "Target columns": ", ".join(map(str, result.get("target_columns", []))),
                "Referential integrity": result.get("referential_integrity"),
                "Inclusion dependency": result.get("inclusion_dependency"),
                "NULL policy": result.get("null_policy"),
            }
        )
    if relationship_rows:
        show_table("Referential integrity and inclusion dependencies", "relationships", pd.DataFrame(relationship_rows))

    return tables


def load_input_output(input_file, output_file, column):
    """Load matching input/output CSVs, copying the input if output is absent."""
    input_path = Path(input_file)
    output_path = Path(output_file)

    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_file}")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output files must be different")

    input_df = pd.read_csv(input_path)
    if column not in input_df.columns:
        raise KeyError(f"Column '{column}' not found in input file")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not output_path.exists():
        shutil.copy2(input_path, output_path)

    output_df = pd.read_csv(output_path)
    if column not in output_df.columns:
        raise KeyError(f"Column '{column}' not found in output file")
    if len(input_df) != len(output_df):
        raise ValueError("Input and output must have the same number of rows")

    return input_df, output_df, output_path
