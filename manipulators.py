"""Prototype interfaces for trace-based dataset manipulators.

The module separates three concerns:

1. Manipulators: perform a targeted data transformation.
2. Constraint specifications: declare what should be preserved or achieved.
3. Validators: check those constraints after a transformation.

NullRatioManipulator, FrequencyDistributionManipulator, DependencyManipulator,
JoinKeyManipulator, and GroupSizeManipulator contain first-version
transformations. The latter two implement deliberately narrow relational
semantics that can be extended as the research requirements become clearer.

Assumptions
-----------
- A dataset is represented as a mapping of table names to pandas DataFrames.
- For row-position-based transformations, reference and candidate tables must
  have the same row count and row order. This module cannot establish row
  identity from row counts alone.
- The reference dataset is never modified.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Protocol, Sequence, TypeAlias

import numpy as np
import pandas as pd


Dataset: TypeAlias = Mapping[str, pd.DataFrame]
ConstraintMode: TypeAlias = Literal["preserve", "target"]


# ---------------------------------------------------------------------------
# Shared data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConstraintSpec:
    """Declarative description of one preservation or target condition.

    This is a specification, not an implementation of the corresponding
    statistical test. A central validator should interpret these specifications.
    """

    property: str
    mode: ConstraintMode
    description: str
    tolerance: float | None = None
    parameters: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class ManipulationResult:
    """Output of a manipulator."""

    dataset: dict[str, pd.DataFrame]
    manipulator: str
    metadata: dict[str, Any] = field(default_factory=dict)


class Manipulator(Protocol):
    """Common interface implemented by all manipulators."""

    @property
    def name(self) -> str:
        ...

    def constraints(self) -> tuple[ConstraintSpec, ...]:
        """Return the preservation conditions and manipulation target."""
        ...

    def apply(
        self,
        reference: Dataset,
        candidate: Dataset,
        *,
        rng: np.random.Generator,
    ) -> ManipulationResult:
        """Return a transformed copy of candidate; never modify reference."""
        ...


class ConstraintValidator(Protocol):
    """Interface for a central validator, separate from the manipulators."""

    def validate(
        self,
        reference: Dataset,
        candidate: Dataset,
        constraints: Sequence[ConstraintSpec],
    ) -> Sequence[str]:
        """Return validation errors; an empty sequence means all checks passed."""
        ...


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _get_table(dataset: Dataset, table_name: str, role: str) -> pd.DataFrame:
    if table_name not in dataset:
        raise KeyError(f"Table '{table_name}' not found in {role} dataset")
    return dataset[table_name]


def _copy_dataset(dataset: Dataset) -> dict[str, pd.DataFrame]:
    return {name: frame.copy(deep=True) for name, frame in dataset.items()}


def _validate_aligned_tables(
    reference: pd.DataFrame,
    candidate: pd.DataFrame,
    table_name: str,
) -> None:
    if len(reference) != len(candidate):
        raise ValueError(
            f"Reference and candidate table '{table_name}' must have the same row count"
        )
    if list(reference.columns) != list(candidate.columns):
        raise ValueError(
            f"Reference and candidate table '{table_name}' must have the same columns"
        )
    # Row-order alignment is a caller responsibility. Equal length and equal
    # columns do not prove that row i refers to the same entity in both tables.


# ---------------------------------------------------------------------------
# Target configurations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NullRatioTarget:
    table: str
    column: str
    ratio: float


@dataclass(frozen=True)
class FrequencyDistributionTarget:
    table: str
    column: str
    # Desired proportions among non-NULL rows. They must sum to 1.0 and
    # include every distinct non-NULL value in the reference domain. Each
    # proportion must be positive so the original value support can be retained.
    frequencies: Mapping[Any, float]


@dataclass(frozen=True)
class DependencyTarget:
    table: str
    columns: tuple[str, ...]
    # Version 1 supports exactly two real numeric columns and:
    # {"method": "spearman", "operation": "shuffle" | "align" | "anti_align"}.
    # "shuffle" randomizes pairing; "align" / "anti_align" create monotone
    # positive / negative rank pairings while preserving both marginals.
    association_specification: Mapping[str, Any]


@dataclass(frozen=True)
class JoinKeyTarget:
    left_table: str
    right_table: str
    left_key: str
    right_key: str
    # Fraction of non-NULL left-side foreign-key rows that match a right-side
    # primary key. If omitted, it is derived from target_fanout (or defaults to
    # 1.0 when strict referential integrity is requested).
    target_match_rate: float | None = None
    # Histogram: {fanout: number_of_right_side_keys_with_that_fanout}.
    # For example, {0: 10, 2: 20, 10: 5} describes 35 right-side keys and
    # 90 matching left-side rows. If supplied, it covers every right-side key.
    target_fanout: Mapping[int, int] | None = None
    # If True, every non-NULL left-side foreign key must reference a right key.
    preserve_referential_integrity: bool = False


@dataclass(frozen=True)
class GroupSizeTarget:
    table: str
    group_column: str
    # Histogram: {group_size: number_of_groups_with_that_size}.
    # The number of groups and number of non-NULL rows must match the candidate.
    target_size_profile: Mapping[int, int]


# ---------------------------------------------------------------------------
# 1. NULL-ratio manipulator
# ---------------------------------------------------------------------------


@dataclass
class NullRatioManipulator:
    target: NullRatioTarget

    @property
    def name(self) -> str:
        return "null_ratio"

    def constraints(self) -> tuple[ConstraintSpec, ...]:
        return (
            ConstraintSpec(
                property="row_count",
                mode="preserve",
                description="Keep the number of rows unchanged.",
                tolerance=0.0,
            ),
            ConstraintSpec(
                property="null_ratio",
                mode="target",
                description="Reach the requested NULL ratio (subject to row-count rounding).",
                tolerance=1.0,
                parameters={"table": self.target.table, "column": self.target.column,
                            "ratio": self.target.ratio},
            ),
            ConstraintSpec(
                property="non_null_empirical_distribution",
                mode="preserve",
                description=(
                    "Use original non-NULL observations as the empirical reference; "
                    "preservation is approximate when values are removed or imputed."
                ),
                tolerance=None,
                parameters={"table": self.target.table, "column": self.target.column},
            ),
        )

    def apply(
        self,
        reference: Dataset,
        candidate: Dataset,
        *,
        rng: np.random.Generator,
    ) -> ManipulationResult:
        ratio = self.target.ratio
        if (
            isinstance(ratio, (bool, np.bool_))
            or not isinstance(ratio, (int, float, np.integer, np.floating))
            or not np.isfinite(ratio)
            or not 0 <= ratio <= 1
        ):
            raise ValueError("Target NULL ratio must be a finite number between 0 and 1")
        ratio = float(ratio)

        ref_df = _get_table(reference, self.target.table, "reference")
        out_df = _get_table(candidate, self.target.table, "candidate")
        _validate_aligned_tables(ref_df, out_df, self.target.table)

        column = self.target.column
        if column not in ref_df.columns or column not in out_df.columns:
            raise KeyError(f"Column '{column}' not found in table '{self.target.table}'")
        if len(out_df) == 0:
            raise ValueError("Cannot manipulate an empty table")

        result_dataset = _copy_dataset(candidate)
        result_df = result_dataset[self.target.table]

        initial_nulls = int(result_df[column].isna().sum())
        target_nulls = int(round(len(result_df) * ratio))
        number_to_change = abs(target_nulls - initial_nulls)
        original_null_ratio = float(ref_df[column].isna().mean())
        initial_output_null_ratio = float(result_df[column].isna().mean())

        if target_nulls > initial_nulls:
            # Select positions from the current candidate, not from the
            # reference. This makes the operation act on the actual output state.
            candidates = np.flatnonzero(result_df[column].notna().to_numpy())
            if number_to_change > len(candidates):
                raise ValueError("Not enough non-NULL candidate values to reach target")

            positions = rng.choice(candidates, size=number_to_change, replace=False)
            # object dtype makes NA assignment consistent across pandas dtypes.
            result_df[column] = result_df[column].astype("object")
            col_idx = result_df.columns.get_loc(column)
            result_df.iloc[positions, col_idx] = pd.NA
            action = "increased"

        elif target_nulls < initial_nulls:
            source_values = ref_df[column].dropna()
            if source_values.empty:
                raise ValueError(
                    "Reference column contains no valid values; empirical imputation is impossible"
                )

            candidates = np.flatnonzero(result_df[column].isna().to_numpy())
            if number_to_change > len(candidates):
                raise ValueError("Not enough NULL candidate positions to reach target")

            positions = rng.choice(candidates, size=number_to_change, replace=False)
            sampled_indices = rng.integers(0, len(source_values), size=number_to_change)
            replacements = source_values.iloc[sampled_indices].to_numpy()

            # object dtype supports categorical values and mixed nullable types.
            result_df[column] = result_df[column].astype("object")
            col_idx = result_df.columns.get_loc(column)
            result_df.iloc[positions, col_idx] = replacements
            action = "decreased"

        else:
            action = "unchanged"

        return ManipulationResult(
            dataset=result_dataset,
            manipulator=self.name,
            metadata={
                "table": self.target.table,
                "column": column,
                "reference_null_ratio": original_null_ratio,
                "initial_candidate_null_ratio": initial_output_null_ratio,
                "target_null_ratio": ratio,
                "output_null_ratio": float(result_df[column].isna().mean()),
                "action": action,
                "seed_controlled_by_caller": True,
            },
        )


# ---------------------------------------------------------------------------
# 2. Frequency-distribution manipulator
# ---------------------------------------------------------------------------


@dataclass
class FrequencyDistributionManipulator:
    target: FrequencyDistributionTarget

    @property
    def name(self) -> str:
        return "frequency_distribution"

    def constraints(self) -> tuple[ConstraintSpec, ...]:
        return (
            ConstraintSpec("row_count", "preserve", "Keep the number of rows unchanged.", 0.0),
            ConstraintSpec(
                "null_ratio", "preserve", "Keep the column NULL ratio unchanged.", 0.0,
                {"table": self.target.table, "column": self.target.column},
            ),
            ConstraintSpec(
                "value_domain", "preserve",
                "Keep the original non-NULL set of distinct values.", 0.0,
                {"table": self.target.table, "column": self.target.column},
            ),
            ConstraintSpec(
                "frequency_distribution", "target",
                "Reach the requested value-frequency profile.", None,
                {"table": self.target.table, "column": self.target.column,
                 "frequencies": self.target.frequencies},
            ),
        )

    def apply(
        self,
        reference: Dataset,
        candidate: Dataset,
        *,
        rng: np.random.Generator,
    ) -> ManipulationResult:
        """Set a column's non-NULL value frequencies by empirical reassignment.

        Semantics
        ---------
        - ``target.frequencies`` maps each allowed value to its desired
          proportion among non-NULL rows and must sum to 1.
        - The target mapping must include every distinct non-NULL value in the
          reference column, with a positive proportion. This preserves the
          original value support and avoids inventing values or assuming a
          distribution family.
        - The candidate row count and NULL positions are preserved.
        - Integer target counts are allocated with the largest-remainder method,
          so the requested proportions are met as closely as possible for the
          available number of non-NULL rows.
        - Values are randomly permuted across the candidate's non-NULL row
          positions to avoid introducing an artificial ordering.

        Reference and candidate rows must be positionally aligned. The
        reference is used only to validate the permitted value domain; the
        candidate is the dataset being transformed.
        """
        table = self.target.table
        column = self.target.column
        ref_df = _get_table(reference, table, "reference")
        candidate_df = _get_table(candidate, table, "candidate")
        _validate_aligned_tables(ref_df, candidate_df, table)

        if column not in ref_df.columns or column not in candidate_df.columns:
            raise KeyError(f"Column '{column}' not found in table '{table}'")
        if not isinstance(self.target.frequencies, Mapping) or not self.target.frequencies:
            raise ValueError("Target frequencies must be a non-empty mapping")

        values = list(self.target.frequencies.keys())
        proportions: list[float] = []
        for value, proportion in self.target.frequencies.items():
            if not pd.api.types.is_scalar(value):
                raise TypeError("Target frequency keys must be scalar values")
            null_test = pd.isna(value)
            if isinstance(null_test, (bool, np.bool_)) and bool(null_test):
                raise ValueError("NULL/NaN cannot be used as a target frequency value")
            if (
                isinstance(proportion, (bool, np.bool_))
                or not isinstance(proportion, (int, float, np.integer, np.floating))
                or not np.isfinite(proportion)
                or proportion < 0
                or proportion > 1
            ):
                raise ValueError(
                    f"Invalid frequency proportion for value {value!r}: {proportion!r}"
                )
            proportions.append(float(proportion))

        proportion_sum = float(sum(proportions))
        if not np.isclose(proportion_sum, 1.0, rtol=1e-9, atol=1e-12):
            raise ValueError(
                f"Target frequencies must sum to 1.0; got {proportion_sum:.12g}"
            )
        # Normalize tiny floating-point sum differences after validation.
        proportions_array = np.asarray(proportions, dtype=float) / proportion_sum

        reference_values = ref_df[column].dropna().astype(object)
        unavailable_values = [
            value for value in values
            if not bool(reference_values.eq(value).any())
        ]
        if unavailable_values:
            raise ValueError(
                "Target values must occur in the reference column. "
                f"Unavailable values: {unavailable_values!r}"
            )

        reference_domain = list(reference_values.unique())
        target_values_series = pd.Series(values, dtype="object")
        omitted_values = [
            value for value in reference_domain
            if not bool(target_values_series.eq(value).any())
        ]
        if omitted_values:
            raise ValueError(
                "Target frequencies must cover the complete non-NULL reference "
                f"value domain. Missing values: {omitted_values!r}"
            )
        if any(proportion <= 0 for proportion in proportions_array):
            raise ValueError(
                "All target proportions must be positive to preserve the value domain"
            )

        result_dataset = _copy_dataset(candidate)
        result_df = result_dataset[table]
        current_series = result_df[column]
        null_mask = current_series.isna().to_numpy()
        non_null_positions = np.flatnonzero(~null_mask)
        non_null_count = len(non_null_positions)
        if non_null_count == 0:
            raise ValueError(
                "Candidate column contains no non-NULL values; "
                "cannot impose a non-NULL frequency distribution while preserving NULL positions"
            )

        # Largest-remainder allocation gives integer counts summing exactly to N.
        raw_counts = proportions_array * non_null_count
        target_counts = np.floor(raw_counts).astype(int)
        remaining = int(non_null_count - target_counts.sum())
        if remaining:
            remainders = raw_counts - target_counts
            remainder_order = np.argsort(-remainders, kind="stable")
            target_counts[remainder_order[:remaining]] += 1
        if np.any(target_counts == 0):
            raise ValueError(
                "The candidate has too few non-NULL rows to retain every value "
                "in the reference domain at the requested frequency profile"
            )

        reassigned_values = np.empty(non_null_count, dtype=object)
        cursor = 0
        for value, count in zip(values, target_counts):
            next_cursor = cursor + int(count)
            reassigned_values[cursor:next_cursor] = value
            cursor = next_cursor

        # Randomize placement while retaining the exact allocated counts.
        rng.shuffle(reassigned_values)

        # Assign positionally. Fall back to object dtype for categorical or
        # extension dtypes that cannot represent all requested values.
        updated_series = result_df[column].copy(deep=True)
        try:
            updated_series.iloc[non_null_positions] = reassigned_values
        except (TypeError, ValueError):
            updated_series = updated_series.astype("object")
            updated_series.iloc[non_null_positions] = reassigned_values
        result_df[column] = updated_series

        output_counts = result_df[column].value_counts(dropna=True, sort=False)
        output_frequencies = {
            value: float(count / non_null_count)
            for value, count in output_counts.items()
        }
        realized_counts = {
            value: int(output_counts.get(value, 0))
            for value in values
        }
        actual_target_counts = {
            value: int(count)
            for value, count in zip(values, target_counts)
        }

        return ManipulationResult(
            dataset=result_dataset,
            manipulator=self.name,
            metadata={
                "table": table,
                "column": column,
                "operation": "set_non_null_frequency_distribution",
                "row_count": len(result_df),
                "null_count": int(null_mask.sum()),
                "null_ratio_preserved": bool(
                    result_df[column].isna().to_numpy().sum() == null_mask.sum()
                ),
                "value_domain_preserved": bool(
                    len(output_counts) == len(reference_domain)
                    and all(value in output_counts.index for value in reference_domain)
                ),
                "target_frequencies": dict(zip(values, proportions_array.tolist())),
                "target_counts": actual_target_counts,
                "output_frequencies": output_frequencies,
                "output_counts": realized_counts,
                "non_null_count": non_null_count,
                "largest_remainder_rounding": True,
                "seed_controlled_by_caller": True,
            },
        )


# ---------------------------------------------------------------------------
# 3. Dependency manipulator
# ---------------------------------------------------------------------------


@dataclass
class DependencyManipulator:
    target: DependencyTarget

    @property
    def name(self) -> str:
        return "dependency"

    def constraints(self) -> tuple[ConstraintSpec, ...]:
        return (
            ConstraintSpec(
                "marginal_distributions", "preserve",
                "Preserve the marginal distribution of each selected column.", None,
                {"table": self.target.table, "columns": self.target.columns},
            ),
            ConstraintSpec(
                "null_masks", "preserve",
                "Preserve the NULL positions/patterns of selected columns unless explicitly relaxed.",
                0.0, {"table": self.target.table, "columns": self.target.columns},
            ),
            ConstraintSpec(
                "joint_dependency", "target",
                "Reach the requested multivariate association specification.", None,
                {"table": self.target.table, "columns": self.target.columns,
                 "association": self.target.association_specification},
            ),
        )

    def apply(
        self,
        reference: Dataset,
        candidate: Dataset,
        *,
        rng: np.random.Generator,
    ) -> ManipulationResult:
        """Manipulate rank dependence between exactly two numeric columns.

        Supported specification::

            {"method": "spearman", "operation": "shuffle"}
            {"method": "spearman", "operation": "align"}
            {"method": "spearman", "operation": "anti_align"}

        ``shuffle`` randomly permutes the second column among rows where both
        columns are non-NULL. The expected Spearman correlation over all such
        random permutations is zero, but one finite random shuffle is not
        guaranteed to produce exactly zero.

        ``align`` pairs the sorted values in ascending order, while
        ``anti_align`` pairs ascending values in the first column with descending
        values in the second. These produce maximally monotone pairings given
        the observed values (ties can prevent correlations of exactly +/-1).

        Both columns' empirical marginal distributions and their NULL positions
        are preserved exactly. Only the pairing in complete-case rows changes.
        The operation is applied to the candidate dataset, not the reference.
        """
        table = self.target.table
        columns = self.target.columns
        if len(columns) != 2 or columns[0] == columns[1]:
            raise ValueError(
                "DependencyManipulator version 1 requires exactly two distinct columns"
            )

        specification = self.target.association_specification
        if not isinstance(specification, Mapping):
            raise TypeError("association_specification must be a mapping")
        method = str(specification.get("method", "spearman")).lower()
        operation = str(specification.get("operation", "")).lower()
        if method != "spearman":
            raise ValueError(
                "DependencyManipulator version 1 supports only method='spearman'"
            )
        supported_operations = {"shuffle", "align", "anti_align"}
        if operation not in supported_operations:
            raise ValueError(
                "Unsupported dependency operation. Choose one of: "
                "'shuffle', 'align', 'anti_align'."
            )
        unsupported_keys = set(specification) - {"method", "operation"}
        if unsupported_keys:
            raise ValueError(
                f"Unsupported association specification keys: {sorted(unsupported_keys)!r}"
            )

        ref_df = _get_table(reference, table, "reference")
        candidate_df = _get_table(candidate, table, "candidate")
        _validate_aligned_tables(ref_df, candidate_df, table)
        for column in columns:
            if column not in ref_df.columns or column not in candidate_df.columns:
                raise KeyError(f"Column '{column}' not found in table '{table}'")
            dtype = candidate_df[column].dtype
            if (
                not pd.api.types.is_numeric_dtype(dtype)
                or pd.api.types.is_bool_dtype(dtype)
                or pd.api.types.is_complex_dtype(dtype)
            ):
                raise TypeError(
                    f"Dependency manipulation requires real numeric columns; "
                    f"'{column}' has dtype {dtype}"
                )

        result_dataset = _copy_dataset(candidate)
        result_df = result_dataset[table]
        first_column, second_column = columns
        first = result_df[first_column]
        second = result_df[second_column]

        first_null_mask = first.isna().to_numpy()
        second_null_mask = second.isna().to_numpy()
        complete_mask = ~(first_null_mask | second_null_mask)
        complete_positions = np.flatnonzero(complete_mask)
        if len(complete_positions) < 2:
            raise ValueError(
                "At least two rows with non-NULL values in both columns are required"
            )

        x_values = first.iloc[complete_positions].to_numpy()
        y_values = second.iloc[complete_positions].to_numpy()
        before_correlation = float(
            pd.Series(x_values).corr(pd.Series(y_values), method="spearman")
        )

        if operation == "shuffle":
            new_y_values = rng.permutation(y_values)
        else:
            # Stable sorting makes tie handling reproducible.
            x_order = np.argsort(x_values, kind="stable")
            sorted_y = np.sort(y_values, kind="stable")
            if operation == "anti_align":
                sorted_y = sorted_y[::-1]
            new_y_values = np.empty_like(y_values)
            new_y_values[x_order] = sorted_y

        updated_series = result_df[second_column].copy(deep=True)
        try:
            updated_series.iloc[complete_positions] = new_y_values
        except (TypeError, ValueError):
            updated_series = updated_series.astype("object")
            updated_series.iloc[complete_positions] = new_y_values
        result_df[second_column] = updated_series

        # Build fresh Series to avoid index alignment surprises when the
        # input DataFrame has duplicate or non-consecutive index labels.
        after_x = result_df[first_column].iloc[complete_positions].to_numpy()
        after_y = result_df[second_column].iloc[complete_positions].to_numpy()
        after_correlation = float(
            pd.Series(after_x).corr(pd.Series(after_y), method="spearman")
        )

        # Compare sorted non-NULL observations to verify exact marginal retention.
        before_second_sorted = np.sort(y_values, kind="stable")
        after_second_values = result_df[second_column].iloc[complete_positions].to_numpy()
        after_second_sorted = np.sort(after_second_values, kind="stable")
        marginal_preserved = bool(
            np.array_equal(before_second_sorted, after_second_sorted)
        )
        null_mask_preserved = bool(
            np.array_equal(first_null_mask, result_df[first_column].isna().to_numpy())
            and np.array_equal(second_null_mask, result_df[second_column].isna().to_numpy())
        )

        return ManipulationResult(
            dataset=result_dataset,
            manipulator=self.name,
            metadata={
                "table": table,
                "columns": columns,
                "method": method,
                "operation": operation,
                "complete_case_rows": int(len(complete_positions)),
                "spearman_before": before_correlation,
                "spearman_after": after_correlation,
                "marginal_distribution_preserved": marginal_preserved,
                "null_masks_preserved": null_mask_preserved,
                "second_column_values_changed": int(
                    np.count_nonzero(~pd.isna(y_values) & (y_values != new_y_values))
                ),
                "note": (
                    "the expected Spearman correlation over random permutations is zero; "
                    "this particular shuffle is not guaranteed to be exactly zero"
                    if operation == "shuffle"
                    else "alignment creates a monotone rank pairing; ties may prevent +/-1 correlation"
                ),
                "seed_controlled_by_caller": True,
            },
        )


# ---------------------------------------------------------------------------
# 4. Join-key manipulator
# ---------------------------------------------------------------------------


@dataclass
class JoinKeyManipulator:
    """Manipulate a conventional many-to-one FK -> PK relationship.

    Version-1 semantics
    -------------------
    - ``left_table[left_key]`` is the foreign-key side.
    - ``right_table[right_key]`` is the primary-key side and must be unique
      and non-NULL.
    - The right table is never modified.
    - Left-table row count and foreign-key NULL positions are preserved.
    - ``target_match_rate`` controls the fraction of non-NULL foreign-key rows
      that match a right-side primary key.
    - ``target_fanout`` optionally specifies a complete histogram over all
      right-side primary keys: ``{fanout: number_of_keys}``.
    - Non-matching foreign-key values are generated as unique synthetic keys.
      This deliberately violates referential integrity and is only permitted
      when ``preserve_referential_integrity`` is False.

    If only a match rate is supplied, matching rows are distributed as evenly
    as possible over all right-side keys. If only a fan-out profile is supplied,
    its implied match rate is used. If strict referential integrity is requested
    without either target, a 100% match rate is used.

    Both input tables must be positionally aligned between reference and
    candidate. The reference dataset is not modified; the candidate's left
    foreign-key column is the transformation target.
    """

    target: JoinKeyTarget

    @property
    def name(self) -> str:
        return "join_key"

    def constraints(self) -> tuple[ConstraintSpec, ...]:
        specs = [
            ConstraintSpec(
                "row_count", "preserve",
                "Keep the row count of both participating tables unchanged.", 0.0,
                {"tables": (self.target.left_table, self.target.right_table)},
            ),
            ConstraintSpec(
                "left_foreign_key_null_mask", "preserve",
                "Keep the candidate foreign-key NULL positions unchanged.", 0.0,
                {"table": self.target.left_table, "column": self.target.left_key},
            ),
            ConstraintSpec(
                "right_primary_key", "preserve",
                "Require a unique, non-NULL primary key and do not modify the right table.", 0.0,
                {"table": self.target.right_table, "column": self.target.right_key},
            ),
            ConstraintSpec(
                "join_match_rate", "target",
                "Reach the requested fraction of matching non-NULL foreign-key rows.", None,
                {"target_match_rate": self.target.target_match_rate},
            ),
        ]
        if self.target.target_fanout is not None:
            specs.append(
                ConstraintSpec(
                    "join_fanout", "target",
                    "Reach the requested fan-out histogram over all right-side keys.", 0.0,
                    {"target_fanout": self.target.target_fanout},
                )
            )
        if self.target.preserve_referential_integrity:
            specs.append(
                ConstraintSpec(
                    "referential_integrity", "preserve",
                    "Every non-NULL left foreign key must reference a right primary key.", 0.0,
                    {"left_table": self.target.left_table,
                     "right_table": self.target.right_table,
                     "left_key": self.target.left_key,
                     "right_key": self.target.right_key},
                )
            )
        return tuple(specs)

    def apply(
        self,
        reference: Dataset,
        candidate: Dataset,
        *,
        rng: np.random.Generator,
    ) -> ManipulationResult:
        left_table = self.target.left_table
        right_table = self.target.right_table
        left_key = self.target.left_key
        right_key = self.target.right_key

        if left_table == right_table:
            raise ValueError(
                "JoinKeyManipulator version 1 requires separate left and right tables"
            )
        if left_key == "" or right_key == "":
            raise ValueError("Join key column names must be non-empty")

        ref_left = _get_table(reference, left_table, "reference")
        ref_right = _get_table(reference, right_table, "reference")
        candidate_left = _get_table(candidate, left_table, "candidate")
        candidate_right = _get_table(candidate, right_table, "candidate")
        _validate_aligned_tables(ref_left, candidate_left, left_table)
        _validate_aligned_tables(ref_right, candidate_right, right_table)

        if left_key not in ref_left.columns or left_key not in candidate_left.columns:
            raise KeyError(f"Foreign-key column '{left_key}' not found in '{left_table}'")
        if right_key not in ref_right.columns or right_key not in candidate_right.columns:
            raise KeyError(f"Primary-key column '{right_key}' not found in '{right_table}'")

        right_key_series = candidate_right[right_key]
        if right_key_series.isna().any():
            raise ValueError(
                f"Right-side primary key '{right_table}.{right_key}' contains NULL values"
            )

        right_values = right_key_series.tolist()
        try:
            right_key_set = set(right_values)
        except TypeError as exc:
            raise TypeError("Join keys must contain hashable scalar values") from exc
        if len(right_key_set) != len(right_values):
            raise ValueError(
                f"Right-side key '{right_table}.{right_key}' must be unique"
            )
        if any(not pd.api.types.is_scalar(value) for value in right_values):
            raise TypeError("Join keys must contain scalar values")

        if (
            self.target.target_match_rate is None
            and self.target.target_fanout is None
            and not self.target.preserve_referential_integrity
        ):
            raise ValueError(
                "Specify target_match_rate, target_fanout, or set "
                "preserve_referential_integrity=True"
            )

        requested_rate = self.target.target_match_rate
        if requested_rate is not None:
            if (
                isinstance(requested_rate, (bool, np.bool_))
                or not isinstance(requested_rate, (int, float, np.integer, np.floating))
                or not np.isfinite(requested_rate)
                or not 0.0 <= float(requested_rate) <= 1.0
            ):
                raise ValueError("target_match_rate must be a finite number between 0 and 1")
            requested_rate = float(requested_rate)

        non_null_mask = candidate_left[left_key].notna().to_numpy()
        non_null_positions = np.flatnonzero(non_null_mask)
        non_null_count = len(non_null_positions)
        if non_null_count == 0 and self.target.target_fanout is not None:
            # A fan-out profile with positive fan-out cannot be realized without
            # any non-NULL FK rows. A zero-only profile is possible.
            pass

        fanout_profile = self.target.target_fanout
        if fanout_profile is not None:
            if not isinstance(fanout_profile, Mapping):
                raise TypeError("target_fanout must be a mapping {fanout: number_of_keys}")
            normalized_profile: dict[int, int] = {}
            for fanout, number_of_keys in fanout_profile.items():
                if (
                    isinstance(fanout, (bool, np.bool_))
                    or not isinstance(fanout, (int, np.integer))
                    or int(fanout) < 0
                ):
                    raise ValueError("Fan-out values must be non-negative integers")
                if (
                    isinstance(number_of_keys, (bool, np.bool_))
                    or not isinstance(number_of_keys, (int, np.integer))
                    or int(number_of_keys) <= 0
                ):
                    raise ValueError(
                        "Each fan-out bucket must contain a positive integer number of keys"
                    )
                normalized_profile[int(fanout)] = int(number_of_keys)

            if sum(normalized_profile.values()) != len(right_values):
                raise ValueError(
                    "target_fanout must describe every right-side primary key exactly once: "
                    f"expected {len(right_values)} keys, got {sum(normalized_profile.values())}"
                )
            matched_count = sum(
                fanout * number_of_keys
                for fanout, number_of_keys in normalized_profile.items()
            )
            if matched_count > non_null_count:
                raise ValueError(
                    "The target fan-out profile requires more matching rows than there "
                    "are non-NULL foreign-key rows"
                )
            if requested_rate is not None:
                expected_matches = int(round(requested_rate * non_null_count))
                if matched_count != expected_matches:
                    raise ValueError(
                        "target_match_rate conflicts with target_fanout: "
                        f"rate implies {expected_matches} matches, fan-out implies {matched_count}"
                    )
        else:
            effective_rate = requested_rate
            if effective_rate is None:
                effective_rate = 1.0  # strict referential integrity default
            matched_count = int(round(effective_rate * non_null_count))
            normalized_profile = None

        if self.target.preserve_referential_integrity and matched_count != non_null_count:
            raise ValueError(
                "preserve_referential_integrity=True requires every non-NULL FK row "
                "to match; the requested match rate/fan-out is below 100%"
            )

        if matched_count > 0 and not right_values:
            raise ValueError("Cannot create matching foreign keys: right-side key table is empty")

        # Build the exact list of right-side key assignments.
        if normalized_profile is not None:
            shuffled_key_indices = rng.permutation(len(right_values))
            assigned_matches: list[Any] = []
            cursor = 0
            for fanout, number_of_keys in sorted(normalized_profile.items()):
                selected_indices = shuffled_key_indices[cursor:cursor + number_of_keys]
                cursor += number_of_keys
                for key_index in selected_indices:
                    assigned_matches.extend([right_values[int(key_index)]] * fanout)
        else:
            assigned_matches = []
            if right_values:
                base_fanout, remainder = divmod(matched_count, len(right_values))
                key_order = rng.permutation(len(right_values))
                extra_keys = set(int(index) for index in key_order[:remainder])
                for key_index, key_value in enumerate(right_values):
                    fanout = base_fanout + (1 if key_index in extra_keys else 0)
                    assigned_matches.extend([key_value] * fanout)
            elif matched_count:
                raise ValueError("Positive match count requested but no right-side keys exist")

        if len(assigned_matches) != matched_count:
            raise RuntimeError("Internal error: generated match assignments have wrong length")
        if assigned_matches:
            assigned_matches_array = np.asarray(assigned_matches, dtype=object)
            rng.shuffle(assigned_matches_array)
        else:
            assigned_matches_array = np.asarray([], dtype=object)

        # Select rows to become matched. Remaining non-NULL rows receive fresh,
        # unique, non-matching identifiers. Existing NULL row positions do not move.
        matched_positions = (
            rng.choice(non_null_positions, size=matched_count, replace=False)
            if matched_count
            else np.asarray([], dtype=int)
        )
        matched_position_set = set(int(position) for position in matched_positions)
        unmatched_positions = np.asarray(
            [position for position in non_null_positions
             if int(position) not in matched_position_set],
            dtype=int,
        )
        unmatched_values = _make_unmatched_join_keys(
            right_values=right_values,
            existing_left_values=candidate_left[left_key].dropna().tolist(),
            count=len(unmatched_positions),
        )

        result_dataset = _copy_dataset(candidate)
        result_left = result_dataset[left_table]
        original_dtype = result_left[left_key].dtype
        updated_values = result_left[left_key].astype("object")
        if len(matched_positions):
            updated_values.iloc[matched_positions] = assigned_matches_array
        if len(unmatched_positions):
            updated_values.iloc[unmatched_positions] = unmatched_values

        # Restore the original dtype when all assigned values are representable.
        try:
            updated_values = updated_values.astype(original_dtype)
        except (TypeError, ValueError, OverflowError):
            pass
        result_left[left_key] = updated_values

        output_left_values = result_left[left_key]
        output_non_null = output_left_values.notna()
        output_matches = output_left_values.isin(right_key_set) & output_non_null
        output_match_count = int(output_matches.sum())
        output_match_rate = (
            float(output_match_count / non_null_count)
            if non_null_count else float("nan")
        )

        # Reconstruct the histogram over every right-side key, including keys
        # with zero referencing rows.
        output_fanout_counts: dict[int, int] = {}
        for right_value in right_values:
            fanout = int((output_left_values == right_value).sum())
            output_fanout_counts[fanout] = output_fanout_counts.get(fanout, 0) + 1

        null_mask_preserved = bool(
            np.array_equal(non_null_mask, result_left[left_key].notna().to_numpy())
        )
        right_unchanged = result_dataset[right_table].equals(candidate_right)

        return ManipulationResult(
            dataset=result_dataset,
            manipulator=self.name,
            metadata={
                "left_table": left_table,
                "right_table": right_table,
                "left_key": left_key,
                "right_key": right_key,
                "initial_match_rate": (
                    float(candidate_left[left_key].isin(right_key_set).sum() / non_null_count)
                    if non_null_count else float("nan")
                ),
                "target_match_rate": requested_rate,
                "output_match_rate": output_match_rate,
                "matched_foreign_key_rows": output_match_count,
                "non_null_foreign_key_rows": non_null_count,
                "target_fanout": dict(self.target.target_fanout)
                if self.target.target_fanout is not None else None,
                "output_fanout": output_fanout_counts,
                "null_positions_preserved": null_mask_preserved,
                "right_table_unchanged": right_unchanged,
                "referential_integrity_preserved": bool(
                    output_match_count == non_null_count
                ),
                "synthetic_unmatched_keys_created": int(len(unmatched_positions)),
                "seed_controlled_by_caller": True,
            },
        )


# ---------------------------------------------------------------------------
# 5. Group-size manipulator
# ---------------------------------------------------------------------------


@dataclass
class GroupSizeManipulator:
    """Reassign existing group identifiers to realize a group-size histogram.

    Version-1 semantics
    -------------------
    - ``target_size_profile`` maps ``group_size`` to ``number_of_groups``.
    - The target profile must account for every observed non-NULL group key
      exactly once and every non-NULL row exactly once.
    - Total row count, non-NULL group-key domain, group cardinality, and the
      candidate's NULL positions are preserved.
    - NULL group-key rows remain NULL and are excluded from the target profile.
    - Other columns are left unchanged; only the group-column assignments move.

    The reference and candidate tables must be positionally aligned. The
    candidate's group key domain must equal the reference domain.
    """

    target: GroupSizeTarget

    @property
    def name(self) -> str:
        return "group_size"

    def constraints(self) -> tuple[ConstraintSpec, ...]:
        return (
            ConstraintSpec(
                "row_count", "preserve", "Keep the total number of rows unchanged.", 0.0,
                {"table": self.target.table},
            ),
            ConstraintSpec(
                "group_cardinality", "preserve",
                "Keep the number of distinct non-NULL group identifiers unchanged.", 0.0,
                {"table": self.target.table, "group_column": self.target.group_column},
            ),
            ConstraintSpec(
                "group_key_domain", "preserve",
                "Keep the original set of non-NULL group identifiers.", 0.0,
                {"table": self.target.table, "group_column": self.target.group_column},
            ),
            ConstraintSpec(
                "group_null_mask", "preserve",
                "Keep the candidate group-column NULL positions unchanged.", 0.0,
                {"table": self.target.table, "group_column": self.target.group_column},
            ),
            ConstraintSpec(
                "group_size_distribution", "target",
                "Reach the requested exact histogram of non-NULL group sizes.", 0.0,
                {"table": self.target.table,
                 "group_column": self.target.group_column,
                 "target_size_profile": self.target.target_size_profile},
            ),
        )

    def apply(
        self,
        reference: Dataset,
        candidate: Dataset,
        *,
        rng: np.random.Generator,
    ) -> ManipulationResult:
        table = self.target.table
        column = self.target.group_column
        ref_df = _get_table(reference, table, "reference")
        candidate_df = _get_table(candidate, table, "candidate")
        _validate_aligned_tables(ref_df, candidate_df, table)

        if column not in ref_df.columns or column not in candidate_df.columns:
            raise KeyError(f"Group column '{column}' not found in table '{table}'")
        profile = self.target.target_size_profile
        if not isinstance(profile, Mapping) or not profile:
            raise ValueError("target_size_profile must be a non-empty mapping")

        normalized_profile: dict[int, int] = {}
        for group_size, number_of_groups in profile.items():
            if (
                isinstance(group_size, (bool, np.bool_))
                or not isinstance(group_size, (int, np.integer))
                or int(group_size) <= 0
            ):
                raise ValueError("Group sizes must be positive integers")
            if (
                isinstance(number_of_groups, (bool, np.bool_))
                or not isinstance(number_of_groups, (int, np.integer))
                or int(number_of_groups) <= 0
            ):
                raise ValueError(
                    "Each group-size bucket must contain a positive integer number of groups"
                )
            normalized_profile[int(group_size)] = int(number_of_groups)

        ref_non_null_values = ref_df[column].dropna()
        candidate_series = candidate_df[column]
        candidate_non_null_values = candidate_series.dropna()
        try:
            reference_domain = list(pd.unique(ref_non_null_values))
            candidate_domain = list(pd.unique(candidate_non_null_values))
            reference_domain_set = set(reference_domain)
            candidate_domain_set = set(candidate_domain)
        except TypeError as exc:
            raise TypeError("Group identifiers must be hashable scalar values") from exc

        if any(not pd.api.types.is_scalar(value) for value in reference_domain):
            raise TypeError("Group identifiers must be scalar values")
        if reference_domain_set != candidate_domain_set:
            raise ValueError(
                "Candidate and reference must have the same non-NULL group-key domain"
            )

        non_null_count = int(candidate_series.notna().sum())
        group_count = len(candidate_domain)
        requested_group_count = sum(normalized_profile.values())
        requested_row_count = sum(
            size * number_of_groups
            for size, number_of_groups in normalized_profile.items()
        )
        if requested_group_count != group_count:
            raise ValueError(
                "target_size_profile must describe every existing non-NULL group exactly once: "
                f"expected {group_count} groups, got {requested_group_count}"
            )
        if requested_row_count != non_null_count:
            raise ValueError(
                "target_size_profile must account for every non-NULL row: "
                f"expected {non_null_count} rows, got {requested_row_count}"
            )
        if group_count == 0:
            raise ValueError(
                "Cannot manipulate group sizes when the column has no non-NULL groups"
            )

        # Assign target sizes to the existing group identifiers in random order.
        key_order = rng.permutation(group_count)
        group_size_by_key: dict[int, int] = {}
        cursor = 0
        for group_size, number_of_groups in sorted(normalized_profile.items()):
            selected = key_order[cursor:cursor + number_of_groups]
            cursor += number_of_groups
            for key_index in selected:
                group_size_by_key[int(key_index)] = group_size

        assigned_values: list[Any] = []
        for key_index, group_value in enumerate(candidate_domain):
            assigned_values.extend(
                [group_value] * group_size_by_key[key_index]
            )
        if len(assigned_values) != non_null_count:
            raise RuntimeError("Internal error: generated group assignments have wrong length")

        assigned_array = np.asarray(assigned_values, dtype=object)
        rng.shuffle(assigned_array)
        non_null_positions = np.flatnonzero(candidate_series.notna().to_numpy())

        result_dataset = _copy_dataset(candidate)
        result_df = result_dataset[table]
        original_dtype = result_df[column].dtype
        updated_values = result_df[column].astype("object")
        updated_values.iloc[non_null_positions] = assigned_array
        try:
            updated_values = updated_values.astype(original_dtype)
        except (TypeError, ValueError, OverflowError):
            pass
        result_df[column] = updated_values

        output_group_sizes = result_df[column].value_counts(dropna=True)
        output_profile: dict[int, int] = {}
        for size in output_group_sizes.to_numpy(dtype=int):
            output_profile[int(size)] = output_profile.get(int(size), 0) + 1

        output_domain = set(pd.unique(result_df[column].dropna()))
        null_mask_preserved = bool(
            np.array_equal(
                candidate_series.isna().to_numpy(),
                result_df[column].isna().to_numpy(),
            )
        )

        return ManipulationResult(
            dataset=result_dataset,
            manipulator=self.name,
            metadata={
                "table": table,
                "group_column": column,
                "target_size_profile": normalized_profile,
                "output_size_profile": output_profile,
                "row_count_preserved": len(result_df) == len(candidate_df),
                "group_cardinality_before": group_count,
                "group_cardinality_after": int(result_df[column].nunique(dropna=True)),
                "group_key_domain_preserved": output_domain == reference_domain_set,
                "null_positions_preserved": null_mask_preserved,
                "null_group_rows_excluded_from_profile": int(candidate_series.isna().sum()),
                "seed_controlled_by_caller": True,
            },
        )


def _make_unmatched_join_keys(
    *,
    right_values: Sequence[Any],
    existing_left_values: Sequence[Any],
    count: int,
) -> list[Any]:
    """Create unique scalar keys that cannot match any right-side key.

    Version 1 intentionally supports homogeneous integer, floating-point, and
    string key domains. Unsupported key types raise a clear error rather than
    silently coercing identifiers into potentially ambiguous values.
    """
    if count <= 0:
        return []

    observed = list(right_values) if right_values else list(existing_left_values)
    if not observed:
        raise ValueError(
            "Cannot infer a type for synthetic unmatched keys because both key columns are empty"
        )
    try:
        used = set(right_values) | set(existing_left_values)
    except TypeError as exc:
        raise TypeError("Join keys must be hashable scalar values") from exc

    if all(
        isinstance(value, (int, np.integer))
        and not isinstance(value, (bool, np.bool_))
        for value in observed
    ):
        next_value = max(int(value) for value in observed) + 1
        generated: list[int] = []
        while len(generated) < count:
            if next_value not in used:
                generated.append(next_value)
                used.add(next_value)
            next_value += 1
        return generated

    if all(
        isinstance(value, (float, np.floating))
        and np.isfinite(value)
        for value in observed
    ):
        maximum = max(float(value) for value in observed)
        next_value = maximum + 1.0
        if not np.isfinite(next_value) or next_value == maximum:
            next_value = float(np.nextafter(maximum, np.inf))
        if not np.isfinite(next_value):
            minimum = min(float(value) for value in observed)
            next_value = float(np.nextafter(minimum, -np.inf))
        generated_float: list[float] = []
        while len(generated_float) < count:
            if not np.isfinite(next_value):
                raise ValueError("Unable to generate additional finite unmatched float keys")
            if next_value not in used:
                generated_float.append(next_value)
                used.add(next_value)
            next_value = float(np.nextafter(next_value, np.inf))
        return generated_float

    if all(isinstance(value, str) for value in observed):
        generated_strings: list[str] = []
        counter = 0
        while len(generated_strings) < count:
            candidate = f"__unmatched_fk_{counter}__"
            counter += 1
            if candidate not in used:
                generated_strings.append(candidate)
                used.add(candidate)
        return generated_strings

    raise TypeError(
        "Creating unmatched keys is currently supported only for homogeneous "
        "integer, floating-point, or string key domains."
    )


# ---------------------------------------------------------------------------
# Example construction (not executed automatically)
# ---------------------------------------------------------------------------


def example_null_ratio_manipulation(
    reference_df: pd.DataFrame,
    candidate_df: pd.DataFrame,
    *,
    column: str,
    target_ratio: float,
    seed: int = 43,
) -> ManipulationResult:
    """Small example showing how the common interface can be used."""

    manipulator = NullRatioManipulator(
        NullRatioTarget(table="main", column=column, ratio=target_ratio)
    )
    rng = np.random.default_rng(seed)
    return manipulator.apply(
        reference={"main": reference_df},
        candidate={"main": candidate_df},
        rng=rng,
    )
