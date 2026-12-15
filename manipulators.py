"""Prototype interfaces for trace-based dataset manipulators.

The module separates three concerns:

1. Manipulators: perform a targeted data transformation.
2. Constraint specifications: declare what should be preserved or achieved.
3. Validators: check those constraints after a transformation.

NullRatioManipulator, FrequencyDistributionManipulator, HistogramManipulator,
DependencyManipulator, JointDistributionManipulator, NullPatternManipulator,
JoinKeyManipulator, and GroupSizeManipulator contain first-version
transformations. The relational manipulators implement
deliberately narrow semantics that can be extended as research requirements
become clearer.

Assumptions
-----------
- A dataset is represented as a mapping of table names to pandas DataFrames.
- For row-position-based transformations, reference and candidate tables must
  have the same row count and row order. This module cannot establish row
  identity from row counts alone.
- The reference dataset is never modified.
"""

from __future__ import annotations

from collections import Counter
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
class HistogramTarget:
    table: str
    column: str
    # Strictly increasing bin boundaries. The first and last bins must contain
    # the observed minimum and maximum, respectively.
    bin_edges: tuple[float, ...]
    # Desired proportions of non-NULL rows per bin; they must sum to 1.0.
    # Exact proportions may not be achievable when duplicate values are kept
    # together, so strict=False reports the closest order-preserving profile.
    bin_proportions: tuple[float, ...]
    strict: bool = False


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
class JointDistributionTarget:
    table: str
    columns: tuple[str, ...]
    # Version 1 independently permutes each selected column's non-NULL values
    # among that column's existing non-NULL row positions. This preserves each
    # column's exact marginal distribution and NULL mask while disrupting the
    # observed row-wise joint distribution.
    operation: Literal["independent_shuffle"] = "independent_shuffle"


@dataclass(frozen=True)
class NullPatternTarget:
    table: str
    columns: tuple[str, ...]
    # Exact histogram of row-wise NULL patterns. Each key is a tuple of bools
    # in column order: True means NULL, False means non-NULL. Counts must sum
    # to the table row count and imply the existing per-column NULL counts.
    target_pattern_counts: Mapping[tuple[bool, ...], int]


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
# 3. Histogram manipulator
# ---------------------------------------------------------------------------


def _largest_remainder_counts(total: int, proportions: Sequence[float]) -> np.ndarray:
    """Convert proportions into integer counts summing exactly to ``total``."""

    raw_counts = np.asarray(proportions, dtype=float) * int(total)
    counts = np.floor(raw_counts).astype(int)
    remaining = int(total - counts.sum())
    if remaining:
        order = np.argsort(-(raw_counts - counts), kind="stable")
        counts[order[:remaining]] += 1
    return counts


def _best_contiguous_weighted_partition(
    weights: Sequence[int],
    target_counts: Sequence[int],
) -> list[int]:
    """Partition ordered value groups into contiguous bins near target counts.

    Each distinct input value is treated as an indivisible group weighted by
    its row frequency. Dynamic programming minimizes squared cumulative-count
    error while preserving the order of distinct values. The first and last
    bins are required to receive at least one group so the observed extrema
    remain in the outer bins.
    """

    weights_array = np.asarray(weights, dtype=np.int64)
    targets_array = np.asarray(target_counts, dtype=np.int64)
    distinct_count = len(weights_array)
    bin_count = len(targets_array)

    if bin_count == 1:
        return [0, distinct_count]
    if distinct_count < 2:
        raise ValueError("At least two distinct values are needed for a non-trivial histogram change")

    prefix = np.concatenate(([0], np.cumsum(weights_array)))
    previous_cost = np.full(distinct_count + 1, np.inf, dtype=float)
    previous_cost[0] = 0.0
    back_pointers: list[np.ndarray] = []

    cumulative_targets = np.cumsum(targets_array)[:-1]
    for boundary_number, cumulative_target in enumerate(cumulative_targets, start=1):
        current_cost = np.full(distinct_count + 1, np.inf, dtype=float)
        back_pointer = np.zeros(distinct_count + 1, dtype=int)

        best_cost = np.inf
        best_index = 0
        for cut in range(distinct_count + 1):
            if previous_cost[cut] < best_cost:
                best_cost = previous_cost[cut]
                best_index = cut
            current_cost[cut] = (
                best_cost + float(prefix[cut] - cumulative_target) ** 2
            )
            back_pointer[cut] = best_index

        # Keep the minimum in the first bin and the maximum in the last bin.
        if boundary_number == 1:
            current_cost[0] = np.inf
        if boundary_number == bin_count - 1:
            current_cost[distinct_count] = np.inf
        if not np.isfinite(current_cost).any():
            raise ValueError("Unable to partition distinct values across the requested bins")

        back_pointers.append(back_pointer)
        previous_cost = current_cost

    final_cut = int(np.argmin(previous_cost))
    cuts = [0] * (bin_count + 1)
    cuts[-1] = distinct_count
    for boundary_index in range(bin_count - 2, -1, -1):
        cuts[boundary_index + 1] = final_cut
        final_cut = int(back_pointers[boundary_index][final_cut])
    cuts[0] = 0
    return cuts


def _spaced_integer_values(low: int, high: int, count: int) -> list[int]:
    """Return ``count`` ordered, distinct integers inside an inclusive range."""

    if count == 0:
        return []
    if high - low + 1 < count:
        raise ValueError(
            "A target histogram bin does not contain enough representable integer "
            "values to preserve the original cardinality"
        )
    if count == 1:
        return [int(low)]
    offsets = np.floor(np.linspace(0, high - low, count)).astype(np.int64)
    values = (offsets + int(low)).tolist()
    if len(set(values)) != count:
        raise ValueError("Unable to generate distinct integer values inside a target bin")
    return [int(value) for value in values]


def _values_for_histogram_bin(
    bin_index: int,
    bin_count: int,
    count: int,
    *,
    edges: np.ndarray,
    minimum: float,
    maximum: float,
    integer_values: bool,
) -> list[float] | list[int]:
    """Generate increasing distinct values in one target bin."""

    if count == 0:
        return []

    is_first = bin_index == 0
    is_last = bin_index == bin_count - 1

    if integer_values:
        min_int = int(minimum)
        max_int = int(maximum)
        if bin_count == 1:
            return _spaced_integer_values(min_int, max_int, count)
        if is_first:
            if count == 1:
                return [min_int]
            upper = int(np.ceil(edges[1])) - 1
            return [min_int] + _spaced_integer_values(min_int + 1, upper, count - 1)
        if is_last:
            if count == 1:
                return [max_int]
            lower = int(np.ceil(edges[-2]))
            return _spaced_integer_values(lower, max_int - 1, count - 1) + [max_int]
        lower = int(np.ceil(edges[bin_index]))
        upper = int(np.ceil(edges[bin_index + 1])) - 1
        return _spaced_integer_values(lower, upper, count)

    if bin_count == 1:
        if count == 1:
            return [float(minimum)]
        return np.linspace(minimum, maximum, count).tolist()
    if is_first:
        if count == 1:
            return [float(minimum)]
        interior = np.linspace(minimum, edges[1], count + 1)[1:-1]
        return [float(minimum)] + interior.tolist()
    if is_last:
        if count == 1:
            return [float(maximum)]
        interior = np.linspace(edges[-2], maximum, count + 1)[1:-1]
        return interior.tolist() + [float(maximum)]

    return np.linspace(
        edges[bin_index], edges[bin_index + 1], count + 2
    )[1:-1].tolist()


@dataclass
class HistogramManipulator:
    """Reshape a numeric column's histogram while retaining its value weights.

    Version-1 semantics
    -------------------
    - The column must contain finite, real numeric values and at least one
      non-NULL observation.
    - ``bin_edges`` define left-closed, right-open bins, with the final bin
      including its right edge (the same convention as ``numpy.histogram``).
    - ``bin_proportions`` specifies desired proportions among non-NULL rows.
    - Distinct input values are kept as indivisible, ordered groups: the
      multiplicity of each rank group and the number of distinct values are
      preserved exactly, although the numeric values themselves are remapped.
    - Distinct values are mapped monotonically into the requested bins. The
      observed minimum and maximum, NULL positions, and row count are preserved.
    - Because duplicate-value groups cannot be split, the requested histogram
      may only be approximated. Set ``strict=True`` to reject a non-exact fit.

    The operation is deterministic; ``rng`` is accepted for interface
    compatibility but is not needed for this rank-preserving transformation.
    """

    target: HistogramTarget

    @property
    def name(self) -> str:
        return "histogram"

    def constraints(self) -> tuple[ConstraintSpec, ...]:
        return (
            ConstraintSpec(
                "row_count", "preserve", "Keep the number of rows unchanged.", 0.0,
                {"table": self.target.table},
            ),
            ConstraintSpec(
                "null_mask", "preserve", "Keep the column NULL positions unchanged.", 0.0,
                {"table": self.target.table, "column": self.target.column},
            ),
            ConstraintSpec(
                "distinct_value_multiplicities", "preserve",
                "Keep the row-frequency weight of each ordered distinct-value group.", 0.0,
                {"table": self.target.table, "column": self.target.column},
            ),
            ConstraintSpec(
                "distinct_value_count", "preserve",
                "Keep the number of distinct non-NULL values unchanged.", 0.0,
                {"table": self.target.table, "column": self.target.column},
            ),
            ConstraintSpec(
                "value_range", "preserve", "Keep the observed minimum and maximum unchanged.", 0.0,
                {"table": self.target.table, "column": self.target.column},
            ),
            ConstraintSpec(
                "histogram", "target", "Approach the requested histogram proportions.", None,
                {
                    "table": self.target.table,
                    "column": self.target.column,
                    "bin_edges": self.target.bin_edges,
                    "bin_proportions": self.target.bin_proportions,
                    "strict": self.target.strict,
                },
            ),
        )

    def apply(
        self,
        reference: Dataset,
        candidate: Dataset,
        *,
        rng: np.random.Generator,
    ) -> ManipulationResult:
        del rng  # The rank-preserving mapping is deterministic.
        table = self.target.table
        column = self.target.column
        ref_df = _get_table(reference, table, "reference")
        candidate_df = _get_table(candidate, table, "candidate")
        _validate_aligned_tables(ref_df, candidate_df, table)

        if column not in ref_df.columns or column not in candidate_df.columns:
            raise KeyError(f"Column '{column}' not found in table '{table}'")

        series = candidate_df[column]
        dtype = series.dtype
        if (
            not pd.api.types.is_numeric_dtype(dtype)
            or pd.api.types.is_bool_dtype(dtype)
            or pd.api.types.is_complex_dtype(dtype)
        ):
            raise TypeError("HistogramManipulator requires a real numeric column")

        edges = np.asarray(self.target.bin_edges, dtype=float)
        proportions = np.asarray(self.target.bin_proportions, dtype=float)
        if edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all():
            raise ValueError("bin_edges must contain at least two finite numeric boundaries")
        if np.any(np.diff(edges) <= 0):
            raise ValueError("bin_edges must be strictly increasing")
        if proportions.ndim != 1 or len(proportions) != len(edges) - 1:
            raise ValueError("bin_proportions must contain one value per histogram bin")
        if (
            not np.isfinite(proportions).all()
            or np.any(proportions < 0)
            or not np.isclose(float(proportions.sum()), 1.0, rtol=1e-9, atol=1e-12)
        ):
            raise ValueError("bin_proportions must be finite, non-negative, and sum to 1.0")
        proportions = proportions / float(proportions.sum())

        null_mask = series.isna().to_numpy()
        non_null_positions = np.flatnonzero(~null_mask)
        if len(non_null_positions) == 0:
            raise ValueError("Cannot manipulate a histogram with no non-NULL observations")

        non_null_original = series.iloc[non_null_positions].to_numpy()
        try:
            numeric_values = np.asarray(non_null_original, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise TypeError("HistogramManipulator requires values convertible to float64") from exc
        if not np.isfinite(numeric_values).all():
            raise ValueError("HistogramManipulator does not support infinite values")

        is_integer = pd.api.types.is_integer_dtype(dtype)
        if is_integer:
            # Float bin boundaries cannot distinguish adjacent integers above
            # 2**53 reliably, so fail rather than silently alter large keys.
            if np.any(np.abs(numeric_values) > 2**53):
                raise ValueError("Integer values outside the exact float64 range are unsupported")
            numeric_values = np.asarray([int(value) for value in non_null_original], dtype=np.float64)

        minimum = float(np.min(numeric_values))
        maximum = float(np.max(numeric_values))
        if edges[0] > minimum or edges[-1] < maximum:
            raise ValueError("bin_edges must cover the observed minimum and maximum")
        if minimum != maximum and (
            not (edges[0] <= minimum < edges[1])
            or not (edges[-2] <= maximum <= edges[-1])
        ):
            raise ValueError(
                "The first bin must contain the observed minimum and the last bin "
                "must contain the observed maximum"
            )

        unique_values, inverse, weights = np.unique(
            numeric_values, return_inverse=True, return_counts=True
        )
        target_counts = _largest_remainder_counts(len(numeric_values), proportions)
        histogram_before = np.histogram(numeric_values, bins=edges)[0].astype(int)

        if len(unique_values) == 1:
            # A constant column has no movable support while preserving its
            # range and cardinality. It is returned unchanged and reported.
            mapped_non_null_values = numeric_values.copy()
            # A constant column has only one possible histogram bin.
        else:
            cuts = _best_contiguous_weighted_partition(weights, target_counts)
            achieved_group_counts = np.asarray(
                [int(np.sum(weights[cuts[i]:cuts[i + 1]])) for i in range(len(target_counts))],
                dtype=int,
            )
            if self.target.strict and not np.array_equal(achieved_group_counts, target_counts):
                raise ValueError(
                    "Exact target histogram is incompatible with preserving each distinct "
                    "value's frequency; use strict=False or choose a feasible target"
                )

            mapped_unique: list[float | int] = []
            for bin_index in range(len(target_counts)):
                start, stop = cuts[bin_index], cuts[bin_index + 1]
                mapped_unique.extend(
                    _values_for_histogram_bin(
                        bin_index,
                        len(target_counts),
                        stop - start,
                        edges=edges,
                        minimum=minimum,
                        maximum=maximum,
                        integer_values=is_integer,
                    )
                )

            if len(mapped_unique) != len(unique_values):
                raise RuntimeError("Internal error: histogram mapping changed distinct-value count")
            output_unique_values = np.asarray(mapped_unique, dtype=np.float64)
            if not np.all(np.diff(output_unique_values) > 0):
                raise ValueError(
                    "Target bins do not provide enough distinct numeric positions "
                    "to preserve the value cardinality"
                )
            mapped_non_null_values = output_unique_values[inverse]

        result_dataset = _copy_dataset(candidate)
        result_df = result_dataset[table]
        updated = result_df[column].astype("object")
        updated.iloc[non_null_positions] = mapped_non_null_values
        try:
            updated = updated.astype(dtype)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"The transformed values cannot be represented by the original dtype {dtype}"
            ) from exc
        result_df[column] = updated

        realized_values = result_df[column].iloc[non_null_positions].to_numpy(dtype=float)
        realized_unique = np.unique(realized_values)
        if len(realized_unique) != len(unique_values):
            raise ValueError("Casting to the original dtype would collapse distinct values")
        histogram_after = np.histogram(realized_values, bins=edges)[0].astype(int)
        if self.target.strict and not np.array_equal(histogram_after, target_counts):
            raise ValueError("Exact target histogram could not be reached")
        null_mask_preserved = np.array_equal(null_mask, result_df[column].isna().to_numpy())
        value_frequency_profile_preserved = np.array_equal(
            np.sort(weights),
            np.sort(pd.Series(realized_values).value_counts(sort=False).to_numpy(dtype=int)),
        )

        return ManipulationResult(
            dataset=result_dataset,
            manipulator=self.name,
            metadata={
                "table": table,
                "column": column,
                "bin_edges": edges.tolist(),
                "target_bin_proportions": proportions.tolist(),
                "target_bin_counts": target_counts.tolist(),
                "histogram_before": histogram_before.tolist(),
                "histogram_after": histogram_after.tolist(),
                "histogram_after_proportions": (
                    (histogram_after / len(realized_values)).tolist()
                    if len(realized_values) else []
                ),
                "strict_target": bool(self.target.strict),
                "exact_target_reached": bool(np.array_equal(histogram_after, target_counts)),
                "row_count_preserved": len(result_df) == len(candidate_df),
                "null_mask_preserved": bool(null_mask_preserved),
                "distinct_value_multiplicities_preserved": bool(value_frequency_profile_preserved),
                "distinct_count_before": int(len(unique_values)),
                "distinct_count_after": int(result_df[column].nunique(dropna=True)),
                "minimum_before": minimum,
                "minimum_after": float(np.min(realized_values)),
                "maximum_before": maximum,
                "maximum_after": float(np.max(realized_values)),
                "rank_order_preserved": True,
                "seed_controlled_by_caller": False,
            },
        )


# ---------------------------------------------------------------------------
# 4. Dependency manipulator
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
# 5. Joint-distribution manipulator
# ---------------------------------------------------------------------------


def _joint_value_key(value: Any) -> tuple[Any, ...]:
    """Return a hashable, type-aware key for a scalar value, including NULL.

    Type information avoids treating values such as ``1`` and ``True`` as the
    same category. NULL values from different pandas/NumPy dtypes are treated
    as the same missing-value marker.
    """

    if not pd.api.types.is_scalar(value):
        raise TypeError(
            "Joint-distribution manipulation requires scalar column values; "
            f"got {type(value).__name__}"
        )

    null_test = pd.isna(value)
    if isinstance(null_test, (bool, np.bool_)) and bool(null_test):
        return ("__NULL__",)

    try:
        hash(value)
    except TypeError as exc:
        raise TypeError(
            "Joint-distribution manipulation requires hashable column values; "
            f"got {type(value).__name__}"
        ) from exc

    value_type = type(value)
    return ("__VALUE__", value_type.__module__, value_type.__qualname__, value)


def _column_value_profile(series: pd.Series) -> Counter[tuple[Any, ...]]:
    """Count a column's exact empirical value support, including NULL."""

    return Counter(_joint_value_key(value) for value in series.array)


def _joint_value_profile(
    frame: pd.DataFrame,
    columns: Sequence[str],
) -> Counter[tuple[tuple[Any, ...], ...]]:
    """Count observed row-wise combinations, treating NULL as a value state."""

    return Counter(
        tuple(_joint_value_key(value) for value in row)
        for row in frame.loc[:, list(columns)].itertuples(index=False, name=None)
    )


def _profile_entropy_bits(
    profile: Counter[tuple[tuple[Any, ...], ...]],
) -> float:
    """Return plug-in entropy of an empirical categorical profile in bits."""

    total = sum(profile.values())
    if total == 0:
        return 0.0
    probabilities = np.fromiter(
        (count / total for count in profile.values()), dtype=float
    )
    return float(-np.sum(probabilities * np.log2(probabilities)))


@dataclass
class JointDistributionManipulator:
    """Disrupt row-wise dependencies across multiple columns.

    Version-1 semantics
    -------------------
    - At least two distinct columns from one table are required.
    - Each selected column is independently permuted across its own non-NULL
      row positions. A column's exact non-NULL values and NULL positions are
      therefore preserved.
    - Row count, selected-column marginal distributions, and selected-column
      NULL masks are preserved exactly.
    - The joint distribution is changed by re-pairing values across columns.
      The operation does not guarantee a particular mutual information,
      correlation, or number of distinct combinations; those are measured in
      the result metadata rather than treated as exact targets.
    - Unselected columns and all other tables are left unchanged.

    Reference and candidate tables must be positionally aligned. The reference
    is used for alignment/schema validation; the candidate is transformed.
    """

    target: JointDistributionTarget

    @property
    def name(self) -> str:
        return "joint_distribution"

    def constraints(self) -> tuple[ConstraintSpec, ...]:
        return (
            ConstraintSpec(
                "row_count",
                "preserve",
                "Keep the number of rows unchanged.",
                0.0,
                {"table": self.target.table},
            ),
            ConstraintSpec(
                "column_null_masks",
                "preserve",
                "Keep the NULL positions of every selected column unchanged.",
                0.0,
                {"table": self.target.table, "columns": self.target.columns},
            ),
            ConstraintSpec(
                "column_marginal_distributions",
                "preserve",
                "Preserve the exact empirical value distribution of every selected column.",
                0.0,
                {"table": self.target.table, "columns": self.target.columns},
            ),
            ConstraintSpec(
                "joint_distribution",
                "target",
                "Independently re-pair selected-column values across rows.",
                None,
                {
                    "table": self.target.table,
                    "columns": self.target.columns,
                    "operation": self.target.operation,
                },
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
        columns = self.target.columns

        if not isinstance(columns, tuple) or len(columns) < 2:
            raise ValueError(
                "JointDistributionManipulator requires a tuple of at least two columns"
            )
        if any(not isinstance(column, str) or not column for column in columns):
            raise ValueError("Selected column names must be non-empty strings")
        if len(set(columns)) != len(columns):
            raise ValueError("Selected columns must be distinct")
        if self.target.operation != "independent_shuffle":
            raise ValueError(
                "Unsupported joint-distribution operation. "
                "Version 1 supports only 'independent_shuffle'."
            )

        ref_df = _get_table(reference, table, "reference")
        candidate_df = _get_table(candidate, table, "candidate")
        _validate_aligned_tables(ref_df, candidate_df, table)

        missing_columns = [
            column
            for column in columns
            if column not in ref_df.columns or column not in candidate_df.columns
        ]
        if missing_columns:
            raise KeyError(
                f"Selected columns not found in table '{table}': {missing_columns!r}"
            )

        # Validate values and capture the candidate's initial empirical profiles.
        marginal_profiles_before = {
            column: _column_value_profile(candidate_df[column])
            for column in columns
        }
        joint_profile_before = _joint_value_profile(candidate_df, columns)
        joint_entropy_before = _profile_entropy_bits(joint_profile_before)
        null_masks_before = {
            column: candidate_df[column].isna().to_numpy(copy=True)
            for column in columns
        }

        result_dataset = _copy_dataset(candidate)
        result_df = result_dataset[table]
        shuffled_value_counts: dict[str, int] = {}

        for column in columns:
            current_series = result_df[column]
            non_null_positions = np.flatnonzero(current_series.notna().to_numpy())
            shuffled_value_counts[column] = int(len(non_null_positions))

            # A single non-NULL value cannot be re-paired with another row.
            if len(non_null_positions) < 2:
                continue

            original_dtype = current_series.dtype
            values = current_series.iloc[non_null_positions].to_numpy(copy=True)
            shuffled_values = rng.permutation(values)

            updated_series = current_series.copy(deep=True)
            try:
                updated_series.iloc[non_null_positions] = shuffled_values
            except (TypeError, ValueError):
                # Object dtype is a safe fallback for categorical and extension
                # dtypes if pandas rejects an otherwise valid permutation.
                updated_series = updated_series.astype("object")
                updated_series.iloc[non_null_positions] = shuffled_values

            # Keep the original dtype whenever pandas can represent the values.
            if updated_series.dtype != original_dtype:
                try:
                    updated_series = updated_series.astype(original_dtype)
                except (TypeError, ValueError, OverflowError):
                    pass
            result_df[column] = updated_series

        marginal_preserved = {
            column: (
                marginal_profiles_before[column]
                == _column_value_profile(result_df[column])
            )
            for column in columns
        }
        null_masks_preserved = {
            column: np.array_equal(
                null_masks_before[column],
                result_df[column].isna().to_numpy(),
            )
            for column in columns
        }

        joint_profile_after = _joint_value_profile(result_df, columns)
        joint_entropy_after = _profile_entropy_bits(joint_profile_after)
        before_rows = [
            tuple(_joint_value_key(value) for value in row)
            for row in candidate_df.loc[:, list(columns)].itertuples(
                index=False, name=None
            )
        ]
        after_rows = [
            tuple(_joint_value_key(value) for value in row)
            for row in result_df.loc[:, list(columns)].itertuples(
                index=False, name=None
            )
        ]
        changed_row_assignments = sum(
            before != after for before, after in zip(before_rows, after_rows)
        )

        return ManipulationResult(
            dataset=result_dataset,
            manipulator=self.name,
            metadata={
                "table": table,
                "columns": columns,
                "operation": self.target.operation,
                "row_count": len(result_df),
                "non_null_values_per_column": shuffled_value_counts,
                "null_masks_preserved": null_masks_preserved,
                "marginal_distributions_preserved": marginal_preserved,
                "joint_distinct_combinations_before": len(joint_profile_before),
                "joint_distinct_combinations_after": len(joint_profile_after),
                "joint_entropy_bits_before": joint_entropy_before,
                "joint_entropy_bits_after": joint_entropy_after,
                "joint_frequency_profile_changed": (
                    joint_profile_before != joint_profile_after
                ),
                "joint_row_assignments_changed": int(changed_row_assignments),
                "all_selected_marginals_preserved": all(marginal_preserved.values()),
                "all_selected_null_masks_preserved": all(
                    null_masks_preserved.values()
                ),
                "seed_controlled_by_caller": True,
            },
        )


# ---------------------------------------------------------------------------
# 6. NULL-pattern manipulator
# ---------------------------------------------------------------------------


@dataclass
class NullPatternManipulator:
    """Control row-wise NULL co-occurrence across multiple columns.

    Version-1 semantics
    -------------------
    - At least two distinct columns from one table are required.
    - ``target_pattern_counts`` is an exact histogram of NULL patterns, with
      ``True`` representing NULL and positions following ``target.columns``.
    - The target profile must preserve the current number of NULL values in
      each selected column; it changes their row-wise co-occurrence, not their
      individual NULL ratios.
    - Each selected column's non-NULL empirical value distribution is retained.
      Values from rows that become NULL are moved, in row order, into newly
      non-NULL positions. Values already in positions that remain non-NULL do
      not move.
    - Row count and all unselected data remain unchanged.
    """

    target: NullPatternTarget

    @property
    def name(self) -> str:
        return "null_pattern"

    def constraints(self) -> tuple[ConstraintSpec, ...]:
        return (
            ConstraintSpec(
                "row_count", "preserve", "Keep the number of rows unchanged.", 0.0,
                {"table": self.target.table},
            ),
            ConstraintSpec(
                "per_column_null_count", "preserve",
                "Keep the NULL count of each selected column unchanged.", 0.0,
                {"table": self.target.table, "columns": self.target.columns},
            ),
            ConstraintSpec(
                "per_column_non_null_distribution", "preserve",
                "Preserve each selected column's non-NULL value distribution.", 0.0,
                {"table": self.target.table, "columns": self.target.columns},
            ),
            ConstraintSpec(
                "null_pattern_distribution", "target",
                "Reach the requested exact histogram of row-wise NULL patterns.", 0.0,
                {
                    "table": self.target.table,
                    "columns": self.target.columns,
                    "target_pattern_counts": self.target.target_pattern_counts,
                },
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
        columns = self.target.columns
        if not isinstance(columns, tuple) or len(columns) < 2:
            raise ValueError("NullPatternManipulator requires a tuple of at least two columns")
        if any(not isinstance(column, str) or not column for column in columns):
            raise ValueError("Selected column names must be non-empty strings")
        if len(set(columns)) != len(columns):
            raise ValueError("Selected columns must be distinct")

        ref_df = _get_table(reference, table, "reference")
        candidate_df = _get_table(candidate, table, "candidate")
        _validate_aligned_tables(ref_df, candidate_df, table)
        missing_columns = [
            column for column in columns
            if column not in ref_df.columns or column not in candidate_df.columns
        ]
        if missing_columns:
            raise KeyError(f"Selected columns not found in table '{table}': {missing_columns!r}")
        if len(candidate_df) == 0:
            raise ValueError("Cannot manipulate NULL patterns in an empty table")

        profile = self.target.target_pattern_counts
        if not isinstance(profile, Mapping) or not profile:
            raise ValueError("target_pattern_counts must be a non-empty mapping")

        normalized_profile: dict[tuple[bool, ...], int] = {}
        for pattern, count in profile.items():
            if not isinstance(pattern, tuple) or len(pattern) != len(columns):
                raise ValueError(
                    "Each NULL pattern must be a tuple of bools matching the selected columns"
                )
            if any(not isinstance(value, (bool, np.bool_)) for value in pattern):
                raise TypeError("NULL pattern entries must be bool values (True means NULL)")
            if (
                isinstance(count, (bool, np.bool_))
                or not isinstance(count, (int, np.integer))
                or int(count) < 0
            ):
                raise ValueError("NULL pattern counts must be non-negative integers")
            normalized_profile[tuple(bool(value) for value in pattern)] = int(count)

        if sum(normalized_profile.values()) != len(candidate_df):
            raise ValueError(
                "target_pattern_counts must account for every table row: "
                f"expected {len(candidate_df)}, got {sum(normalized_profile.values())}"
            )
        normalized_profile = {
            pattern: count for pattern, count in normalized_profile.items() if count > 0
        }
        if not normalized_profile:
            raise ValueError("At least one NULL pattern must have a positive count")

        null_masks_before = {
            column: candidate_df[column].isna().to_numpy(copy=True)
            for column in columns
        }
        for column_index, column in enumerate(columns):
            requested_nulls = sum(
                count for pattern, count in normalized_profile.items()
                if pattern[column_index]
            )
            actual_nulls = int(null_masks_before[column].sum())
            if requested_nulls != actual_nulls:
                raise ValueError(
                    f"Target profile implies {requested_nulls} NULLs for '{column}', "
                    f"but the candidate currently has {actual_nulls}; per-column NULL "
                    "ratios must be preserved"
                )

        def pattern_key(row: Sequence[Any]) -> tuple[bool, ...]:
            return tuple(bool(value) for value in row)

        patterns_before = np.column_stack([null_masks_before[column] for column in columns])
        before_counts: Counter[tuple[bool, ...]] = Counter(
            pattern_key(row) for row in patterns_before
        )

        assigned_patterns = np.empty((len(candidate_df), len(columns)), dtype=bool)
        cursor = 0
        for pattern, count in normalized_profile.items():
            assigned_patterns[cursor:cursor + count, :] = np.asarray(pattern, dtype=bool)
            cursor += count
        rng.shuffle(assigned_patterns, axis=0)

        result_dataset = _copy_dataset(candidate)
        result_df = result_dataset[table]
        moved_values: dict[str, int] = {}
        marginal_profiles_before = {
            column: _column_value_profile(candidate_df[column])
            for column in columns
        }

        for column_index, column in enumerate(columns):
            current_series = candidate_df[column]
            current_null_mask = null_masks_before[column]
            target_null_mask = assigned_patterns[:, column_index]
            newly_null_positions = np.flatnonzero(~current_null_mask & target_null_mask)
            newly_non_null_positions = np.flatnonzero(current_null_mask & ~target_null_mask)
            if len(newly_null_positions) != len(newly_non_null_positions):
                raise RuntimeError(
                    "Internal error: target NULL pattern changed a column's NULL count"
                )

            updated_series = result_df[column].astype("object")
            if len(newly_null_positions):
                displaced_values = current_series.iloc[newly_null_positions].to_numpy(dtype=object)
                updated_series.iloc[newly_null_positions] = pd.NA
                # Stable positional transfer minimizes unrelated changes to
                # the non-NULL value ordering within this column.
                updated_series.iloc[newly_non_null_positions] = displaced_values
            try:
                updated_series = updated_series.astype(current_series.dtype)
            except (TypeError, ValueError, OverflowError):
                # Object is a safe fallback for mixed/extension values. The
                # selected column's values and missingness remain explicit.
                pass
            result_df[column] = updated_series
            moved_values[column] = int(len(newly_null_positions))

        output_patterns = np.column_stack(
            [result_df[column].isna().to_numpy() for column in columns]
        )
        after_counts: Counter[tuple[bool, ...]] = Counter(
            pattern_key(row) for row in output_patterns
        )
        null_masks_preserved_as_marginals = {
            column: int(result_df[column].isna().sum()) == int(null_masks_before[column].sum())
            for column in columns
        }
        marginal_profiles_preserved = {
            column: (
                marginal_profiles_before[column] == _column_value_profile(result_df[column])
            )
            for column in columns
        }

        def printable_profile(counts: Mapping[tuple[bool, ...], int]) -> dict[str, int]:
            return {
                "".join("1" if is_null else "0" for is_null in pattern): int(count)
                for pattern, count in sorted(counts.items())
            }

        row_null_patterns_changed = bool(np.any(patterns_before != output_patterns))
        pattern_profile_changed = before_counts != after_counts

        return ManipulationResult(
            dataset=result_dataset,
            manipulator=self.name,
            metadata={
                "table": table,
                "columns": columns,
                "pattern_encoding": "1 = NULL, 0 = non-NULL; bit order follows columns",
                "target_pattern_counts": printable_profile(normalized_profile),
                "pattern_counts_before": printable_profile(before_counts),
                "pattern_counts_after": printable_profile(after_counts),
                "per_column_null_counts_before": {
                    column: int(null_masks_before[column].sum()) for column in columns
                },
                "per_column_null_counts_after": {
                    column: int(result_df[column].isna().sum()) for column in columns
                },
                "moved_non_null_values_per_column": moved_values,
                "row_null_patterns_changed": row_null_patterns_changed,
                "null_pattern_profile_changed": pattern_profile_changed,
                "target_pattern_reached": after_counts == Counter(normalized_profile),
                "per_column_null_counts_preserved": null_masks_preserved_as_marginals,
                "per_column_value_distributions_preserved": marginal_profiles_preserved,
                "row_count_preserved": len(result_df) == len(candidate_df),
                "seed_controlled_by_caller": True,
            },
        )


# ---------------------------------------------------------------------------
# 7. Join-key manipulator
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
# 8. Group-size manipulator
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


def example_histogram_manipulation(
    reference_df: pd.DataFrame,
    candidate_df: pd.DataFrame,
    *,
    column: str,
    bin_edges: tuple[float, ...],
    bin_proportions: tuple[float, ...],
    strict: bool = False,
    seed: int = 43,
) -> ManipulationResult:
    """Demonstrate a rank-preserving histogram manipulation."""

    manipulator = HistogramManipulator(
        HistogramTarget(
            table="main",
            column=column,
            bin_edges=bin_edges,
            bin_proportions=bin_proportions,
            strict=strict,
        )
    )
    return manipulator.apply(
        reference={"main": reference_df},
        candidate={"main": candidate_df},
        rng=np.random.default_rng(seed),
    )


def example_null_pattern_manipulation(
    reference_df: pd.DataFrame,
    candidate_df: pd.DataFrame,
    *,
    columns: tuple[str, ...],
    target_pattern_counts: Mapping[tuple[bool, ...], int],
    seed: int = 43,
) -> ManipulationResult:
    """Demonstrate control over NULL co-occurrence across selected columns."""

    manipulator = NullPatternManipulator(
        NullPatternTarget(
            table="main",
            columns=columns,
            target_pattern_counts=target_pattern_counts,
        )
    )
    return manipulator.apply(
        reference={"main": reference_df},
        candidate={"main": candidate_df},
        rng=np.random.default_rng(seed),
    )


def example_joint_distribution_manipulation(
    reference_df: pd.DataFrame,
    candidate_df: pd.DataFrame,
    *,
    columns: tuple[str, ...],
    seed: int = 43,
) -> ManipulationResult:
    """Demonstrate marginal-preserving joint-distribution manipulation."""

    manipulator = JointDistributionManipulator(
        JointDistributionTarget(
            table="main",
            columns=columns,
        )
    )
    rng = np.random.default_rng(seed)
    return manipulator.apply(
        reference={"main": reference_df},
        candidate={"main": candidate_df},
        rng=rng,
    )
