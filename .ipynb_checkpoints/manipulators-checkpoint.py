import pandas as pd
import numpy as np
from pathlib import Path
from helper import (
    load_input_output,
    get_valid_values,
    generate_bounded_noise
)
from aggregate import (
    get_null_ratio,
    get_average,
    get_variance,
    get_correlation,
)
import shutil

def set_null_ratio(
    input_file,
    output_file,
    column,
    target_ratio,
    seed=43
):
    """
    Modifies the NULL ratio in an output CSV based exclusively
    on the original input dataset.

    The input file is the reference.
    The output file is the modification target.
    """

    input_path = Path(input_file)
    output_path = Path(output_file)

    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_file}")

    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output files must be different")

    if not 0 <= target_ratio <= 1:
        raise ValueError("Target ratio must be between 0 and 1")

    input_df, output_df, output_path = load_input_output(
        input_file, output_file, column
    )

    if column not in output_df.columns:
        raise KeyError(f"Column '{column}' not found in output")

    if len(input_df) != len(output_df):
        raise ValueError("Input and output must have the same number of rows")

    rng = np.random.default_rng(seed)

    # ------------------------------------------
    # DERIVE STATISTICS FROM INPUT ONLY
    # ------------------------------------------

    current_ratio = get_null_ratio(input_df, column)

    current_nulls = int(input_df[column].isna().sum())
    target_nulls = round(len(input_df) * target_ratio)

    col_idx = output_df.columns.get_loc(column)

    # ------------------------------------------
    # INCREASE NULL RATIO
    # ------------------------------------------

    if target_nulls > current_nulls:

        series = output_df[column]

        if pd.api.types.is_unsigned_integer_dtype(series.dtype):
            output_df[column] = series.astype("UInt64")

        elif pd.api.types.is_integer_dtype(series.dtype):
            output_df[column] = series.astype("Int64")

        elif pd.api.types.is_bool_dtype(series.dtype):
            output_df[column] = series.astype("boolean")

        # Candidate positions derived from INPUT
        candidates = np.flatnonzero(
            input_df[column].notna().to_numpy()
        )

        positions = rng.choice(
            candidates,
            size=target_nulls - current_nulls,
            replace=False
        )

        # Apply changes to OUTPUT
        output_df.iloc[positions, col_idx] = pd.NA

        action = "increased"

    # ------------------------------------------
    # DECREASE NULL RATIO
    # ------------------------------------------

    elif target_nulls < current_nulls:

        if (
            not pd.api.types.is_numeric_dtype(input_df[column])
            or pd.api.types.is_bool_dtype(input_df[column])
            or pd.api.types.is_complex_dtype(input_df[column])
        ):
            raise TypeError(
                "Decreasing NULL ratio requires a real numeric column"
            )

        # Determine range from INPUT
        source_values = input_df[column].dropna()

        if source_values.empty:
            raise ValueError("Input column contains no valid values")

        minimum = source_values.min()
        maximum = source_values.max()

        if not np.isfinite([minimum, maximum]).all():
            raise ValueError("Input column contains infinite values")

        # Candidate positions derived from INPUT
        candidates = np.flatnonzero(
            input_df[column].isna().to_numpy()
        )

        number_to_fill = current_nulls - target_nulls

        positions = rng.choice(
            candidates,
            size=number_to_fill,
            replace=False
        )

        # Generate values within original input range
        integral_values = np.all(
            np.equal(source_values.to_numpy() % 1, 0)
        )

        if integral_values:
            replacements = rng.integers(
                int(minimum),
                int(maximum),
                size=number_to_fill,
                endpoint=True
            )
        else:
            replacements = rng.uniform(
                float(minimum),
                float(maximum),
                size=number_to_fill
            )

        # Apply changes to OUTPUT
        output_df.iloc[positions, col_idx] = replacements

        action = "decreased"

    else:
        action = "unchanged"

    # Save modified output
    output_df.to_csv(output_path, index=False)

    return {
        "input_file": str(input_path),
        "output_file": str(output_path),
        "column": column,
        "original_null_ratio": current_ratio,
        "target_null_ratio": target_ratio,
        "output_null_ratio": get_null_ratio(output_df, column),
        "action": action
    }

def set_average(
    input_file,
    output_file,
    column,
    target_average,
    mean_tolerance=0.0,
    variance_tolerance=0.05,
    absolute_variance_tolerance=0.0,
    randomness=1.0,
    seed=43
):
    """
    Changes the average of a column.

    Reference statistics are derived from the input file.
    Modifications are applied to the output file.

    A constant shift changes the average, while bounded
    random perturbations introduce controlled variety.
    """

    if not np.isfinite(target_average):
        raise ValueError(
            "Target average must be finite"
        )

    if (
        mean_tolerance < 0
        or not np.isfinite(mean_tolerance)
    ):
        raise ValueError(
            "Mean tolerance must be finite and non-negative"
        )

    if not 0 <= randomness <= 1:
        raise ValueError(
            "Randomness must be between 0 and 1"
        )

    input_df, output_df, output_path = load_input_output(
        input_file, output_file, column
    )

    # Extract valid observations
    valid_mask, source, output_values = get_valid_values(
        input_df, output_df, column
    )

    # Calculate original statistics from INPUT
    original_average = np.mean(source)
    original_variance = np.var(source, ddof=1)

    rng = np.random.default_rng(seed)

    # Select an actual target average within tolerance
    actual_target = target_average + (
        rng.uniform(-mean_tolerance, mean_tolerance)
        * randomness
    )

    # Calculate required average shift
    shift = actual_target - original_average

    # Generate bounded random perturbations
    noise, max_deviation = generate_bounded_noise(
        n=len(source),
        reference_variance=original_variance,
        variance_tolerance=variance_tolerance,
        absolute_variance_tolerance=absolute_variance_tolerance,
        randomness=randomness,
        rng=rng
    )

    # Apply shift and perturbations
    modified_values = output_values + shift + noise

    # Only modify valid output positions
    result = output_df[column].astype(float).copy()

    result.loc[valid_mask] = modified_values

    output_df[column] = result

    # Save output
    output_df.to_csv(output_path, index=False)

    return {
        "column": column,
        "original_average": original_average,
        "target_average": target_average,
        "actual_target_average": actual_target,
        "applied_shift": shift,
        "original_variance": original_variance,
        "max_random_deviation": max_deviation,
        "output_average": get_average(output_df, column),
        "output_file": str(output_path)
    }

def set_variance(
    input_file,
    output_file,
    column,
    target_variance,
    target_average=None,
    mean_tolerance=0.0,
    variance_tolerance=0.05,
    absolute_variance_tolerance=0.0,
    randomness=1.0,
    seed=43
):
    """
    Changes the variance of a column.

    Reference statistics are derived from the input file.
    Modifications are applied to the output file.

    Variance is changed by scaling deviations around
    the original average.

    Bounded random perturbations introduce variety.
    """

    if (
        not np.isfinite(target_variance)
        or target_variance < 0
    ):
        raise ValueError(
            "Target variance must be finite and non-negative"
        )

    if (
        mean_tolerance < 0
        or not np.isfinite(mean_tolerance)
    ):
        raise ValueError(
            "Mean tolerance must be finite and non-negative"
        )

    if not 0 <= randomness <= 1:
        raise ValueError(
            "Randomness must be between 0 and 1"
        )

    input_df, output_df, output_path = load_input_output(
        input_file, output_file, column
    )

    # Extract valid observations
    valid_mask, source, output_values = get_valid_values(
        input_df, output_df, column
    )

    # Calculate original statistics from INPUT
    original_average = np.mean(source)
    original_variance = np.var(source, ddof=1)

    # Handle constant columns
    if original_variance == 0 and target_variance > 0:
        raise ValueError(
            "Cannot increase variance from a constant column "
            "using scaling alone"
        )

    rng = np.random.default_rng(seed)

    # Select target average
    if target_average is None:
        target_average = original_average

    if not np.isfinite(target_average):
        raise ValueError(
            "Target average must be finite"
        )

    actual_average = target_average + (
        rng.uniform(-mean_tolerance, mean_tolerance)
        * randomness
    )

    # Calculate scaling factor
    if original_variance == 0:
        scaling_factor = 0.0
    else:
        scaling_factor = np.sqrt(
            target_variance / original_variance
        )

    # Scale deviations around original average
    scaled_values = (
        actual_average
        + (output_values - original_average) * scaling_factor
    )

    # Generate bounded random perturbations
    noise, max_deviation = generate_bounded_noise(
        n=len(source),
        reference_variance=target_variance,
        variance_tolerance=variance_tolerance,
        absolute_variance_tolerance=absolute_variance_tolerance,
        randomness=randomness,
        rng=rng
    )

    # Apply perturbations
    modified_values = scaled_values + noise

    # Only modify valid output positions
    result = output_df[column].astype(float).copy()

    result.loc[valid_mask] = modified_values

    output_df[column] = result

    # Save output
    output_df.to_csv(output_path, index=False)

    return {
        "column": column,
        "original_average": original_average,
        "original_variance": original_variance,
        "target_average": actual_average,
        "target_variance": target_variance,
        "scaling_factor": scaling_factor,
        "max_random_deviation": max_deviation,
        "output_variance": get_variance(output_df, column),
        "output_file": str(output_path)
    }

def set_correlation(
    input_file,
    output_file,
    column_x,
    column_y,
    target_correlation,
    seed=43
):
    """
    Changes the Pearson correlation between two columns.

    column_x remains unchanged.
    column_y is modified to achieve the target correlation.

    The mean and sample variance are preserved before integer quantization.
    If column_y has an integer dtype, modified values are rounded to the
    nearest integer before saving. This can slightly change the achieved
    correlation, mean, and variance.

    Reference correlation is calculated from the input file.
    Modifications are applied to the output file.
    """

    if (
        not np.isfinite(target_correlation)
        or not -1 <= target_correlation <= 1
    ):
        raise ValueError(
            "Target correlation must be between -1 and 1"
        )

    if column_x == column_y:
        raise ValueError("Columns must be different")

    input_df, output_df, output_path = load_input_output(
        input_file, output_file, column_x
    )

    if column_y not in input_df.columns or column_y not in output_df.columns:
        raise ValueError(f"Column {column_y} not found")

    # Identify valid observations in both columns
    mask_x, _, _ = get_valid_values(
        input_df, output_df, column_x
    )

    mask_y, _, _ = get_valid_values(
        input_df, output_df, column_y
    )

    valid_mask = (
        np.asarray(mask_x, dtype=bool)
        & np.asarray(mask_y, dtype=bool)
    )

    positions = np.flatnonzero(valid_mask)

    # Extract paired observations
    source_x = input_df.iloc[positions][column_x].astype(float).to_numpy()
    source_y = input_df.iloc[positions][column_y].astype(float).to_numpy()

    x = output_df.iloc[positions][column_x].astype(float).to_numpy()
    y = output_df.iloc[positions][column_y].astype(float).to_numpy()

    # Remove non-finite pairs
    finite = (
        np.isfinite(source_x)
        & np.isfinite(source_y)
        & np.isfinite(x)
        & np.isfinite(y)
    )

    positions = positions[finite]
    source_x = source_x[finite]
    source_y = source_y[finite]
    x = x[finite]
    y = y[finite]

    n = len(x)

    if n < 2:
        raise ValueError("At least two valid pairs are required")

    # Calculate reference correlation from INPUT
    original_correlation = np.corrcoef(
        source_x, source_y
    )[0, 1] if (
        np.std(source_x, ddof=1) > 0
        and np.std(source_y, ddof=1) > 0
    ) else np.nan

    # Remember the original dtype before using floating-point arithmetic.
    original_y_dtype = output_df[column_y].dtype
    preserve_integer_dtype = pd.api.types.is_integer_dtype(original_y_dtype)

    # Calculate current OUTPUT statistics
    x_mean = np.mean(x)
    y_mean = np.mean(y)

    x_std = np.std(x, ddof=1)
    y_std = np.std(y, ddof=1)

    if x_std == 0 or y_std == 0:
        raise ValueError(
            "Cannot manipulate correlation with constant columns"
        )

    # Standardize both columns
    z_x = (x - x_mean) / x_std
    z_y = (y - y_mean) / y_std

    current_correlation = np.dot(
        z_x, z_y
    ) / (n - 1)

    current_correlation = np.clip(
        current_correlation, -1, 1
    )

    rng = np.random.default_rng(seed)

    # Construct a component orthogonal to column_x
    if abs(target_correlation) == 1:
        new_z_y = target_correlation * z_x

    else:
        residual = z_y - current_correlation * z_x

        residual_std = np.std(residual, ddof=1)

        # Handle perfectly correlated input columns
        if residual_std < 1e-12:

            if n < 3:
                raise ValueError(
                    "At least three valid pairs are required "
                    "to create a correlation strictly between -1 and 1"
                )

            # Generate an independent random component
            for _ in range(10):
                residual = rng.standard_normal(n)

                residual -= np.mean(residual)

                residual -= (
                    np.dot(residual, z_x)
                    / np.dot(z_x, z_x)
                ) * z_x

                residual_std = np.std(residual, ddof=1)

                if residual_std > 1e-12:
                    break
            else:
                raise ValueError(
                    "Could not generate an orthogonal component"
                )

        # Normalize the orthogonal component
        z_orthogonal = residual / residual_std

        # Construct the target correlation
        new_z_y = (
            target_correlation * z_x
            + np.sqrt(1 - target_correlation**2)
            * z_orthogonal
        )

    # Restore original mean and variance of column_y
    modified_values = y_mean + y_std * new_z_y

    # Update only valid positions in column_y
    result = output_df[column_y].astype(float).copy()

    result.iloc[positions] = modified_values

    # Integer-coded columns are rounded back to integers. Rounding to the
    # nearest integer avoids the systematic downward bias of truncation.
    if preserve_integer_dtype:
        result = result.round().astype(original_y_dtype)

    output_df[column_y] = result

    # Measure the values that will actually be written to disk. This is
    # important because integer rounding can change the requested metrics.
    final_y = output_df.iloc[positions][column_y].astype(float).to_numpy()

    # Save output
    output_df.to_csv(output_path, index=False)

    return {
        "column_x": column_x,
        "column_y": column_y,
        "original_correlation": original_correlation,
        "previous_output_correlation": current_correlation,
        "target_correlation": target_correlation,
        "output_correlation": np.corrcoef(
            x, final_y
        )[0, 1],
        "output_average": np.mean(final_y),
        "output_variance": np.var(final_y, ddof=1),
        "output_file": str(output_path)
    }

# Outer-loop controller for the dataset generator

def generate_dataset(
    input_file,
    output_file,
    *,
    # Allowed absolute errors are required; their units are explained below.
    null_ratio_tolerance,
    average_tolerance,
    variance_tolerance,
    correlation_tolerance,
    # Desired values. None means: preserve the value measured in the input.
    target_null_ratio=None,
    target_average=None,
    target_variance=None,
    target_correlation=None,
    # Columns to which the transformations apply.
    null_column="Delay",
    average_column="Delay",
    variance_column="Delay",
    correlation_columns=("AirportTo", "AirportFrom"),
    seed=43,
):
    """Generate one output dataset and validate all four target metrics.

    Tolerances are absolute:
      - null_ratio_tolerance: fraction (0.01 means one percentage point)
      - average_tolerance: same unit as the average column
      - variance_tolerance: squared unit of the variance column
      - correlation_tolerance: absolute Pearson-correlation units

    The output file is reset to a copy of the input at the start of each run.
    The function applies each setter once and returns a validation report.
    """

    input_path = Path(input_file)
    output_path = Path(output_file)

    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_file}")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output files must be different")
    if len(correlation_columns) != 2:
        raise ValueError("correlation_columns must contain exactly two column names")

    tolerances = {
        "null_ratio": null_ratio_tolerance,
        "average": average_tolerance,
        "variance": variance_tolerance,
        "correlation": correlation_tolerance,
    }
    for name, tolerance in tolerances.items():
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError(f"{name}_tolerance must be finite and non-negative")

    # Read the reference data once. All None targets are derived from this file.
    input_df = pd.read_csv(input_path)
    column_x, column_y = correlation_columns

    for column in (null_column, average_column, variance_column, column_x, column_y):
        if column not in input_df.columns:
            raise KeyError(f"Column '{column}' not found in input dataset")

    targets = {
        "null_ratio": (
            get_null_ratio(input_df, null_column)
            if target_null_ratio is None else target_null_ratio
        ),
        "average": (
            get_average(input_df, average_column)
            if target_average is None else target_average
        ),
        "variance": (
            get_variance(input_df, variance_column)
            if target_variance is None else target_variance
        ),
        "correlation": (
            get_correlation(input_df, column_x, column_y)
            if target_correlation is None else target_correlation
        ),
    }

    for name, target in targets.items():
        if not np.isfinite(target):
            raise ValueError(
                f"Target for {name} is not finite. Check the input column(s) "
                "or provide an explicit target."
            )

    # Validate ranges before creating or modifying the output.
    if not 0 <= targets["null_ratio"] <= 1:
        raise ValueError("target_null_ratio must be between 0 and 1")
    if not -1 <= targets["correlation"] <= 1:
        raise ValueError("target_correlation must be between -1 and 1")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(input_path, output_path)

    setter_results = {}

    # 1. Set NULL ratio.
    setter_results["null_ratio"] = set_null_ratio(
        input_path,
        output_path,
        column=null_column,
        target_ratio=targets["null_ratio"],
        seed=seed,
    )

    # 2. Set variance around the mean of the currently valid input/output rows.
    #    target_average=None is intentional: the average is set separately below.
    setter_results["variance"] = set_variance(
        input_path,
        output_path,
        column=variance_column,
        target_variance=targets["variance"],
        target_average=None,
        randomness=0.0,
        seed=seed,
    )

    # 3. Apply the final average as a constant shift. randomness=0 disables
    #    perturbations so they do not obscure the controller's tolerance check.
    setter_results["average"] = set_average(
        input_path,
        output_path,
        column=average_column,
        target_average=targets["average"],
        randomness=0.0,
        seed=seed,
    )

    # 4. Set correlation after the single-column transformations.
    setter_results["correlation"] = set_correlation(
        input_path,
        output_path,
        column_x=column_x,
        column_y=column_y,
        target_correlation=targets["correlation"],
        seed=seed,
    )

    # Measure the final output and check every target against its tolerance.
    output_df = pd.read_csv(output_path)
    actual = {
        "null_ratio": get_null_ratio(output_df, null_column),
        "average": get_average(output_df, average_column),
        "variance": get_variance(output_df, variance_column),
        "correlation": get_correlation(output_df, column_x, column_y),
    }

    checks = {
        name: bool(
            np.isfinite(actual[name])
            and abs(float(actual[name]) - float(targets[name])) <= tolerances[name]
        )
        for name in targets
    }

    return {
        "input_file": str(input_path),
        "output_file": str(output_path),
        "targets": targets,
        "actual": actual,
        "tolerances": tolerances,
        "checks": checks,
        "all_constraints_met": all(checks.values()),
        "setter_results": setter_results,
    }

def generate_dataset_with_relaxed_tolerances(
    input_file,
    output_file,
    *,
    null_ratio_tolerance,
    average_tolerance,
    variance_tolerance,
    correlation_tolerance,
    target_null_ratio=None,
    target_average=None,
    target_variance=None,
    target_correlation=None,
    tolerance_increments=None,
    max_attempts=10,
    seed=43,
    vary_seed=True,
    null_column="Delay",
    average_column="Delay",
    variance_column="Delay",
    correlation_columns=("AirportTo", "AirportFrom"),
):
    """Retry dataset generation while gradually relaxing validation tolerances.

    Important: the tolerances passed to ``generate_dataset`` are validation
    limits. They do not directly change how the setters transform the data.
    Each attempt therefore starts again from the original input file. A new
    seed is used on each attempt by default, allowing randomized setters (most
    notably NULL-position selection) to produce a different candidate.

    Tolerance growth is additive:
        tolerance_i = initial_tolerance + i * tolerance_increment

    ``tolerance_increments`` is an optional dictionary with keys
    ``null_ratio``, ``average``, ``variance`` and ``correlation``. When omitted
    for a metric, its increment defaults to its initial tolerance. If the
    initial tolerance is zero, an increment must be supplied explicitly
    (positive to relax it, or zero to keep it strict).

    Returns the same validation information as ``generate_dataset``, plus:
      - converged: whether an attempt met every constraint
      - attempts: number of attempts performed
      - tolerance_at_success: tolerances accepted on the successful attempt,
        or None if no attempt succeeded
      - last_tolerances_tried: tolerances used on the final attempt
      - absolute_errors: absolute difference between each actual and target
      - attempt_history: compact summary of every attempt

    If all attempts fail, ``output_file`` contains the dataset from the final
    attempt. The function does not claim that a failed run is a valid result.
    """

    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")

    initial_tolerances = {
        "null_ratio": null_ratio_tolerance,
        "average": average_tolerance,
        "variance": variance_tolerance,
        "correlation": correlation_tolerance,
    }

    for name, value in initial_tolerances.items():
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"Initial {name} tolerance must be finite and non-negative")

    if tolerance_increments is None:
        tolerance_increments = {}
    elif not isinstance(tolerance_increments, dict):
        raise TypeError("tolerance_increments must be a dictionary")

    unknown_metrics = set(tolerance_increments) - set(initial_tolerances)
    if unknown_metrics:
        raise ValueError(
            "Unknown tolerance increment keys: "
            + ", ".join(sorted(unknown_metrics))
        )

    increments = {}
    for name, initial_value in initial_tolerances.items():
        if name in tolerance_increments:
            increment = tolerance_increments[name]
        else:
            increment = initial_value
            if initial_value == 0:
                raise ValueError(
                    f"The initial {name} tolerance is zero. Provide an explicit "
                    f"tolerance_increments['{name}'] value (use 0 to keep it strict)."
                )

        if not np.isfinite(increment) or increment < 0:
            raise ValueError(
                f"The {name} tolerance increment must be finite and non-negative"
            )
        increments[name] = float(increment)

    attempt_history = []
    last_report = None

    for attempt_index in range(max_attempts):
        current_tolerances = {
            name: float(initial_tolerances[name])
                  + attempt_index * increments[name]
            for name in initial_tolerances
        }
        current_seed = seed + attempt_index if vary_seed else seed

        # generate_dataset copies input_file over output_file at the beginning
        # of every call, so each attempt is independent of previous attempts.
        last_report = generate_dataset(
            input_file,
            output_file,
            null_ratio_tolerance=current_tolerances["null_ratio"],
            average_tolerance=current_tolerances["average"],
            variance_tolerance=current_tolerances["variance"],
            correlation_tolerance=current_tolerances["correlation"],
            target_null_ratio=target_null_ratio,
            target_average=target_average,
            target_variance=target_variance,
            target_correlation=target_correlation,
            null_column=null_column,
            average_column=average_column,
            variance_column=variance_column,
            correlation_columns=correlation_columns,
            seed=current_seed,
        )

        absolute_errors = {
            name: abs(float(last_report["actual"][name]) - float(last_report["targets"][name]))
            for name in initial_tolerances
        }

        attempt_summary = {
            "attempt": attempt_index + 1,
            "seed": current_seed,
            "tolerances": current_tolerances.copy(),
            "absolute_errors": absolute_errors.copy(),
            "checks": last_report["checks"].copy(),
            "all_constraints_met": last_report["all_constraints_met"],
        }
        attempt_history.append(attempt_summary)

        if last_report["all_constraints_met"]:
            last_report.update({
                "converged": True,
                "attempts": attempt_index + 1,
                "seed_used": current_seed,
                "absolute_errors": absolute_errors,
                "tolerance_at_success": current_tolerances.copy(),
                "last_tolerances_tried": current_tolerances.copy(),
                "tolerance_increments": increments.copy(),
                "attempt_history": attempt_history,
            })
            return last_report

    # No candidate met all constraints within the configured attempt budget.
    last_report.update({
        "converged": False,
        "attempts": max_attempts,
        "seed_used": current_seed,
        "absolute_errors": absolute_errors,
        "tolerance_at_success": None,
        "last_tolerances_tried": current_tolerances.copy(),
        "tolerance_increments": increments.copy(),
        "attempt_history": attempt_history,
    })
    return last_report