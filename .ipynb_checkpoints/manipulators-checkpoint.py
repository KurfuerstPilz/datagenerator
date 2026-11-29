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