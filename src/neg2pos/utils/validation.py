"""Input validation and error message utilities."""

from pathlib import Path
from typing import Union, List


def validate_gamma(gamma: float) -> None:
    """
    Validate gamma parameter is in acceptable range.

    Args:
        gamma: Gamma value to validate

    Raises:
        ValueError: If gamma is outside valid range
    """
    if gamma <= 0:
        raise ValueError(f"Gamma must be positive, got {gamma}")

    if gamma < 0.1 or gamma > 10.0:
        raise ValueError(
            f"Gamma {gamma} is outside typical range [0.1, 10.0]. "
            "For film negatives, use 1.8-2.4"
        )


def validate_clip_percentile(value: float, name: str = "clip") -> None:
    """
    Validate percentile clipping value.

    Args:
        value: Percentile value (0.0 to 0.5)
        name: Parameter name for error messages

    Raises:
        ValueError: If value outside valid range
    """
    if not 0.0 <= value <= 0.5:
        raise ValueError(
            f"{name} must be in [0.0, 0.5], got {value}. "
            "Values > 0.5 would clip more than half the histogram."
        )


def validate_quality(quality: int) -> None:
    """
    Validate JPEG quality parameter.

    Args:
        quality: Quality value (1-100)

    Raises:
        ValueError: If quality outside valid range
    """
    if not isinstance(quality, int):
        raise ValueError(f"Quality must be integer, got {type(quality).__name__}")

    if not 1 <= quality <= 100:
        raise ValueError(f"Quality must be 1-100, got {quality}")


def validate_file_exists(path: Union[str, Path]) -> Path:
    """
    Validate file exists and is readable.

    Args:
        path: File path to validate

    Returns:
        Path object

    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If path is not a file
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    return path


def validate_output_format(format: str) -> str:
    """
    Validate output format is supported.

    Args:
        format: File format (e.g., "tiff", "jpeg", "png")

    Returns:
        Normalized format string (lowercase, no dot)

    Raises:
        ValueError: If format not supported
    """
    SUPPORTED = {'tiff', 'tif', 'jpeg', 'jpg', 'png', 'bmp'}

    # Normalize: lowercase, remove leading dot
    format = format.lower().lstrip('.')

    if format not in SUPPORTED:
        raise ValueError(
            f"Unsupported format: {format}. "
            f"Supported: {', '.join(sorted(SUPPORTED))}"
        )

    return format


def validate_batch_inputs(
    input_paths: List[Path],
    min_count: int = 1
) -> List[Path]:
    """
    Validate list of input files for batch processing.

    Args:
        input_paths: List of file paths
        min_count: Minimum number of files required

    Returns:
        List of validated Path objects

    Raises:
        ValueError: If insufficient files or validation fails
    """
    if len(input_paths) < min_count:
        raise ValueError(
            f"Expected at least {min_count} files, got {len(input_paths)}"
        )

    validated = []
    errors = []

    for path in input_paths:
        try:
            validated.append(validate_file_exists(path))
        except (FileNotFoundError, ValueError) as e:
            errors.append(f"{path}: {e}")

    if errors:
        raise ValueError(
            f"Batch validation failed:\n" + "\n".join(errors)
        )

    return validated
