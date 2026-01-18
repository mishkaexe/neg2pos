"""Complete image processing pipeline orchestration."""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional

from .inversion import invert_negative
from .histogram import histogram_stretch
from .gamma import apply_gamma
from .curves import sigmoid_curve


def process_bw_negative(
    input_path: Path,
    output_path: Path,
    gamma: float = 2.2,
    black_clip: float = 0.005,
    white_clip: float = 0.005,
    use_clahe: bool = True,
    clahe_clip: float = 2.0,
    apply_scurve: bool = True,
    scurve_contrast: float = 8.0,
) -> None:
    """
    Complete processing pipeline for B&W film negatives.

    Processing steps:
    1. Load preserving bit depth (16-bit if available)
    2. Convert to grayscale if color
    3. Invert negative to positive
    4. Histogram stretch (auto levels)
    5. Gamma correction for midtone adjustment
    6. CLAHE for local contrast (optional)
    7. S-curve for film-like response (optional)
    8. Save output

    Args:
        input_path: Path to negative image file
        output_path: Path to save positive image
        gamma: Gamma correction value (1.8-2.4 typical)
        black_clip: Histogram black point percentile (0.005 = 0.5%)
        white_clip: Histogram white point percentile
        use_clahe: Apply CLAHE local contrast enhancement
        clahe_clip: CLAHE clip limit (2.0-4.0 typical)
        apply_scurve: Apply sigmoid tone curve
        scurve_contrast: S-curve contrast parameter (5-15 typical)

    Raises:
        ValueError: If image cannot be loaded
        FileNotFoundError: If input file doesn't exist

    Examples:
        >>> process_bw_negative(
        ...     Path("negative.tiff"),
        ...     Path("positive.tiff"),
        ...     gamma=2.2,
        ...     use_clahe=True
        ... )
    """
    # Validate input file exists
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if not input_path.is_file():
        raise ValueError(f"Input path is not a file: {input_path}")

    # 1. Load preserving bit depth
    img = cv2.imread(str(input_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not load image: {input_path}")

    # 2. Convert to grayscale if color
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 3. Invert negative to positive
    img = invert_negative(img)

    # 4. Histogram stretch
    img = histogram_stretch(img, black_clip, white_clip)

    # 5. Gamma correction
    if gamma != 1.0:
        img = apply_gamma(img, gamma)

    # 6. CLAHE for local contrast (requires special handling for 16-bit)
    if use_clahe:
        if img.dtype == np.uint16:
            # OpenCV CLAHE only works with 8-bit, so convert temporarily
            img_8bit = (img / 256).astype(np.uint8)
            clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
            img_8bit = clahe.apply(img_8bit)
            img = img_8bit.astype(np.uint16) * 256
        else:
            clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
            img = clahe.apply(img)

    # 7. S-curve for film-like response
    if apply_scurve:
        img = sigmoid_curve(img, scurve_contrast, 0.5)

    # 8. Save output
    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    success = cv2.imwrite(str(output_path), img)
    if not success:
        raise ValueError(f"Failed to write output file: {output_path}")
