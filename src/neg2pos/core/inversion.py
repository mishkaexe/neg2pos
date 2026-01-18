"""Negative to positive inversion algorithms."""

import numpy as np


def invert_negative(img: np.ndarray) -> np.ndarray:
    """
    Invert a film negative to positive using linear inversion.

    For B&W negatives: output = max_value - input

    Args:
        img: Input negative image (np.uint8 or np.uint16)

    Returns:
        Inverted positive image (same dtype as input)

    Raises:
        ValueError: If image is empty or invalid dtype

    Examples:
        >>> neg = np.array([[0, 128, 255]], dtype=np.uint8)
        >>> pos = invert_negative(neg)
        >>> pos
        array([[255, 127, 0]], dtype=uint8)
    """
    if img.size == 0:
        raise ValueError("Cannot invert empty image")

    if img.dtype not in [np.uint8, np.uint16]:
        raise ValueError(f"Unsupported dtype: {img.dtype}. Must be uint8 or uint16")

    # Determine max value based on bit depth
    max_val = 65535 if img.dtype == np.uint16 else 255

    # Perform inversion: positive = max - negative
    return (max_val - img).astype(img.dtype)
