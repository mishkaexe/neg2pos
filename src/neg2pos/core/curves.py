"""Tone curve and LUT operations."""

import numpy as np


def sigmoid_curve(
    img: np.ndarray,
    contrast: float = 10.0,
    midpoint: float = 0.5
) -> np.ndarray:
    """
    Apply sigmoid (S-curve) for film-like tonal response.

    Creates natural highlight rolloff and shadow lift characteristic of
    optical photographic prints. The sigmoid function compresses highlights
    and shadows while maintaining midtone contrast.

    Formula: f(x) = 1 / (1 + e^(-contrast * (x - midpoint)))

    Args:
        img: Input image (uint8 or uint16)
        contrast: Steepness of curve (5-15 typical, higher = more contrast)
        midpoint: Center of curve (0.5 = middle gray)

    Returns:
        S-curve adjusted image (same dtype as input)

    Notes:
        - Output is normalized to use full range
        - Higher contrast values create more aggressive S-curve
        - Midpoint controls where maximum slope occurs

    Examples:
        >>> gradient = np.linspace(0, 255, 256, dtype=np.uint8)
        >>> curved = sigmoid_curve(gradient, contrast=10.0, midpoint=0.5)
        >>> # Shadows lifted, highlights compressed
    """
    if contrast <= 0:
        raise ValueError(f"Contrast must be positive, got {contrast}")

    if not 0 <= midpoint <= 1:
        raise ValueError(f"Midpoint must be in [0, 1], got {midpoint}")

    max_val = 65535 if img.dtype == np.uint16 else 255

    # Normalize to [0, 1]
    normalized = img.astype(np.float32) / max_val

    # Apply sigmoid function
    curved = 1.0 / (1.0 + np.exp(-contrast * (normalized - midpoint)))

    # Normalize output to fill [0, 1] range
    # Calculate sigmoid values at 0 and 1 for normalization
    curve_min = 1.0 / (1.0 + np.exp(-contrast * (0.0 - midpoint)))
    curve_max = 1.0 / (1.0 + np.exp(-contrast * (1.0 - midpoint)))

    # Stretch to full range
    curved = (curved - curve_min) / (curve_max - curve_min)

    # Scale back to original range
    return (curved * max_val).astype(img.dtype)
