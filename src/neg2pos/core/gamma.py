"""Gamma correction and color space transfer functions."""

import numpy as np


def apply_gamma(img: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    """
    Apply gamma correction: output = input ^ (1/gamma)

    Film negatives require gamma correction to restore proper midtone
    brightness after inversion. Standard values:
    - gamma < 1.0: Brightens midtones (for dense negatives)
    - gamma > 1.0: Darkens midtones (for thin negatives)
    - gamma = 2.2: Standard sRGB display gamma

    Args:
        img: Input image (uint8 or uint16)
        gamma: Gamma exponent (typical range: 1.8-2.4)

    Returns:
        Gamma-corrected image (same dtype as input)

    Notes:
        - Black (0) and white (max) are preserved
        - Operates in normalized [0, 1] space internally
        - Uses power function: out = in^(1/gamma)

    Examples:
        >>> mid_gray = np.array([[128]], dtype=np.uint8)
        >>> bright = apply_gamma(mid_gray, gamma=2.2)
        >>> bright[0, 0]  # Should be ~186
        186
    """
    if gamma <= 0:
        raise ValueError(f"Gamma must be positive, got {gamma}")

    max_val = 65535 if img.dtype == np.uint16 else 255

    # Normalize to [0, 1]
    normalized = img.astype(np.float32) / max_val

    # Apply gamma correction
    corrected = np.power(normalized, 1.0 / gamma)

    # Scale back to original range
    return (corrected * max_val).astype(img.dtype)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """
    Apply sRGB transfer function for proper display encoding.

    The sRGB standard uses a piecewise function that combines a linear
    segment near black with a power curve for the rest of the range.

    Formula:
        if V <= 0.0031308: V_sRGB = 12.92 * V
        else: V_sRGB = 1.055 * V^(1/2.4) - 0.055

    Args:
        linear: Linear light image in 0-255 range (uint8)

    Returns:
        sRGB-encoded image (uint8)

    Notes:
        - Input should be in linear light space
        - Output is gamma-encoded for display
        - This is NOT the same as simple gamma 2.2

    Examples:
        >>> linear = np.array([[127, 255]], dtype=np.uint8)
        >>> srgb = linear_to_srgb(linear)
        >>> srgb.dtype
        dtype('uint8')
    """
    # Normalize to [0, 1]
    normalized = linear.astype(np.float32) / 255.0

    # Apply sRGB piecewise transfer function
    srgb = np.where(
        normalized <= 0.0031308,
        normalized * 12.92,
        1.055 * np.power(normalized, 1.0 / 2.4) - 0.055
    )

    # Clip and scale to 8-bit
    return (np.clip(srgb, 0, 1) * 255).astype(np.uint8)
