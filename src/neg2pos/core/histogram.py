"""Histogram manipulation functions."""

import numpy as np


def histogram_stretch(
    img: np.ndarray,
    black_clip: float = 0.01,
    white_clip: float = 0.01
) -> np.ndarray:
    """
    Stretch histogram to fill dynamic range, clipping percentiles.

    Expands the pixel value range to use the full 0-255 (or 0-65535) range
    by mapping the black_clip percentile to 0 and white_clip percentile to max.

    Args:
        img: Input image (grayscale or BGR, uint8 or uint16)
        black_clip: Percentile to clip as black (0.01 = 1%)
        white_clip: Percentile to clip as white (0.01 = 1%)

    Returns:
        Histogram-stretched image (same dtype and shape as input)

    Notes:
        - For color images, each channel is processed independently
        - Clipping prevents outliers from dominating the stretch
        - If high <= low, returns original image unchanged

    Examples:
        >>> dark_img = np.array([[50, 60], [70, 80]], dtype=np.uint8)
        >>> stretched = histogram_stretch(dark_img, 0.0, 0.0)
        >>> stretched.min(), stretched.max()
        (0, 255)
    """
    # Handle multi-channel images recursively
    if len(img.shape) == 3:
        channels = []
        for c in range(img.shape[2]):
            channels.append(histogram_stretch(img[:, :, c], black_clip, white_clip))
        return np.stack(channels, axis=2)

    # Flatten for percentile calculation
    flat = img.flatten()
    low = np.percentile(flat, black_clip * 100)
    high = np.percentile(flat, (1 - white_clip) * 100)

    # Avoid division by zero
    if high <= low:
        return img.copy()

    # Apply linear stretch: out = (in - low) / (high - low) * max_val
    max_val = 65535 if img.dtype == np.uint16 else 255

    stretched = (img.astype(np.float32) - low) / (high - low) * max_val
    stretched = np.clip(stretched, 0, max_val)

    return stretched.astype(img.dtype)
