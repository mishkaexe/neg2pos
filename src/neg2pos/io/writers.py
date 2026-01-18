"""Image writing with format and quality options."""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional


def save_image(
    img: np.ndarray,
    path: Path,
    quality: int = 95,
    compression: Optional[str] = None
) -> None:
    """
    Save image with format-specific quality settings.

    Args:
        img: Image array to save (uint8 or uint16)
        path: Output file path (extension determines format)
        quality: JPEG quality (1-100, default 95)
        compression: PNG compression level (None for default)

    Raises:
        ValueError: If save fails or invalid parameters

    Examples:
        >>> img = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
        >>> save_image(img, Path("output.jpg"), quality=90)
    """
    # Validate quality parameter
    if not 1 <= quality <= 100:
        raise ValueError(f"Quality must be 1-100, got {quality}")

    # Ensure output directory exists
    path.parent.mkdir(parents=True, exist_ok=True)

    # Determine format from extension
    suffix = path.suffix.lower()

    # Set format-specific parameters
    params = []

    if suffix in {'.jpg', '.jpeg'}:
        # JPEG quality (95 = high quality, minimal compression)
        params = [cv2.IMWRITE_JPEG_QUALITY, quality]

        # JPEG only supports 8-bit
        if img.dtype == np.uint16:
            img = (img / 256).astype(np.uint8)

    elif suffix == '.png':
        # PNG compression level (0=no compression, 9=max compression)
        # Map quality (1-100) to compression (9-0)
        if compression is None:
            compression_level = int((100 - quality) / 100 * 9)
        else:
            compression_level = int(compression)

        params = [cv2.IMWRITE_PNG_COMPRESSION, compression_level]

    elif suffix in {'.tiff', '.tif'}:
        # TIFF supports 16-bit, no quality parameter needed
        pass

    else:
        # Use default parameters for other formats
        pass

    # Write file
    success = cv2.imwrite(str(path), img, params)

    if not success:
        raise ValueError(f"Failed to write image to: {path}")


def save_image_batch(
    images: list[np.ndarray],
    output_dir: Path,
    prefix: str = "output",
    format: str = "tiff",
    quality: int = 95
) -> list[Path]:
    """
    Save multiple images to a directory with sequential naming.

    Args:
        images: List of image arrays
        output_dir: Directory to save images
        prefix: Filename prefix (default: "output")
        format: File format extension without dot (default: "tiff")
        quality: JPEG quality or PNG compression

    Returns:
        List of paths to saved files

    Examples:
        >>> images = [np.zeros((10, 10), dtype=np.uint8) for _ in range(5)]
        >>> paths = save_image_batch(images, Path("output/"), "neg", "tiff")
        >>> len(paths)
        5
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = []

    for i, img in enumerate(images):
        filename = f"{prefix}_{i+1:04d}.{format}"
        output_path = output_dir / filename

        save_image(img, output_path, quality=quality)
        saved_paths.append(output_path)

    return saved_paths
