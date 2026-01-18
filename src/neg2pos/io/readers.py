"""Image loading and format detection."""

from pathlib import Path

import cv2
import numpy as np

# Supported image formats
SUPPORTED_FORMATS = {
    '.tiff', '.tif',  # TIFF (best for 16-bit)
    '.png',           # PNG (supports 16-bit grayscale)
    '.jpg', '.jpeg',  # JPEG (8-bit only)
    '.bmp',           # BMP
    '.heic', '.heif', # iPhone HEIC (requires pillow-heif)
    '.dng',           # ProRAW (requires rawpy)
}


def load_image(path: Path, preserve_bit_depth: bool = True) -> np.ndarray:
    """
    Load an image file preserving bit depth when possible.

    Uses OpenCV for standard formats to maintain 16-bit support.
    Falls back to Pillow for HEIC/HEIF formats.

    Args:
        path: Path to image file
        preserve_bit_depth: If True, load 16-bit images as uint16

    Returns:
        Image as numpy array (uint8 or uint16, grayscale or BGR)

    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If file cannot be loaded or format unsupported

    Examples:
        >>> img = load_image(Path("negative.tiff"))
        >>> img.dtype
        dtype('uint16')  # If TIFF was 16-bit
    """
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")

    if path.is_dir():
        raise ValueError(f"Path is a directory, not a file: {path}")

    # Check file extension
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported format: {suffix}. "
            f"Supported: {', '.join(sorted(SUPPORTED_FORMATS))}"
        )

    # Load with OpenCV (handles most formats, preserves 16-bit)
    if suffix not in {'.heic', '.heif', '.dng'}:
        flags = cv2.IMREAD_UNCHANGED if preserve_bit_depth else cv2.IMREAD_COLOR
        img = cv2.imread(str(path), flags)

        if img is None:
            raise ValueError(f"Could not load image: {path}")

        return img

    # Handle HEIC/HEIF with Pillow
    if suffix in {'.heic', '.heif'}:
        try:
            import pillow_heif
            from PIL import Image

            pillow_heif.register_heif_opener()
            pil_img = Image.open(path)

            # Convert to numpy array
            img = np.array(pil_img)

            # Convert RGB to BGR for consistency with OpenCV
            if len(img.shape) == 3 and img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

            return img

        except ImportError as e:
            raise ValueError(
                "HEIC support requires pillow-heif. "
                "Install with: pip install neg2pos[heif]"
            ) from e

    # Handle DNG/RAW with rawpy
    if suffix == '.dng':
        try:
            import rawpy

            with rawpy.imread(str(path)) as raw:
                # Process to RGB
                rgb = raw.postprocess(
                    use_camera_wb=True,
                    output_bps=16 if preserve_bit_depth else 8
                )

            # Convert RGB to BGR
            img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            return img

        except ImportError as e:
            raise ValueError(
                "RAW/DNG support requires rawpy. "
                "Install with: pip install neg2pos[raw]"
            ) from e

    # Should never reach here
    raise ValueError(f"Unhandled format: {suffix}")


def get_image_info(path: Path) -> dict:
    """
    Get basic image information without loading full image.

    Args:
        path: Path to image file

    Returns:
        Dictionary with keys: width, height, channels, dtype

    Examples:
        >>> info = get_image_info(Path("test.tiff"))
        >>> info['dtype']
        'uint16'
    """
    img = load_image(path)

    return {
        'width': img.shape[1] if len(img.shape) >= 2 else 0,
        'height': img.shape[0] if len(img.shape) >= 1 else 0,
        'channels': img.shape[2] if len(img.shape) == 3 else 1,
        'dtype': str(img.dtype),
        'shape': img.shape,
    }
