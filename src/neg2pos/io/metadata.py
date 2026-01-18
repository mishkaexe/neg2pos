"""EXIF metadata handling and color profile management."""

import piexif
from pathlib import Path
from typing import Optional, Dict, Any
from PIL import Image


def read_exif(path: Path) -> Dict[str, Any]:
    """
    Read EXIF metadata from image file.

    Args:
        path: Path to image file

    Returns:
        Dictionary containing EXIF data (empty if none)

    Examples:
        >>> exif = read_exif(Path("photo.jpg"))
        >>> exif.get('0th', {}).get(piexif.ImageIFD.Make)
        'Apple'
    """
    try:
        exif_dict = piexif.load(str(path))
        return exif_dict
    except Exception:
        # No EXIF or invalid format
        return {}


def write_exif(
    path: Path,
    exif_dict: Dict[str, Any],
    preserve_existing: bool = True
) -> None:
    """
    Write EXIF metadata to image file.

    Args:
        path: Path to image file
        exif_dict: EXIF dictionary to write
        preserve_existing: If True, merge with existing EXIF

    Examples:
        >>> exif = {
        ...     '0th': {piexif.ImageIFD.Software: b'neg2pos'},
        ... }
        >>> write_exif(Path("output.jpg"), exif)
    """
    if preserve_existing:
        existing = read_exif(path)
        # Merge dictionaries (new values override)
        for ifd in exif_dict:
            if ifd in existing:
                existing[ifd].update(exif_dict[ifd])
            else:
                existing[ifd] = exif_dict[ifd]
        exif_dict = existing

    # Convert to bytes
    exif_bytes = piexif.dump(exif_dict)

    # Write using Pillow
    img = Image.open(path)
    img.save(path, exif=exif_bytes)


def get_orientation(path: Path) -> int:
    """
    Get EXIF orientation tag.

    Args:
        path: Path to image file

    Returns:
        Orientation value (1-8), or 1 if not present

    Notes:
        Orientation values:
        1 = Normal
        3 = Rotated 180°
        6 = Rotated 90° CW
        8 = Rotated 90° CCW
    """
    exif = read_exif(path)
    return exif.get('0th', {}).get(piexif.ImageIFD.Orientation, 1)


def auto_rotate(img_array, orientation: int):
    """
    Auto-rotate image based on EXIF orientation.

    Args:
        img_array: Numpy image array
        orientation: EXIF orientation value (1-8)

    Returns:
        Rotated image array
    """
    import cv2

    if orientation == 1:
        return img_array  # Normal
    elif orientation == 3:
        return cv2.rotate(img_array, cv2.ROTATE_180)
    elif orientation == 6:
        return cv2.rotate(img_array, cv2.ROTATE_90_CLOCKWISE)
    elif orientation == 8:
        return cv2.rotate(img_array, cv2.ROTATE_90_COUNTERCLOCKWISE)
    else:
        # Flipped orientations (less common)
        return img_array


def add_processing_metadata(path: Path, params: Dict[str, Any]) -> None:
    """
    Add processing parameters to EXIF UserComment field.

    Args:
        path: Path to processed image
        params: Dictionary of processing parameters

    Examples:
        >>> add_processing_metadata(
        ...     Path("output.jpg"),
        ...     {"gamma": 2.2, "clahe": True}
        ... )
    """
    import json

    # Create comment with processing parameters
    comment = json.dumps(params, separators=(',', ':'))
    comment_bytes = comment.encode('utf-8')

    exif_dict = {
        'Exif': {
            piexif.ExifIFD.UserComment: comment_bytes,
        },
        '0th': {
            piexif.ImageIFD.Software: b'neg2pos',
            piexif.ImageIFD.ProcessingSoftware: b'neg2pos',
        }
    }

    write_exif(path, exif_dict)
