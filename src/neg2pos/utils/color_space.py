"""Color space conversion utilities."""

import numpy as np
from PIL import Image, ImageCms
from typing import Optional


def has_display_p3(img: Image.Image) -> bool:
    """
    Check if PIL Image has Display P3 color profile.

    Args:
        img: PIL Image object

    Returns:
        True if image has Display P3 profile
    """
    if 'icc_profile' not in img.info:
        return False

    # Check profile description
    try:
        profile = ImageCms.ImageCmsProfile(img.info['icc_profile'])
        desc = ImageCms.getProfileDescription(profile)
        return 'Display P3' in desc or 'P3' in desc
    except Exception:
        return False


def convert_p3_to_srgb(img: Image.Image) -> Image.Image:
    """
    Convert Display P3 image to sRGB color space.

    iPhone cameras use Display P3 by default. This function converts
    to sRGB for consistent processing across devices.

    Args:
        img: PIL Image with Display P3 profile

    Returns:
        PIL Image in sRGB color space

    Examples:
        >>> img = Image.open("iphone_photo.jpg")
        >>> if has_display_p3(img):
        ...     img = convert_p3_to_srgb(img)
    """
    if 'icc_profile' not in img.info:
        # No profile, assume sRGB
        return img

    try:
        # Get input profile from image
        input_profile = ImageCms.ImageCmsProfile(img.info['icc_profile'])

        # Use built-in sRGB profile
        srgb_profile = ImageCms.createProfile('sRGB')

        # Perform conversion
        img_srgb = ImageCms.profileToProfile(
            img,
            input_profile,
            srgb_profile,
            renderingIntent=ImageCms.Intent.PERCEPTUAL,
            outputMode='RGB'
        )

        return img_srgb

    except Exception as e:
        # Conversion failed, return original
        print(f"Warning: Color profile conversion failed: {e}")
        return img


def rgb_to_lab(img: np.ndarray) -> np.ndarray:
    """
    Convert RGB image to LAB color space.

    LAB is useful for processing luminance separately from color.

    Args:
        img: RGB image (uint8, shape: H x W x 3)

    Returns:
        LAB image (uint8, shape: H x W x 3)
        L in [0, 255], A in [0, 255], B in [0, 255]
    """
    import cv2
    return cv2.cvtColor(img, cv2.COLOR_RGB2LAB)


def lab_to_rgb(img: np.ndarray) -> np.ndarray:
    """
    Convert LAB image back to RGB.

    Args:
        img: LAB image (uint8, shape: H x W x 3)

    Returns:
        RGB image (uint8, shape: H x W x 3)
    """
    import cv2
    return cv2.cvtColor(img, cv2.COLOR_LAB2RGB)
