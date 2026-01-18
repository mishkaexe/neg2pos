"""Tests for negative inversion algorithms."""

import numpy as np
import pytest
from neg2pos.core.inversion import invert_negative


def test_inversion_8bit_values(solid_gray_8bit):
    """Verify basic inversion: 128 → 127."""
    result = invert_negative(solid_gray_8bit)
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, 127)


def test_inversion_16bit_values(solid_gray_16bit):
    """Verify 16-bit inversion preserves precision."""
    result = invert_negative(solid_gray_16bit)
    assert result.dtype == np.uint16
    expected = 65535 - 32768
    np.testing.assert_array_equal(result, expected)


def test_inversion_is_reversible(gradient_image):
    """Verify double inversion returns original."""
    inverted = invert_negative(gradient_image)
    restored = invert_negative(inverted)
    np.testing.assert_array_equal(restored, gradient_image)


@pytest.mark.parametrize("value,expected", [
    (0, 255),
    (255, 0),
    (128, 127),
    (1, 254),
    (100, 155),
])
def test_inversion_specific_values(value, expected):
    """Verify specific value mappings."""
    img = np.array([[value]], dtype=np.uint8)
    result = invert_negative(img)
    assert result[0, 0] == expected


def test_inversion_empty_raises(empty_image):
    """Empty image should raise ValueError."""
    with pytest.raises(ValueError, match="empty"):
        invert_negative(empty_image)


def test_inversion_invalid_dtype():
    """Invalid dtype should raise ValueError."""
    img = np.array([[0.5]], dtype=np.float32)
    with pytest.raises(ValueError, match="dtype"):
        invert_negative(img)


def test_inversion_preserves_shape():
    """Inversion should preserve image shape."""
    img = np.random.randint(0, 255, (50, 100, 3), dtype=np.uint8)
    result = invert_negative(img)
    assert result.shape == img.shape


def test_inversion_single_pixel(single_pixel):
    """1x1 image should process correctly."""
    result = invert_negative(single_pixel)
    assert result.shape == (1, 1)
    assert result[0, 0] == 127
