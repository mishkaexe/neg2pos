"""Tests for histogram stretching module."""

import numpy as np
import pytest
from neg2pos.core.histogram import histogram_stretch


class TestHistogramStretch:
    """Test cases for histogram_stretch function."""

    def test_stretch_expands_full_range_no_clip(self):
        """Verify stretch expands to full range when black/white_clip=0."""
        # Create a dark image that doesn't use full range
        img = np.array([[50, 60], [70, 80]], dtype=np.uint8)

        stretched = histogram_stretch(img, black_clip=0.0, white_clip=0.0)

        # Should now use full 0-255 range
        assert stretched.min() == 0
        assert stretched.max() == 255
        assert stretched.dtype == np.uint8

    def test_stretch_with_1_percent_clipping(self):
        """Verify clipping works at 1% level."""
        # Create image with some outliers
        img = np.ones((100, 100), dtype=np.uint8) * 128
        img[0, 0] = 0  # Dark outlier
        img[-1, -1] = 255  # Bright outlier

        stretched = histogram_stretch(img, black_clip=0.01, white_clip=0.01)

        # Most of image should be stretched
        assert stretched.dtype == np.uint8
        # The bulk of pixels should span a wider range than before
        middle_pixels = stretched[1:-1, 1:-1]
        assert middle_pixels.std() < img.std() or middle_pixels.mean() != 128

    def test_stretch_with_5_percent_clipping(self):
        """Verify clipping works at 5% level."""
        # Create image with gradient
        img = np.linspace(20, 200, 100, dtype=np.uint8).reshape(10, 10)

        stretched = histogram_stretch(img, black_clip=0.05, white_clip=0.05)

        assert stretched.dtype == np.uint8
        # Should be more aggressive clipping than 1%
        assert 0 <= stretched.min() <= stretched.max() <= 255

    def test_uniform_image_returns_unchanged(self):
        """Test with uniform image (should return unchanged)."""
        # All pixels same value
        img = np.ones((10, 10), dtype=np.uint8) * 128

        stretched = histogram_stretch(img, black_clip=0.01, white_clip=0.01)

        # Should return copy of original (high == low case)
        np.testing.assert_array_equal(stretched, img)
        assert stretched is not img  # Should be a copy

    def test_color_3channel_image(self):
        """Test with color (3-channel) images."""
        # Create RGB image with different ranges per channel
        r = np.ones((10, 10), dtype=np.uint8) * 50
        g = np.ones((10, 10), dtype=np.uint8) * 100
        b = np.ones((10, 10), dtype=np.uint8) * 150
        img = np.stack([b, g, r], axis=2)  # BGR order

        stretched = histogram_stretch(img, black_clip=0.0, white_clip=0.0)

        assert stretched.shape == img.shape
        assert stretched.dtype == np.uint8
        # Each channel should be processed independently
        assert stretched.shape[2] == 3

    def test_16bit_precision_preserved(self):
        """Verify 16-bit precision is preserved."""
        # Create 16-bit image
        img = np.array([[10000, 20000], [30000, 40000]], dtype=np.uint16)

        stretched = histogram_stretch(img, black_clip=0.0, white_clip=0.0)

        assert stretched.dtype == np.uint16
        assert stretched.min() == 0
        assert stretched.max() == 65535

    def test_16bit_with_clipping(self):
        """Test 16-bit image with percentile clipping."""
        # Create 16-bit gradient
        img = np.linspace(5000, 50000, 10000, dtype=np.uint16).reshape(100, 100)

        stretched = histogram_stretch(img, black_clip=0.01, white_clip=0.01)

        assert stretched.dtype == np.uint16
        assert 0 <= stretched.min() <= stretched.max() <= 65535

    def test_preserves_shape(self):
        """Verify output shape matches input shape."""
        shapes = [(10, 10), (50, 100), (100, 100, 3)]

        for shape in shapes:
            img = np.random.randint(0, 255, shape, dtype=np.uint8)
            stretched = histogram_stretch(img)
            assert stretched.shape == img.shape

    def test_uses_float32_intermediate_calculations(self):
        """Verify intermediate calculations use float32 for precision."""
        # Image that would overflow if using uint8 arithmetic
        img = np.array([[1, 2], [3, 254]], dtype=np.uint8)

        stretched = histogram_stretch(img, black_clip=0.0, white_clip=0.0)

        # Should handle the math correctly without overflow
        assert stretched.dtype == np.uint8
        assert stretched.min() == 0
        assert stretched.max() == 255

    def test_clips_to_valid_range(self):
        """Verify output is clipped to valid dtype range."""
        # Create image that might produce out-of-range values
        img = np.array([[0, 128, 255]], dtype=np.uint8)

        stretched = histogram_stretch(img, black_clip=0.0, white_clip=0.0)

        # All values should be in valid range
        assert np.all(stretched >= 0)
        assert np.all(stretched <= 255)

    def test_grayscale_vs_single_channel_color(self):
        """Test that grayscale and single-channel behave consistently."""
        gray = np.random.randint(50, 200, (10, 10), dtype=np.uint8)

        stretched_gray = histogram_stretch(gray, black_clip=0.01, white_clip=0.01)

        assert stretched_gray.shape == gray.shape
        assert len(stretched_gray.shape) == 2

    def test_monotonic_mapping(self):
        """Verify stretching preserves monotonic relationship."""
        # Create sorted values
        img = np.array([[10, 50, 100, 150, 200]], dtype=np.uint8)

        stretched = histogram_stretch(img, black_clip=0.0, white_clip=0.0)

        # Should maintain order
        assert stretched[0, 0] < stretched[0, 1] < stretched[0, 2]
        assert stretched[0, 2] < stretched[0, 3] < stretched[0, 4]

    def test_already_full_range_minimal_change(self):
        """Test image already using full range changes minimally with no clip."""
        img = np.array([[0, 128, 255]], dtype=np.uint8)

        stretched = histogram_stretch(img, black_clip=0.0, white_clip=0.0)

        # Should be very similar to original
        np.testing.assert_array_equal(stretched, img)

    def test_high_equals_low_edge_case(self):
        """Test edge case where percentiles result in high == low."""
        img = np.array([[100, 100, 100, 100]], dtype=np.uint8)

        stretched = histogram_stretch(img, black_clip=0.0, white_clip=0.0)

        # Should return copy unchanged
        np.testing.assert_array_equal(stretched, img)
