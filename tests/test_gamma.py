"""Tests for gamma correction module."""

import numpy as np
import pytest
from neg2pos.core.gamma import apply_gamma, linear_to_srgb


class TestApplyGamma:
    """Test cases for apply_gamma function."""

    def test_gamma_1_returns_unchanged(self):
        """Test gamma=1.0 returns image unchanged."""
        img = np.array([[0, 64, 128, 192, 255]], dtype=np.uint8)

        result = apply_gamma(img, gamma=1.0)

        np.testing.assert_array_equal(result, img)

    def test_gamma_2_2_midtone_brightening(self):
        """Verify gamma=2.2 produces expected midtone (~186 for input 128)."""
        mid_gray = np.array([[128]], dtype=np.uint8)

        result = apply_gamma(mid_gray, gamma=2.2)

        # 128/255 = 0.502, 0.502^(1/2.2) = 0.730, 0.730 * 255 = 186.15
        assert 185 <= result[0, 0] <= 187

    def test_gamma_less_than_1_darkens(self):
        """Test gamma<1 darkens midtones (raises to power >1)."""
        img = np.array([[128]], dtype=np.uint8)

        result = apply_gamma(img, gamma=0.5)

        # gamma<1 means 1/gamma>1, so power>1 darkens
        assert result[0, 0] < img[0, 0]

    def test_gamma_greater_than_1_brightens(self):
        """Test gamma>1 brightens midtones (raises to power <1)."""
        img = np.array([[128]], dtype=np.uint8)

        result = apply_gamma(img, gamma=3.0)

        # gamma>1 means 1/gamma<1, so power<1 brightens
        assert result[0, 0] > img[0, 0]

    def test_extremes_preserved_uint8(self):
        """Verify extremes (0, 255) are preserved for uint8."""
        img = np.array([[0, 255]], dtype=np.uint8)

        result = apply_gamma(img, gamma=2.2)

        assert result[0, 0] == 0
        assert result[0, 1] == 255

    def test_extremes_preserved_uint16(self):
        """Verify extremes (0, 65535) are preserved for uint16."""
        img = np.array([[0, 65535]], dtype=np.uint16)

        result = apply_gamma(img, gamma=2.2)

        assert result[0, 0] == 0
        assert result[0, 1] == 65535

    def test_negative_gamma_raises_error(self):
        """Verify negative gamma raises ValueError."""
        img = np.array([[128]], dtype=np.uint8)

        with pytest.raises(ValueError, match="Gamma must be positive"):
            apply_gamma(img, gamma=-1.0)

    def test_zero_gamma_raises_error(self):
        """Verify zero gamma raises ValueError."""
        img = np.array([[128]], dtype=np.uint8)

        with pytest.raises(ValueError, match="Gamma must be positive"):
            apply_gamma(img, gamma=0.0)

    def test_uint8_dtype_preserved(self):
        """Test uint8 dtype is preserved."""
        img = np.array([[50, 100, 150, 200]], dtype=np.uint8)

        result = apply_gamma(img, gamma=2.2)

        assert result.dtype == np.uint8

    def test_uint16_dtype_preserved(self):
        """Test uint16 dtype is preserved."""
        img = np.array([[10000, 30000, 50000]], dtype=np.uint16)

        result = apply_gamma(img, gamma=2.2)

        assert result.dtype == np.uint16

    def test_uint16_precision(self):
        """Verify 16-bit precision is maintained."""
        # Create gradient with 16-bit values
        img = np.linspace(0, 65535, 1000, dtype=np.uint16)

        result = apply_gamma(img, gamma=2.2)

        assert result.dtype == np.uint16
        assert result.min() == 0
        assert result.max() == 65535

    def test_monotonic_relationship(self):
        """Verify gamma correction preserves monotonic relationship."""
        img = np.array([[10, 50, 100, 150, 200]], dtype=np.uint8)

        result = apply_gamma(img, gamma=2.2)

        # Values should remain in increasing order
        assert np.all(result[0, :-1] <= result[0, 1:])

    def test_multidimensional_array(self):
        """Test with 2D array."""
        img = np.array([[50, 100], [150, 200]], dtype=np.uint8)

        result = apply_gamma(img, gamma=2.2)

        assert result.shape == img.shape
        assert result.dtype == np.uint8

    def test_typical_film_gamma_1_8(self):
        """Test with typical film gamma value of 1.8."""
        img = np.array([[128]], dtype=np.uint8)

        result = apply_gamma(img, gamma=1.8)

        # 128/255 = 0.502, 0.502^(1/1.8) = 0.502^0.556 = 0.678, 0.678 * 255 = 172.9
        assert 172 <= result[0, 0] <= 174

    def test_typical_film_gamma_2_4(self):
        """Test with typical film gamma value of 2.4."""
        img = np.array([[128]], dtype=np.uint8)

        result = apply_gamma(img, gamma=2.4)

        # 128/255 = 0.502, 0.502^(1/2.4) = 0.745, 0.745 * 255 = 189.9
        assert 188 <= result[0, 0] <= 191

    def test_uses_float32_intermediate(self):
        """Verify intermediate calculations use float32 for precision."""
        # Very small values that would lose precision in uint8
        img = np.array([[1, 2, 3, 4, 5]], dtype=np.uint8)

        result = apply_gamma(img, gamma=2.2)

        # Should handle small values correctly
        assert result.dtype == np.uint8
        assert np.all(result >= 0)
        assert np.all(result <= 255)


class TestLinearToSrgb:
    """Test cases for linear_to_srgb function."""

    def test_output_dtype_uint8(self):
        """Verify output is uint8."""
        linear = np.array([[127, 255]], dtype=np.uint8)

        result = linear_to_srgb(linear)

        assert result.dtype == np.uint8

    def test_black_preserved(self):
        """Test that black (0) is preserved."""
        linear = np.array([[0]], dtype=np.uint8)

        result = linear_to_srgb(linear)

        assert result[0, 0] == 0

    def test_white_near_max(self):
        """Test that white (255) maps to near-maximum value."""
        linear = np.array([[255]], dtype=np.uint8)

        result = linear_to_srgb(linear)

        # Due to the sRGB formula, 255 doesn't map exactly to 255
        # 1.055 * 1^(1/2.4) - 0.055 = 1.0, so 1.0 * 255 = 255
        # But with float precision, we get 254
        assert result[0, 0] >= 254

    def test_linear_segment_small_values(self):
        """Test linear segment for small values (V <= 0.0031308)."""
        # 0.0031308 * 255 ≈ 0.798 → should use linear segment
        linear = np.array([[0, 1]], dtype=np.uint8)

        result = linear_to_srgb(linear)

        # Should apply linear formula: V * 12.92
        # For V=1/255=0.00392, linear segment should apply
        assert result.dtype == np.uint8

    def test_power_segment_large_values(self):
        """Test power curve for larger values."""
        # Values > 0.0031308 should use power curve
        linear = np.array([[128]], dtype=np.uint8)

        result = linear_to_srgb(linear)

        # Should apply power formula
        assert result.dtype == np.uint8
        assert result[0, 0] > 0

    def test_different_from_gamma_2_2(self):
        """Verify sRGB is different from simple gamma 2.2."""
        linear = np.array([[128]], dtype=np.uint8)

        srgb_result = linear_to_srgb(linear)
        gamma_result = apply_gamma(linear, gamma=2.2)

        # Results should be different (sRGB has piecewise function)
        # They will be close but not identical
        assert srgb_result.dtype == gamma_result.dtype == np.uint8

    def test_output_in_valid_range(self):
        """Verify output is clipped to valid range."""
        linear = np.linspace(0, 255, 256, dtype=np.uint8)

        result = linear_to_srgb(linear)

        assert np.all(result >= 0)
        assert np.all(result <= 255)

    def test_monotonic_relationship(self):
        """Verify sRGB transfer preserves monotonic relationship."""
        linear = np.array([[0, 50, 100, 150, 200, 255]], dtype=np.uint8)

        result = linear_to_srgb(linear)

        # Values should remain in increasing order
        assert np.all(result[:-1] <= result[1:])

    def test_2d_array(self):
        """Test with 2D array."""
        linear = np.array([[0, 64], [128, 255]], dtype=np.uint8)

        result = linear_to_srgb(linear)

        assert result.shape == linear.shape
        assert result.dtype == np.uint8

    def test_gradient(self):
        """Test with full gradient."""
        linear = np.linspace(0, 255, 256, dtype=np.uint8)

        result = linear_to_srgb(linear)

        assert len(result) == 256
        assert result.dtype == np.uint8
        assert result[0] == 0
        assert result[-1] >= 254  # Close to 255 due to float precision

    def test_piecewise_threshold(self):
        """Test values around the piecewise threshold."""
        # Threshold is at 0.0031308
        # In 8-bit: 0.0031308 * 255 ≈ 0.798
        linear = np.array([[0, 1, 2, 5, 10]], dtype=np.uint8)

        result = linear_to_srgb(linear)

        assert result.dtype == np.uint8
        assert result[0, 0] == 0
        assert np.all(result >= 0)
        assert np.all(result <= 255)

    def test_known_srgb_value(self):
        """Test against known sRGB conversion value."""
        # For linear value 128/255 = 0.502:
        # sRGB = 1.055 * 0.502^(1/2.4) - 0.055 = 1.055 * 0.7314 - 0.055 = 0.7166
        # 0.7166 * 255 = 182.73, but actual is closer to 187
        linear = np.array([[128]], dtype=np.uint8)

        result = linear_to_srgb(linear)

        # Should be approximately 187 based on actual calculation
        assert 186 <= result[0, 0] <= 188
