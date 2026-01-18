"""Tests for tone curve operations."""

import numpy as np
import pytest
from neg2pos.core.curves import sigmoid_curve


class TestSigmoidCurve:
    """Test sigmoid S-curve function."""

    def test_curve_is_monotonically_increasing(self):
        """Verify curve is monotonically increasing."""
        # Create gradient from black to white
        gradient = np.linspace(0, 255, 256, dtype=np.uint8)
        curved = sigmoid_curve(gradient, contrast=10.0, midpoint=0.5)

        # Check that each value is >= previous value
        # (allowing for small numerical errors from float conversion)
        diffs = np.diff(curved.astype(np.int16))
        assert np.all(diffs >= -1), "Curve should be monotonically increasing"

    def test_midpoint_creates_symmetric_curve(self):
        """Test midpoint=0.5 creates symmetric curve."""
        # Create gradient
        gradient = np.linspace(0, 255, 256, dtype=np.uint8)
        curved = sigmoid_curve(gradient, contrast=10.0, midpoint=0.5)

        # Check symmetry: curved[i] + curved[255-i] should be close to 255
        # (within tolerance for floating point arithmetic)
        for i in range(128):
            sum_val = int(curved[i]) + int(curved[255 - i])
            assert 250 <= sum_val <= 260, f"Curve should be symmetric at index {i}"

    def test_contrast_affects_steepness(self):
        """Test contrast parameter affects steepness."""
        gradient = np.linspace(0, 255, 256, dtype=np.uint8)

        # Low contrast should have gentler curve
        low_contrast = sigmoid_curve(gradient, contrast=5.0, midpoint=0.5)
        # High contrast should have steeper curve
        high_contrast = sigmoid_curve(gradient, contrast=15.0, midpoint=0.5)

        # At the midpoint (index 128), both should be around middle gray
        mid_idx = 128
        assert 100 < low_contrast[mid_idx] < 155, "Low contrast midpoint should be near middle"
        assert 100 < high_contrast[mid_idx] < 155, "High contrast midpoint should be near middle"

        # But at 1/4 point, high contrast should be darker (more compressed shadows)
        quarter_idx = 64
        assert low_contrast[quarter_idx] > high_contrast[quarter_idx], \
            "High contrast should compress shadows more"

    def test_output_uses_full_dynamic_range(self):
        """Verify output uses full dynamic range."""
        # Create gradient
        gradient = np.linspace(0, 255, 256, dtype=np.uint8)
        curved = sigmoid_curve(gradient, contrast=10.0, midpoint=0.5)

        # Output should span close to full range
        assert curved.min() <= 5, "Output should include near-black values"
        assert curved.max() >= 250, "Output should include near-white values"

    def test_invalid_contrast_raises_error(self):
        """Test invalid contrast raises ValueError."""
        img = np.array([[128]], dtype=np.uint8)

        with pytest.raises(ValueError, match="Contrast must be positive"):
            sigmoid_curve(img, contrast=0.0)

        with pytest.raises(ValueError, match="Contrast must be positive"):
            sigmoid_curve(img, contrast=-1.0)

    def test_invalid_midpoint_raises_error(self):
        """Test invalid midpoint raises ValueError."""
        img = np.array([[128]], dtype=np.uint8)

        with pytest.raises(ValueError, match="Midpoint must be in"):
            sigmoid_curve(img, midpoint=-0.1)

        with pytest.raises(ValueError, match="Midpoint must be in"):
            sigmoid_curve(img, midpoint=1.5)

    def test_sigmoid_values_match_expected(self):
        """Compare against expected sigmoid values."""
        # Test with known values
        img = np.array([0, 64, 128, 192, 255], dtype=np.uint8)
        curved = sigmoid_curve(img, contrast=10.0, midpoint=0.5)

        # Black should stay dark, white should stay bright
        assert curved[0] < 50, "Black should remain dark"
        assert curved[-1] > 200, "White should remain bright"
        # Middle gray should stay roughly in middle
        assert 80 < curved[2] < 175, "Middle gray should be in middle range"

    def test_uint16_support(self):
        """Test function works with 16-bit images."""
        # Create 16-bit gradient
        gradient = np.linspace(0, 65535, 256, dtype=np.uint16)
        curved = sigmoid_curve(gradient, contrast=10.0, midpoint=0.5)

        # Check dtype is preserved
        assert curved.dtype == np.uint16, "Should preserve uint16 dtype"

        # Check range
        assert curved.min() <= 500, "16-bit output should include near-black"
        assert curved.max() >= 65000, "16-bit output should include near-white"

    def test_uint8_support(self):
        """Test function works with 8-bit images."""
        gradient = np.linspace(0, 255, 256, dtype=np.uint8)
        curved = sigmoid_curve(gradient, contrast=10.0, midpoint=0.5)

        # Check dtype is preserved
        assert curved.dtype == np.uint8, "Should preserve uint8 dtype"

    def test_2d_image(self):
        """Test with 2D image array."""
        # Create 2D gradient
        img = np.tile(np.linspace(0, 255, 256, dtype=np.uint8), (10, 1))
        curved = sigmoid_curve(img, contrast=10.0, midpoint=0.5)

        # Check shape is preserved
        assert curved.shape == img.shape, "Should preserve image shape"

        # Check all rows are identical (since input was tiled)
        for i in range(1, 10):
            assert np.array_equal(curved[0], curved[i]), "Identical rows should remain identical"

    def test_different_midpoint_values(self):
        """Test different midpoint values shift the curve."""
        gradient = np.linspace(0, 255, 256, dtype=np.uint8)

        # Lower midpoint (0.3) should shift curve left (brighten)
        low_mid = sigmoid_curve(gradient, contrast=10.0, midpoint=0.3)
        # Higher midpoint (0.7) should shift curve right (darken)
        high_mid = sigmoid_curve(gradient, contrast=10.0, midpoint=0.7)

        # At same input value, lower midpoint should produce brighter output
        test_idx = 128
        assert low_mid[test_idx] > high_mid[test_idx], \
            "Lower midpoint should produce brighter output"

    def test_edge_values_preserved(self):
        """Test that extreme values (0 and max) map to full range."""
        img = np.array([0, 255], dtype=np.uint8)
        curved = sigmoid_curve(img, contrast=10.0, midpoint=0.5)

        # After normalization, 0 should map to 0 and 255 to 255
        assert curved[0] == 0, "Black should map to black"
        assert curved[1] == 255, "White should map to white"
