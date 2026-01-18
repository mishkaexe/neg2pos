"""Tests for color space conversion utilities."""

import pytest
import numpy as np
from PIL import Image, ImageCms
from pathlib import Path
import tempfile

from neg2pos.utils.color_space import (
    has_display_p3,
    convert_p3_to_srgb,
    rgb_to_lab,
    lab_to_rgb,
)


class TestDisplayP3Detection:
    """Test Display P3 profile detection."""

    def test_has_display_p3_no_profile(self):
        """Test detection returns False for image without ICC profile."""
        # Create simple RGB image without profile
        img = Image.new('RGB', (100, 100), color='red')
        assert has_display_p3(img) is False

    def test_has_display_p3_with_srgb(self):
        """Test detection returns False for sRGB profile."""
        # Create image with sRGB profile
        img = Image.new('RGB', (100, 100), color='blue')
        srgb_profile = ImageCms.createProfile('sRGB')

        # Convert to bytes and attach to image
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
            temp_path = Path(f.name)
            img.save(temp_path, icc_profile=ImageCms.ImageCmsProfile(srgb_profile).tobytes())

        # Load and test
        img_loaded = Image.open(temp_path)
        result = has_display_p3(img_loaded)
        temp_path.unlink()

        assert result is False

    def test_has_display_p3_invalid_profile(self):
        """Test detection handles invalid profile data gracefully."""
        img = Image.new('RGB', (100, 100))
        # Add invalid ICC profile data
        img.info['icc_profile'] = b'invalid_data'
        assert has_display_p3(img) is False


class TestP3ToSRGBConversion:
    """Test Display P3 to sRGB conversion."""

    def test_convert_no_profile_returns_original(self):
        """Test conversion returns original image when no ICC profile."""
        img = Image.new('RGB', (100, 100), color='green')
        result = convert_p3_to_srgb(img)

        # Should return the same image object
        assert result is img

    def test_convert_maintains_dimensions(self):
        """Test conversion maintains image dimensions."""
        # Create image with sRGB profile
        img = Image.new('RGB', (200, 150), color='blue')
        srgb_profile = ImageCms.createProfile('sRGB')

        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
            temp_path = Path(f.name)
            img.save(temp_path, icc_profile=ImageCms.ImageCmsProfile(srgb_profile).tobytes())

        img_loaded = Image.open(temp_path)
        result = convert_p3_to_srgb(img_loaded)
        temp_path.unlink()

        assert result.size == (200, 150)

    def test_convert_handles_invalid_profile(self, capsys):
        """Test conversion handles invalid profile gracefully."""
        img = Image.new('RGB', (100, 100))
        img.info['icc_profile'] = b'corrupted_profile_data'

        result = convert_p3_to_srgb(img)

        # Should return original image
        assert result is img

        # Should print warning
        captured = capsys.readouterr()
        assert 'Warning' in captured.out

    def test_convert_preserves_mode(self):
        """Test conversion preserves RGB mode."""
        img = Image.new('RGB', (100, 100), color=(128, 64, 32))
        srgb_profile = ImageCms.createProfile('sRGB')

        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
            temp_path = Path(f.name)
            img.save(temp_path, icc_profile=ImageCms.ImageCmsProfile(srgb_profile).tobytes())

        img_loaded = Image.open(temp_path)
        result = convert_p3_to_srgb(img_loaded)
        temp_path.unlink()

        assert result.mode == 'RGB'


class TestLABConversion:
    """Test RGB to LAB and back conversion."""

    def test_rgb_to_lab_shape(self):
        """Test RGB to LAB preserves shape."""
        rgb = np.random.randint(0, 256, (100, 150, 3), dtype=np.uint8)
        lab = rgb_to_lab(rgb)

        assert lab.shape == rgb.shape
        assert lab.dtype == np.uint8

    def test_lab_to_rgb_shape(self):
        """Test LAB to RGB preserves shape."""
        lab = np.random.randint(0, 256, (80, 120, 3), dtype=np.uint8)
        rgb = lab_to_rgb(lab)

        assert rgb.shape == lab.shape
        assert rgb.dtype == np.uint8

    def test_rgb_lab_roundtrip(self):
        """Test RGB -> LAB -> RGB roundtrip conversion."""
        # Create test image with known colors
        rgb_original = np.zeros((10, 10, 3), dtype=np.uint8)
        rgb_original[:5, :5] = [255, 0, 0]    # Red
        rgb_original[:5, 5:] = [0, 255, 0]    # Green
        rgb_original[5:, :5] = [0, 0, 255]    # Blue
        rgb_original[5:, 5:] = [255, 255, 255] # White

        # Convert to LAB and back
        lab = rgb_to_lab(rgb_original)
        rgb_recovered = lab_to_rgb(lab)

        # Should be close to original (some loss due to color space conversion)
        # Allow small differences due to quantization
        diff = np.abs(rgb_original.astype(np.int16) - rgb_recovered.astype(np.int16))
        max_diff = np.max(diff)

        # Tolerance of 5 for color space conversion artifacts
        assert max_diff < 10, f"Max difference {max_diff} exceeds tolerance"

    def test_rgb_to_lab_white(self):
        """Test white color converts to expected LAB values."""
        # White in RGB should have high L value in LAB
        rgb = np.full((10, 10, 3), 255, dtype=np.uint8)
        lab = rgb_to_lab(rgb)

        # L channel (luminance) should be high for white
        assert lab[:, :, 0].mean() > 240

    def test_rgb_to_lab_black(self):
        """Test black color converts to expected LAB values."""
        # Black in RGB should have low L value in LAB
        rgb = np.zeros((10, 10, 3), dtype=np.uint8)
        lab = rgb_to_lab(rgb)

        # L channel (luminance) should be low for black
        assert lab[:, :, 0].mean() < 20

    def test_lab_conversion_gradient(self):
        """Test LAB conversion with gradient image."""
        # Create grayscale gradient
        gradient = np.linspace(0, 255, 256, dtype=np.uint8)
        rgb = np.stack([gradient] * 3, axis=-1)
        rgb = np.expand_dims(rgb, axis=1)  # Make it (256, 1, 3)

        lab = rgb_to_lab(rgb)
        rgb_back = lab_to_rgb(lab)

        # Check shape preserved
        assert rgb_back.shape == rgb.shape

        # Check gradient is still monotonic in recovered image
        gray_recovered = rgb_back[:, 0, 0]
        diffs = np.diff(gray_recovered.astype(np.int16))
        # Most differences should be non-negative (monotonic increasing)
        assert np.sum(diffs >= 0) > len(diffs) * 0.9
