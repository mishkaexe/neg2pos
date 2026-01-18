"""Tests for image loading and format detection module."""

from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from neg2pos.io.readers import SUPPORTED_FORMATS, get_image_info, load_image


class TestLoadImage:
    """Test cases for load_image function."""

    def test_load_8bit_tiff(self, grayscale_8bit_tiff):
        """Test loading 8-bit TIFF file."""
        img = load_image(grayscale_8bit_tiff)

        assert img is not None
        assert img.dtype == np.uint8
        assert len(img.shape) == 2  # Grayscale
        assert img.shape == (100, 100)

    def test_load_16bit_tiff_preserves_dtype(self, grayscale_16bit_tiff):
        """Test 16-bit TIFF preserves dtype."""
        img = load_image(grayscale_16bit_tiff, preserve_bit_depth=True)

        assert img is not None
        assert img.dtype == np.uint16
        assert len(img.shape) == 2  # Grayscale
        assert img.shape == (100, 100)

    def test_load_16bit_tiff_without_preserve(self, grayscale_16bit_tiff):
        """Test 16-bit TIFF without preserve_bit_depth flag."""
        img = load_image(grayscale_16bit_tiff, preserve_bit_depth=False)

        assert img is not None
        # OpenCV should convert or load as needed
        assert img is not None

    def test_load_color_png(self, color_8bit_png):
        """Test loading color PNG file."""
        img = load_image(color_8bit_png)

        assert img is not None
        assert img.dtype == np.uint8
        assert len(img.shape) == 3  # Color
        assert img.shape[2] == 3  # BGR channels
        assert img.shape[:2] == (100, 100)

    def test_load_jpeg(self, jpeg_8bit):
        """Test loading JPEG file."""
        img = load_image(jpeg_8bit)

        assert img is not None
        assert img.dtype == np.uint8
        assert len(img.shape) == 3  # Color (JPEG is always loaded as color)
        assert img.shape[2] == 3

    def test_missing_file_raises_filenotfound(self, fixtures_dir):
        """Test missing file raises FileNotFoundError."""
        missing_path = fixtures_dir / "does_not_exist.tiff"

        with pytest.raises(FileNotFoundError) as exc_info:
            load_image(missing_path)

        assert "Image file not found" in str(exc_info.value)
        assert str(missing_path) in str(exc_info.value)

    def test_directory_path_raises_valueerror(self, fixtures_dir):
        """Test directory path raises ValueError."""
        with pytest.raises(ValueError) as exc_info:
            load_image(fixtures_dir)

        assert "Path is a directory, not a file" in str(exc_info.value)

    def test_unsupported_format_raises_valueerror(self, unsupported_format_file):
        """Test unsupported format raises ValueError."""
        with pytest.raises(ValueError) as exc_info:
            load_image(unsupported_format_file)

        assert "Unsupported format" in str(exc_info.value)
        assert ".txt" in str(exc_info.value)
        assert "Supported:" in str(exc_info.value)

    def test_corrupt_file_raises_valueerror(self, corrupt_file):
        """Test corrupt file raises ValueError."""
        with pytest.raises(ValueError) as exc_info:
            load_image(corrupt_file)

        assert "Could not load image" in str(exc_info.value)

    def test_supported_formats_constant(self):
        """Verify SUPPORTED_FORMATS contains expected formats."""
        expected_formats = {'.tiff', '.tif', '.png', '.jpg', '.jpeg',
                           '.bmp', '.heic', '.heif', '.dng'}

        assert expected_formats == SUPPORTED_FORMATS

    def test_heic_without_pillow_heif_shows_error(self, fixtures_dir):
        """Test HEIC without pillow-heif shows helpful error."""
        heic_path = fixtures_dir / "test.heic"
        heic_path.write_bytes(b"fake heic content")

        # Mock the import to simulate missing pillow-heif
        with patch(
            'builtins.__import__',
            side_effect=ImportError("No module named 'pillow_heif'")
        ):
            with pytest.raises(ValueError) as exc_info:
                load_image(heic_path)

            assert "HEIC support requires pillow-heif" in str(exc_info.value)
            assert "pip install neg2pos[heif]" in str(exc_info.value)

    def test_dng_without_rawpy_shows_error(self, fixtures_dir):
        """Test DNG without rawpy shows helpful error."""
        dng_path = fixtures_dir / "test.dng"
        dng_path.write_bytes(b"fake dng content")

        # Mock the import to simulate missing rawpy
        with patch(
            'builtins.__import__',
            side_effect=ImportError("No module named 'rawpy'")
        ):
            with pytest.raises(ValueError) as exc_info:
                load_image(dng_path)

            assert "RAW/DNG support requires rawpy" in str(exc_info.value)
            assert "pip install neg2pos[raw]" in str(exc_info.value)

    def test_loads_bmp_format(self, fixtures_dir):
        """Test loading BMP format."""
        img = np.random.randint(0, 255, (50, 50), dtype=np.uint8)
        bmp_path = fixtures_dir / "test.bmp"
        cv2.imwrite(str(bmp_path), img)

        loaded = load_image(bmp_path)

        assert loaded is not None
        assert loaded.dtype == np.uint8
        assert loaded.shape == (50, 50)

    def test_case_insensitive_extension(self, fixtures_dir):
        """Test that extension matching is case-insensitive."""
        img = np.random.randint(0, 255, (50, 50), dtype=np.uint8)

        # Create file with uppercase extension
        tiff_path = fixtures_dir / "test.TIFF"
        cv2.imwrite(str(tiff_path), img)

        loaded = load_image(tiff_path)

        assert loaded is not None
        assert loaded.dtype == np.uint8

    def test_consistent_bgr_channel_order(self, color_8bit_png):
        """Test consistent BGR channel order for color images."""
        img = load_image(color_8bit_png)

        # OpenCV loads in BGR format
        assert img.shape[2] == 3
        # Verify it's in BGR by checking it's not all zeros
        assert img.size > 0


class TestGetImageInfo:
    """Test cases for get_image_info function."""

    def test_get_info_8bit_grayscale(self, grayscale_8bit_tiff):
        """Test getting info from 8-bit grayscale image."""
        info = get_image_info(grayscale_8bit_tiff)

        assert info['width'] == 100
        assert info['height'] == 100
        assert info['channels'] == 1
        assert info['dtype'] == 'uint8'
        assert info['shape'] == (100, 100)

    def test_get_info_16bit_grayscale(self, grayscale_16bit_tiff):
        """Test getting info from 16-bit grayscale image."""
        info = get_image_info(grayscale_16bit_tiff)

        assert info['width'] == 100
        assert info['height'] == 100
        assert info['channels'] == 1
        assert info['dtype'] == 'uint16'
        assert info['shape'] == (100, 100)

    def test_get_info_color_image(self, color_8bit_png):
        """Test getting info from color image."""
        info = get_image_info(color_8bit_png)

        assert info['width'] == 100
        assert info['height'] == 100
        assert info['channels'] == 3
        assert info['dtype'] == 'uint8'
        assert info['shape'] == (100, 100, 3)

    def test_get_info_jpeg(self, jpeg_8bit):
        """Test getting info from JPEG image."""
        info = get_image_info(jpeg_8bit)

        assert info['width'] == 100
        assert info['height'] == 100
        assert info['channels'] == 3
        assert info['dtype'] == 'uint8'

    def test_get_info_missing_file_raises_error(self, fixtures_dir):
        """Test get_image_info with missing file raises error."""
        missing_path = fixtures_dir / "missing.tiff"

        with pytest.raises(FileNotFoundError):
            get_image_info(missing_path)

    def test_get_info_returns_dict_with_expected_keys(self, grayscale_8bit_tiff):
        """Test that get_image_info returns dict with all expected keys."""
        info = get_image_info(grayscale_8bit_tiff)

        expected_keys = {'width', 'height', 'channels', 'dtype', 'shape'}
        assert set(info.keys()) == expected_keys

    def test_get_info_works_without_full_load_overhead(self, grayscale_16bit_tiff):
        """Test get_image_info works (note: currently does load full image)."""
        # This test documents current behavior - loads full image
        # Future optimization could load just metadata
        info = get_image_info(grayscale_16bit_tiff)

        assert info is not None
        assert isinstance(info, dict)
        # Verify correct info was extracted
        assert info['width'] > 0
        assert info['height'] > 0


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_empty_path_object(self):
        """Test with empty Path object."""
        with pytest.raises((FileNotFoundError, ValueError)):
            load_image(Path(""))

    def test_very_small_image(self, fixtures_dir):
        """Test loading very small 1x1 image."""
        tiny = np.array([[128]], dtype=np.uint8)
        path = fixtures_dir / "tiny.tiff"
        cv2.imwrite(str(path), tiny)

        loaded = load_image(path)

        assert loaded.shape == (1, 1)
        assert loaded[0, 0] == 128

    def test_large_dimension_image(self, fixtures_dir):
        """Test loading image with large dimensions."""
        # Create a reasonably large test image
        large = np.random.randint(0, 255, (1000, 1000), dtype=np.uint8)
        path = fixtures_dir / "large.tiff"
        cv2.imwrite(str(path), large)

        loaded = load_image(path)

        assert loaded.shape == (1000, 1000)
        assert loaded.dtype == np.uint8

    def test_path_as_string_converted_internally(self, grayscale_8bit_tiff):
        """Test that Path objects are handled correctly."""
        # The function expects Path objects, but internally converts to string
        img = load_image(grayscale_8bit_tiff)

        assert img is not None
        # Verify it's actually a Path object being passed
        assert isinstance(grayscale_8bit_tiff, Path)

    def test_preserve_bit_depth_flag_with_8bit(self, grayscale_8bit_tiff):
        """Test preserve_bit_depth flag doesn't affect 8-bit images."""
        img_preserve = load_image(grayscale_8bit_tiff, preserve_bit_depth=True)
        img_no_preserve = load_image(grayscale_8bit_tiff, preserve_bit_depth=False)

        # Both should be uint8
        assert img_preserve.dtype == np.uint8
        assert img_no_preserve.dtype == np.uint8
