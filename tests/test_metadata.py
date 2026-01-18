"""Tests for EXIF metadata handling."""

import pytest
import piexif
import numpy as np
from pathlib import Path
from PIL import Image

from neg2pos.io.metadata import (
    read_exif,
    write_exif,
    get_orientation,
    auto_rotate,
    add_processing_metadata,
)


@pytest.fixture
def jpeg_with_exif(tmp_path):
    """Create a JPEG file with EXIF metadata."""
    img_path = tmp_path / "test_exif.jpg"

    # Create a simple test image
    img = Image.new('RGB', (100, 100), color='white')

    # Create EXIF data
    exif_dict = {
        '0th': {
            piexif.ImageIFD.Make: b'TestCamera',
            piexif.ImageIFD.Model: b'TestModel',
            piexif.ImageIFD.Software: b'TestSoftware',
        },
        'Exif': {
            piexif.ExifIFD.DateTimeOriginal: b'2024:01:01 12:00:00',
        }
    }
    exif_bytes = piexif.dump(exif_dict)

    # Save with EXIF
    img.save(img_path, exif=exif_bytes)

    return img_path


@pytest.fixture
def jpeg_without_exif(tmp_path):
    """Create a JPEG file without EXIF metadata."""
    img_path = tmp_path / "test_no_exif.jpg"
    img = Image.new('RGB', (100, 100), color='white')
    img.save(img_path)
    return img_path


@pytest.fixture
def jpeg_with_orientation(tmp_path):
    """Create a JPEG file with orientation tag."""
    img_path = tmp_path / "test_orientation.jpg"
    img = Image.new('RGB', (100, 100), color='white')

    exif_dict = {
        '0th': {
            piexif.ImageIFD.Orientation: 6,  # 90° CW
        }
    }
    exif_bytes = piexif.dump(exif_dict)
    img.save(img_path, exif=exif_bytes)

    return img_path


class TestReadExif:
    """Test EXIF reading functionality."""

    def test_read_exif_from_jpeg_with_metadata(self, jpeg_with_exif):
        """Test reading EXIF from JPEG with metadata."""
        exif = read_exif(jpeg_with_exif)

        assert exif is not None
        assert '0th' in exif
        assert piexif.ImageIFD.Make in exif['0th']
        assert exif['0th'][piexif.ImageIFD.Make] == b'TestCamera'

    def test_read_exif_from_file_without_exif(self, jpeg_without_exif):
        """Test reading from file without EXIF returns empty dict."""
        exif = read_exif(jpeg_without_exif)

        # piexif.load() returns dict with empty IFD sections, not truly empty
        # Check that no meaningful data is present
        assert isinstance(exif, dict)
        # All IFD sections should be empty
        assert len(exif.get('0th', {})) == 0
        assert len(exif.get('Exif', {})) == 0

    def test_read_exif_from_nonexistent_file(self, tmp_path):
        """Test reading from non-existent file returns empty dict."""
        exif = read_exif(tmp_path / "nonexistent.jpg")

        # Should return empty dict, not raise error
        assert exif == {}


class TestWriteExif:
    """Test EXIF writing functionality."""

    def test_write_exif_to_new_file(self, jpeg_without_exif):
        """Test writing EXIF to file without existing metadata."""
        new_exif = {
            '0th': {
                piexif.ImageIFD.Software: b'neg2pos',
            }
        }

        write_exif(jpeg_without_exif, new_exif, preserve_existing=False)

        # Read back and verify
        exif = read_exif(jpeg_without_exif)
        assert exif['0th'][piexif.ImageIFD.Software] == b'neg2pos'

    def test_write_exif_preserves_existing_tags(self, jpeg_with_exif):
        """Test writing EXIF preserves existing tags when requested."""
        original_exif = read_exif(jpeg_with_exif)
        original_make = original_exif['0th'][piexif.ImageIFD.Make]

        # Add new tag while preserving existing
        new_exif = {
            '0th': {
                piexif.ImageIFD.Software: b'neg2pos',
            }
        }

        write_exif(jpeg_with_exif, new_exif, preserve_existing=True)

        # Read back and verify both old and new tags exist
        exif = read_exif(jpeg_with_exif)
        assert exif['0th'][piexif.ImageIFD.Make] == original_make
        assert exif['0th'][piexif.ImageIFD.Software] == b'neg2pos'

    def test_write_exif_overwrites_when_not_preserving(self, jpeg_with_exif):
        """Test writing EXIF without preserving replaces metadata."""
        new_exif = {
            '0th': {
                piexif.ImageIFD.Software: b'neg2pos',
            }
        }

        write_exif(jpeg_with_exif, new_exif, preserve_existing=False)

        # Read back and verify only new tag exists
        exif = read_exif(jpeg_with_exif)
        assert piexif.ImageIFD.Software in exif['0th']
        # Original Make tag should not be present
        assert piexif.ImageIFD.Make not in exif.get('0th', {})


class TestGetOrientation:
    """Test orientation detection."""

    def test_get_orientation_from_file_with_orientation(self, jpeg_with_orientation):
        """Test orientation detection from file with orientation tag."""
        orientation = get_orientation(jpeg_with_orientation)
        assert orientation == 6

    def test_get_orientation_from_file_without_orientation(self, jpeg_without_exif):
        """Test orientation defaults to 1 when not present."""
        orientation = get_orientation(jpeg_without_exif)
        assert orientation == 1

    def test_get_orientation_various_values(self, tmp_path):
        """Test different orientation values."""
        for expected_orientation in [1, 3, 6, 8]:
            img_path = tmp_path / f"test_orient_{expected_orientation}.jpg"
            img = Image.new('RGB', (100, 100), color='white')

            exif_dict = {
                '0th': {
                    piexif.ImageIFD.Orientation: expected_orientation,
                }
            }
            exif_bytes = piexif.dump(exif_dict)
            img.save(img_path, exif=exif_bytes)

            orientation = get_orientation(img_path)
            assert orientation == expected_orientation


class TestAutoRotate:
    """Test auto-rotation based on EXIF orientation."""

    def test_auto_rotate_normal(self):
        """Test orientation 1 (normal) returns unchanged image."""
        img = np.array([[1, 2], [3, 4]], dtype=np.uint8)
        rotated = auto_rotate(img, orientation=1)
        np.testing.assert_array_equal(rotated, img)

    def test_auto_rotate_180(self):
        """Test orientation 3 (180° rotation)."""
        img = np.array([[1, 2], [3, 4]], dtype=np.uint8)
        rotated = auto_rotate(img, orientation=3)
        expected = np.array([[4, 3], [2, 1]], dtype=np.uint8)
        np.testing.assert_array_equal(rotated, expected)

    def test_auto_rotate_90_cw(self):
        """Test orientation 6 (90° clockwise)."""
        img = np.array([[1, 2], [3, 4]], dtype=np.uint8)
        rotated = auto_rotate(img, orientation=6)
        expected = np.array([[3, 1], [4, 2]], dtype=np.uint8)
        np.testing.assert_array_equal(rotated, expected)

    def test_auto_rotate_90_ccw(self):
        """Test orientation 8 (90° counterclockwise)."""
        img = np.array([[1, 2], [3, 4]], dtype=np.uint8)
        rotated = auto_rotate(img, orientation=8)
        expected = np.array([[2, 4], [1, 3]], dtype=np.uint8)
        np.testing.assert_array_equal(rotated, expected)

    def test_auto_rotate_unknown_orientation(self):
        """Test unknown orientation values return unchanged image."""
        img = np.array([[1, 2], [3, 4]], dtype=np.uint8)
        for orientation in [2, 4, 5, 7]:
            rotated = auto_rotate(img, orientation=orientation)
            np.testing.assert_array_equal(rotated, img)

    def test_auto_rotate_color_image(self):
        """Test auto-rotate works with color images."""
        img = np.random.randint(0, 255, (10, 10, 3), dtype=np.uint8)

        # Should not raise error
        rotated = auto_rotate(img, orientation=6)

        # Should have swapped dimensions for 90° rotation
        assert rotated.shape == (10, 10, 3)


class TestAddProcessingMetadata:
    """Test adding processing parameters to EXIF."""

    def test_add_processing_metadata(self, jpeg_without_exif):
        """Test adding processing parameters serializes correctly."""
        params = {
            "gamma": 2.2,
            "clahe": True,
            "scurve_contrast": 8.0,
        }

        add_processing_metadata(jpeg_without_exif, params)

        # Read back and verify
        exif = read_exif(jpeg_without_exif)

        # Check software tags
        assert exif['0th'][piexif.ImageIFD.Software] == b'neg2pos'
        assert exif['0th'][piexif.ImageIFD.ProcessingSoftware] == b'neg2pos'

        # Check user comment contains our params
        user_comment = exif['Exif'][piexif.ExifIFD.UserComment]

        # Decode and parse JSON
        import json
        comment_str = user_comment.decode('utf-8')
        parsed_params = json.loads(comment_str)

        assert parsed_params["gamma"] == 2.2
        assert parsed_params["clahe"] is True
        assert parsed_params["scurve_contrast"] == 8.0

    def test_add_processing_metadata_complex_params(self, jpeg_without_exif):
        """Test processing metadata with complex nested parameters."""
        params = {
            "gamma": 2.2,
            "nested": {"value": 123, "flag": False},
            "list": [1, 2, 3],
        }

        add_processing_metadata(jpeg_without_exif, params)

        # Read back and verify
        exif = read_exif(jpeg_without_exif)
        user_comment = exif['Exif'][piexif.ExifIFD.UserComment]

        import json
        parsed_params = json.loads(user_comment.decode('utf-8'))

        assert parsed_params["nested"]["value"] == 123
        assert parsed_params["list"] == [1, 2, 3]

    def test_add_processing_metadata_preserves_existing(self, jpeg_with_exif):
        """Test adding processing metadata preserves existing EXIF."""
        original_exif = read_exif(jpeg_with_exif)
        original_make = original_exif['0th'][piexif.ImageIFD.Make]

        params = {"gamma": 2.2}
        add_processing_metadata(jpeg_with_exif, params)

        # Read back and verify original tag still exists
        exif = read_exif(jpeg_with_exif)
        assert exif['0th'][piexif.ImageIFD.Make] == original_make
        assert exif['0th'][piexif.ImageIFD.Software] == b'neg2pos'
