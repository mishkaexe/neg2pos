"""Pytest fixtures for neg2pos tests."""

import cv2
import pytest
import numpy as np
from PIL import Image
from pathlib import Path


# Task 7.1 fixtures - new standard fixtures
@pytest.fixture
def solid_gray_8bit():
    """10x10 solid mid-gray 8-bit image."""
    return np.full((10, 10), 128, dtype=np.uint8)


@pytest.fixture
def solid_gray_16bit():
    """10x10 solid mid-gray 16-bit image."""
    return np.full((10, 10), 32768, dtype=np.uint16)


@pytest.fixture
def gradient_image():
    """Horizontal gradient 0-255 for testing tonal operations."""
    return np.tile(np.arange(256, dtype=np.uint8), (10, 1))


@pytest.fixture
def synthetic_negative():
    """Simulated B&W negative: inverted gradient."""
    gradient = np.tile(np.arange(256, dtype=np.uint8), (10, 1))
    return 255 - gradient  # Inverted


@pytest.fixture
def test_images_dir(tmp_path):
    """Create temporary directory with test images."""
    # Create 8-bit test image
    img_8bit = Image.fromarray(
        np.full((10, 10), 128, dtype=np.uint8),
        mode='L'
    )
    img_8bit.save(tmp_path / "test_8bit.png")

    # Create 16-bit test image (as TIFF)
    arr_16bit = np.full((10, 10), 32768, dtype=np.uint16)
    img_16bit = Image.fromarray(arr_16bit)
    img_16bit.save(tmp_path / "test_16bit.tiff")

    # Create gradient negative
    gradient = np.tile(np.arange(256, dtype=np.uint8), (100, 1))
    negative = 255 - gradient
    Image.fromarray(negative).save(tmp_path / "gradient_neg.tiff")

    return tmp_path


@pytest.fixture
def color_image_8bit():
    """10x10 color (BGR) 8-bit image."""
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    img[:, :, 0] = 100  # Blue
    img[:, :, 1] = 150  # Green
    img[:, :, 2] = 200  # Red
    return img


@pytest.fixture
def empty_image():
    """Empty 0x0 image for testing edge cases."""
    return np.array([], dtype=np.uint8).reshape(0, 0)


@pytest.fixture
def single_pixel():
    """1x1 single pixel image."""
    return np.array([[128]], dtype=np.uint8)


@pytest.fixture
def large_image():
    """1000x1000 test image for performance testing."""
    return np.random.randint(0, 255, (1000, 1000), dtype=np.uint8)


# Legacy fixtures - for compatibility with existing tests
@pytest.fixture
def fixtures_dir(tmp_path):
    """Create a temporary fixtures directory."""
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir(exist_ok=True)
    return fixtures


@pytest.fixture
def grayscale_8bit_tiff(fixtures_dir):
    """Create an 8-bit grayscale TIFF test image."""
    img = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    path = fixtures_dir / "test_8bit.tiff"
    cv2.imwrite(str(path), img)
    return path


@pytest.fixture
def grayscale_16bit_tiff(fixtures_dir):
    """Create a 16-bit grayscale TIFF test image."""
    img = np.random.randint(0, 65535, (100, 100), dtype=np.uint16)
    path = fixtures_dir / "test_16bit.tiff"
    cv2.imwrite(str(path), img)
    return path


@pytest.fixture
def color_8bit_png(fixtures_dir):
    """Create an 8-bit color PNG test image."""
    img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    path = fixtures_dir / "test_color.png"
    cv2.imwrite(str(path), img)
    return path


@pytest.fixture
def jpeg_8bit(fixtures_dir):
    """Create an 8-bit JPEG test image."""
    img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    path = fixtures_dir / "test.jpg"
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return path


@pytest.fixture
def corrupt_file(fixtures_dir):
    """Create a corrupt image file."""
    path = fixtures_dir / "corrupt.tiff"
    path.write_bytes(b"This is not a valid image file")
    return path


@pytest.fixture
def unsupported_format_file(fixtures_dir):
    """Create a file with unsupported format."""
    path = fixtures_dir / "test.txt"
    path.write_text("Not an image")
    return path
