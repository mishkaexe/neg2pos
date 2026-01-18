"""Shared test fixtures and configuration."""

import cv2
import numpy as np
import pytest
from pathlib import Path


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
