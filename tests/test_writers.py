"""Tests for image writing module."""

import pytest
import numpy as np
import cv2
from pathlib import Path

from neg2pos.io.writers import save_image, save_image_batch


class TestSaveImage:
    """Tests for save_image function."""

    def test_save_jpeg_with_quality(self, tmp_path):
        """Test saving JPEG with quality parameter."""
        img = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
        output_path = tmp_path / "test.jpg"

        save_image(img, output_path, quality=90)

        assert output_path.exists()
        loaded = cv2.imread(str(output_path), cv2.IMREAD_GRAYSCALE)
        assert loaded is not None
        assert loaded.shape == img.shape

    def test_save_png_with_compression(self, tmp_path):
        """Test saving PNG with compression."""
        img = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
        output_path = tmp_path / "test.png"

        save_image(img, output_path, quality=95)

        assert output_path.exists()
        loaded = cv2.imread(str(output_path), cv2.IMREAD_GRAYSCALE)
        assert loaded is not None

    def test_save_tiff_preserves_16bit(self, tmp_path):
        """Test saving TIFF preserves 16-bit."""
        img = np.random.randint(0, 65535, (100, 100), dtype=np.uint16)
        output_path = tmp_path / "test.tiff"

        save_image(img, output_path)

        assert output_path.exists()
        loaded = cv2.imread(str(output_path), cv2.IMREAD_UNCHANGED)
        assert loaded.dtype == np.uint16
        assert np.array_equal(loaded, img)

    def test_16bit_image_converts_for_jpeg(self, tmp_path):
        """Test 16-bit image auto-converts for JPEG."""
        img = np.full((100, 100), 32768, dtype=np.uint16)  # Mid-gray in 16-bit
        output_path = tmp_path / "test.jpg"

        save_image(img, output_path, quality=95)

        assert output_path.exists()
        loaded = cv2.imread(str(output_path), cv2.IMREAD_GRAYSCALE)
        assert loaded.dtype == np.uint8
        # Should be approximately 128 (32768 / 256)
        assert 125 <= loaded[50, 50] <= 131

    def test_output_directory_creation(self, tmp_path):
        """Test output directory creation."""
        img = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
        output_path = tmp_path / "subdir" / "nested" / "test.png"

        save_image(img, output_path)

        assert output_path.exists()
        assert output_path.parent.exists()

    def test_invalid_quality_raises_error(self, tmp_path):
        """Test invalid quality raises ValueError."""
        img = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
        output_path = tmp_path / "test.jpg"

        with pytest.raises(ValueError, match="Quality must be 1-100"):
            save_image(img, output_path, quality=0)

        with pytest.raises(ValueError, match="Quality must be 1-100"):
            save_image(img, output_path, quality=101)

    def test_save_different_formats(self, tmp_path):
        """Test saving in different formats."""
        img = np.random.randint(0, 255, (100, 100), dtype=np.uint8)

        formats = ['.jpg', '.jpeg', '.png', '.tiff', '.tif', '.bmp']
        for fmt in formats:
            output_path = tmp_path / f"test{fmt}"
            save_image(img, output_path)
            assert output_path.exists()

    def test_png_custom_compression(self, tmp_path):
        """Test PNG with custom compression level."""
        img = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
        output_path = tmp_path / "test.png"

        save_image(img, output_path, compression="9")

        assert output_path.exists()


class TestSaveImageBatch:
    """Tests for save_image_batch function."""

    def test_batch_save_creates_correct_filenames(self, tmp_path):
        """Test batch save creates correct filenames."""
        images = [np.zeros((10, 10), dtype=np.uint8) for _ in range(5)]
        output_dir = tmp_path / "batch"

        paths = save_image_batch(images, output_dir, "neg", "tiff")

        assert len(paths) == 5
        for i, path in enumerate(paths):
            expected = output_dir / f"neg_{i+1:04d}.tiff"
            assert path == expected
            assert path.exists()

    def test_batch_save_default_parameters(self, tmp_path):
        """Test batch save with default parameters."""
        images = [np.ones((10, 10), dtype=np.uint8) * i * 50 for i in range(3)]
        output_dir = tmp_path / "batch"

        paths = save_image_batch(images, output_dir)

        assert len(paths) == 3
        assert all(p.exists() for p in paths)
        assert all(p.suffix == ".tiff" for p in paths)

    def test_batch_save_jpeg_format(self, tmp_path):
        """Test batch save with JPEG format."""
        images = [np.random.randint(0, 255, (10, 10), dtype=np.uint8) for _ in range(3)]
        output_dir = tmp_path / "batch"

        paths = save_image_batch(images, output_dir, "img", "jpg", quality=90)

        assert len(paths) == 3
        assert all(p.suffix == ".jpg" for p in paths)

    def test_batch_save_creates_output_directory(self, tmp_path):
        """Test batch save creates output directory if missing."""
        images = [np.zeros((10, 10), dtype=np.uint8)]
        output_dir = tmp_path / "new" / "nested" / "dir"

        paths = save_image_batch(images, output_dir)

        assert output_dir.exists()
        assert len(paths) == 1

    def test_batch_save_numbering_pads_correctly(self, tmp_path):
        """Test batch save uses zero-padded numbering."""
        images = [np.zeros((10, 10), dtype=np.uint8) for _ in range(12)]
        output_dir = tmp_path / "batch"

        paths = save_image_batch(images, output_dir, "test", "png")

        # Check that numbers are zero-padded to 4 digits
        assert paths[0].name == "test_0001.png"
        assert paths[9].name == "test_0010.png"
        assert paths[11].name == "test_0012.png"

    def test_batch_save_empty_list(self, tmp_path):
        """Test batch save with empty list."""
        images = []
        output_dir = tmp_path / "batch"

        paths = save_image_batch(images, output_dir)

        assert len(paths) == 0
        assert output_dir.exists()

    def test_batch_save_mixed_dtypes(self, tmp_path):
        """Test batch save with mixed uint8 and uint16 images."""
        images = [
            np.zeros((10, 10), dtype=np.uint8),
            np.ones((10, 10), dtype=np.uint16) * 1000,
            np.full((10, 10), 128, dtype=np.uint8),
        ]
        output_dir = tmp_path / "batch"

        paths = save_image_batch(images, output_dir, "mixed", "tiff")

        assert len(paths) == 3
        # Load and check dtypes
        img0 = cv2.imread(str(paths[0]), cv2.IMREAD_UNCHANGED)
        img1 = cv2.imread(str(paths[1]), cv2.IMREAD_UNCHANGED)
        assert img0.dtype == np.uint8
        assert img1.dtype == np.uint16
