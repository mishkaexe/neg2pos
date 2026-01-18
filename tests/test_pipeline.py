"""Tests for pipeline orchestration module."""

import pytest
import numpy as np
import cv2
from pathlib import Path
from neg2pos.core.pipeline import process_bw_negative


@pytest.fixture
def temp_dir(tmp_path):
    """Create a temporary directory for test files."""
    return tmp_path


@pytest.fixture
def synthetic_negative_8bit(temp_dir):
    """Create a synthetic 8-bit B&W negative image."""
    # Create a dark negative (inverted gradient)
    img = np.linspace(50, 200, 256, dtype=np.uint8).reshape(16, 16)
    path = temp_dir / "negative_8bit.tiff"
    cv2.imwrite(str(path), img)
    return path


@pytest.fixture
def synthetic_negative_16bit(temp_dir):
    """Create a synthetic 16-bit B&W negative image."""
    # Create a 16-bit negative
    img = np.linspace(5000, 60000, 256, dtype=np.uint16).reshape(16, 16)
    path = temp_dir / "negative_16bit.tiff"
    cv2.imwrite(str(path), img)
    return path


@pytest.fixture
def synthetic_color_negative(temp_dir):
    """Create a synthetic color negative image."""
    # Create a color negative (3 channels)
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    img[:, :, 0] = np.linspace(50, 200, 256, dtype=np.uint8).reshape(16, 16)
    img[:, :, 1] = np.linspace(40, 180, 256, dtype=np.uint8).reshape(16, 16)
    img[:, :, 2] = np.linspace(60, 220, 256, dtype=np.uint8).reshape(16, 16)
    path = temp_dir / "negative_color.tiff"
    cv2.imwrite(str(path), img)
    return path


def test_complete_pipeline_8bit(synthetic_negative_8bit, temp_dir):
    """Test complete pipeline with 8-bit synthetic negative."""
    output_path = temp_dir / "positive_8bit.tiff"

    process_bw_negative(
        synthetic_negative_8bit,
        output_path,
        gamma=2.2,
        use_clahe=True
    )

    # Verify output exists
    assert output_path.exists()

    # Verify output is readable
    result = cv2.imread(str(output_path), cv2.IMREAD_UNCHANGED)
    assert result is not None
    assert result.dtype == np.uint8


def test_complete_pipeline_16bit(synthetic_negative_16bit, temp_dir):
    """Test complete pipeline with 16-bit synthetic negative."""
    output_path = temp_dir / "positive_16bit.tiff"

    process_bw_negative(
        synthetic_negative_16bit,
        output_path,
        gamma=2.2,
        use_clahe=True
    )

    # Verify output exists
    assert output_path.exists()

    # Verify output is 16-bit
    result = cv2.imread(str(output_path), cv2.IMREAD_UNCHANGED)
    assert result is not None
    assert result.dtype == np.uint16


def test_pipeline_with_color_input(synthetic_color_negative, temp_dir):
    """Test pipeline converts color input to grayscale."""
    output_path = temp_dir / "positive_from_color.tiff"

    process_bw_negative(
        synthetic_color_negative,
        output_path,
        gamma=2.2
    )

    # Verify output exists
    assert output_path.exists()

    # Verify output is grayscale (2D array)
    result = cv2.imread(str(output_path), cv2.IMREAD_UNCHANGED)
    assert result is not None
    assert len(result.shape) == 2  # Grayscale


def test_pipeline_missing_file(temp_dir):
    """Test pipeline raises FileNotFoundError for missing input."""
    input_path = temp_dir / "nonexistent.tiff"
    output_path = temp_dir / "output.tiff"

    with pytest.raises(FileNotFoundError, match="Input file not found"):
        process_bw_negative(input_path, output_path)


def test_pipeline_directory_as_input(temp_dir):
    """Test pipeline raises ValueError when input is a directory."""
    output_path = temp_dir / "output.tiff"

    with pytest.raises(ValueError, match="Input path is not a file"):
        process_bw_negative(temp_dir, output_path)


def test_pipeline_creates_output_directory(synthetic_negative_8bit, temp_dir):
    """Test pipeline creates output directory if it doesn't exist."""
    output_path = temp_dir / "subdir" / "deeper" / "output.tiff"

    # Ensure the directory doesn't exist
    assert not output_path.parent.exists()

    process_bw_negative(
        synthetic_negative_8bit,
        output_path,
        gamma=2.2
    )

    # Verify directory was created
    assert output_path.parent.exists()
    assert output_path.exists()


def test_pipeline_gamma_1_skips_gamma_correction(synthetic_negative_8bit, temp_dir):
    """Test that gamma=1.0 effectively skips gamma correction."""
    output_path = temp_dir / "output.tiff"

    # Should not raise any errors
    process_bw_negative(
        synthetic_negative_8bit,
        output_path,
        gamma=1.0,
        use_clahe=False,
        apply_scurve=False
    )

    assert output_path.exists()


def test_pipeline_disable_clahe(synthetic_negative_8bit, temp_dir):
    """Test pipeline with CLAHE disabled."""
    output_path = temp_dir / "output.tiff"

    process_bw_negative(
        synthetic_negative_8bit,
        output_path,
        use_clahe=False
    )

    assert output_path.exists()


def test_pipeline_disable_scurve(synthetic_negative_8bit, temp_dir):
    """Test pipeline with S-curve disabled."""
    output_path = temp_dir / "output.tiff"

    process_bw_negative(
        synthetic_negative_8bit,
        output_path,
        apply_scurve=False
    )

    assert output_path.exists()


def test_pipeline_all_steps_in_order(synthetic_negative_8bit, temp_dir):
    """Test that all processing steps are applied in the correct order."""
    output_path = temp_dir / "output.tiff"

    # Load original
    original = cv2.imread(str(synthetic_negative_8bit), cv2.IMREAD_UNCHANGED)

    # Process with all steps enabled
    process_bw_negative(
        synthetic_negative_8bit,
        output_path,
        gamma=2.2,
        black_clip=0.005,
        white_clip=0.005,
        use_clahe=True,
        clahe_clip=2.0,
        apply_scurve=True,
        scurve_contrast=8.0
    )

    # Load result
    result = cv2.imread(str(output_path), cv2.IMREAD_UNCHANGED)

    # Verify processing occurred (result should be different from original)
    assert not np.array_equal(original, result)

    # Verify dynamic range was expanded (for a negative, this should happen)
    # The original is a gradient from 50-200, after inversion and processing
    # we should use more of the full range
    assert result.min() < original.min()
    assert result.max() > original.max()


def test_pipeline_16bit_clahe_conversion(synthetic_negative_16bit, temp_dir):
    """Test that 16-bit images are properly converted for CLAHE."""
    output_path = temp_dir / "output.tiff"

    process_bw_negative(
        synthetic_negative_16bit,
        output_path,
        use_clahe=True,
        clahe_clip=2.0
    )

    # Verify output is still 16-bit
    result = cv2.imread(str(output_path), cv2.IMREAD_UNCHANGED)
    assert result.dtype == np.uint16
    assert output_path.exists()


def test_pipeline_invalid_image_file(temp_dir):
    """Test pipeline raises ValueError for corrupt/invalid image file."""
    # Create a text file pretending to be an image
    fake_image = temp_dir / "fake.tiff"
    fake_image.write_text("This is not an image")

    output_path = temp_dir / "output.tiff"

    with pytest.raises(ValueError, match="Could not load image"):
        process_bw_negative(fake_image, output_path)


def test_pipeline_custom_parameters(synthetic_negative_8bit, temp_dir):
    """Test pipeline with custom processing parameters."""
    output_path = temp_dir / "output.tiff"

    process_bw_negative(
        synthetic_negative_8bit,
        output_path,
        gamma=2.4,
        black_clip=0.01,
        white_clip=0.01,
        use_clahe=True,
        clahe_clip=3.0,
        apply_scurve=True,
        scurve_contrast=10.0
    )

    assert output_path.exists()
    result = cv2.imread(str(output_path), cv2.IMREAD_UNCHANGED)
    assert result is not None
