"""Tests for input validation utilities."""

import pytest
from pathlib import Path
from neg2pos.utils.validation import (
    validate_gamma,
    validate_clip_percentile,
    validate_quality,
    validate_file_exists,
    validate_output_format,
    validate_batch_inputs,
)


class TestValidateGamma:
    """Tests for gamma validation."""

    def test_accepts_valid_range(self):
        """Should accept gamma values in typical range."""
        # Should not raise
        validate_gamma(1.8)
        validate_gamma(2.0)
        validate_gamma(2.2)
        validate_gamma(2.4)

    def test_accepts_edge_values(self):
        """Should accept edge values within valid range."""
        validate_gamma(0.1)
        validate_gamma(10.0)

    def test_rejects_negative(self):
        """Should reject negative gamma values."""
        with pytest.raises(ValueError, match="Gamma must be positive"):
            validate_gamma(-1.0)

    def test_rejects_zero(self):
        """Should reject zero gamma."""
        with pytest.raises(ValueError, match="Gamma must be positive"):
            validate_gamma(0.0)

    def test_warns_outside_typical_range(self):
        """Should raise error for values outside typical range."""
        with pytest.raises(ValueError, match="outside typical range"):
            validate_gamma(0.05)

        with pytest.raises(ValueError, match="outside typical range"):
            validate_gamma(15.0)


class TestValidateClipPercentile:
    """Tests for clip percentile validation."""

    def test_accepts_valid_values(self):
        """Should accept valid percentile values."""
        validate_clip_percentile(0.0)
        validate_clip_percentile(0.005)
        validate_clip_percentile(0.01)
        validate_clip_percentile(0.1)
        validate_clip_percentile(0.5)

    def test_rejects_values_above_half(self):
        """Should reject values > 0.5."""
        with pytest.raises(ValueError, match="must be in \\[0.0, 0.5\\]"):
            validate_clip_percentile(0.6)

        with pytest.raises(ValueError, match="clip more than half"):
            validate_clip_percentile(1.0)

    def test_rejects_negative_values(self):
        """Should reject negative values."""
        with pytest.raises(ValueError, match="must be in \\[0.0, 0.5\\]"):
            validate_clip_percentile(-0.1)

    def test_custom_parameter_name(self):
        """Should use custom name in error message."""
        with pytest.raises(ValueError, match="black_clip must be"):
            validate_clip_percentile(0.6, "black_clip")


class TestValidateQuality:
    """Tests for quality parameter validation."""

    def test_accepts_valid_quality(self):
        """Should accept quality values 1-100."""
        validate_quality(1)
        validate_quality(50)
        validate_quality(95)
        validate_quality(100)

    def test_rejects_out_of_range(self):
        """Should reject quality outside 1-100."""
        with pytest.raises(ValueError, match="Quality must be 1-100"):
            validate_quality(0)

        with pytest.raises(ValueError, match="Quality must be 1-100"):
            validate_quality(101)

    def test_rejects_float(self):
        """Should reject float values."""
        with pytest.raises(ValueError, match="Quality must be integer"):
            validate_quality(95.5)

    def test_rejects_string(self):
        """Should reject string values."""
        with pytest.raises(ValueError, match="Quality must be integer"):
            validate_quality("95")


class TestValidateFileExists:
    """Tests for file existence validation."""

    def test_accepts_existing_file(self, tmp_path):
        """Should accept existing file."""
        test_file = tmp_path / "test.txt"
        test_file.write_text("test")

        result = validate_file_exists(test_file)
        assert result == test_file
        assert isinstance(result, Path)

    def test_accepts_string_path(self, tmp_path):
        """Should accept string path and return Path object."""
        test_file = tmp_path / "test.txt"
        test_file.write_text("test")

        result = validate_file_exists(str(test_file))
        assert result == test_file
        assert isinstance(result, Path)

    def test_rejects_missing_file(self, tmp_path):
        """Should reject non-existent file."""
        missing = tmp_path / "missing.txt"

        with pytest.raises(FileNotFoundError, match="File not found"):
            validate_file_exists(missing)

    def test_rejects_directory(self, tmp_path):
        """Should reject directory path."""
        with pytest.raises(ValueError, match="Path is not a file"):
            validate_file_exists(tmp_path)


class TestValidateOutputFormat:
    """Tests for output format validation."""

    def test_accepts_valid_formats(self):
        """Should accept all supported formats."""
        assert validate_output_format("tiff") == "tiff"
        assert validate_output_format("tif") == "tif"
        assert validate_output_format("jpeg") == "jpeg"
        assert validate_output_format("jpg") == "jpg"
        assert validate_output_format("png") == "png"
        assert validate_output_format("bmp") == "bmp"

    def test_normalizes_uppercase(self):
        """Should normalize uppercase to lowercase."""
        assert validate_output_format("TIFF") == "tiff"
        assert validate_output_format("JPEG") == "jpeg"
        assert validate_output_format("PNG") == "png"

    def test_strips_leading_dot(self):
        """Should remove leading dot from format."""
        assert validate_output_format(".tiff") == "tiff"
        assert validate_output_format(".jpeg") == "jpeg"
        assert validate_output_format(".png") == "png"

    def test_normalizes_mixed_case_with_dot(self):
        """Should handle both case and dot normalization."""
        assert validate_output_format(".TIFF") == "tiff"
        assert validate_output_format(".JpEg") == "jpeg"

    def test_rejects_unsupported_format(self):
        """Should reject unsupported formats."""
        with pytest.raises(ValueError, match="Unsupported format: gif"):
            validate_output_format("gif")

        with pytest.raises(ValueError, match="Supported:"):
            validate_output_format("webp")


class TestValidateBatchInputs:
    """Tests for batch input validation."""

    def test_validates_all_files(self, tmp_path):
        """Should validate all files in batch."""
        files = []
        for i in range(3):
            f = tmp_path / f"test{i}.txt"
            f.write_text("test")
            files.append(f)

        result = validate_batch_inputs(files)
        assert len(result) == 3
        assert all(isinstance(p, Path) for p in result)

    def test_respects_min_count(self, tmp_path):
        """Should check minimum file count."""
        files = [tmp_path / "test.txt"]
        files[0].write_text("test")

        with pytest.raises(ValueError, match="Expected at least 5 files, got 1"):
            validate_batch_inputs(files, min_count=5)

    def test_collects_all_errors(self, tmp_path):
        """Should collect all validation errors."""
        # Create mix of valid and invalid files
        valid = tmp_path / "valid.txt"
        valid.write_text("test")

        missing1 = tmp_path / "missing1.txt"
        missing2 = tmp_path / "missing2.txt"

        files = [valid, missing1, missing2]

        with pytest.raises(ValueError, match="Batch validation failed") as exc_info:
            validate_batch_inputs(files)

        # Should mention both missing files
        error_msg = str(exc_info.value)
        assert "missing1.txt" in error_msg
        assert "missing2.txt" in error_msg

    def test_empty_list_with_default_min(self, tmp_path):
        """Should reject empty list with default min_count=1."""
        with pytest.raises(ValueError, match="Expected at least 1 files, got 0"):
            validate_batch_inputs([])

    def test_accepts_empty_list_with_zero_min(self):
        """Should accept empty list when min_count=0."""
        result = validate_batch_inputs([], min_count=0)
        assert result == []
