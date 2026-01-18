"""Tests for CLI commands."""

import pytest
from pathlib import Path
from typer.testing import CliRunner
from neg2pos.cli import app
import numpy as np
import cv2


runner = CliRunner()


@pytest.fixture
def sample_negative(tmp_path):
    """Create a sample negative image for testing."""
    # Create a simple inverted gradient (negative)
    img = np.linspace(255, 0, 256, dtype=np.uint8).reshape(16, 16)
    img_path = tmp_path / "test_negative.tiff"
    cv2.imwrite(str(img_path), img)
    return img_path


@pytest.fixture
def sample_negatives_dir(tmp_path):
    """Create directory with multiple sample negatives."""
    neg_dir = tmp_path / "negatives"
    neg_dir.mkdir()

    for i in range(3):
        img = np.full((16, 16), 200 - i * 50, dtype=np.uint8)
        img_path = neg_dir / f"negative_{i:02d}.tiff"
        cv2.imwrite(str(img_path), img)

    return neg_dir


class TestConvertCommand:
    """Tests for convert command."""

    def test_convert_with_defaults(self, sample_negative, tmp_path):
        """Should convert image with default parameters."""
        result = runner.invoke(app, [
            "convert",
            str(sample_negative),
        ])

        assert result.exit_code == 0
        assert "OK" in result.stdout

        # Check output file was created
        expected_output = sample_negative.with_stem(
            f"{sample_negative.stem}_positive"
        ).with_suffix(".tiff")
        assert expected_output.exists()

    def test_convert_with_custom_output(self, sample_negative, tmp_path):
        """Should save to custom output path."""
        output_path = tmp_path / "custom_output.tiff"

        result = runner.invoke(app, [
            "convert",
            str(sample_negative),
            "--output", str(output_path),
        ])

        assert result.exit_code == 0
        assert output_path.exists()

    def test_convert_with_custom_gamma(self, sample_negative):
        """Should accept custom gamma parameter."""
        result = runner.invoke(app, [
            "convert",
            str(sample_negative),
            "--gamma", "2.4",
        ])

        assert result.exit_code == 0

    def test_convert_with_format_jpeg(self, sample_negative):
        """Should convert to JPEG format."""
        result = runner.invoke(app, [
            "convert",
            str(sample_negative),
            "--format", "jpeg",
            "--quality", "90",
        ])

        assert result.exit_code == 0

        expected_output = sample_negative.with_stem(
            f"{sample_negative.stem}_positive"
        ).with_suffix(".jpeg")
        assert expected_output.exists()

    def test_convert_with_preset(self, sample_negative):
        """Should apply film preset parameters."""
        result = runner.invoke(app, [
            "convert",
            str(sample_negative),
            "--preset", "tri_x",
        ])

        assert result.exit_code == 0
        assert "Using preset:" in result.stdout

    def test_convert_with_invalid_preset(self, sample_negative):
        """Should fail with invalid preset."""
        result = runner.invoke(app, [
            "convert",
            str(sample_negative),
            "--preset", "nonexistent_preset",
        ])

        assert result.exit_code == 1
        assert "ERROR:" in result.stdout

    def test_convert_with_clahe_disabled(self, sample_negative):
        """Should work with CLAHE disabled."""
        result = runner.invoke(app, [
            "convert",
            str(sample_negative),
            "--no-clahe",
        ])

        assert result.exit_code == 0

    def test_convert_with_scurve_disabled(self, sample_negative):
        """Should work with S-curve disabled."""
        result = runner.invoke(app, [
            "convert",
            str(sample_negative),
            "--no-scurve",
        ])

        assert result.exit_code == 0

    def test_convert_with_custom_clip_values(self, sample_negative):
        """Should accept custom black/white clip values."""
        result = runner.invoke(app, [
            "convert",
            str(sample_negative),
            "--black-clip", "0.01",
            "--white-clip", "0.01",
        ])

        assert result.exit_code == 0

    def test_convert_with_invalid_gamma(self, sample_negative):
        """Should fail with invalid gamma value."""
        result = runner.invoke(app, [
            "convert",
            str(sample_negative),
            "--gamma", "15.0",
        ])

        assert result.exit_code == 1
        assert "ERROR:" in result.stdout

    def test_convert_with_invalid_quality(self, sample_negative):
        """Should fail with invalid quality value."""
        result = runner.invoke(app, [
            "convert",
            str(sample_negative),
            "--quality", "150",
        ])

        assert result.exit_code == 1
        assert "ERROR:" in result.stdout

    def test_convert_with_invalid_clip_percentile(self, sample_negative):
        """Should fail with invalid clip percentile."""
        result = runner.invoke(app, [
            "convert",
            str(sample_negative),
            "--black-clip", "0.6",
        ])

        assert result.exit_code == 1
        assert "ERROR:" in result.stdout

    def test_convert_missing_file(self, tmp_path):
        """Should fail with missing input file."""
        nonexistent = tmp_path / "missing.tiff"

        result = runner.invoke(app, [
            "convert",
            str(nonexistent),
        ])

        assert result.exit_code != 0


class TestBatchCommand:
    """Tests for batch command."""

    def test_batch_basic(self, sample_negatives_dir, tmp_path):
        """Should process all files in directory."""
        result = runner.invoke(app, [
            "batch",
            str(sample_negatives_dir),
        ])

        assert result.exit_code == 0
        assert "Found 3 images" in result.stdout
        assert "Complete!" in result.stdout

        # Check output directory was created
        output_dir = sample_negatives_dir.parent / f"{sample_negatives_dir.name}_output"
        assert output_dir.exists()

        # Check output files exist
        output_files = list(output_dir.glob("*.tiff"))
        assert len(output_files) == 3

    def test_batch_with_custom_output(self, sample_negatives_dir, tmp_path):
        """Should save to custom output directory."""
        output_dir = tmp_path / "custom_output"

        result = runner.invoke(app, [
            "batch",
            str(sample_negatives_dir),
            "--output", str(output_dir),
        ])

        assert result.exit_code == 0
        assert output_dir.exists()
        assert len(list(output_dir.glob("*.tiff"))) == 3

    def test_batch_with_pattern(self, sample_negatives_dir):
        """Should filter files by pattern."""
        # This will match all tiff files
        result = runner.invoke(app, [
            "batch",
            str(sample_negatives_dir),
            "--pattern", "*.tiff",
        ])

        assert result.exit_code == 0
        assert "Found 3 images" in result.stdout

    def test_batch_with_preset(self, sample_negatives_dir):
        """Should apply preset to batch processing."""
        result = runner.invoke(app, [
            "batch",
            str(sample_negatives_dir),
            "--preset", "hp5",
        ])

        assert result.exit_code == 0
        assert "Using preset:" in result.stdout

    def test_batch_with_custom_format(self, sample_negatives_dir, tmp_path):
        """Should convert to specified format."""
        output_dir = tmp_path / "jpg_output"

        result = runner.invoke(app, [
            "batch",
            str(sample_negatives_dir),
            "--output", str(output_dir),
            "--format", "jpeg",
        ])

        assert result.exit_code == 0
        assert len(list(output_dir.glob("*.jpeg"))) == 3

    def test_batch_recursive(self, tmp_path):
        """Should process files recursively."""
        # Create nested structure
        base_dir = tmp_path / "base"
        base_dir.mkdir()
        sub_dir = base_dir / "subdir"
        sub_dir.mkdir()

        # Create images in both directories
        for i, dir_path in enumerate([base_dir, sub_dir]):
            img = np.full((16, 16), 200, dtype=np.uint8)
            img_path = dir_path / f"neg_{i}.tiff"
            cv2.imwrite(str(img_path), img)

        result = runner.invoke(app, [
            "batch",
            str(base_dir),
            "--recursive",
        ])

        assert result.exit_code == 0
        assert "Found 2 images" in result.stdout

    def test_batch_no_files_found(self, tmp_path):
        """Should fail when no files match pattern."""
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()

        result = runner.invoke(app, [
            "batch",
            str(empty_dir),
        ])

        assert result.exit_code == 1
        assert "No files matching" in result.stdout

    def test_batch_missing_directory(self, tmp_path):
        """Should fail with missing directory."""
        nonexistent = tmp_path / "missing"

        result = runner.invoke(app, [
            "batch",
            str(nonexistent),
        ])

        assert result.exit_code != 0


class TestPresetsCommand:
    """Tests for presets command."""

    def test_presets_lists_available(self):
        """Should list all available presets."""
        result = runner.invoke(app, ["presets"])

        assert result.exit_code == 0
        assert "Available Film Presets" in result.stdout
        assert "tri_x" in result.stdout.lower() or "Tri-X" in result.stdout
        assert "Use with:" in result.stdout

    def test_presets_shows_descriptions(self):
        """Should show preset descriptions."""
        result = runner.invoke(app, ["presets"])

        assert result.exit_code == 0
        # Should contain some description text
        assert "Kodak" in result.stdout or "Ilford" in result.stdout


class TestInfoCommand:
    """Tests for info command."""

    def test_info_displays_basic_info(self, sample_negative):
        """Should display image information."""
        result = runner.invoke(app, [
            "info",
            str(sample_negative),
        ])

        assert result.exit_code == 0
        assert "Image Info:" in result.stdout
        assert "Dimensions" in result.stdout
        assert "Bit Depth" in result.stdout
        assert "File Size" in result.stdout

    def test_info_shows_channels(self, sample_negative):
        """Should show number of channels."""
        result = runner.invoke(app, [
            "info",
            str(sample_negative),
        ])

        assert result.exit_code == 0
        assert "Channels" in result.stdout

    def test_info_missing_file(self, tmp_path):
        """Should fail with missing file."""
        nonexistent = tmp_path / "missing.tiff"

        result = runner.invoke(app, [
            "info",
            str(nonexistent),
        ])

        assert result.exit_code != 0


class TestHelpText:
    """Tests for command help text."""

    def test_main_help(self):
        """Should show main help text."""
        result = runner.invoke(app, ["--help"])

        assert result.exit_code == 0
        assert "Convert film negatives to positive images" in result.stdout
        assert "convert" in result.stdout
        assert "batch" in result.stdout
        assert "presets" in result.stdout
        assert "info" in result.stdout

    def test_convert_help(self):
        """Should show convert command help."""
        result = runner.invoke(app, ["convert", "--help"])

        assert result.exit_code == 0
        assert "Convert a B&W film negative" in result.stdout
        assert "--gamma" in result.stdout
        assert "--preset" in result.stdout
        assert "--format" in result.stdout

    def test_batch_help(self):
        """Should show batch command help."""
        result = runner.invoke(app, ["batch", "--help"])

        assert result.exit_code == 0
        assert "Process all images in a directory" in result.stdout
        assert "--recursive" in result.stdout
        assert "--pattern" in result.stdout

    def test_presets_help(self):
        """Should show presets command help."""
        result = runner.invoke(app, ["presets", "--help"])

        assert result.exit_code == 0
        assert "List available film presets" in result.stdout

    def test_info_help(self):
        """Should show info command help."""
        result = runner.invoke(app, ["info", "--help"])

        assert result.exit_code == 0
        assert "Display image information" in result.stdout


class TestExitCodes:
    """Tests for proper exit codes."""

    def test_success_returns_zero(self, sample_negative):
        """Successful operations should return exit code 0."""
        result = runner.invoke(app, [
            "convert",
            str(sample_negative),
        ])

        assert result.exit_code == 0

    def test_error_returns_one(self, tmp_path):
        """Errors should return exit code 1."""
        nonexistent = tmp_path / "missing.tiff"

        result = runner.invoke(app, [
            "convert",
            str(nonexistent),
        ])

        assert result.exit_code != 0
