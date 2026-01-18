"""Tests for README.md validation."""

import pytest
from pathlib import Path


def test_readme_exists():
    """Test that README.md file exists."""
    readme_path = Path(__file__).parent.parent / "README.md"
    assert readme_path.exists(), "README.md must exist"


def test_readme_has_installation_instructions():
    """Test that README includes installation instructions."""
    readme_path = Path(__file__).parent.parent / "README.md"
    content = readme_path.read_text()

    # Should have installation section
    assert "## Installation" in content
    assert "pip install neg2pos" in content
    assert "From source" in content
    assert "git clone" in content


def test_readme_has_usage_examples():
    """Test that README covers common usage scenarios."""
    readme_path = Path(__file__).parent.parent / "README.md"
    content = readme_path.read_text()

    # Should have Quick Start section
    assert "## Quick Start" in content

    # Should cover common scenarios
    assert "Convert a single negative" in content
    assert "Use a film preset" in content
    assert "Batch process" in content
    assert "Custom processing" in content

    # Should have concrete examples
    assert "neg2pos convert" in content
    assert "neg2pos batch" in content
    assert "--preset tri_x" in content


def test_readme_has_scanning_tips():
    """Test that README includes specific and actionable scanning tips."""
    readme_path = Path(__file__).parent.parent / "README.md"
    content = readme_path.read_text()

    # Should have scanning tips section
    assert "## Scanning Tips for iPhone Users" in content

    # Should have specific actionable tips
    assert "ProRAW" in content
    assert "Lock exposure" in content
    assert "AE/AF Lock" in content
    assert "1x main lens" in content
    assert "Lightbox" in content
    assert "5500K-6500K" in content

    # Should have recommended workflow
    assert "Recommended Workflow" in content


def test_readme_has_command_reference():
    """Test that README has complete command reference."""
    readme_path = Path(__file__).parent.parent / "README.md"
    content = readme_path.read_text()

    # Should have Command Reference section
    assert "## Command Reference" in content

    # Should document all main commands
    assert "### convert" in content
    assert "### batch" in content
    assert "### presets" in content
    assert "### info" in content

    # Should list command options
    assert "--gamma" in content
    assert "--clahe" in content
    assert "--scurve" in content
    assert "--output" in content
    assert "--format" in content


def test_readme_has_troubleshooting():
    """Test that README has helpful troubleshooting section."""
    readme_path = Path(__file__).parent.parent / "README.md"
    content = readme_path.read_text()

    # Should have Troubleshooting section
    assert "## Troubleshooting" in content

    # Should cover common issues
    assert "Images too dark" in content
    assert "Low contrast" in content
    assert "Grainy/noisy" in content
    assert "Color cast" in content

    # Should provide solutions
    assert "Increase gamma" in content
    assert "Reduce CLAHE" in content


def test_readme_has_technical_details():
    """Test that README explains technical details."""
    readme_path = Path(__file__).parent.parent / "README.md"
    content = readme_path.read_text()

    # Should have Technical Details section
    assert "## Technical Details" in content

    # Should explain algorithm
    assert "Algorithm" in content
    assert "logarithmic response" in content
    assert "Gamma correction" in content

    # Should explain processing pipeline
    assert "## Processing Pipeline" in content
    assert "Load" in content
    assert "Inversion" in content
    assert "Histogram stretch" in content


def test_readme_has_film_presets_info():
    """Test that README documents available film presets."""
    readme_path = Path(__file__).parent.parent / "README.md"
    content = readme_path.read_text()

    # Should have Film Presets section
    assert "## Film Presets" in content

    # Should list available presets
    assert "tri_x" in content
    assert "hp5" in content
    assert "tmax100" in content
    assert "tmax400" in content
    assert "delta400" in content

    # Should show how to use presets
    assert "neg2pos presets" in content


def test_readme_has_development_section():
    """Test that README includes development information."""
    readme_path = Path(__file__).parent.parent / "README.md"
    content = readme_path.read_text()

    # Should have Development section
    assert "## Development" in content

    # Should explain how to run tests
    assert "pytest" in content

    # Should explain linting
    assert "ruff" in content


def test_readme_has_license_and_contributing():
    """Test that README includes license and contributing info."""
    readme_path = Path(__file__).parent.parent / "README.md"
    content = readme_path.read_text()

    # Should have License section
    assert "## License" in content
    assert "MIT" in content

    # Should have Contributing section
    assert "## Contributing" in content


def test_readme_structure_is_clear():
    """Test that README has clear structure with proper headers."""
    readme_path = Path(__file__).parent.parent / "README.md"
    content = readme_path.read_text()

    # Should start with title
    assert content.startswith("# neg2pos:")

    # Should have description
    assert "Convert film negatives" in content

    # Should have Features section early
    lines = content.split('\n')
    features_line = next(i for i, line in enumerate(lines) if "## Features" in line)
    assert features_line < 20, "Features should appear early in README"
