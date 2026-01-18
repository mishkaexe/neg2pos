"""Tests for config/defaults.toml file."""

import tomllib
from pathlib import Path
import pytest


def test_defaults_toml_valid_syntax():
    """Test that defaults.toml has valid TOML syntax."""
    config_path = Path(__file__).parent.parent / "src" / "neg2pos" / "config" / "defaults.toml"

    with open(config_path, 'rb') as f:
        config = tomllib.load(f)

    # Should load without errors
    assert config is not None
    assert isinstance(config, dict)


def test_defaults_section_contains_required_parameters():
    """Test that defaults section contains all required parameters from PRD."""
    config_path = Path(__file__).parent.parent / "src" / "neg2pos" / "config" / "defaults.toml"

    with open(config_path, 'rb') as f:
        config = tomllib.load(f)

    # Check defaults section exists
    assert 'defaults' in config
    defaults = config['defaults']

    # Check all required parameters
    required_params = [
        'gamma', 'clahe', 'clahe_clip', 'scurve', 'scurve_contrast',
        'output_format', 'bit_depth', 'black_clip', 'white_clip'
    ]

    for param in required_params:
        assert param in defaults, f"Missing parameter: {param}"

    # Verify types and reasonable values
    assert isinstance(defaults['gamma'], float)
    assert 1.0 <= defaults['gamma'] <= 3.0

    assert isinstance(defaults['clahe'], bool)
    assert isinstance(defaults['clahe_clip'], float)
    assert defaults['clahe_clip'] > 0

    assert isinstance(defaults['scurve'], bool)
    assert isinstance(defaults['scurve_contrast'], float)
    assert defaults['scurve_contrast'] > 0

    assert isinstance(defaults['output_format'], str)
    assert defaults['output_format'] in ['tiff', 'jpeg', 'png']

    assert isinstance(defaults['bit_depth'], int)
    assert defaults['bit_depth'] in [8, 16]

    assert isinstance(defaults['black_clip'], float)
    assert 0.0 <= defaults['black_clip'] <= 0.5

    assert isinstance(defaults['white_clip'], float)
    assert 0.0 <= defaults['white_clip'] <= 0.5


def test_processing_section_exists():
    """Test that processing section contains required parameters."""
    config_path = Path(__file__).parent.parent / "src" / "neg2pos" / "config" / "defaults.toml"

    with open(config_path, 'rb') as f:
        config = tomllib.load(f)

    assert 'processing' in config
    processing = config['processing']

    assert 'max_workers' in processing
    assert isinstance(processing['max_workers'], int)
    assert processing['max_workers'] > 0

    assert 'preserve_metadata' in processing
    assert isinstance(processing['preserve_metadata'], bool)


def test_film_presets_use_realistic_values():
    """Test that film presets use realistic parameter values."""
    config_path = Path(__file__).parent.parent / "src" / "neg2pos" / "config" / "defaults.toml"

    with open(config_path, 'rb') as f:
        config = tomllib.load(f)

    assert 'film_presets' in config
    presets = config['film_presets']

    # Check B&W presets
    bw_presets = ['tri_x', 'hp5', 'tmax100', 'tmax400', 'delta400']

    for preset_name in bw_presets:
        assert preset_name in presets, f"Missing preset: {preset_name}"
        preset = presets[preset_name]

        # Each preset should have a description
        assert 'description' in preset
        assert isinstance(preset['description'], str)
        assert len(preset['description']) > 0

        # Check gamma values are realistic (1.5-3.0)
        assert 'gamma' in preset
        assert 1.5 <= preset['gamma'] <= 3.0

        # Check scurve_contrast is realistic (3.0-15.0)
        assert 'scurve_contrast' in preset
        assert 3.0 <= preset['scurve_contrast'] <= 15.0

        # Check clahe_clip is realistic (1.0-5.0)
        assert 'clahe_clip' in preset
        assert 1.0 <= preset['clahe_clip'] <= 5.0


def test_color_presets_marked_as_disabled():
    """Test that color presets are marked as disabled/future."""
    config_path = Path(__file__).parent.parent / "src" / "neg2pos" / "config" / "defaults.toml"

    with open(config_path, 'rb') as f:
        config = tomllib.load(f)

    presets = config['film_presets']

    # Color presets that should be disabled
    color_presets = ['portra400', 'ektar100']

    for preset_name in color_presets:
        assert preset_name in presets, f"Missing color preset: {preset_name}"
        preset = presets[preset_name]

        # Should have description mentioning future/color
        assert 'description' in preset
        assert 'color' in preset['description'].lower() or 'future' in preset['description'].lower()

        # Should be explicitly disabled
        assert 'enabled' in preset
        assert preset['enabled'] is False


def test_preset_descriptions_are_meaningful():
    """Test that preset descriptions contain film stock information."""
    config_path = Path(__file__).parent.parent / "src" / "neg2pos" / "config" / "defaults.toml"

    with open(config_path, 'rb') as f:
        config = tomllib.load(f)

    presets = config['film_presets']

    for preset_name, preset in presets.items():
        assert 'description' in preset
        desc = preset['description']

        # Description should be non-empty and contain useful info
        assert len(desc) > 10

        # Should mention brand or characteristic
        assert any(keyword in desc for keyword in [
            'Kodak', 'Ilford', 'contrast', 'grain', 'color', 'future', 'balanced'
        ])
