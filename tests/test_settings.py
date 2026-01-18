"""Tests for configuration loading and management."""

import pytest
import tempfile
from pathlib import Path

from neg2pos.config.settings import (
    load_config,
    get_preset,
    merge_configs,
    list_presets,
    CONFIG_LOCATIONS,
)


class TestLoadConfig:
    """Test configuration loading functionality."""

    def test_load_from_package_defaults(self):
        """Test loading from package defaults.toml."""
        config = load_config()

        # Should have defaults section
        assert 'defaults' in config
        assert config['defaults']['gamma'] == 2.2
        assert config['defaults']['clahe'] is True

    def test_load_from_custom_path(self, tmp_path):
        """Test loading from explicit custom path."""
        # Create a custom config file
        config_file = tmp_path / "custom.toml"
        config_file.write_text("""
[defaults]
gamma = 3.0
clahe = false
""")

        config = load_config(config_path=config_file)
        assert config['defaults']['gamma'] == 3.0
        assert config['defaults']['clahe'] is False

    def test_load_nonexistent_explicit_path_raises_error(self, tmp_path):
        """Test that loading from non-existent explicit path raises FileNotFoundError."""
        nonexistent = tmp_path / "does_not_exist.toml"

        with pytest.raises(FileNotFoundError, match="Config file not found"):
            load_config(config_path=nonexistent)

    def test_fallback_to_hardcoded_defaults(self, tmp_path, monkeypatch):
        """Test fallback to hardcoded defaults if no file found."""
        # Monkeypatch CONFIG_LOCATIONS to point to non-existent paths
        fake_locations = [
            tmp_path / "nonexistent1.toml",
            tmp_path / "nonexistent2.toml",
            tmp_path / "nonexistent3.toml",
        ]
        monkeypatch.setattr('neg2pos.config.settings.CONFIG_LOCATIONS', fake_locations)

        config = load_config()

        # Should return hardcoded defaults
        assert 'defaults' in config
        assert config['defaults']['gamma'] == 2.2
        assert config['defaults']['clahe'] is True
        assert config['defaults']['scurve'] is True

    def test_config_search_order(self, tmp_path, monkeypatch):
        """Test that config files are searched in priority order."""
        # Create config files in different locations
        cwd_config = tmp_path / "neg2pos.toml"
        cwd_config.write_text("""
[defaults]
gamma = 1.0
""")

        home_config = tmp_path / ".config" / "neg2pos" / "config.toml"
        home_config.parent.mkdir(parents=True)
        home_config.write_text("""
[defaults]
gamma = 2.0
""")

        defaults_config = tmp_path / "defaults.toml"
        defaults_config.write_text("""
[defaults]
gamma = 3.0
""")

        # Monkeypatch CONFIG_LOCATIONS
        monkeypatch.setattr('neg2pos.config.settings.CONFIG_LOCATIONS', [
            cwd_config,
            home_config,
            defaults_config,
        ])

        # Should load from cwd_config (first in order)
        config = load_config()
        assert config['defaults']['gamma'] == 1.0

        # Remove cwd config, should fall back to home config
        cwd_config.unlink()
        config = load_config()
        assert config['defaults']['gamma'] == 2.0

        # Remove home config, should fall back to defaults
        home_config.unlink()
        config = load_config()
        assert config['defaults']['gamma'] == 3.0


class TestGetPreset:
    """Test film preset retrieval."""

    def test_get_preset_returns_correct_params(self):
        """Test retrieving preset returns correct parameters."""
        params = get_preset("tri_x")

        assert params['gamma'] == 2.4
        assert params['scurve_contrast'] == 10.0
        assert params['clahe_clip'] == 2.5

    def test_get_preset_with_custom_config(self):
        """Test retrieving preset from custom config."""
        custom_config = {
            'film_presets': {
                'my_preset': {
                    'gamma': 1.5,
                    'description': 'My custom preset'
                }
            }
        }

        params = get_preset("my_preset", config=custom_config)
        assert params['gamma'] == 1.5

    def test_get_nonexistent_preset_raises_error(self):
        """Test that requesting non-existent preset raises ValueError."""
        with pytest.raises(ValueError, match="Unknown preset: nonexistent"):
            get_preset("nonexistent")

    def test_get_disabled_preset_raises_error(self):
        """Test that requesting disabled preset raises ValueError."""
        config = {
            'film_presets': {
                'disabled_preset': {
                    'enabled': False,
                    'description': 'Not yet implemented'
                }
            }
        }

        with pytest.raises(ValueError, match="not yet implemented"):
            get_preset("disabled_preset", config=config)

    def test_preset_enabled_defaults_to_true(self):
        """Test that presets without 'enabled' key are treated as enabled."""
        config = {
            'film_presets': {
                'enabled_preset': {
                    'gamma': 2.2,
                    # No 'enabled' key
                }
            }
        }

        # Should not raise error
        params = get_preset("enabled_preset", config=config)
        assert params['gamma'] == 2.2


class TestMergeConfigs:
    """Test configuration merging."""

    def test_merge_simple_override(self):
        """Test merging with simple value override."""
        base = {'gamma': 2.2, 'clahe': True}
        override = {'gamma': 3.0}

        merged = merge_configs(base, override)

        assert merged['gamma'] == 3.0
        assert merged['clahe'] is True

    def test_merge_nested_dicts(self):
        """Test recursive merging of nested dictionaries."""
        base = {
            'defaults': {
                'gamma': 2.2,
                'clahe': True
            }
        }
        override = {
            'defaults': {
                'gamma': 3.0
            }
        }

        merged = merge_configs(base, override)

        assert merged['defaults']['gamma'] == 3.0
        assert merged['defaults']['clahe'] is True

    def test_merge_new_keys(self):
        """Test merging adds new keys from override."""
        base = {'gamma': 2.2}
        override = {'clahe': True, 'scurve': False}

        merged = merge_configs(base, override)

        assert merged['gamma'] == 2.2
        assert merged['clahe'] is True
        assert merged['scurve'] is False

    def test_merge_does_not_modify_originals(self):
        """Test that merge doesn't modify input dictionaries."""
        base = {'gamma': 2.2}
        override = {'gamma': 3.0}

        merged = merge_configs(base, override)

        # Original base should be unchanged
        assert base['gamma'] == 2.2
        assert merged['gamma'] == 3.0


class TestListPresets:
    """Test preset listing functionality."""

    def test_list_presets_returns_descriptions(self):
        """Test listing presets returns name-to-description mapping."""
        presets = list_presets()

        assert 'tri_x' in presets
        assert 'hp5' in presets
        assert 'Kodak Tri-X' in presets['tri_x']

    def test_list_presets_excludes_disabled(self):
        """Test that disabled presets are not listed."""
        config = {
            'film_presets': {
                'enabled_preset': {
                    'enabled': True,
                    'description': 'Enabled preset'
                },
                'disabled_preset': {
                    'enabled': False,
                    'description': 'Disabled preset'
                }
            }
        }

        presets = list_presets(config=config)

        assert 'enabled_preset' in presets
        assert 'disabled_preset' not in presets

    def test_list_presets_includes_presets_without_enabled_key(self):
        """Test that presets without 'enabled' key are included."""
        config = {
            'film_presets': {
                'preset_without_enabled': {
                    'description': 'No enabled key'
                }
            }
        }

        presets = list_presets(config=config)

        assert 'preset_without_enabled' in presets

    def test_list_presets_handles_missing_description(self):
        """Test that presets without description get default text."""
        config = {
            'film_presets': {
                'no_desc': {
                    'gamma': 2.2
                }
            }
        }

        presets = list_presets(config=config)

        assert presets['no_desc'] == 'No description'
