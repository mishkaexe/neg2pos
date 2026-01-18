"""Configuration loading and management."""

import sys
from pathlib import Path
from typing import Dict, Any, Optional

# Config file search paths (in priority order)
CONFIG_LOCATIONS = [
    Path.cwd() / "neg2pos.toml",  # Current directory
    Path.home() / ".config" / "neg2pos" / "config.toml",  # User config
    Path(__file__).parent / "defaults.toml",  # Package defaults
]


def load_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """
    Load configuration from TOML file.

    Search order:
    1. Explicit config_path if provided
    2. ./neg2pos.toml in current directory
    3. ~/.config/neg2pos/config.toml
    4. Package defaults.toml

    Args:
        config_path: Optional explicit path to config file

    Returns:
        Configuration dictionary

    Examples:
        >>> config = load_config()
        >>> config['defaults']['gamma']
        2.2
    """
    # Try tomllib (3.11+) or fallback to tomli (3.10)
    try:
        import tomllib
    except ImportError:
        try:
            import tomli as tomllib
        except ImportError:
            raise ImportError(
                "TOML support required. Install with: pip install tomli"
            )

    # Determine which config file to use
    if config_path is not None:
        paths_to_try = [config_path]
    else:
        paths_to_try = CONFIG_LOCATIONS

    for path in paths_to_try:
        if path.exists():
            with open(path, 'rb') as f:
                return tomllib.load(f)

    # No config found
    if config_path is not None:
        raise FileNotFoundError(f"Config file not found: {config_path}")

    # Return minimal defaults if no config file found
    return {
        'defaults': {
            'gamma': 2.2,
            'clahe': True,
            'clahe_clip': 2.0,
            'scurve': True,
            'scurve_contrast': 8.0,
        }
    }


def get_preset(preset_name: str, config: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Get film preset parameters.

    Args:
        preset_name: Name of film preset (e.g., "tri_x", "hp5")
        config: Optional config dict (loads default if not provided)

    Returns:
        Dictionary of preset parameters

    Raises:
        ValueError: If preset not found

    Examples:
        >>> params = get_preset("tri_x")
        >>> params['gamma']
        2.4
    """
    if config is None:
        config = load_config()

    presets = config.get('film_presets', {})

    if preset_name not in presets:
        available = ', '.join(presets.keys())
        raise ValueError(
            f"Unknown preset: {preset_name}. "
            f"Available: {available}"
        )

    preset = presets[preset_name]

    # Check if preset is enabled (for future color presets)
    if not preset.get('enabled', True):
        raise ValueError(
            f"Preset '{preset_name}' is not yet implemented: "
            f"{preset.get('description', 'No description')}"
        )

    return preset


def merge_configs(base: Dict, override: Dict) -> Dict:
    """
    Merge two config dictionaries, with override taking precedence.

    Args:
        base: Base configuration
        override: Override configuration

    Returns:
        Merged configuration
    """
    merged = base.copy()

    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            # Recursively merge nested dicts
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = value

    return merged


def list_presets(config: Optional[Dict] = None) -> Dict[str, str]:
    """
    List all available film presets with descriptions.

    Args:
        config: Optional config dict

    Returns:
        Dictionary mapping preset names to descriptions

    Examples:
        >>> presets = list_presets()
        >>> presets['tri_x']
        'Kodak Tri-X 400 (high contrast)'
    """
    if config is None:
        config = load_config()

    presets = config.get('film_presets', {})

    return {
        name: preset.get('description', 'No description')
        for name, preset in presets.items()
        if preset.get('enabled', True)
    }
