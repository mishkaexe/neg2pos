# Film Negative to Positive Converter: Complete Architecture Document

Converting film negatives to positives requires more than simple inversion—it demands understanding film physics, careful color space handling, and a multi-step processing pipeline. This document provides a complete, actionable blueprint for building a Python CLI tool that transforms iPhone-captured negatives into properly rendered positive images, starting with black and white and architected for future color negative support.

## Core algorithm: multiplicative inverse with gamma correction

The fundamental insight is that film negatives have a **logarithmic response to light**. Simple linear inversion (`255 - pixel`) produces flat, low-contrast results because it ignores film's characteristic curve. The physics-based approach uses multiplicative inversion:

```python
# Correct physics-based inversion formula
output = k × (1 / input_value) ^ p
# Where k = scaling coefficient, p = film response exponent (1.5-3.0)
```

For B&W negatives, the recommended processing pipeline is:

1. **Load image** → Preserve 16-bit depth if available
2. **Flat field correction** → Remove lightbox unevenness
3. **Histogram analysis** → Determine black/white points
4. **Inversion** → Apply `max_value - pixel` for B&W
5. **Gamma correction** → Apply γ = 2.2 for proper midtones
6. **CLAHE** (optional) → Local contrast enhancement
7. **Tone curve** → S-curve for film-like response
8. **Output conversion** → Apply sRGB profile

**For future color negative support**, the orange mask removal algorithm requires:

```python
# Aaron Buchler's density balance method (future implementation)
wb_multipliers = sample_film_border(image)  # Sample unexposed rebate
for channel in [r, g, b]:
    pixel[channel] *= wb_multipliers[channel]  # White balance
    pixel[channel] = pow(pixel[channel], density_balance[channel])  # Per-channel gamma
    pixel[channel] = 0.01 / pixel[channel]  # Division-based inversion
```

## Library stack: OpenCV core with Typer CLI

After evaluating major Python image processing libraries, the recommended stack balances performance, capability, and maintainability:

| Component | Library | Rationale |
|-----------|---------|-----------|
| **Core processing** | OpenCV (cv2) | Native 16-bit support, multi-threaded LUT, fastest histogram ops |
| **Exposure algorithms** | scikit-image | Scientific precision, built-in gamma/sigmoid/CLAHE |
| **File I/O + metadata** | Pillow + piexif | Best format support, EXIF preservation |
| **CLI framework** | Typer | Type hints → auto documentation, minimal boilerplate |
| **Progress/output** | Rich | Beautiful progress bars, formatted errors |

**Critical limitation**: Pillow does NOT support 16-bit multichannel RGB—only 8-bit for RGB or 16-bit grayscale. Use OpenCV for loading/processing high-bit-depth images:

```python
import cv2
import numpy as np

# Load preserving bit depth (critical for quality)
img = cv2.imread("negative.tiff", cv2.IMREAD_UNCHANGED)  # Returns 16-bit if available

# Fast gamma via LUT (8-bit only, use direct calc for 16-bit)
def apply_gamma_lut(img, gamma=2.2):
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 
                      for i in range(256)]).astype("uint8")
    return cv2.LUT(img, table)

# CLAHE for local contrast (apply to L channel in LAB space)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
l, a, b = cv2.split(lab)
l = clahe.apply(l)
result = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
```

## iPhone image handling: Display P3 and computational photography

iPhone cameras present specific challenges for negative scanning:

- **Default color space is Display P3** (25% larger gamut than sRGB)—ignoring this causes desaturated results
- **HEIC format is 10-bit** with aggressive compression
- **ProRAW (DNG)** offers 12-14 bit linear response, bypasses computational photography
- **Smart HDR/Deep Fusion** can create artifacts when scanning uniform light sources

**Recommended preprocessing for iPhone images**:

```python
from PIL import Image
import piexif

def preprocess_iphone_image(path):
    img = Image.open(path)
    
    # Handle EXIF orientation
    exif = piexif.load(str(path))
    orientation = exif.get('0th', {}).get(piexif.ImageIFD.Orientation, 1)
    
    rotation_map = {3: 180, 6: 270, 8: 90}
    if orientation in rotation_map:
        img = img.rotate(rotation_map[orientation], expand=True)
    
    # Convert Display P3 to sRGB if needed (ICC profile in image)
    if img.info.get('icc_profile'):
        # Use ImageCMS for proper color conversion
        pass
    
    return img
```

**Scanning recommendations for users** (document these in README):
- Use ProRAW if available (iPhone 12 Pro+)
- Lock exposure and white balance manually
- Use 1x main lens (best optical quality)
- Expose so film base appears white (+0.7 to +1.0 EV)

## Repository structure following src-layout

The **src/ layout** is required for proper pip installation behavior and prevents import confusion during development:

```
neg2pos/
├── src/
│   └── neg2pos/
│       ├── __init__.py           # Version, public API exports
│       ├── __main__.py           # python -m neg2pos entry point
│       ├── cli.py                # Typer CLI definitions
│       ├── core/
│       │   ├── __init__.py
│       │   ├── inversion.py      # Negative inversion algorithms
│       │   ├── histogram.py      # Histogram stretch, equalize, CLAHE
│       │   ├── gamma.py          # Gamma correction, sRGB transfer
│       │   ├── curves.py         # Tone curves, S-curves, LUTs
│       │   └── pipeline.py       # Processing pipeline orchestration
│       ├── io/
│       │   ├── __init__.py
│       │   ├── readers.py        # Image loading, format detection
│       │   ├── writers.py        # Output with quality/format options
│       │   └── metadata.py       # EXIF handling, color profiles
│       ├── utils/
│       │   ├── __init__.py
│       │   ├── color_space.py    # P3→sRGB, LAB conversions
│       │   └── validation.py     # Input validation, error messages
│       └── config/
│           ├── __init__.py
│           ├── settings.py       # Config loading hierarchy
│           └── defaults.toml     # Default parameters
├── tests/
│   ├── conftest.py               # Shared fixtures
│   ├── test_inversion.py
│   ├── test_histogram.py
│   ├── test_gamma.py
│   ├── test_curves.py
│   ├── test_cli.py
│   └── fixtures/
│       ├── synthetic_8bit.png    # 10x10 test images
│       └── synthetic_16bit.tiff
├── pyproject.toml
├── README.md
└── LICENSE
```

## Dependencies and pyproject.toml

```toml
[build-system]
requires = ["setuptools>=61.0", "setuptools-scm>=8.0"]
build-backend = "setuptools.build_meta"

[project]
name = "neg2pos"
dynamic = ["version"]
description = "Convert film negatives to positive images"
readme = "README.md"
license = "MIT"
requires-python = ">=3.10"
dependencies = [
    "typer>=0.9",
    "opencv-python>=4.8",
    "numpy>=1.24",
    "Pillow>=10.0",
    "piexif>=1.1",
    "rich>=13.0",
    "scikit-image>=0.21",
]

[project.optional-dependencies]
heif = ["pillow-heif>=0.15"]      # iPhone HEIC support
raw = ["rawpy>=0.18"]              # ProRAW/DNG support
dev = [
    "pytest>=7.4",
    "pytest-cov>=4.1",
    "pytest-mock>=3.12",
    "ruff>=0.1",
    "mypy>=1.7",
]

[project.scripts]
neg2pos = "neg2pos.cli:app"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra -q --cov=neg2pos --cov-report=term-missing"
pythonpath = ["src"]

[tool.coverage.run]
branch = true
source = ["src/neg2pos"]
omit = ["*/tests/*", "*/__main__.py"]

[tool.coverage.report]
exclude_lines = ["pragma: no cover", "if TYPE_CHECKING:"]

[tool.ruff]
line-length = 88
target-version = "py310"
src = ["src"]

[tool.ruff.lint]
select = ["E", "F", "I", "N", "W", "UP", "B", "C4", "SIM"]
```

## Mathematical algorithms with implementation

### Histogram stretching (auto levels)

Expands pixel range to use full 0-255 dynamic range:

```python
def histogram_stretch(img: np.ndarray, black_clip: float = 0.01, white_clip: float = 0.01) -> np.ndarray:
    """
    Stretch histogram to fill dynamic range, clipping percentiles.
    
    Args:
        img: Input image (grayscale or BGR)
        black_clip: Percentile to clip as black (0.01 = 1%)
        white_clip: Percentile to clip as white
    """
    if len(img.shape) == 3:
        # Process each channel independently
        return np.stack([histogram_stretch(img[:,:,c], black_clip, white_clip) 
                         for c in range(img.shape[2])], axis=2)
    
    flat = img.flatten()
    low = np.percentile(flat, black_clip * 100)
    high = np.percentile(flat, (1 - white_clip) * 100)
    
    # Avoid division by zero
    if high <= low:
        return img
    
    # Formula: out = (in - low) / (high - low) * max_val
    max_val = 65535 if img.dtype == np.uint16 else 255
    stretched = np.clip((img.astype(np.float32) - low) / (high - low) * max_val, 0, max_val)
    return stretched.astype(img.dtype)
```

### Gamma correction with sRGB transfer function

Film negatives require gamma correction to restore proper midtone brightness:

```python
def apply_gamma(img: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    """
    Apply gamma correction: output = input ^ (1/gamma)
    
    Gamma < 1: Brightens midtones (for dense negatives)
    Gamma > 1: Darkens midtones (for thin negatives)
    """
    max_val = 65535 if img.dtype == np.uint16 else 255
    normalized = img.astype(np.float32) / max_val
    corrected = np.power(normalized, 1.0 / gamma)
    return (corrected * max_val).astype(img.dtype)

def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """
    Apply sRGB transfer function for proper display encoding.
    
    Formula:
        if V <= 0.0031308: V_sRGB = 12.92 * V
        else: V_sRGB = 1.055 * V^(1/2.4) - 0.055
    """
    normalized = linear.astype(np.float32) / 255.0
    srgb = np.where(
        normalized <= 0.0031308,
        normalized * 12.92,
        1.055 * np.power(normalized, 1.0/2.4) - 0.055
    )
    return (np.clip(srgb, 0, 1) * 255).astype(np.uint8)
```

### S-curve for film-like tonal response

Creates natural highlight rolloff and shadow lift characteristic of optical prints:

```python
def sigmoid_curve(img: np.ndarray, contrast: float = 10.0, midpoint: float = 0.5) -> np.ndarray:
    """
    Apply sigmoid (S-curve) for film-like tonal response.
    
    Formula: f(x) = 1 / (1 + e^(-contrast * (x - midpoint)))
    
    Args:
        contrast: Steepness of curve (5-15 typical)
        midpoint: Center of curve (0.5 = middle gray)
    """
    max_val = 65535 if img.dtype == np.uint16 else 255
    normalized = img.astype(np.float32) / max_val
    
    # Apply sigmoid
    curved = 1.0 / (1.0 + np.exp(-contrast * (normalized - midpoint)))
    
    # Normalize output to 0-1 range
    curve_min = 1.0 / (1.0 + np.exp(-contrast * (0 - midpoint)))
    curve_max = 1.0 / (1.0 + np.exp(-contrast * (1 - midpoint)))
    curved = (curved - curve_min) / (curve_max - curve_min)
    
    return (curved * max_val).astype(img.dtype)
```

### Complete B&W negative processing pipeline

```python
import cv2
import numpy as np
from pathlib import Path

def process_bw_negative(
    input_path: Path,
    output_path: Path,
    gamma: float = 2.2,
    black_clip: float = 0.005,
    white_clip: float = 0.005,
    use_clahe: bool = True,
    clahe_clip: float = 2.0,
    apply_scurve: bool = True,
    scurve_contrast: float = 8.0,
) -> None:
    """
    Complete processing pipeline for B&W film negatives.
    """
    # 1. Load preserving bit depth
    img = cv2.imread(str(input_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not load image: {input_path}")
    
    # Convert to grayscale if color
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    max_val = 65535 if img.dtype == np.uint16 else 255
    
    # 2. Invert (negative to positive)
    img = max_val - img
    
    # 3. Histogram stretch
    img = histogram_stretch(img, black_clip, white_clip)
    
    # 4. Gamma correction
    if gamma != 1.0:
        img = apply_gamma(img, gamma)
    
    # 5. CLAHE for local contrast (convert to 8-bit for OpenCV CLAHE)
    if use_clahe:
        if img.dtype == np.uint16:
            img_8bit = (img / 256).astype(np.uint8)
            clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
            img_8bit = clahe.apply(img_8bit)
            img = img_8bit.astype(np.uint16) * 256
        else:
            clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
            img = clahe.apply(img)
    
    # 6. S-curve for film-like response
    if apply_scurve:
        img = sigmoid_curve(img, scurve_contrast, 0.5)
    
    # 7. Save output
    cv2.imwrite(str(output_path), img)
```

## CLI interface implementation

```python
# src/neg2pos/cli.py
import typer
from pathlib import Path
from typing import Optional
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

app = typer.Typer(
    name="neg2pos",
    help="Convert film negatives to positive images",
    add_completion=False,
)
console = Console()

@app.command()
def convert(
    input_path: Path = typer.Argument(..., help="Input negative image or directory"),
    output_path: Optional[Path] = typer.Option(None, "--output", "-o", help="Output path"),
    gamma: float = typer.Option(2.2, "--gamma", "-g", help="Gamma correction (1.8-2.4)"),
    clahe: bool = typer.Option(True, "--clahe/--no-clahe", help="Apply CLAHE"),
    clahe_clip: float = typer.Option(2.0, "--clahe-clip", help="CLAHE clip limit"),
    scurve: bool = typer.Option(True, "--scurve/--no-scurve", help="Apply S-curve"),
    contrast: float = typer.Option(8.0, "--contrast", "-c", help="S-curve contrast"),
    quality: int = typer.Option(95, "--quality", "-q", help="JPEG quality (1-100)"),
    format: str = typer.Option("tiff", "--format", "-f", help="Output format (tiff, jpeg, png)"),
):
    """
    Convert a B&W film negative to a positive image.
    
    Example:
        neg2pos negative.tiff -o positive.tiff --gamma 2.2 --clahe
    """
    from neg2pos.core.pipeline import process_bw_negative
    
    if output_path is None:
        output_path = input_path.with_stem(f"{input_path.stem}_positive")
    
    try:
        with console.status(f"Processing {input_path.name}..."):
            process_bw_negative(
                input_path=input_path,
                output_path=output_path,
                gamma=gamma,
                use_clahe=clahe,
                clahe_clip=clahe_clip,
                apply_scurve=scurve,
                scurve_contrast=contrast,
            )
        console.print(f"[green]✓[/green] {input_path.name} → {output_path.name}")
    except Exception as e:
        console.print(f"[red]✗[/red] Error: {e}")
        raise typer.Exit(1)

@app.command()
def batch(
    input_dir: Path = typer.Argument(..., help="Directory of negatives"),
    output_dir: Optional[Path] = typer.Option(None, "--output", "-o"),
    recursive: bool = typer.Option(False, "--recursive", "-r"),
):
    """Process all images in a directory."""
    # Implementation for batch processing
    pass

if __name__ == "__main__":
    app()
```

## Unit test strategy with pytest

### Test fixtures for synthetic images

```python
# tests/conftest.py
import pytest
import numpy as np
from PIL import Image
from pathlib import Path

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
    """Simulated B&W negative: inverted gradient with gamma."""
    gradient = np.tile(np.arange(256, dtype=np.uint8), (10, 1))
    return 255 - gradient  # Inverted

@pytest.fixture
def test_images_dir(tmp_path):
    """Create temporary directory with test images."""
    # Create 8-bit test image
    img_8bit = Image.fromarray(np.full((10, 10), 128, dtype=np.uint8), mode='L')
    img_8bit.save(tmp_path / "test_8bit.png")
    
    # Create 16-bit test image (as TIFF)
    arr_16bit = np.full((10, 10), 32768, dtype=np.uint16)
    Image.fromarray(arr_16bit).save(tmp_path / "test_16bit.tiff")
    
    return tmp_path
```

### Algorithm tests with numerical verification

```python
# tests/test_inversion.py
import numpy as np
import pytest
from neg2pos.core.inversion import invert_negative

def test_inversion_8bit_values(solid_gray_8bit):
    """Verify basic inversion: 128 → 127."""
    result = invert_negative(solid_gray_8bit)
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, 127)

def test_inversion_16bit_values(solid_gray_16bit):
    """Verify 16-bit inversion preserves precision."""
    result = invert_negative(solid_gray_16bit)
    assert result.dtype == np.uint16
    expected = 65535 - 32768
    np.testing.assert_array_equal(result, expected)

def test_inversion_is_reversible(gradient_image):
    """Verify double inversion returns original."""
    inverted = invert_negative(gradient_image)
    restored = invert_negative(inverted)
    np.testing.assert_array_equal(restored, gradient_image)

@pytest.mark.parametrize("value,expected", [
    (0, 255),
    (255, 0),
    (128, 127),
    (1, 254),
])
def test_inversion_specific_values(value, expected):
    """Verify specific value mappings."""
    from neg2pos.core.inversion import invert_negative
    img = np.array([[value]], dtype=np.uint8)
    result = invert_negative(img)
    assert result[0, 0] == expected
```

```python
# tests/test_gamma.py
import numpy as np
import pytest
from neg2pos.core.gamma import apply_gamma

def test_gamma_identity():
    """Gamma 1.0 should not change image."""
    img = np.array([[0, 128, 255]], dtype=np.uint8)
    result = apply_gamma(img, gamma=1.0)
    np.testing.assert_array_equal(result, img)

def test_gamma_brightens_midtones():
    """Gamma < 1 should brighten midtones."""
    img = np.array([[128]], dtype=np.uint8)
    result = apply_gamma(img, gamma=0.5)
    assert result[0, 0] > 128  # Midtones brighter

def test_gamma_preserves_extremes():
    """Gamma should not affect 0 and 255."""
    img = np.array([[0, 255]], dtype=np.uint8)
    result = apply_gamma(img, gamma=2.2)
    assert result[0, 0] == 0
    assert result[0, 1] == 255

def test_gamma_standard_value():
    """Test gamma 2.2 produces expected midtone."""
    # Middle gray (128) with gamma 2.2 should become ~186
    img = np.array([[128]], dtype=np.uint8)
    result = apply_gamma(img, gamma=2.2)
    expected = int(255 * (128/255) ** (1/2.2))  # ≈ 186
    assert abs(result[0, 0] - expected) <= 1
```

### Edge case and error handling tests

```python
# tests/test_edge_cases.py
import pytest
import numpy as np
from pathlib import Path
from neg2pos.io.readers import load_image

def test_empty_file_raises(tmp_path):
    """Empty file should raise clear error."""
    empty_file = tmp_path / "empty.png"
    empty_file.write_bytes(b"")
    
    with pytest.raises(ValueError, match="Could not load"):
        load_image(empty_file)

def test_corrupt_file_raises(tmp_path):
    """Truncated file should raise clear error."""
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"\x89PNG\r\n\x1a\n")  # PNG header only
    
    with pytest.raises(ValueError):
        load_image(corrupt)

def test_missing_file_raises():
    """Missing file should raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_image(Path("/nonexistent/image.png"))

def test_directory_as_input_raises(tmp_path):
    """Directory path should raise clear error."""
    with pytest.raises(ValueError, match="not a file"):
        load_image(tmp_path)

def test_single_pixel_image():
    """1x1 image should process without error."""
    from neg2pos.core.pipeline import process_bw_negative
    img = np.array([[128]], dtype=np.uint8)
    # Should not raise
    result = invert_negative(img)
    assert result.shape == (1, 1)

def test_zero_dimension_raises():
    """Zero-dimension array should raise."""
    from neg2pos.core.inversion import invert_negative
    empty = np.array([], dtype=np.uint8).reshape(0, 10)
    
    with pytest.raises(ValueError, match="empty"):
        invert_negative(empty)
```

### CLI integration tests

```python
# tests/test_cli.py
from typer.testing import CliRunner
from neg2pos.cli import app
import pytest

runner = CliRunner()

def test_convert_basic(test_images_dir, tmp_path):
    """Basic conversion completes successfully."""
    input_file = test_images_dir / "test_8bit.png"
    output_file = tmp_path / "output.png"
    
    result = runner.invoke(app, ["convert", str(input_file), "-o", str(output_file)])
    
    assert result.exit_code == 0
    assert output_file.exists()
    assert "✓" in result.stdout

def test_convert_missing_file():
    """Missing input file shows error."""
    result = runner.invoke(app, ["convert", "/nonexistent.png"])
    
    assert result.exit_code != 0
    assert "Error" in result.stdout or "not found" in result.stdout.lower()

def test_help_shows_options():
    """--help displays all options."""
    result = runner.invoke(app, ["convert", "--help"])
    
    assert result.exit_code == 0
    assert "--gamma" in result.stdout
    assert "--clahe" in result.stdout
    assert "--output" in result.stdout
```

## Configuration file structure

```toml
# ~/.config/neg2pos/config.toml

[defaults]
gamma = 2.2
clahe = true
clahe_clip = 2.0
scurve = true
scurve_contrast = 8.0
output_format = "tiff"
bit_depth = 16

[processing]
max_workers = 4
preserve_metadata = true

[film_presets.tri_x]
gamma = 2.4
scurve_contrast = 10.0
clahe_clip = 2.5

[film_presets.hp5]
gamma = 2.2
scurve_contrast = 7.0
clahe_clip = 2.0

[film_presets.tmax100]
gamma = 2.0
scurve_contrast = 6.0
clahe_clip = 1.5
```

## Implementation action items for Claude Code

Execute these discrete steps in order:

1. **Initialize project structure**: Create `neg2pos/` directory with src-layout, `pyproject.toml`, and empty `__init__.py` files

2. **Install dependencies**: `pip install opencv-python numpy Pillow piexif scikit-image typer rich pytest pytest-cov`

3. **Implement core/inversion.py**: Basic inversion function with 8-bit and 16-bit support

4. **Implement core/histogram.py**: `histogram_stretch()` with percentile clipping

5. **Implement core/gamma.py**: `apply_gamma()` and `linear_to_srgb()` functions

6. **Implement core/curves.py**: `sigmoid_curve()` S-curve implementation

7. **Implement core/pipeline.py**: `process_bw_negative()` orchestrating all steps

8. **Implement io/readers.py**: `load_image()` with OpenCV, format detection, error handling

9. **Implement io/writers.py**: `save_image()` with quality settings, format options

10. **Implement io/metadata.py**: EXIF reading/writing with piexif

11. **Implement cli.py**: Typer commands for `convert` and `batch`

12. **Create tests/conftest.py**: Synthetic image fixtures

13. **Create test files**: `test_inversion.py`, `test_gamma.py`, `test_histogram.py`, `test_cli.py`

14. **Add README.md**: Installation, usage examples, scanning tips for iPhone users

15. **Run tests**: `pytest --cov=neg2pos --cov-report=term-missing`

**Coverage target**: 80%+ overall, 90%+ for core algorithms. All algorithm functions should have parametrized tests verifying specific input/output values with `np.testing.assert_array_almost_equal()` for numerical accuracy.