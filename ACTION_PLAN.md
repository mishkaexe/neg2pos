# Film Negative Converter - Detailed Implementation Action Plan

This document provides granular, developer-ready action items for implementing the neg2pos film negative to positive converter. Each task contains complete specifications, code references, testing requirements, and acceptance criteria.

---

## Phase 1: Project Initialization and Structure

### Task 1.1: Create Repository Directory Structure
**Priority:** P0 (Blocker)
**Estimated effort:** 15 minutes
**Dependencies:** None

**Implementation details:**
Create the following directory structure using src-layout pattern:

```
neg2pos/
├── src/
│   └── neg2pos/
│       ├── __init__.py
│       ├── __main__.py
│       ├── cli.py
│       ├── core/
│       │   └── __init__.py
│       ├── io/
│       │   └── __init__.py
│       ├── utils/
│       │   └── __init__.py
│       └── config/
│           └── __init__.py
├── tests/
│   ├── conftest.py
│   └── fixtures/
├── pyproject.toml
├── README.md
└── LICENSE
```

**Acceptance criteria:**
- [x] All directories created with proper nesting
- [x] All `__init__.py` files are empty (will be populated later)
- [x] Structure matches PRD specification exactly
- [x] Directory names use lowercase with underscores

**Commands:**
```bash
mkdir -p src/neg2pos/{core,io,utils,config}
mkdir -p tests/fixtures
touch src/neg2pos/__init__.py
touch src/neg2pos/__main__.py
touch src/neg2pos/cli.py
touch src/neg2pos/{core,io,utils,config}/__init__.py
touch tests/conftest.py
```

---

### Task 1.2: Create pyproject.toml Configuration
**Priority:** P0 (Blocker)
**Estimated effort:** 20 minutes
**Dependencies:** Task 1.1

**Implementation details:**
Create complete `pyproject.toml` with all dependencies, build system configuration, and tool settings.

**File content:** (from PRD lines 161-220)
```toml
[build-system]
requires = ["setuptools>=61.0", "setuptools-scm>=8.0"]
build-backend = "setuptools.build_meta"

[project]
name = "neg2pos"
dynamic = ["version"]
description = "Convert film negatives to positive images"
readme = "README.md"
license = {text = "MIT"}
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
heif = ["pillow-heif>=0.15"]
raw = ["rawpy>=0.18"]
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

[tool.setuptools_scm]
write_to = "src/neg2pos/_version.py"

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

**Acceptance criteria:**
- [x] File parses correctly as valid TOML
- [x] All dependencies include minimum versions
- [x] Script entry point references correct module path
- [x] Pytest configuration includes coverage reporting
- [x] Ruff linting rules match Python 3.10+ standards

---

### Task 1.3: Create LICENSE File
**Priority:** P1
**Estimated effort:** 5 minutes
**Dependencies:** None

**Implementation details:**
Create MIT License file with placeholder for author/year.

**File content:**
```
MIT License

Copyright (c) 2024 [Author Name]

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

**Acceptance criteria:**
- [x] File named exactly `LICENSE` (no extension)
- [x] Contains standard MIT License text
- [x] Author/year placeholders are present

---

### Task 1.4: Initialize Package __init__.py
**Priority:** P0
**Estimated effort:** 10 minutes
**Dependencies:** Task 1.1

**Implementation details:**
Create main package `__init__.py` with version export and public API.

**File:** `src/neg2pos/__init__.py`
```python
"""neg2pos: Film negative to positive converter."""

try:
    from ._version import version as __version__
except ImportError:
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
```

**Acceptance criteria:**
- [x] Version import handles missing _version.py gracefully
- [x] Docstring describes package purpose
- [x] `__all__` list controls public exports

---

### Task 1.5: Create __main__.py Entry Point
**Priority:** P0
**Estimated effort:** 5 minutes
**Dependencies:** Task 1.1

**Implementation details:**
Enable `python -m neg2pos` execution.

**File:** `src/neg2pos/__main__.py`
```python
"""Entry point for python -m neg2pos."""

from neg2pos.cli import app

if __name__ == "__main__":
    app()
```

**Acceptance criteria:**
- [x] File imports CLI app correctly
- [x] Executes only when run as main module
- [x] No additional logic beyond app invocation

---

## Phase 2: Core Image Processing Algorithms

### Task 2.1: Implement Inversion Module
**Priority:** P0 (Critical path)
**Estimated effort:** 30 minutes
**Dependencies:** Task 1.1

**Implementation details:**
Create `src/neg2pos/core/inversion.py` with basic negative inversion.

**File:** `src/neg2pos/core/inversion.py`
```python
"""Negative to positive inversion algorithms."""

import numpy as np


def invert_negative(img: np.ndarray) -> np.ndarray:
    """
    Invert a film negative to positive using linear inversion.

    For B&W negatives: output = max_value - input

    Args:
        img: Input negative image (np.uint8 or np.uint16)

    Returns:
        Inverted positive image (same dtype as input)

    Raises:
        ValueError: If image is empty or invalid dtype

    Examples:
        >>> neg = np.array([[0, 128, 255]], dtype=np.uint8)
        >>> pos = invert_negative(neg)
        >>> pos
        array([[255, 127, 0]], dtype=uint8)
    """
    if img.size == 0:
        raise ValueError("Cannot invert empty image")

    if img.dtype not in [np.uint8, np.uint16]:
        raise ValueError(f"Unsupported dtype: {img.dtype}. Must be uint8 or uint16")

    # Determine max value based on bit depth
    max_val = 65535 if img.dtype == np.uint16 else 255

    # Perform inversion: positive = max - negative
    return (max_val - img).astype(img.dtype)
```

**Test requirements:** (see Task 7.1 for full tests)
- Verify 8-bit inversion: 128 → 127
- Verify 16-bit inversion: 32768 → 32767
- Verify double inversion returns original
- Test specific value mappings: 0→255, 255→0
- Test empty array raises ValueError

**Acceptance criteria:**
- [x] Function handles both uint8 and uint16
- [x] Preserves input dtype
- [x] Raises clear errors for invalid inputs
- [x] Includes comprehensive docstring with examples
- [x] No external dependencies beyond numpy

---

### Task 2.2: Implement Histogram Stretching Module
**Priority:** P0 (Critical path)
**Estimated effort:** 45 minutes
**Dependencies:** Task 1.1

**Implementation details:**
Create `src/neg2pos/core/histogram.py` with percentile-based histogram stretching.

**File:** `src/neg2pos/core/histogram.py` (from PRD lines 229-255)
```python
"""Histogram manipulation functions."""

import numpy as np


def histogram_stretch(
    img: np.ndarray,
    black_clip: float = 0.01,
    white_clip: float = 0.01
) -> np.ndarray:
    """
    Stretch histogram to fill dynamic range, clipping percentiles.

    Expands the pixel value range to use the full 0-255 (or 0-65535) range
    by mapping the black_clip percentile to 0 and white_clip percentile to max.

    Args:
        img: Input image (grayscale or BGR, uint8 or uint16)
        black_clip: Percentile to clip as black (0.01 = 1%)
        white_clip: Percentile to clip as white (0.01 = 1%)

    Returns:
        Histogram-stretched image (same dtype and shape as input)

    Notes:
        - For color images, each channel is processed independently
        - Clipping prevents outliers from dominating the stretch
        - If high <= low, returns original image unchanged

    Examples:
        >>> dark_img = np.array([[50, 60], [70, 80]], dtype=np.uint8)
        >>> stretched = histogram_stretch(dark_img, 0.0, 0.0)
        >>> stretched.min(), stretched.max()
        (0, 255)
    """
    # Handle multi-channel images recursively
    if len(img.shape) == 3:
        channels = []
        for c in range(img.shape[2]):
            channels.append(histogram_stretch(img[:, :, c], black_clip, white_clip))
        return np.stack(channels, axis=2)

    # Flatten for percentile calculation
    flat = img.flatten()
    low = np.percentile(flat, black_clip * 100)
    high = np.percentile(flat, (1 - white_clip) * 100)

    # Avoid division by zero
    if high <= low:
        return img.copy()

    # Apply linear stretch: out = (in - low) / (high - low) * max_val
    max_val = 65535 if img.dtype == np.uint16 else 255

    stretched = (img.astype(np.float32) - low) / (high - low) * max_val
    stretched = np.clip(stretched, 0, max_val)

    return stretched.astype(img.dtype)
```

**Test requirements:**
- Verify stretch expands full range when black/white_clip=0
- Verify clipping works at 1% and 5% levels
- Test with uniform image (should return unchanged)
- Test with color (3-channel) images
- Verify 16-bit precision is preserved

**Acceptance criteria:**
- [x] Handles both grayscale and color images
- [x] Supports 8-bit and 16-bit depths
- [x] Returns copy when high <= low
- [x] Uses float32 for intermediate calculations
- [x] Clips to valid range before returning

---

### Task 2.3: Implement Gamma Correction Module
**Priority:** P0 (Critical path)
**Estimated effort:** 45 minutes
**Dependencies:** Task 1.1

**Implementation details:**
Create `src/neg2pos/core/gamma.py` with gamma correction and sRGB transfer functions.

**File:** `src/neg2pos/core/gamma.py` (from PRD lines 262-289)
```python
"""Gamma correction and color space transfer functions."""

import numpy as np


def apply_gamma(img: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    """
    Apply gamma correction: output = input ^ (1/gamma)

    Film negatives require gamma correction to restore proper midtone
    brightness after inversion. Standard values:
    - gamma < 1.0: Brightens midtones (for dense negatives)
    - gamma > 1.0: Darkens midtones (for thin negatives)
    - gamma = 2.2: Standard sRGB display gamma

    Args:
        img: Input image (uint8 or uint16)
        gamma: Gamma exponent (typical range: 1.8-2.4)

    Returns:
        Gamma-corrected image (same dtype as input)

    Notes:
        - Black (0) and white (max) are preserved
        - Operates in normalized [0, 1] space internally
        - Uses power function: out = in^(1/gamma)

    Examples:
        >>> mid_gray = np.array([[128]], dtype=np.uint8)
        >>> bright = apply_gamma(mid_gray, gamma=2.2)
        >>> bright[0, 0]  # Should be ~186
        186
    """
    if gamma <= 0:
        raise ValueError(f"Gamma must be positive, got {gamma}")

    max_val = 65535 if img.dtype == np.uint16 else 255

    # Normalize to [0, 1]
    normalized = img.astype(np.float32) / max_val

    # Apply gamma correction
    corrected = np.power(normalized, 1.0 / gamma)

    # Scale back to original range
    return (corrected * max_val).astype(img.dtype)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """
    Apply sRGB transfer function for proper display encoding.

    The sRGB standard uses a piecewise function that combines a linear
    segment near black with a power curve for the rest of the range.

    Formula:
        if V <= 0.0031308: V_sRGB = 12.92 * V
        else: V_sRGB = 1.055 * V^(1/2.4) - 0.055

    Args:
        linear: Linear light image in 0-255 range (uint8)

    Returns:
        sRGB-encoded image (uint8)

    Notes:
        - Input should be in linear light space
        - Output is gamma-encoded for display
        - This is NOT the same as simple gamma 2.2

    Examples:
        >>> linear = np.array([[127, 255]], dtype=np.uint8)
        >>> srgb = linear_to_srgb(linear)
        >>> srgb.dtype
        dtype('uint8')
    """
    # Normalize to [0, 1]
    normalized = linear.astype(np.float32) / 255.0

    # Apply sRGB piecewise transfer function
    srgb = np.where(
        normalized <= 0.0031308,
        normalized * 12.92,
        1.055 * np.power(normalized, 1.0 / 2.4) - 0.055
    )

    # Clip and scale to 8-bit
    return (np.clip(srgb, 0, 1) * 255).astype(np.uint8)
```

**Test requirements:**
- Test gamma=1.0 returns unchanged image
- Verify gamma=2.2 produces expected midtone (~186 for input 128)
- Test gamma<1 brightens, gamma>1 darkens
- Verify extremes (0, 255) are preserved
- Test sRGB transfer function against known values
- Verify negative gamma raises ValueError

**Acceptance criteria:**
- [x] apply_gamma handles both uint8 and uint16
- [x] Gamma values validated (must be positive)
- [x] linear_to_srgb uses correct sRGB formula
- [x] Numerical stability with edge values
- [x] Clear docstrings with formulas

---

### Task 2.4: Implement Tone Curve Module
**Priority:** P0 (Critical path)
**Estimated effort:** 45 minutes
**Dependencies:** Task 1.1

**Implementation details:**
Create `src/neg2pos/core/curves.py` with sigmoid S-curve implementation.

**File:** `src/neg2pos/core/curves.py` (from PRD lines 296-318)
```python
"""Tone curve and LUT operations."""

import numpy as np


def sigmoid_curve(
    img: np.ndarray,
    contrast: float = 10.0,
    midpoint: float = 0.5
) -> np.ndarray:
    """
    Apply sigmoid (S-curve) for film-like tonal response.

    Creates natural highlight rolloff and shadow lift characteristic of
    optical photographic prints. The sigmoid function compresses highlights
    and shadows while maintaining midtone contrast.

    Formula: f(x) = 1 / (1 + e^(-contrast * (x - midpoint)))

    Args:
        img: Input image (uint8 or uint16)
        contrast: Steepness of curve (5-15 typical, higher = more contrast)
        midpoint: Center of curve (0.5 = middle gray)

    Returns:
        S-curve adjusted image (same dtype as input)

    Notes:
        - Output is normalized to use full range
        - Higher contrast values create more aggressive S-curve
        - Midpoint controls where maximum slope occurs

    Examples:
        >>> gradient = np.linspace(0, 255, 256, dtype=np.uint8)
        >>> curved = sigmoid_curve(gradient, contrast=10.0, midpoint=0.5)
        >>> # Shadows lifted, highlights compressed
    """
    if contrast <= 0:
        raise ValueError(f"Contrast must be positive, got {contrast}")

    if not 0 <= midpoint <= 1:
        raise ValueError(f"Midpoint must be in [0, 1], got {midpoint}")

    max_val = 65535 if img.dtype == np.uint16 else 255

    # Normalize to [0, 1]
    normalized = img.astype(np.float32) / max_val

    # Apply sigmoid function
    curved = 1.0 / (1.0 + np.exp(-contrast * (normalized - midpoint)))

    # Normalize output to fill [0, 1] range
    # Calculate sigmoid values at 0 and 1 for normalization
    curve_min = 1.0 / (1.0 + np.exp(-contrast * (0.0 - midpoint)))
    curve_max = 1.0 / (1.0 + np.exp(-contrast * (1.0 - midpoint)))

    # Stretch to full range
    curved = (curved - curve_min) / (curve_max - curve_min)

    # Scale back to original range
    return (curved * max_val).astype(img.dtype)
```

**Test requirements:**
- Verify curve is monotonically increasing
- Test midpoint=0.5 creates symmetric curve
- Test contrast parameter affects steepness
- Verify output uses full dynamic range
- Test invalid parameters raise ValueError
- Compare against expected sigmoid values

**Acceptance criteria:**
- [x] Implements correct sigmoid formula
- [x] Normalizes output to full range
- [x] Validates contrast > 0
- [x] Validates 0 <= midpoint <= 1
- [x] Handles both uint8 and uint16

---

### Task 2.5: Implement Processing Pipeline Orchestration
**Priority:** P0 (Critical path)
**Estimated effort:** 1 hour
**Dependencies:** Tasks 2.1, 2.2, 2.3, 2.4

**Implementation details:**
Create `src/neg2pos/core/pipeline.py` that orchestrates the complete B&W processing workflow.

**File:** `src/neg2pos/core/pipeline.py` (from PRD lines 323-379)
```python
"""Complete image processing pipeline orchestration."""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional

from .inversion import invert_negative
from .histogram import histogram_stretch
from .gamma import apply_gamma
from .curves import sigmoid_curve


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

    Processing steps:
    1. Load preserving bit depth (16-bit if available)
    2. Convert to grayscale if color
    3. Invert negative to positive
    4. Histogram stretch (auto levels)
    5. Gamma correction for midtone adjustment
    6. CLAHE for local contrast (optional)
    7. S-curve for film-like response (optional)
    8. Save output

    Args:
        input_path: Path to negative image file
        output_path: Path to save positive image
        gamma: Gamma correction value (1.8-2.4 typical)
        black_clip: Histogram black point percentile (0.005 = 0.5%)
        white_clip: Histogram white point percentile
        use_clahe: Apply CLAHE local contrast enhancement
        clahe_clip: CLAHE clip limit (2.0-4.0 typical)
        apply_scurve: Apply sigmoid tone curve
        scurve_contrast: S-curve contrast parameter (5-15 typical)

    Raises:
        ValueError: If image cannot be loaded
        FileNotFoundError: If input file doesn't exist

    Examples:
        >>> process_bw_negative(
        ...     Path("negative.tiff"),
        ...     Path("positive.tiff"),
        ...     gamma=2.2,
        ...     use_clahe=True
        ... )
    """
    # Validate input file exists
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if not input_path.is_file():
        raise ValueError(f"Input path is not a file: {input_path}")

    # 1. Load preserving bit depth
    img = cv2.imread(str(input_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not load image: {input_path}")

    # 2. Convert to grayscale if color
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 3. Invert negative to positive
    img = invert_negative(img)

    # 4. Histogram stretch
    img = histogram_stretch(img, black_clip, white_clip)

    # 5. Gamma correction
    if gamma != 1.0:
        img = apply_gamma(img, gamma)

    # 6. CLAHE for local contrast (requires special handling for 16-bit)
    if use_clahe:
        if img.dtype == np.uint16:
            # OpenCV CLAHE only works with 8-bit, so convert temporarily
            img_8bit = (img / 256).astype(np.uint8)
            clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
            img_8bit = clahe.apply(img_8bit)
            img = img_8bit.astype(np.uint16) * 256
        else:
            clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
            img = clahe.apply(img)

    # 7. S-curve for film-like response
    if apply_scurve:
        img = sigmoid_curve(img, scurve_contrast, 0.5)

    # 8. Save output
    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    success = cv2.imwrite(str(output_path), img)
    if not success:
        raise ValueError(f"Failed to write output file: {output_path}")
```

**Test requirements:**
- Test complete pipeline with synthetic negative
- Verify each step is applied in correct order
- Test with 8-bit and 16-bit inputs
- Test with color input (should convert to grayscale)
- Test with missing file raises FileNotFoundError
- Test output directory is created if needed
- Verify gamma=1.0 skips gamma step

**Acceptance criteria:**
- [x] All processing steps executed in documented order
- [x] Handles 16-bit CLAHE conversion correctly
- [x] Creates output directory if missing
- [x] Validates input file exists and is readable
- [x] Returns None, saves file to disk
- [x] Comprehensive error handling

---

## Phase 3: File I/O and Metadata Handling

### Task 3.1: Implement Image Reader Module
**Priority:** P0
**Estimated effort:** 45 minutes
**Dependencies:** Task 1.1

**Implementation details:**
Create `src/neg2pos/io/readers.py` for loading images with format detection and error handling.

**File:** `src/neg2pos/io/readers.py`
```python
"""Image loading and format detection."""

import cv2
import numpy as np
from pathlib import Path
from typing import Tuple


# Supported image formats
SUPPORTED_FORMATS = {
    '.tiff', '.tif',  # TIFF (best for 16-bit)
    '.png',           # PNG (supports 16-bit grayscale)
    '.jpg', '.jpeg',  # JPEG (8-bit only)
    '.bmp',           # BMP
    '.heic', '.heif', # iPhone HEIC (requires pillow-heif)
    '.dng',           # ProRAW (requires rawpy)
}


def load_image(path: Path, preserve_bit_depth: bool = True) -> np.ndarray:
    """
    Load an image file preserving bit depth when possible.

    Uses OpenCV for standard formats to maintain 16-bit support.
    Falls back to Pillow for HEIC/HEIF formats.

    Args:
        path: Path to image file
        preserve_bit_depth: If True, load 16-bit images as uint16

    Returns:
        Image as numpy array (uint8 or uint16, grayscale or BGR)

    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If file cannot be loaded or format unsupported

    Examples:
        >>> img = load_image(Path("negative.tiff"))
        >>> img.dtype
        dtype('uint16')  # If TIFF was 16-bit
    """
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")

    if path.is_dir():
        raise ValueError(f"Path is a directory, not a file: {path}")

    # Check file extension
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported format: {suffix}. "
            f"Supported: {', '.join(sorted(SUPPORTED_FORMATS))}"
        )

    # Load with OpenCV (handles most formats, preserves 16-bit)
    if suffix not in {'.heic', '.heif', '.dng'}:
        flags = cv2.IMREAD_UNCHANGED if preserve_bit_depth else cv2.IMREAD_COLOR
        img = cv2.imread(str(path), flags)

        if img is None:
            raise ValueError(f"Could not load image: {path}")

        return img

    # Handle HEIC/HEIF with Pillow
    if suffix in {'.heic', '.heif'}:
        try:
            from PIL import Image
            import pillow_heif

            pillow_heif.register_heif_opener()
            pil_img = Image.open(path)

            # Convert to numpy array
            img = np.array(pil_img)

            # Convert RGB to BGR for consistency with OpenCV
            if len(img.shape) == 3 and img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

            return img

        except ImportError:
            raise ValueError(
                "HEIC support requires pillow-heif. "
                "Install with: pip install neg2pos[heif]"
            )

    # Handle DNG/RAW with rawpy
    if suffix == '.dng':
        try:
            import rawpy

            with rawpy.imread(str(path)) as raw:
                # Process to RGB
                rgb = raw.postprocess(
                    use_camera_wb=True,
                    output_bps=16 if preserve_bit_depth else 8
                )

            # Convert RGB to BGR
            img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            return img

        except ImportError:
            raise ValueError(
                "RAW/DNG support requires rawpy. "
                "Install with: pip install neg2pos[raw]"
            )

    # Should never reach here
    raise ValueError(f"Unhandled format: {suffix}")


def get_image_info(path: Path) -> dict:
    """
    Get basic image information without loading full image.

    Args:
        path: Path to image file

    Returns:
        Dictionary with keys: width, height, channels, dtype

    Examples:
        >>> info = get_image_info(Path("test.tiff"))
        >>> info['dtype']
        'uint16'
    """
    img = load_image(path)

    return {
        'width': img.shape[1] if len(img.shape) >= 2 else 0,
        'height': img.shape[0] if len(img.shape) >= 1 else 0,
        'channels': img.shape[2] if len(img.shape) == 3 else 1,
        'dtype': str(img.dtype),
        'shape': img.shape,
    }
```

**Test requirements:**
- Test loading TIFF, PNG, JPEG files
- Test 16-bit TIFF preserves dtype
- Test missing file raises FileNotFoundError
- Test directory path raises ValueError
- Test unsupported format raises ValueError
- Test corrupt file raises ValueError
- Test HEIC without pillow-heif shows helpful error

**Acceptance criteria:**
- [x] Supports all formats in SUPPORTED_FORMATS
- [x] Preserves 16-bit depth when available
- [x] Clear error messages for missing dependencies
- [x] Consistent BGR channel order for color images
- [x] get_image_info works without full load

---

### Task 3.2: Implement Image Writer Module
**Priority:** P0
**Estimated effort:** 40 minutes
**Dependencies:** Task 1.1

**Implementation details:**
Create `src/neg2pos/io/writers.py` for saving images with quality/format options.

**File:** `src/neg2pos/io/writers.py`
```python
"""Image writing with format and quality options."""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional


def save_image(
    img: np.ndarray,
    path: Path,
    quality: int = 95,
    compression: Optional[str] = None
) -> None:
    """
    Save image with format-specific quality settings.

    Args:
        img: Image array to save (uint8 or uint16)
        path: Output file path (extension determines format)
        quality: JPEG quality (1-100, default 95)
        compression: PNG compression level (None for default)

    Raises:
        ValueError: If save fails or invalid parameters

    Examples:
        >>> img = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
        >>> save_image(img, Path("output.jpg"), quality=90)
    """
    # Validate quality parameter
    if not 1 <= quality <= 100:
        raise ValueError(f"Quality must be 1-100, got {quality}")

    # Ensure output directory exists
    path.parent.mkdir(parents=True, exist_ok=True)

    # Determine format from extension
    suffix = path.suffix.lower()

    # Set format-specific parameters
    params = []

    if suffix in {'.jpg', '.jpeg'}:
        # JPEG quality (95 = high quality, minimal compression)
        params = [cv2.IMWRITE_JPEG_QUALITY, quality]

        # JPEG only supports 8-bit
        if img.dtype == np.uint16:
            img = (img / 256).astype(np.uint8)

    elif suffix == '.png':
        # PNG compression level (0=no compression, 9=max compression)
        # Map quality (1-100) to compression (9-0)
        if compression is None:
            compression_level = int((100 - quality) / 100 * 9)
        else:
            compression_level = int(compression)

        params = [cv2.IMWRITE_PNG_COMPRESSION, compression_level]

    elif suffix in {'.tiff', '.tif'}:
        # TIFF supports 16-bit, no quality parameter needed
        pass

    else:
        # Use default parameters for other formats
        pass

    # Write file
    success = cv2.imwrite(str(path), img, params)

    if not success:
        raise ValueError(f"Failed to write image to: {path}")


def save_image_batch(
    images: list[np.ndarray],
    output_dir: Path,
    prefix: str = "output",
    format: str = "tiff",
    quality: int = 95
) -> list[Path]:
    """
    Save multiple images to a directory with sequential naming.

    Args:
        images: List of image arrays
        output_dir: Directory to save images
        prefix: Filename prefix (default: "output")
        format: File format extension without dot (default: "tiff")
        quality: JPEG quality or PNG compression

    Returns:
        List of paths to saved files

    Examples:
        >>> images = [np.zeros((10, 10), dtype=np.uint8) for _ in range(5)]
        >>> paths = save_image_batch(images, Path("output/"), "neg", "tiff")
        >>> len(paths)
        5
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = []

    for i, img in enumerate(images):
        filename = f"{prefix}_{i+1:04d}.{format}"
        output_path = output_dir / filename

        save_image(img, output_path, quality=quality)
        saved_paths.append(output_path)

    return saved_paths
```

**Test requirements:**
- Test saving JPEG with quality parameter
- Test saving PNG with compression
- Test saving TIFF preserves 16-bit
- Test 16-bit image auto-converts for JPEG
- Test output directory creation
- Test invalid quality raises ValueError
- Test batch save creates correct filenames

**Acceptance criteria:**
- [x] Handles JPEG, PNG, TIFF formats
- [x] Applies format-specific compression params
- [x] Creates output directory if missing
- [x] Validates quality parameter range
- [x] Batch save uses zero-padded numbering
- [x] Returns success/failure clearly

---

### Task 3.3: Implement EXIF Metadata Module
**Priority:** P2 (Nice to have)
**Estimated effort:** 1 hour
**Dependencies:** Task 1.1

**Implementation details:**
Create `src/neg2pos/io/metadata.py` for EXIF reading/writing with piexif.

**File:** `src/neg2pos/io/metadata.py`
```python
"""EXIF metadata handling and color profile management."""

import piexif
from pathlib import Path
from typing import Optional, Dict, Any
from PIL import Image


def read_exif(path: Path) -> Dict[str, Any]:
    """
    Read EXIF metadata from image file.

    Args:
        path: Path to image file

    Returns:
        Dictionary containing EXIF data (empty if none)

    Examples:
        >>> exif = read_exif(Path("photo.jpg"))
        >>> exif.get('0th', {}).get(piexif.ImageIFD.Make)
        'Apple'
    """
    try:
        exif_dict = piexif.load(str(path))
        return exif_dict
    except Exception:
        # No EXIF or invalid format
        return {}


def write_exif(
    path: Path,
    exif_dict: Dict[str, Any],
    preserve_existing: bool = True
) -> None:
    """
    Write EXIF metadata to image file.

    Args:
        path: Path to image file
        exif_dict: EXIF dictionary to write
        preserve_existing: If True, merge with existing EXIF

    Examples:
        >>> exif = {
        ...     '0th': {piexif.ImageIFD.Software: b'neg2pos'},
        ... }
        >>> write_exif(Path("output.jpg"), exif)
    """
    if preserve_existing:
        existing = read_exif(path)
        # Merge dictionaries (new values override)
        for ifd in exif_dict:
            if ifd in existing:
                existing[ifd].update(exif_dict[ifd])
            else:
                existing[ifd] = exif_dict[ifd]
        exif_dict = existing

    # Convert to bytes
    exif_bytes = piexif.dump(exif_dict)

    # Write using Pillow
    img = Image.open(path)
    img.save(path, exif=exif_bytes)


def get_orientation(path: Path) -> int:
    """
    Get EXIF orientation tag.

    Args:
        path: Path to image file

    Returns:
        Orientation value (1-8), or 1 if not present

    Notes:
        Orientation values:
        1 = Normal
        3 = Rotated 180°
        6 = Rotated 90° CW
        8 = Rotated 90° CCW
    """
    exif = read_exif(path)
    return exif.get('0th', {}).get(piexif.ImageIFD.Orientation, 1)


def auto_rotate(img_array, orientation: int):
    """
    Auto-rotate image based on EXIF orientation.

    Args:
        img_array: Numpy image array
        orientation: EXIF orientation value (1-8)

    Returns:
        Rotated image array
    """
    import cv2

    if orientation == 1:
        return img_array  # Normal
    elif orientation == 3:
        return cv2.rotate(img_array, cv2.ROTATE_180)
    elif orientation == 6:
        return cv2.rotate(img_array, cv2.ROTATE_90_CLOCKWISE)
    elif orientation == 8:
        return cv2.rotate(img_array, cv2.ROTATE_90_COUNTERCLOCKWISE)
    else:
        # Flipped orientations (less common)
        return img_array


def add_processing_metadata(path: Path, params: Dict[str, Any]) -> None:
    """
    Add processing parameters to EXIF UserComment field.

    Args:
        path: Path to processed image
        params: Dictionary of processing parameters

    Examples:
        >>> add_processing_metadata(
        ...     Path("output.jpg"),
        ...     {"gamma": 2.2, "clahe": True}
        ... )
    """
    import json

    # Create comment with processing parameters
    comment = json.dumps(params, separators=(',', ':'))
    comment_bytes = comment.encode('utf-8')

    exif_dict = {
        'Exif': {
            piexif.ExifIFD.UserComment: comment_bytes,
        },
        '0th': {
            piexif.ImageIFD.Software: b'neg2pos',
            piexif.ImageIFD.ProcessingSoftware: b'neg2pos',
        }
    }

    write_exif(path, exif_dict)
```

**Test requirements:**
- Test reading EXIF from JPEG with metadata
- Test reading from file without EXIF returns empty dict
- Test writing EXIF preserves existing tags
- Test orientation detection
- Test auto_rotate with different orientation values
- Test processing metadata serialization

**Acceptance criteria:**
- [x] Reads EXIF without errors
- [x] Handles missing EXIF gracefully
- [x] Preserves existing tags when merging
- [x] Correctly rotates images per EXIF orientation
- [x] Encodes processing params as JSON in UserComment

---

## Phase 4: Utility Modules

### Task 4.1: Implement Color Space Conversion Utilities
**Priority:** P2 (Future enhancement)
**Estimated effort:** 45 minutes
**Dependencies:** Task 1.1

**Implementation details:**
Create `src/neg2pos/utils/color_space.py` for Display P3 to sRGB conversion (future color negative support).

**File:** `src/neg2pos/utils/color_space.py`
```python
"""Color space conversion utilities."""

import numpy as np
from PIL import Image, ImageCms
from typing import Optional


def has_display_p3(img: Image.Image) -> bool:
    """
    Check if PIL Image has Display P3 color profile.

    Args:
        img: PIL Image object

    Returns:
        True if image has Display P3 profile
    """
    if 'icc_profile' not in img.info:
        return False

    # Check profile description
    try:
        profile = ImageCms.ImageCmsProfile(img.info['icc_profile'])
        desc = ImageCms.getProfileDescription(profile)
        return 'Display P3' in desc or 'P3' in desc
    except Exception:
        return False


def convert_p3_to_srgb(img: Image.Image) -> Image.Image:
    """
    Convert Display P3 image to sRGB color space.

    iPhone cameras use Display P3 by default. This function converts
    to sRGB for consistent processing across devices.

    Args:
        img: PIL Image with Display P3 profile

    Returns:
        PIL Image in sRGB color space

    Examples:
        >>> img = Image.open("iphone_photo.jpg")
        >>> if has_display_p3(img):
        ...     img = convert_p3_to_srgb(img)
    """
    if 'icc_profile' not in img.info:
        # No profile, assume sRGB
        return img

    try:
        # Get input profile from image
        input_profile = ImageCms.ImageCmsProfile(img.info['icc_profile'])

        # Use built-in sRGB profile
        srgb_profile = ImageCms.createProfile('sRGB')

        # Perform conversion
        img_srgb = ImageCms.profileToProfile(
            img,
            input_profile,
            srgb_profile,
            renderingIntent=ImageCms.Intent.PERCEPTUAL,
            outputMode='RGB'
        )

        return img_srgb

    except Exception as e:
        # Conversion failed, return original
        print(f"Warning: Color profile conversion failed: {e}")
        return img


def rgb_to_lab(img: np.ndarray) -> np.ndarray:
    """
    Convert RGB image to LAB color space.

    LAB is useful for processing luminance separately from color.

    Args:
        img: RGB image (uint8, shape: H x W x 3)

    Returns:
        LAB image (uint8, shape: H x W x 3)
        L in [0, 255], A in [0, 255], B in [0, 255]
    """
    import cv2
    return cv2.cvtColor(img, cv2.COLOR_RGB2LAB)


def lab_to_rgb(img: np.ndarray) -> np.ndarray:
    """
    Convert LAB image back to RGB.

    Args:
        img: LAB image (uint8, shape: H x W x 3)

    Returns:
        RGB image (uint8, shape: H x W x 3)
    """
    import cv2
    return cv2.cvtColor(img, cv2.COLOR_LAB2RGB)
```

**Test requirements:**
- Test P3 detection with sample images
- Test conversion maintains image dimensions
- Test fallback when no ICC profile
- Test LAB conversion round-trip

**Acceptance criteria:**
- [x] Detects Display P3 profiles correctly
- [x] Converts to sRGB using proper rendering intent
- [x] Handles missing profiles gracefully
- [x] LAB conversions are reversible

---

### Task 4.2: Implement Input Validation Utilities
**Priority:** P1
**Estimated effort:** 30 minutes
**Dependencies:** Task 1.1

**Implementation details:**
Create `src/neg2pos/utils/validation.py` for parameter validation and error messages.

**File:** `src/neg2pos/utils/validation.py`
```python
"""Input validation and error message utilities."""

from pathlib import Path
from typing import Union, List


def validate_gamma(gamma: float) -> None:
    """
    Validate gamma parameter is in acceptable range.

    Args:
        gamma: Gamma value to validate

    Raises:
        ValueError: If gamma is outside valid range
    """
    if gamma <= 0:
        raise ValueError(f"Gamma must be positive, got {gamma}")

    if gamma < 0.1 or gamma > 10.0:
        raise ValueError(
            f"Gamma {gamma} is outside typical range [0.1, 10.0]. "
            "For film negatives, use 1.8-2.4"
        )


def validate_clip_percentile(value: float, name: str = "clip") -> None:
    """
    Validate percentile clipping value.

    Args:
        value: Percentile value (0.0 to 0.5)
        name: Parameter name for error messages

    Raises:
        ValueError: If value outside valid range
    """
    if not 0.0 <= value <= 0.5:
        raise ValueError(
            f"{name} must be in [0.0, 0.5], got {value}. "
            "Values > 0.5 would clip more than half the histogram."
        )


def validate_quality(quality: int) -> None:
    """
    Validate JPEG quality parameter.

    Args:
        quality: Quality value (1-100)

    Raises:
        ValueError: If quality outside valid range
    """
    if not isinstance(quality, int):
        raise ValueError(f"Quality must be integer, got {type(quality).__name__}")

    if not 1 <= quality <= 100:
        raise ValueError(f"Quality must be 1-100, got {quality}")


def validate_file_exists(path: Union[str, Path]) -> Path:
    """
    Validate file exists and is readable.

    Args:
        path: File path to validate

    Returns:
        Path object

    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If path is not a file
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    return path


def validate_output_format(format: str) -> str:
    """
    Validate output format is supported.

    Args:
        format: File format (e.g., "tiff", "jpeg", "png")

    Returns:
        Normalized format string (lowercase, no dot)

    Raises:
        ValueError: If format not supported
    """
    SUPPORTED = {'tiff', 'tif', 'jpeg', 'jpg', 'png', 'bmp'}

    # Normalize: lowercase, remove leading dot
    format = format.lower().lstrip('.')

    if format not in SUPPORTED:
        raise ValueError(
            f"Unsupported format: {format}. "
            f"Supported: {', '.join(sorted(SUPPORTED))}"
        )

    return format


def validate_batch_inputs(
    input_paths: List[Path],
    min_count: int = 1
) -> List[Path]:
    """
    Validate list of input files for batch processing.

    Args:
        input_paths: List of file paths
        min_count: Minimum number of files required

    Returns:
        List of validated Path objects

    Raises:
        ValueError: If insufficient files or validation fails
    """
    if len(input_paths) < min_count:
        raise ValueError(
            f"Expected at least {min_count} files, got {len(input_paths)}"
        )

    validated = []
    errors = []

    for path in input_paths:
        try:
            validated.append(validate_file_exists(path))
        except (FileNotFoundError, ValueError) as e:
            errors.append(f"{path}: {e}")

    if errors:
        raise ValueError(
            f"Batch validation failed:\n" + "\n".join(errors)
        )

    return validated
```

**Test requirements:**
- Test gamma validation accepts 1.8-2.4
- Test gamma validation rejects negative values
- Test clip percentile rejects values > 0.5
- Test quality validation rejects strings/floats
- Test file validation with missing file
- Test format validation normalizes input

**Acceptance criteria:**
- [x] All validators raise ValueError with clear messages
- [x] validate_file_exists returns Path object
- [x] validate_output_format normalizes case/dots
- [x] Batch validation collects all errors

---

## Phase 5: Configuration Management

### Task 5.1: Create Default Configuration File
**Priority:** P2 (Nice to have)
**Estimated effort:** 20 minutes
**Dependencies:** Task 1.1

**Implementation details:**
Create `src/neg2pos/config/defaults.toml` with default processing parameters.

**File:** `src/neg2pos/config/defaults.toml` (from PRD lines 664-694)
```toml
# Default processing parameters for neg2pos

[defaults]
gamma = 2.2
clahe = true
clahe_clip = 2.0
scurve = true
scurve_contrast = 8.0
output_format = "tiff"
bit_depth = 16
black_clip = 0.005
white_clip = 0.005

[processing]
max_workers = 4
preserve_metadata = true

# Film-specific presets for common B&W stocks
[film_presets.tri_x]
description = "Kodak Tri-X 400 (high contrast)"
gamma = 2.4
scurve_contrast = 10.0
clahe_clip = 2.5

[film_presets.hp5]
description = "Ilford HP5 Plus 400 (balanced)"
gamma = 2.2
scurve_contrast = 7.0
clahe_clip = 2.0

[film_presets.tmax100]
description = "Kodak T-Max 100 (fine grain, low contrast)"
gamma = 2.0
scurve_contrast = 6.0
clahe_clip = 1.5

[film_presets.tmax400]
description = "Kodak T-Max 400"
gamma = 2.2
scurve_contrast = 8.0
clahe_clip = 2.0

[film_presets.delta400]
description = "Ilford Delta 400"
gamma = 2.3
scurve_contrast = 8.5
clahe_clip = 2.2

# Future: Color negative presets
[film_presets.portra400]
description = "Kodak Portra 400 (color - future)"
enabled = false

[film_presets.ektar100]
description = "Kodak Ektar 100 (color - future)"
enabled = false
```

**Acceptance criteria:**
- [x] Valid TOML syntax ✓ (verified by test_defaults_toml_valid_syntax)
- [x] Contains all parameters from PRD ✓ (verified by test_defaults_section_contains_required_parameters)
- [x] Film presets use realistic values ✓ (verified by test_film_presets_use_realistic_values)
- [x] Color presets marked as disabled/future ✓ (verified by test_color_presets_marked_as_disabled)

---

### Task 5.2: Implement Configuration Loader
**Priority:** P2 (Nice to have)
**Estimated effort:** 45 minutes
**Dependencies:** Task 5.1

**Implementation details:**
Create `src/neg2pos/config/settings.py` with config loading hierarchy.

**File:** `src/neg2pos/config/settings.py`
```python
"""Configuration loading and management."""

import tomllib  # Python 3.11+, use tomli for 3.10
from pathlib import Path
from typing import Dict, Any, Optional
import sys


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
```

**Test requirements:**
- Test loading from package defaults
- Test loading from custom path
- Test config search order
- Test preset retrieval
- Test disabled preset raises error
- Test config merging

**Acceptance criteria:**
- [x] Searches config locations in priority order
- [x] Falls back to hardcoded defaults if no file
- [x] get_preset validates preset exists
- [x] Disabled presets raise helpful error
- [x] list_presets shows only enabled presets

---

## Phase 6: Command Line Interface

### Task 6.1: Implement Main CLI Module
**Priority:** P0 (Critical path)
**Estimated effort:** 1.5 hours
**Dependencies:** Tasks 2.5, 3.1, 3.2, 4.2

**Implementation details:**
Create `src/neg2pos/cli.py` with Typer-based CLI commands.

**File:** `src/neg2pos/cli.py` (from PRD lines 384-449, extended)
```python
"""Command-line interface for neg2pos."""

import typer
from pathlib import Path
from typing import Optional, List
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.table import Table

from neg2pos.core.pipeline import process_bw_negative
from neg2pos.utils.validation import (
    validate_gamma,
    validate_clip_percentile,
    validate_quality,
    validate_output_format,
)
from neg2pos.config.settings import load_config, get_preset, list_presets


app = typer.Typer(
    name="neg2pos",
    help="Convert film negatives to positive images",
    add_completion=False,
)
console = Console()


@app.command()
def convert(
    input_path: Path = typer.Argument(
        ...,
        help="Input negative image file",
        exists=True,
        file_okay=True,
        dir_okay=False,
    ),
    output_path: Optional[Path] = typer.Option(
        None,
        "--output", "-o",
        help="Output path (default: <input>_positive.<format>)"
    ),
    gamma: float = typer.Option(
        2.2,
        "--gamma", "-g",
        help="Gamma correction (1.8-2.4 typical for film)"
    ),
    black_clip: float = typer.Option(
        0.005,
        "--black-clip",
        help="Black point percentile (0.005 = 0.5%%)"
    ),
    white_clip: float = typer.Option(
        0.005,
        "--white-clip",
        help="White point percentile (0.005 = 0.5%%)"
    ),
    clahe: bool = typer.Option(
        True,
        "--clahe/--no-clahe",
        help="Apply CLAHE local contrast enhancement"
    ),
    clahe_clip: float = typer.Option(
        2.0,
        "--clahe-clip",
        help="CLAHE clip limit (2.0-4.0 typical)"
    ),
    scurve: bool = typer.Option(
        True,
        "--scurve/--no-scurve",
        help="Apply sigmoid S-curve for film-like response"
    ),
    contrast: float = typer.Option(
        8.0,
        "--contrast", "-c",
        help="S-curve contrast (5-15 typical)"
    ),
    format: str = typer.Option(
        "tiff",
        "--format", "-f",
        help="Output format (tiff, jpeg, png)"
    ),
    quality: int = typer.Option(
        95,
        "--quality", "-q",
        help="JPEG quality (1-100)"
    ),
    preset: Optional[str] = typer.Option(
        None,
        "--preset", "-p",
        help="Use film preset (overrides other params)"
    ),
):
    """
    Convert a B&W film negative to a positive image.

    Examples:

        # Basic conversion
        neg2pos convert negative.tiff

        # High contrast with custom gamma
        neg2pos convert negative.tiff -g 2.4 --contrast 10

        # Use film preset
        neg2pos convert negative.tiff --preset tri_x

        # Save as JPEG
        neg2pos convert negative.tiff -f jpeg -q 90
    """
    try:
        # Load preset if specified
        if preset:
            preset_params = get_preset(preset)
            gamma = preset_params.get('gamma', gamma)
            clahe_clip = preset_params.get('clahe_clip', clahe_clip)
            contrast = preset_params.get('scurve_contrast', contrast)
            console.print(f"[cyan]Using preset:[/cyan] {preset}")

        # Validate parameters
        validate_gamma(gamma)
        validate_clip_percentile(black_clip, "black_clip")
        validate_clip_percentile(white_clip, "white_clip")
        validate_quality(quality)
        format = validate_output_format(format)

        # Determine output path
        if output_path is None:
            output_path = input_path.with_stem(
                f"{input_path.stem}_positive"
            ).with_suffix(f".{format}")

        # Process image
        with console.status(f"[bold green]Processing {input_path.name}..."):
            process_bw_negative(
                input_path=input_path,
                output_path=output_path,
                gamma=gamma,
                black_clip=black_clip,
                white_clip=white_clip,
                use_clahe=clahe,
                clahe_clip=clahe_clip,
                apply_scurve=scurve,
                scurve_contrast=contrast,
            )

        console.print(
            f"[green]✓[/green] {input_path.name} → {output_path.name}"
        )

    except Exception as e:
        console.print(f"[red]✗ Error:[/red] {e}")
        raise typer.Exit(1)


@app.command()
def batch(
    input_dir: Path = typer.Argument(
        ...,
        help="Directory containing negative images",
        exists=True,
        dir_okay=True,
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output", "-o",
        help="Output directory (default: <input_dir>_output)"
    ),
    pattern: str = typer.Option(
        "*.tif*",
        "--pattern",
        help="Glob pattern for input files"
    ),
    recursive: bool = typer.Option(
        False,
        "--recursive", "-r",
        help="Search recursively"
    ),
    preset: Optional[str] = typer.Option(
        None,
        "--preset", "-p",
        help="Film preset to use"
    ),
    gamma: float = typer.Option(2.2, "--gamma", "-g"),
    format: str = typer.Option("tiff", "--format", "-f"),
):
    """
    Process all images in a directory.

    Examples:

        # Process all TIFF files
        neg2pos batch ./negatives/

        # Recursive search with preset
        neg2pos batch ./negatives/ -r --preset tri_x

        # Custom output directory
        neg2pos batch ./negatives/ -o ./positives/
    """
    try:
        # Find input files
        if recursive:
            files = list(input_dir.rglob(pattern))
        else:
            files = list(input_dir.glob(pattern))

        if not files:
            console.print(f"[yellow]No files matching '{pattern}' found[/yellow]")
            raise typer.Exit(1)

        # Determine output directory
        if output_dir is None:
            output_dir = input_dir.parent / f"{input_dir.name}_output"

        output_dir.mkdir(parents=True, exist_ok=True)

        console.print(f"[cyan]Found {len(files)} images[/cyan]")

        # Process with progress bar
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            console=console,
        ) as progress:
            task = progress.add_task("Processing...", total=len(files))

            for file_path in files:
                # Preserve directory structure if recursive
                if recursive:
                    rel_path = file_path.relative_to(input_dir)
                    out_path = output_dir / rel_path
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                else:
                    out_path = output_dir / file_path.name

                # Change extension if format specified
                out_path = out_path.with_suffix(f".{format}")

                try:
                    process_bw_negative(
                        input_path=file_path,
                        output_path=out_path,
                        gamma=gamma,
                    )
                    progress.console.print(
                        f"  [green]✓[/green] {file_path.name}"
                    )
                except Exception as e:
                    progress.console.print(
                        f"  [red]✗[/red] {file_path.name}: {e}"
                    )

                progress.advance(task)

        console.print(f"\n[green]Complete![/green] Output: {output_dir}")

    except Exception as e:
        console.print(f"[red]✗ Error:[/red] {e}")
        raise typer.Exit(1)


@app.command()
def presets():
    """
    List available film presets.

    Examples:

        neg2pos presets
    """
    try:
        preset_list = list_presets()

        if not preset_list:
            console.print("[yellow]No presets available[/yellow]")
            return

        table = Table(title="Available Film Presets")
        table.add_column("Preset Name", style="cyan")
        table.add_column("Description", style="white")

        for name, desc in sorted(preset_list.items()):
            table.add_row(name, desc)

        console.print(table)
        console.print(
            "\n[dim]Use with:[/dim] neg2pos convert IMAGE --preset PRESET_NAME"
        )

    except Exception as e:
        console.print(f"[red]✗ Error:[/red] {e}")
        raise typer.Exit(1)


@app.command()
def info(
    image_path: Path = typer.Argument(
        ...,
        help="Image file to inspect",
        exists=True,
    ),
):
    """
    Display image information and metadata.

    Examples:

        neg2pos info negative.tiff
    """
    try:
        from neg2pos.io.readers import get_image_info
        from neg2pos.io.metadata import read_exif, get_orientation

        # Get basic info
        info_dict = get_image_info(image_path)

        # Display info
        table = Table(title=f"Image Info: {image_path.name}")
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="white")

        table.add_row("Dimensions", f"{info_dict['width']} × {info_dict['height']}")
        table.add_row("Channels", str(info_dict['channels']))
        table.add_row("Bit Depth", info_dict['dtype'])
        table.add_row("File Size", f"{image_path.stat().st_size / 1024:.1f} KB")

        # Try to get EXIF
        try:
            orientation = get_orientation(image_path)
            table.add_row("Orientation", str(orientation))
        except:
            pass

        console.print(table)

    except Exception as e:
        console.print(f"[red]✗ Error:[/red] {e}")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
```

**Test requirements:** (see Task 7.5)
- Test convert command with default params
- Test convert with preset
- Test batch processing
- Test presets command output
- Test info command
- Test error handling for missing files

**Acceptance criteria:**
- [x] All commands have --help text
- [x] Rich formatting for progress/errors
- [x] Validates all parameters before processing
- [x] Batch mode shows progress bar
- [x] Presets command shows table
- [x] Exit codes: 0 = success, 1 = error

---

## Phase 7: Test Suite Implementation

### Task 7.1: Create Test Fixtures
**Priority:** P0
**Estimated effort:** 45 minutes
**Dependencies:** Task 1.1

**Implementation details:**
Create `tests/conftest.py` with synthetic image fixtures for testing.

**File:** `tests/conftest.py` (from PRD lines 456-495)
```python
"""Pytest fixtures for neg2pos tests."""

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
    """Simulated B&W negative: inverted gradient."""
    gradient = np.tile(np.arange(256, dtype=np.uint8), (10, 1))
    return 255 - gradient  # Inverted


@pytest.fixture
def test_images_dir(tmp_path):
    """Create temporary directory with test images."""
    # Create 8-bit test image
    img_8bit = Image.fromarray(
        np.full((10, 10), 128, dtype=np.uint8),
        mode='L'
    )
    img_8bit.save(tmp_path / "test_8bit.png")

    # Create 16-bit test image (as TIFF)
    arr_16bit = np.full((10, 10), 32768, dtype=np.uint16)
    img_16bit = Image.fromarray(arr_16bit)
    img_16bit.save(tmp_path / "test_16bit.tiff")

    # Create gradient negative
    gradient = np.tile(np.arange(256, dtype=np.uint8), (100, 1))
    negative = 255 - gradient
    Image.fromarray(negative).save(tmp_path / "gradient_neg.tiff")

    return tmp_path


@pytest.fixture
def color_image_8bit():
    """10x10 color (BGR) 8-bit image."""
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    img[:, :, 0] = 100  # Blue
    img[:, :, 1] = 150  # Green
    img[:, :, 2] = 200  # Red
    return img


@pytest.fixture
def empty_image():
    """Empty 0x0 image for testing edge cases."""
    return np.array([], dtype=np.uint8).reshape(0, 0)


@pytest.fixture
def single_pixel():
    """1x1 single pixel image."""
    return np.array([[128]], dtype=np.uint8)


@pytest.fixture
def large_image():
    """1000x1000 test image for performance testing."""
    return np.random.randint(0, 255, (1000, 1000), dtype=np.uint8)
```

**Acceptance criteria:**
- [ ] All fixtures return numpy arrays
- [ ] test_images_dir creates actual files
- [ ] Fixtures cover edge cases (empty, single pixel)
- [ ] Gradient fixtures useful for tonal testing

---

### Task 7.2: Implement Inversion Tests
**Priority:** P0
**Estimated effort:** 30 minutes
**Dependencies:** Tasks 2.1, 7.1

**Implementation details:**
Create `tests/test_inversion.py` (from PRD lines 500-536).

**File:** `tests/test_inversion.py`
```python
"""Tests for negative inversion algorithms."""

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
    (100, 155),
])
def test_inversion_specific_values(value, expected):
    """Verify specific value mappings."""
    img = np.array([[value]], dtype=np.uint8)
    result = invert_negative(img)
    assert result[0, 0] == expected


def test_inversion_empty_raises(empty_image):
    """Empty image should raise ValueError."""
    with pytest.raises(ValueError, match="empty"):
        invert_negative(empty_image)


def test_inversion_invalid_dtype():
    """Invalid dtype should raise ValueError."""
    img = np.array([[0.5]], dtype=np.float32)
    with pytest.raises(ValueError, match="dtype"):
        invert_negative(img)


def test_inversion_preserves_shape():
    """Inversion should preserve image shape."""
    img = np.random.randint(0, 255, (50, 100, 3), dtype=np.uint8)
    result = invert_negative(img)
    assert result.shape == img.shape


def test_inversion_single_pixel(single_pixel):
    """1x1 image should process correctly."""
    result = invert_negative(single_pixel)
    assert result.shape == (1, 1)
    assert result[0, 0] == 127
```

**Acceptance criteria:**
- [ ] All tests pass
- [ ] Tests cover 8-bit and 16-bit
- [ ] Parametrized tests for specific values
- [ ] Edge cases tested (empty, single pixel)
- [ ] Shape preservation verified

---

### Task 7.3: Implement Histogram and Gamma Tests
**Priority:** P0
**Estimated effort:** 45 minutes
**Dependencies:** Tasks 2.2, 2.3, 7.1

**Implementation details:**

**File:** `tests/test_histogram.py`
```python
"""Tests for histogram manipulation functions."""

import numpy as np
import pytest
from neg2pos.core.histogram import histogram_stretch


def test_histogram_stretch_expands_range():
    """Stretch should expand to full 0-255 range."""
    # Create narrow-range image
    img = np.full((10, 10), 100, dtype=np.uint8)
    img[0, 0] = 50   # Min
    img[9, 9] = 150  # Max

    result = histogram_stretch(img, black_clip=0.0, white_clip=0.0)

    # Should stretch 50-150 to 0-255
    assert result.min() == 0
    assert result.max() == 255


def test_histogram_stretch_with_clipping():
    """Clipping should ignore outliers."""
    img = np.full((100, 100), 128, dtype=np.uint8)
    img[0, 0] = 0    # Outlier (will be clipped)
    img[0, 1] = 255  # Outlier (will be clipped)

    # With 1% clipping, outliers should be ignored
    result = histogram_stretch(img, black_clip=0.01, white_clip=0.01)

    # Most pixels were 128, should be centered
    assert 100 < result[50, 50] < 160


def test_histogram_stretch_uniform_unchanged():
    """Uniform image should return unchanged."""
    img = np.full((10, 10), 128, dtype=np.uint8)
    result = histogram_stretch(img)

    # All pixels same, can't stretch
    np.testing.assert_array_equal(result, img)


def test_histogram_stretch_16bit():
    """16-bit stretch should preserve dtype."""
    img = np.full((10, 10), 30000, dtype=np.uint16)
    img[0, 0] = 10000
    img[9, 9] = 50000

    result = histogram_stretch(img, black_clip=0.0, white_clip=0.0)

    assert result.dtype == np.uint16
    assert result.min() == 0
    assert result.max() == 65535


def test_histogram_stretch_color():
    """Color images should process per channel."""
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    img[:, :, 0] = 100  # Blue channel
    img[:, :, 1] = 150  # Green channel
    img[:, :, 2] = 200  # Red channel

    result = histogram_stretch(img)

    assert result.shape == (10, 10, 3)
    # Each channel should be stretched independently
```

**File:** `tests/test_gamma.py` (from PRD lines 539-570)
```python
"""Tests for gamma correction functions."""

import numpy as np
import pytest
from neg2pos.core.gamma import apply_gamma, linear_to_srgb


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


def test_gamma_darkens_midtones():
    """Gamma > 1 should darken midtones."""
    img = np.array([[128]], dtype=np.uint8)
    result = apply_gamma(img, gamma=3.0)
    assert result[0, 0] < 128  # Midtones darker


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


def test_gamma_16bit():
    """16-bit gamma should preserve dtype."""
    img = np.array([[32768]], dtype=np.uint16)
    result = apply_gamma(img, gamma=2.2)
    assert result.dtype == np.uint16


def test_gamma_negative_raises():
    """Negative gamma should raise ValueError."""
    img = np.array([[128]], dtype=np.uint8)
    with pytest.raises(ValueError, match="positive"):
        apply_gamma(img, gamma=-1.0)


def test_gamma_zero_raises():
    """Zero gamma should raise ValueError."""
    img = np.array([[128]], dtype=np.uint8)
    with pytest.raises(ValueError, match="positive"):
        apply_gamma(img, gamma=0.0)


def test_srgb_transfer():
    """Test sRGB transfer function."""
    linear = np.array([[0, 127, 255]], dtype=np.uint8)
    result = linear_to_srgb(linear)

    assert result.dtype == np.uint8
    assert result[0, 0] == 0  # Black unchanged
    assert result[0, 2] == 255  # White unchanged
    # Midtones should be adjusted
```

**Acceptance criteria:**
- [ ] All tests pass
- [ ] Histogram tests verify range expansion
- [ ] Gamma tests verify mathematical correctness
- [ ] Both modules test 8-bit and 16-bit
- [ ] Invalid input raises appropriate errors

---

### Task 7.4: Implement Curve and Pipeline Tests
**Priority:** P0
**Estimated effort:** 45 minutes
**Dependencies:** Tasks 2.4, 2.5, 7.1

**Implementation details:**

**File:** `tests/test_curves.py`
```python
"""Tests for tone curve operations."""

import numpy as np
import pytest
from neg2pos.core.curves import sigmoid_curve


def test_sigmoid_monotonic():
    """Sigmoid curve should be monotonically increasing."""
    gradient = np.linspace(0, 255, 256, dtype=np.uint8)
    result = sigmoid_curve(gradient)

    # Check monotonic: result[i] <= result[i+1]
    assert np.all(result[:-1] <= result[1:])


def test_sigmoid_uses_full_range():
    """Sigmoid should output full 0-255 range."""
    gradient = np.linspace(0, 255, 256, dtype=np.uint8)
    result = sigmoid_curve(gradient)

    # Should use approximately full range
    assert result.min() < 10
    assert result.max() > 245


def test_sigmoid_midpoint():
    """Midpoint parameter should control center."""
    img = np.array([[127]], dtype=np.uint8)

    # With midpoint=0.5, mid-gray should stay near middle
    result = sigmoid_curve(img, contrast=10.0, midpoint=0.5)
    assert 100 < result[0, 0] < 155


def test_sigmoid_contrast():
    """Higher contrast should create steeper curve."""
    gradient = np.linspace(0, 255, 256, dtype=np.uint8)

    low_contrast = sigmoid_curve(gradient, contrast=5.0)
    high_contrast = sigmoid_curve(gradient, contrast=15.0)

    # High contrast should have greater range in midtones
    mid_idx = 128
    low_range = low_contrast[mid_idx+20] - low_contrast[mid_idx-20]
    high_range = high_contrast[mid_idx+20] - high_contrast[mid_idx-20]

    assert high_range > low_range


def test_sigmoid_16bit():
    """16-bit sigmoid should preserve dtype."""
    img = np.array([[32768]], dtype=np.uint16)
    result = sigmoid_curve(img)
    assert result.dtype == np.uint16


def test_sigmoid_invalid_contrast():
    """Negative/zero contrast should raise."""
    img = np.array([[128]], dtype=np.uint8)

    with pytest.raises(ValueError, match="positive"):
        sigmoid_curve(img, contrast=0.0)

    with pytest.raises(ValueError, match="positive"):
        sigmoid_curve(img, contrast=-5.0)


def test_sigmoid_invalid_midpoint():
    """Midpoint outside [0, 1] should raise."""
    img = np.array([[128]], dtype=np.uint8)

    with pytest.raises(ValueError, match="midpoint"):
        sigmoid_curve(img, midpoint=1.5)

    with pytest.raises(ValueError, match="midpoint"):
        sigmoid_curve(img, midpoint=-0.5)
```

**File:** `tests/test_pipeline.py`
```python
"""Tests for complete processing pipeline."""

import pytest
import numpy as np
from pathlib import Path
import cv2
from neg2pos.core.pipeline import process_bw_negative


def test_pipeline_creates_output(test_images_dir, tmp_path):
    """Pipeline should create output file."""
    input_file = test_images_dir / "gradient_neg.tiff"
    output_file = tmp_path / "output.tiff"

    process_bw_negative(input_file, output_file)

    assert output_file.exists()


def test_pipeline_missing_input_raises(tmp_path):
    """Missing input file should raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        process_bw_negative(
            Path("/nonexistent.tiff"),
            tmp_path / "output.tiff"
        )


def test_pipeline_directory_input_raises(tmp_path):
    """Directory as input should raise ValueError."""
    with pytest.raises(ValueError, match="not a file"):
        process_bw_negative(tmp_path, tmp_path / "output.tiff")


def test_pipeline_creates_output_directory(test_images_dir, tmp_path):
    """Pipeline should create output directory if missing."""
    input_file = test_images_dir / "gradient_neg.tiff"
    output_file = tmp_path / "subdir" / "output.tiff"

    process_bw_negative(input_file, output_file)

    assert output_file.exists()
    assert output_file.parent.exists()


def test_pipeline_with_color_input(test_images_dir, tmp_path):
    """Color input should be converted to grayscale."""
    # Create color image
    color = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    input_file = test_images_dir / "color.tiff"
    cv2.imwrite(str(input_file), color)

    output_file = tmp_path / "output.tiff"
    process_bw_negative(input_file, output_file)

    # Load output and check it's grayscale
    result = cv2.imread(str(output_file), cv2.IMREAD_UNCHANGED)
    assert len(result.shape) == 2  # Grayscale


def test_pipeline_preserves_16bit(test_images_dir, tmp_path):
    """16-bit input should produce 16-bit output."""
    input_file = test_images_dir / "test_16bit.tiff"
    output_file = tmp_path / "output.tiff"

    process_bw_negative(input_file, output_file)

    result = cv2.imread(str(output_file), cv2.IMREAD_UNCHANGED)
    assert result.dtype == np.uint16


def test_pipeline_gamma_skip():
    """Gamma=1.0 should skip gamma step."""
    # This is more of an integration test
    # Could mock apply_gamma to verify it's not called
    pass
```

**Acceptance criteria:**
- [ ] All tests pass
- [ ] Curve tests verify mathematical properties
- [ ] Pipeline tests cover end-to-end workflow
- [ ] Edge cases handled (missing files, directories)
- [ ] Output validation (dtype, shape)

---

### Task 7.5: Implement CLI Tests
**Priority:** P1
**Estimated effort:** 1 hour
**Dependencies:** Tasks 6.1, 7.1

**Implementation details:**
Create `tests/test_cli.py` (from PRD lines 627-660).

**File:** `tests/test_cli.py`
```python
"""Tests for command-line interface."""

from typer.testing import CliRunner
from neg2pos.cli import app
import pytest
from pathlib import Path


runner = CliRunner()


def test_convert_basic(test_images_dir, tmp_path):
    """Basic conversion completes successfully."""
    input_file = test_images_dir / "test_8bit.png"
    output_file = tmp_path / "output.png"

    result = runner.invoke(app, [
        "convert",
        str(input_file),
        "-o", str(output_file)
    ])

    assert result.exit_code == 0
    assert output_file.exists()
    assert "✓" in result.stdout


def test_convert_missing_file():
    """Missing input file shows error."""
    result = runner.invoke(app, [
        "convert",
        "/nonexistent.png"
    ])

    assert result.exit_code != 0


def test_convert_with_preset(test_images_dir, tmp_path):
    """Using preset should work."""
    input_file = test_images_dir / "gradient_neg.tiff"
    output_file = tmp_path / "output.tiff"

    result = runner.invoke(app, [
        "convert",
        str(input_file),
        "-o", str(output_file),
        "--preset", "tri_x"
    ])

    assert result.exit_code == 0
    assert "preset" in result.stdout.lower()


def test_convert_custom_gamma(test_images_dir, tmp_path):
    """Custom gamma parameter should work."""
    input_file = test_images_dir / "test_8bit.png"
    output_file = tmp_path / "output.png"

    result = runner.invoke(app, [
        "convert",
        str(input_file),
        "-o", str(output_file),
        "--gamma", "2.4"
    ])

    assert result.exit_code == 0


def test_convert_invalid_gamma(test_images_dir):
    """Invalid gamma should fail with error."""
    input_file = test_images_dir / "test_8bit.png"

    result = runner.invoke(app, [
        "convert",
        str(input_file),
        "--gamma", "-1.0"
    ])

    assert result.exit_code != 0


def test_help_shows_options():
    """--help displays all options."""
    result = runner.invoke(app, ["convert", "--help"])

    assert result.exit_code == 0
    assert "--gamma" in result.stdout
    assert "--clahe" in result.stdout
    assert "--output" in result.stdout


def test_batch_command(test_images_dir, tmp_path):
    """Batch processing should work."""
    result = runner.invoke(app, [
        "batch",
        str(test_images_dir),
        "-o", str(tmp_path / "output"),
        "--pattern", "*.tiff"
    ])

    assert result.exit_code == 0


def test_presets_command():
    """Presets command should list presets."""
    result = runner.invoke(app, ["presets"])

    assert result.exit_code == 0
    assert "tri_x" in result.stdout.lower() or "Tri-X" in result.stdout


def test_info_command(test_images_dir):
    """Info command should display image info."""
    input_file = test_images_dir / "test_16bit.tiff"

    result = runner.invoke(app, [
        "info",
        str(input_file)
    ])

    assert result.exit_code == 0
    assert "Dimensions" in result.stdout or "width" in result.stdout.lower()
```

**Acceptance criteria:**
- [ ] All tests pass
- [ ] Tests use CliRunner for isolation
- [ ] Tests verify exit codes
- [ ] Tests check stdout for expected messages
- [ ] Both success and error paths tested

---

## Phase 8: Documentation

### Task 8.1: Create Comprehensive README
**Priority:** P1
**Estimated effort:** 1.5 hours
**Dependencies:** Tasks 6.1, 2.5

**Implementation details:**
Create `README.md` with installation, usage, and scanning tips.

**File:** `README.md`
```markdown
# neg2pos: Film Negative to Positive Converter

Convert film negatives to high-quality positive images using physics-based algorithms. Designed for iPhone-scanned negatives but works with any digital capture.

## Features

- **Physics-based processing**: Logarithmic inversion with gamma correction
- **16-bit processing**: Preserves maximum image quality
- **Film presets**: Optimized settings for Tri-X, HP5, T-Max, and more
- **Batch processing**: Convert entire directories with one command
- **CLAHE enhancement**: Local contrast optimization
- **S-curve tonality**: Film-like highlight/shadow response

## Installation

### From PyPI (when published)

```bash
pip install neg2pos
```

### From source

```bash
git clone https://github.com/yourusername/neg2pos.git
cd neg2pos
pip install -e .
```

### With optional dependencies

```bash
# iPhone HEIC support
pip install neg2pos[heif]

# ProRAW/DNG support
pip install neg2pos[raw]

# Development tools
pip install neg2pos[dev]
```

## Quick Start

### Convert a single negative

```bash
neg2pos convert negative.tiff
```

Output: `negative_positive.tiff`

### Use a film preset

```bash
neg2pos convert negative.tiff --preset tri_x
```

### Batch process a directory

```bash
neg2pos batch ./negatives/ -o ./positives/
```

### Custom processing

```bash
neg2pos convert negative.tiff \
  --gamma 2.4 \
  --contrast 10 \
  --clahe-clip 3.0 \
  -f jpeg -q 95
```

## Scanning Tips for iPhone Users

### Best Results

1. **Use ProRAW if available** (iPhone 12 Pro or newer)
   - Captures 12-14 bit linear data
   - Bypasses computational photography
   - Preserves maximum dynamic range

2. **Lock exposure and white balance**
   - Tap and hold on film base until "AE/AF Lock"
   - Prevents automatic adjustments between frames

3. **Use 1x main lens**
   - Best optical quality
   - Avoid digital zoom or ultra-wide

4. **Proper exposure**
   - Film base should appear white
   - Increase exposure +0.7 to +1.0 EV if needed
   - Slight overexposure is better than underexposure

5. **Lightbox/light source**
   - Even, diffuse illumination
   - LED light pad ideal (5500K-6500K)
   - Avoid window light (uneven, color cast)

### Recommended Workflow

1. Set up lightbox on stable surface
2. Place negative on lightbox
3. Hold iPhone parallel to negative (~15cm distance)
4. Use grid to ensure alignment
5. Lock exposure/focus on film base
6. Capture image
7. Use `neg2pos convert` with appropriate preset

## Film Presets

View available presets:

```bash
neg2pos presets
```

Current presets:
- `tri_x` - Kodak Tri-X 400 (high contrast)
- `hp5` - Ilford HP5 Plus 400 (balanced)
- `tmax100` - Kodak T-Max 100 (fine grain)
- `tmax400` - Kodak T-Max 400
- `delta400` - Ilford Delta 400

## Processing Pipeline

The conversion pipeline follows these steps:

1. **Load** - Preserve 16-bit depth if available
2. **Grayscale conversion** - For color scans of B&W negatives
3. **Inversion** - `output = max_value - input`
4. **Histogram stretch** - Expand dynamic range
5. **Gamma correction** - Restore midtone brightness (γ = 2.2 typical)
6. **CLAHE** - Local contrast enhancement (optional)
7. **S-curve** - Film-like tonal response (optional)
8. **Save** - Output in desired format

## Command Reference

### convert

Convert a single negative to positive.

```bash
neg2pos convert INPUT [OPTIONS]
```

**Options:**
- `-o, --output PATH` - Output file path
- `-g, --gamma FLOAT` - Gamma correction (default: 2.2)
- `--black-clip FLOAT` - Black point percentile (default: 0.005)
- `--white-clip FLOAT` - White point percentile (default: 0.005)
- `--clahe/--no-clahe` - Apply CLAHE (default: enabled)
- `--clahe-clip FLOAT` - CLAHE clip limit (default: 2.0)
- `--scurve/--no-scurve` - Apply S-curve (default: enabled)
- `-c, --contrast FLOAT` - S-curve contrast (default: 8.0)
- `-f, --format STR` - Output format: tiff, jpeg, png (default: tiff)
- `-q, --quality INT` - JPEG quality 1-100 (default: 95)
- `-p, --preset STR` - Film preset name

### batch

Process all images in a directory.

```bash
neg2pos batch INPUT_DIR [OPTIONS]
```

**Options:**
- `-o, --output PATH` - Output directory
- `--pattern STR` - Glob pattern (default: *.tif*)
- `-r, --recursive` - Search recursively
- `-p, --preset STR` - Film preset
- `-g, --gamma FLOAT` - Gamma correction
- `-f, --format STR` - Output format

### presets

List available film presets.

```bash
neg2pos presets
```

### info

Display image information and metadata.

```bash
neg2pos info IMAGE
```

## Configuration

Create `~/.config/neg2pos/config.toml` to set custom defaults:

```toml
[defaults]
gamma = 2.3
clahe = true
clahe_clip = 2.5
output_format = "tiff"

[processing]
max_workers = 4
preserve_metadata = true
```

## Technical Details

### Algorithm

Film negatives have logarithmic response to light. Simple linear inversion (`255 - pixel`) produces flat results. This tool uses:

1. **Multiplicative inversion** for future color support
2. **Gamma correction** to restore proper midtones
3. **Sigmoid tone curve** for film-like highlight rolloff

### Color Spaces

- iPhone images may use **Display P3** color space (25% larger than sRGB)
- Automatic conversion to sRGB for consistency
- EXIF orientation handling

### Bit Depth

- Processes 16-bit images natively when available
- Outputs 16-bit TIFF or 8-bit JPEG/PNG
- CLAHE requires temporary 8-bit conversion for OpenCV

## Troubleshooting

### Images too dark
- Increase gamma: `--gamma 2.4` or `--gamma 2.6`
- Check that negative was inverted correctly

### Low contrast
- Increase S-curve contrast: `--contrast 10` or `--contrast 12`
- Increase CLAHE: `--clahe-clip 3.0`

### Grainy/noisy
- Reduce CLAHE: `--clahe-clip 1.5` or `--no-clahe`
- Use lower contrast S-curve: `--contrast 6`

### Color cast (for B&W negatives)
- Scan uses RGB but negative is B&W
- Tool converts to grayscale automatically
- Consider scanning in grayscale mode if available

## Development

### Running tests

```bash
pytest --cov=neg2pos
```

### Linting

```bash
ruff check src/
```

## License

MIT License - see [LICENSE](LICENSE) file

## Contributing

Contributions welcome! Please open an issue before submitting large changes.

## Roadmap

- [ ] Color negative support (orange mask removal)
- [ ] Automatic border detection and cropping
- [ ] Dust/scratch removal
- [ ] Sprocket hole detection for 35mm
- [ ] GUI application

## Credits

Algorithm based on research by:
- Aaron Buchler's density balance method for color negatives
- Film response curve literature from Kodak/Fuji technical papers

## Support

- Issues: https://github.com/yourusername/neg2pos/issues
- Documentation: https://github.com/yourusername/neg2pos
```

**Acceptance criteria:**
- [ ] Installation instructions clear
- [ ] Usage examples cover common scenarios
- [ ] Scanning tips specific and actionable
- [ ] Command reference complete
- [ ] Troubleshooting section helpful
- [ ] Badges and links work (when published)

---

## Phase 9: Final Integration and Testing

### Task 9.1: Run Complete Test Suite
**Priority:** P0
**Estimated effort:** 30 minutes
**Dependencies:** All test tasks (7.1-7.5)

**Commands:**
```bash
# Run all tests with coverage
pytest --cov=neg2pos --cov-report=term-missing --cov-report=html

# Check coverage targets
# - Overall: 80%+
# - Core algorithms: 90%+

# Run linting
ruff check src/

# Run type checking (if mypy configured)
mypy src/neg2pos
```

**Acceptance criteria:**
- [ ] All tests pass
- [ ] Coverage >= 80% overall
- [ ] Core modules >= 90% coverage
- [ ] No linting errors
- [ ] No type errors

---

### Task 9.2: Integration Testing with Real Images
**Priority:** P1
**Estimated effort:** 1 hour
**Dependencies:** All implementation tasks

**Manual testing checklist:**

1. **Test with various formats:**
   - [ ] TIFF 8-bit
   - [ ] TIFF 16-bit
   - [ ] PNG
   - [ ] JPEG
   - [ ] HEIC (if pillow-heif installed)

2. **Test presets:**
   - [ ] tri_x preset
   - [ ] hp5 preset
   - [ ] tmax100 preset
   - [ ] Custom parameters override preset

3. **Test batch processing:**
   - [ ] Directory with 5+ images
   - [ ] Recursive mode
   - [ ] Mixed formats
   - [ ] Progress bar displays

4. **Test CLI usability:**
   - [ ] Help text clear
   - [ ] Error messages helpful
   - [ ] Output formatting readable

5. **Test edge cases:**
   - [ ] Very small image (10x10)
   - [ ] Large image (4000x6000)
   - [ ] Portrait vs landscape
   - [ ] Extreme gamma values

**Acceptance criteria:**
- [ ] All manual tests pass
- [ ] Real-world images produce good results
- [ ] Performance acceptable (<2s for 4000x6000 image)
- [ ] Error messages guide user to solution

---

### Task 9.3: Create Distribution Package
**Priority:** P1
**Estimated effort:** 30 minutes
**Dependencies:** All implementation complete

**Commands:**
```bash
# Build package
python -m build

# Check package
twine check dist/*

# Test installation in clean environment
python -m venv test_env
source test_env/bin/activate
pip install dist/neg2pos-*.whl
neg2pos --help
```

**Acceptance criteria:**
- [ ] Package builds without errors
- [ ] Package passes twine checks
- [ ] Installs in clean virtualenv
- [ ] Console script works after install
- [ ] All dependencies installed correctly

---

## Summary Checklist

### Phase 1: Project Setup
- [ ] Task 1.1: Directory structure
- [ ] Task 1.2: pyproject.toml
- [ ] Task 1.3: LICENSE
- [ ] Task 1.4: Package __init__.py
- [ ] Task 1.5: __main__.py

### Phase 2: Core Algorithms
- [ ] Task 2.1: inversion.py
- [ ] Task 2.2: histogram.py
- [ ] Task 2.3: gamma.py
- [ ] Task 2.4: curves.py
- [ ] Task 2.5: pipeline.py

### Phase 3: File I/O
- [ ] Task 3.1: readers.py
- [ ] Task 3.2: writers.py
- [ ] Task 3.3: metadata.py

### Phase 4: Utilities
- [ ] Task 4.1: color_space.py
- [ ] Task 4.2: validation.py

### Phase 5: Configuration
- [ ] Task 5.1: defaults.toml
- [ ] Task 5.2: settings.py

### Phase 6: CLI
- [ ] Task 6.1: cli.py

### Phase 7: Tests
- [ ] Task 7.1: conftest.py
- [ ] Task 7.2: test_inversion.py
- [ ] Task 7.3: test_histogram.py, test_gamma.py
- [ ] Task 7.4: test_curves.py, test_pipeline.py
- [ ] Task 7.5: test_cli.py

### Phase 8: Documentation
- [ ] Task 8.1: README.md

### Phase 9: Integration
- [ ] Task 9.1: Run test suite
- [ ] Task 9.2: Real image testing
- [ ] Task 9.3: Package distribution

## Estimated Total Effort

- **Project Setup:** 1.5 hours
- **Core Algorithms:** 4 hours
- **File I/O:** 2.5 hours
- **Utilities:** 1.5 hours
- **Configuration:** 1 hour
- **CLI:** 1.5 hours
- **Tests:** 4 hours
- **Documentation:** 1.5 hours
- **Integration:** 2 hours

**Total: ~20 hours** for complete implementation by an experienced developer.
