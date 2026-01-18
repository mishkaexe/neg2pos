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
