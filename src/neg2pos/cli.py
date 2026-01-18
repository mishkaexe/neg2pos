"""Command-line interface for neg2pos."""

import typer
from pathlib import Path
from typing import Optional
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
            f"[green]OK[/green] {input_path.name} -> {output_path.name}"
        )

    except Exception as e:
        console.print(f"[red]ERROR:[/red] {e}")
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

        # Get preset parameters if specified
        if preset:
            preset_params = get_preset(preset)
            gamma = preset_params.get('gamma', gamma)
            console.print(f"[cyan]Using preset:[/cyan] {preset}")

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
                        f"  [green]OK[/green] {file_path.name}"
                    )
                except Exception as e:
                    progress.console.print(
                        f"  [red]ERROR[/red] {file_path.name}: {e}"
                    )

                progress.advance(task)

        console.print(f"\n[green]Complete![/green] Output: {output_dir}")

    except Exception as e:
        console.print(f"[red]ERROR:[/red] {e}")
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
        console.print(f"[red]ERROR:[/red] {e}")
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

        table.add_row("Dimensions", f"{info_dict['width']} x {info_dict['height']}")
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
        console.print(f"[red]ERROR:[/red] {e}")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
