from pathlib import Path

import typer

from .refine import refine_command
from .review import review_command
from .run import run_command

app = typer.Typer(
    help="Analyze particles in transmission electron microscopy images.",
    no_args_is_help=True,
    add_completion=False,
)
app.command("run")(run_command)
app.command("review")(review_command)
app.command("refine")(refine_command)


@app.callback()
def main() -> None:
    """Batch particle analysis for TEM images."""


@app.command()
def measure(
    images: Path = typer.Option(..., exists=True, file_okay=False, help="Source TIFF directory."),
    coco: Path = typer.Option(..., exists=True, dir_okay=False, help="COCO masks to measure."),
    out: Path = typer.Option(..., file_okay=False, help="Output directory."),
    overlays: bool = typer.Option(True, "--overlays/--no-overlays", help="Write one annotated PNG per source TIFF."),
) -> None:
    """Measure COCO masks against the original TIFF data on CPU."""
    from .measure import measure_dataset

    try:
        result = measure_dataset(images, coco, out, overlays=overlays)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc

    typer.echo(f"Measured {result['particles']} particles across {len(result['images'])} views.")
