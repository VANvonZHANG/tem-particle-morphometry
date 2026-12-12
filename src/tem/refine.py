"""Re-run a single view with SAM 3.1 prompts and publish its reviewed version."""

import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import typer

from .measure import _image_path, _indexed
from .review import review_dataset
from .run import DEFAULT_CHECKPOINT, coco_view, file_sha256, infer_image, load_guidance, write_json
from .sam_backend import MODEL_REPOSITORY, SAM_COMMIT, Sam31Predictor


def refine_dataset(
    images: Path, parent: Path, guidance_file: Path, out: Path, checkpoint: Path, *,
    image_id: int, annotation_id: int | None = None, score: float = 0.5, max_objects: int = 128,
) -> dict:
    """Re-run the specified view. A point prompt adds or replaces a single instance."""
    dataset = json.loads(parent.read_bytes())
    views = _indexed(dataset["images"], "parent image")
    if image_id not in views:
        raise ValueError(f"Image ID {image_id} is absent from the parent COCO.")
    view = views[image_id]
    filename = view["file_name"]
    source = _image_path(images, filename)
    prompts = load_guidance(guidance_file)
    if filename not in prompts:
        raise ValueError(f"Prompt JSON must contain a key for {filename}.")
    guidance = prompts[filename]
    if not (guidance.text or guidance.boxes or guidance.points):
        raise ValueError(f"No text, box, or point guidance was supplied for {filename}.")
    guidance.request_fields(view["width"], view["height"], "particle")
    if out.exists():
        raise FileExistsError(f"Review output already exists: {out}.")

    annotations = _indexed(dataset["annotations"], "parent annotation")
    selected = {id_: ann for id_, ann in annotations.items() if ann["image_id"] == image_id}
    if annotation_id is not None and (not guidance.points or annotation_id not in selected):
        raise ValueError("Replacing one annotation requires a point prompt and an ID in the selected image.")
    if annotation_id is None:
        category = next((cat["id"] for cat in dataset["categories"] if cat["name"] == "particle"), None)
        if category is None:
            raise ValueError("Refinement requires a particle category in the parent COCO.")
    else:
        category = selected[annotation_id]["category_id"]

    checkpoint_hash = file_sha256(checkpoint)
    predictor = Sam31Predictor(checkpoint, score=score, max_objects=max_objects)
    detections, info = infer_image(source, predictor, prompt="particle", guidance=guidance)
    edited_view, predicted = coco_view(
        detections, info, image_id=image_id, name=filename,
        first_annotation_id=max(annotations, default=0) + 1,
    )
    if not predicted:
        raise ValueError(f"SAM 3.1 found no masks for {filename}. The parent version remains available.")
    if guidance.points and len(predicted) != 1:
        raise ValueError("Single-instance point guidance returned more than one mask.")
    for annotation in predicted:
        annotation["category_id"] = category
    if annotation_id is not None:
        predicted[0]["id"] = annotation_id

    siblings = [ann for id_, ann in selected.items() if id_ != annotation_id] if guidance.points else []
    edited = {"images": [edited_view], "categories": dataset["categories"], "annotations": siblings + predicted}
    provenance = {
        "image_id": image_id, "annotation_id": annotation_id, "guidance": asdict(guidance),
        "checkpoint_sha256": checkpoint_hash, "checkpoint_repository": MODEL_REPOSITORY,
        "code_commit": SAM_COMMIT, "score_threshold": score, "max_objects": max_objects,
    }
    with TemporaryDirectory(prefix="tem-refine-") as staging:
        edit_file = Path(staging) / "predicted.coco.json"
        write_json(edit_file, edited)
        return review_dataset(
            images, parent, edit_file, out, stable_ids=bool(guidance.points),
            preserve_unchanged=bool(guidance.points), retain_edited=True,
            run_metadata={"refinement": provenance},
        )


def refine_command(
    images: Path = typer.Option(..., exists=True, file_okay=False, help="Source TIFF directory."),
    parent: Path = typer.Option(..., exists=True, dir_okay=False, help="Parent COCO version."),
    guidance: Path = typer.Option(..., exists=True, dir_okay=False, help="Prompt JSON keyed by relative TIFF name."),
    out: Path = typer.Option(..., file_okay=False, help="New reviewed version directory."),
    checkpoint: Path = typer.Option(
        DEFAULT_CHECKPOINT, dir_okay=False, envvar="TEM_SAM31_CHECKPOINT",
        help="Local SAM 3.1 multiplex checkpoint.",
    ),
    image_id: int = typer.Option(..., help="Parent COCO image ID to re-run."),
    annotation_id: int | None = typer.Option(None, help="Existing annotation to replace with a point-guided mask."),
    score: float = typer.Option(0.5, min=0, max=1, help="Minimum mask score."),
    max_objects: int = typer.Option(128, min=1, help="Maximum number of SAM objects."),
) -> None:
    """Refine one image with text, box, or point guidance and measure a new version."""
    try:
        manifest = refine_dataset(
            images, parent, guidance, out, checkpoint, image_id=image_id, annotation_id=annotation_id,
            score=score, max_objects=max_objects,
        )
    except (OSError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"Refined image {image_id}. Measured {manifest['particles']} particles across {len(manifest['images'])} views.")
