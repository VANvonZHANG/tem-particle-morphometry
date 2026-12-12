from dataclasses import asdict, dataclass
from functools import partial
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from pycocotools import mask as coco_mask
import supervision as sv
import typer

from .measure import PixelCalibration, measure_dataset, read_tiff
from .sam_backend import Guidance, MODEL_FILENAME, MODEL_REPOSITORY, SAM_COMMIT, Sam31Predictor
from .tiling import TileConfig, model_input, predict_tiled

DEFAULT_CHECKPOINT = Path("models/SAM3.1") / MODEL_FILENAME
TIFF_EXTENSIONS = {".tif", ".tiff"}


@dataclass(frozen=True)
class ImageInfo:
    width: int
    height: int
    calibration: PixelCalibration | None


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: dict) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def infer_image(
    path: Path,
    predictor: Sam31Predictor,
    *,
    prompt: str,
    guidance: Guidance | None = None,
    tiling: TileConfig | None = None,
    enhanced: bool = False,
) -> tuple[sv.Detections, ImageInfo]:
    raw, calibration = read_tiff(path)
    scale = (calibration.x_nm_per_px, calibration.y_nm_per_px) if calibration else None
    rgb = model_input(raw, enhanced=enhanced, pixel_size_nm=scale)
    if tiling is None:
        detections = predictor.predict(rgb, prompt=prompt, guidance=guidance)
    else:
        text = guidance.text if guidance and guidance.text is not None else prompt
        detections = predict_tiled(rgb, partial(predictor.predict, prompt=text), tiling)
    return detections, ImageInfo(width=raw.shape[1], height=raw.shape[0], calibration=calibration)


def coco_view(
    detections: sv.Detections,
    info: ImageInfo,
    *,
    image_id: int,
    name: str,
    first_annotation_id: int,
) -> tuple[dict, list[dict]]:
    record = {
        "id": image_id,
        "file_name": name,
        "width": info.width,
        "height": info.height,
        "valid_roi_xyxy": [0, 0, info.width, info.height],
    }
    if info.calibration:
        record.update(x_nm_per_px=info.calibration.x_nm_per_px, y_nm_per_px=info.calibration.y_nm_per_px)
    if not len(detections):
        return record, []

    masks = detections.mask
    shape = (info.height, info.width)
    if masks is None or masks.shape[1:] != shape:
        raise ValueError(f"{name}: predicted masks do not match the original image dimensions.")
    if not isinstance(masks, sv.CompactMask):
        inclusive = sv.mask_to_xyxy(masks).astype(int)
        masks = sv.CompactMask.from_dense(masks, inclusive, image_shape=shape)

    rles = masks.to_coco_rle(compressed=True)
    boxes = coco_mask.toBbox(rles)
    scores = detections.confidence
    annotations = []
    for i, (segmentation, area, box) in enumerate(zip(rles, masks.area, boxes, strict=True)):
        if not area:
            continue
        annotation = {
            "id": first_annotation_id + len(annotations),
            "image_id": image_id,
            "category_id": 1,
            "segmentation": segmentation,
            "area": int(area),
            "bbox": [int(value) for value in box],
            "iscrowd": 0,
            "attributes": {"review_status": "automatic"},
        }
        if scores is not None:
            annotation["score"] = float(scores[i])
        annotations.append(annotation)
    return record, annotations


def load_guidance(path: Path | None) -> dict[str, Guidance]:
    if path is None:
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        prompts = {}
        for name, entry in raw.items():
            text = entry.get("text")
            if text is not None and (not isinstance(text, str) or not text.strip()):
                raise ValueError(f"{name}: text must be a non-empty string.")
            if set(entry) - {"text", "boxes", "points"}:
                raise ValueError(f"{name}: prompt fields are text, boxes and points.")
            boxes = tuple(tuple(map(float, (x, y, w, h))) for x, y, w, h in entry.get("boxes", []))
            points = tuple((float(x), float(y), label) for x, y, label in entry.get("points", []))
            prompts[name] = Guidance(text=text, boxes=boxes, points=points)
        return prompts
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid prompt JSON in {path}: {exc}") from exc


def run_dataset(
    images: Path,
    out: Path,
    checkpoint: Path,
    *,
    prompt: str = "particle",
    guidance: dict[str, Guidance] | None = None,
    score: float = 0.5,
    max_objects: int = 128,
    tiling: TileConfig | None = None,
    enhanced: bool = False,
    resume: bool = False,
) -> dict:
    from tempfile import TemporaryDirectory

    from .run_state import lock_output

    started = perf_counter()
    images = images.resolve()
    sources = {
        path.relative_to(images).as_posix(): path
        for path in sorted(images.rglob("*"))
        if path.is_file() and path.suffix.lower() in TIFF_EXTENSIONS
    }
    if not sources:
        raise ValueError(f"No TIFF images found under {images}.")
    guidance = guidance or {}
    if unknown := guidance.keys() - sources.keys():
        raise ValueError(f"Prompt JSON references unknown TIFF files: {', '.join(sorted(unknown))}")
    if tiling is not None and any(entry.boxes or entry.points for entry in guidance.values()):
        raise ValueError("Use whole-image inference for pixel-coordinate box or point prompts.")
    if not prompt.strip():
        raise ValueError("The text prompt must be non-empty.")

    checkpoint = checkpoint.resolve()
    digest = file_sha256(checkpoint)
    sidecar_path = checkpoint.with_name("checkpoint.json")
    revision = None
    if sidecar_path.exists():
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        if sidecar.get("sha256") == digest:
            revision = sidecar.get("revision")
    model = {
        "repository": MODEL_REPOSITORY, "code_commit": SAM_COMMIT,
        "checkpoint_sha256": digest, "version": "sam3.1", "compile": False,
        "use_fa3": False, "score_threshold": score, "max_objects": max_objects,
    }
    parameters = {
        "prompt": prompt, "guidance": {name: asdict(entry) for name, entry in guidance.items()},
        "preprocessing": "p1" if enhanced else "p0",
        "tiling": asdict(tiling) if tiling else None,
    }
    identity = json.loads(json.dumps({
        "schema": 1, "model": model, "parameters": parameters,
        "input_directory": str(images),
        "inputs": list(sources),
    }, allow_nan=False))

    with lock_output(out) as lock_path:
        progress_path = out / "progress.json"
        state_dir = out / ".tem-run"
        runtime = {}
        if resume:
            if not progress_path.is_file():
                raise ValueError(f"No resumable TEM run found in {out}.")
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
            if progress["identity"] != identity:
                raise ValueError("Resume requires the original input inventory, model, and inference settings.")
            runtime = progress.get("runtime", {})
        else:
            if any(path != lock_path for path in out.iterdir()):
                raise ValueError(f"Output directory already contains files: {out}. Use --resume for the same run.")
            write_json(progress_path, {"identity": identity, "status": "incomplete", "runtime": runtime})
        state_dir.mkdir(exist_ok=True)

        saved: dict[int, dict] = {}
        for image_id, (name, path) in enumerate(sources.items(), 1):
            state_path = state_dir / f"{image_id}.json"
            if not state_path.is_file():
                continue
            view = json.loads(state_path.read_text(encoding="utf-8"))
            details = view["details"]
            if details["status"] == "ok":
                if (
                    details["file_name"] != name or details["image_id"] != image_id
                    or not path.resolve().is_relative_to(images)
                    or details["source_sha256"] != file_sha256(path)
                ):
                    raise ValueError(f"Source changed since the successful inference: {name}.")
                saved[image_id] = view
        next_annotation_id = 1 + max(
            (annotation["id"] for view in saved.values() for annotation in view["annotations"]),
            default=0,
        )
        if saved:
            runtime["peak_allocated_cuda_bytes"] = max(
                runtime.get("peak_allocated_cuda_bytes", 0),
                *(view["details"].get("peak_allocated_cuda_bytes", 0) for view in saved.values()),
            )
        write_json(progress_path, {"identity": identity, "status": "incomplete", "runtime": runtime})
        predictor = None
        if len(saved) < len(sources):
            predictor = Sam31Predictor(checkpoint, score=score, max_objects=max_objects)
            runtime = {
                "device": predictor.device, "torch": predictor.torch.__version__,
                "cuda": predictor.torch.version.cuda,
                "peak_allocated_cuda_bytes": runtime.get("peak_allocated_cuda_bytes", 0),
            }
            write_json(progress_path, {"identity": identity, "status": "incomplete", "runtime": runtime})

        coco = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "particle"}]}
        inference = []
        for image_id, (name, path) in enumerate(sources.items(), 1):
            if image_id in saved:
                view = saved[image_id]
                inference.append({**view["details"], "reused": True})
                coco["images"].append(view["record"])
                coco["annotations"].extend(view["annotations"])
                continue

            view_start = perf_counter()
            details = {"image_id": image_id, "file_name": name, "reused": False}
            view = {"details": details}
            try:
                if not path.resolve().is_relative_to(images):
                    raise ValueError("The TIFF resolves outside the input directory.")
                details["source_sha256"] = file_sha256(path)
                detections, info = infer_image(
                    path, predictor, prompt=prompt, guidance=guidance.get(name),
                    tiling=tiling, enhanced=enhanced,
                )
                record, annotations = coco_view(
                    detections, info, image_id=image_id, name=name,
                    first_annotation_id=next_annotation_id,
                )
                next_annotation_id += len(annotations)
                view.update(record=record, annotations=annotations)
                details.update(status="ok", particles=len(annotations), device=predictor.device)
            except (OSError, ValueError, TypeError, KeyError, RuntimeError, AssertionError) as exc:
                details.update(status="error", error=f"{type(exc).__name__}: {exc}")
            details["elapsed_seconds"] = perf_counter() - view_start
            details["peak_allocated_cuda_bytes"] = predictor.peak_cuda_bytes
            write_json(state_dir / f"{image_id}.json", view)
            if details["status"] == "ok":
                coco["images"].append(view["record"])
                coco["annotations"].extend(view["annotations"])
            inference.append(details)

        if predictor is not None:
            runtime["peak_allocated_cuda_bytes"] = max(
                runtime["peak_allocated_cuda_bytes"], predictor.peak_cuda_bytes,
            )
        status = "complete" if all(view["status"] == "ok" for view in inference) else "partial"
        metadata = {
            "mode": "sam3.1", "status": status,
            "model": {**model, "checkpoint": str(checkpoint), "checkpoint_revision": revision, **runtime},
            "parameters": parameters, "input_directory": str(images), "inference": inference,
        }
        coco_path = out / "instances.coco.json"
        with TemporaryDirectory(dir=state_dir) as temporary:
            staging = Path(temporary)
            staged_coco = staging / coco_path.name
            write_json(staged_coco, coco)
            result = measure_dataset(images, staged_coco, staging, run_metadata=metadata)
            expected_hashes = {
                view["image_id"]: view["source_sha256"] for view in inference if view["status"] == "ok"
            }
            for view in result["images"]:
                if view["source_sha256"] != expected_hashes[view["image_id"]]:
                    raise ValueError(f"Source changed during the run: {view['file_name']}.")
            for artifact in staging.rglob("*"):
                if artifact.is_file() and artifact != staging / "run.json":
                    target = out / artifact.relative_to(staging)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    artifact.replace(target)
        result["coco"] = str(coco_path.resolve())
        result["elapsed_seconds"] = perf_counter() - started
        write_json(out / "run.json", result)
        write_json(progress_path, {"identity": identity, "status": status, "runtime": runtime})
        return result


def run_command(
    images: Path = typer.Option(..., "--input", exists=True, file_okay=False, help="Source TIFF directory."),
    out: Path = typer.Option(..., file_okay=False, help="Output directory for this run."),
    checkpoint: Path = typer.Option(
        DEFAULT_CHECKPOINT, dir_okay=False, envvar="TEM_SAM31_CHECKPOINT",
        help="Local SAM 3.1 multiplex checkpoint.",
    ),
    prompt: str = typer.Option("particle", help="Default text prompt."),
    prompts: Path | None = typer.Option(None, exists=True, dir_okay=False, help="JSON prompts by relative TIFF path (text, XYWH boxes, or XY/label points)."),
    score: float = typer.Option(0.5, min=0.0, max=1.0, help="Minimum SAM instance score."),
    max_objects: int = typer.Option(128, min=1, help="Maximum SAM objects per session."),
    tile: int = typer.Option(0, min=0, help="Square tile width in pixels; zero uses the whole image."),
    overlap: int = typer.Option(256, min=0, help="Overlap between tiles in pixels."),
    merge: str = typer.Option("nmm", help="Tile merge: nmm, nms, or keep_all."),
    merge_metric: str = typer.Option("ios", help="Tile overlap metric: ios or iou."),
    merge_threshold: float = typer.Option(0.4, help="Tile overlap threshold."),
    enhanced: bool = typer.Option(False, help="Apply denoising and CLAHE before inference."),
    resume: bool = typer.Option(False, "--resume", help="Reuse successful views and retry incomplete views."),
) -> None:
    """Segment TIFF images with SAM 3.1 on CUDA and measure their particles."""
    try:
        tiling = TileConfig((tile, tile), (overlap, overlap), merge, merge_metric, merge_threshold) if tile else None
        result = run_dataset(
            images, out, checkpoint, prompt=prompt, guidance=load_guidance(prompts),
            score=score, max_objects=max_objects, tiling=tiling, enhanced=enhanced, resume=resume,
        )
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    failures = [view for view in result["inference"] if view["status"] == "error"]
    for view in failures:
        typer.echo(f"{view['file_name']}: {view['error']}", err=True)
    typer.echo(f"Measured {result['particles']} particles across {len(result['images'])} views.")
    if failures:
        raise typer.Exit(1)
