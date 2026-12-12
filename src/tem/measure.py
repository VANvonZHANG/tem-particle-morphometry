"""Read original TIFF values and measure COCO masks in the original coordinates."""

import csv
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import supervision as sv
import tifffile
from PIL import Image
from pycocotools import mask as coco_mask
from scipy.ndimage import binary_erosion

from .morphology import MORPHOLOGY_COLUMNS, measure_shape


ECD_EDGES_NM = (0, 60, 100, 150, 300, 500, 1000, 2000, 5000, math.inf)
EXCLUSION_REASONS = (
    "truncated", "outside_valid_roi", "unresolved_overlap", "copper_occluded", "rejected",
)
PARTICLE_COLUMNS = (
    "sample_id", "image_id", "file_name", "annotation_id", "category_id",
    "mask_version", "review_status", "included", "included_in_nm_distribution",
    "exclusion_reasons", "touches_grid", "calibration_source", "x_nm_per_px",
    "y_nm_per_px", "x_px", "y_px", "width_px", "height_px", "area_px2",
    "ecd_px", "area_nm2", "ecd_nm", "major_axis_px", "minor_axis_px",
    "major_axis_nm", "minor_axis_nm", "aspect_ratio", "mean_raw_intensity",
    *MORPHOLOGY_COLUMNS,
)
SUMMARY_COLUMNS = (
    "sample_id", "mask_version", "images", "candidate_count", "included_count",
    "excluded_count", "missing_calibration_count", "reviewed_count",
    "nm_distribution_count", *EXCLUSION_REASONS,
)
DISTRIBUTION_COLUMNS = ("sample_id", "mask_version", "lower_nm", "upper_nm", "count")


@dataclass(frozen=True)
class PixelCalibration:
    x_nm_per_px: float
    y_nm_per_px: float
    source: str

    def __post_init__(self) -> None:
        for value in (self.x_nm_per_px, self.y_nm_per_px):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Pixel calibration must be positive and finite.")


def _calibration(metadata: dict, source: str) -> PixelCalibration | None:
    if "x_nm_per_px" in metadata or "y_nm_per_px" in metadata:
        return PixelCalibration(float(metadata["x_nm_per_px"]), float(metadata["y_nm_per_px"]), source)
    for key, nm in (("nm_per_px", 1), ("pixel_size_um", 1000)):
        if key in metadata:
            value = float(metadata[key]) * nm
            return PixelCalibration(value, value, source)
    return None


def read_tiff(path: Path) -> tuple[np.ndarray, PixelCalibration | None]:
    """Read a grayscale plane and explicit pixel-size metadata if available."""
    with tifffile.TiffFile(path) as image:
        raw = image.asarray()
        metadata = (image.shaped_metadata or ({},))[0]
    if raw.ndim != 2 or not raw.size or raw.dtype.kind not in "ui":
        raise ValueError(f"{path.name}: expected a non-empty 2D integer grayscale TIFF.")
    return raw, _calibration(metadata, "tiff_metadata")


def display_rgb(raw: np.ndarray, *, minimum_relative_span: float = 0.0) -> np.ndarray:
    """Map original grayscale values to RGB for inference or visualization."""
    sample = raw.reshape(-1)[::max(1, raw.size // 262_144)]
    low, high = np.percentile(sample, (1, 99.8))
    if high <= low:
        low, high = float(raw.min()), float(raw.max())
    if high <= low:
        return np.full((*raw.shape, 3), 127, dtype=np.uint8)
    low = min(low, high - minimum_relative_span * abs(high))
    gray = raw.astype(np.float32)
    gray -= low
    gray *= 255 / (high - low)
    np.clip(gray, 0, 255, out=gray)
    return np.repeat(gray.astype(np.uint8)[..., None], 3, axis=2)


def _canonical_rle(segmentation: dict | list, shape: tuple[int, int]) -> dict:
    height, width = shape
    if isinstance(segmentation, dict):
        if tuple(segmentation["size"]) != shape:
            raise ValueError("Mask size does not match source image dimensions.")
        if isinstance(segmentation["counts"], list):
            return coco_mask.frPyObjects(segmentation, height, width)
        return segmentation
    if isinstance(segmentation, list) and segmentation:
        return coco_mask.merge(coco_mask.frPyObjects(segmentation, height, width))
    raise ValueError("Expected a COCO polygon or RLE mask.")


def _indexed(records: list[dict], kind: str) -> dict[int, dict]:
    indexed = {}
    for record in records:
        key = record["id"]
        if type(key) is not int or key in indexed:
            raise ValueError(f"Non-integer or duplicate {kind} ID {key!r}.")
        indexed[key] = record
    return indexed


def _image_path(directory: Path, source_name: str) -> Path:
    path = (directory / source_name).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise ValueError(f"COCO image path escapes the image directory: {source_name}.")
    return path


def _measure_view(
    raw: np.ndarray,
    image: dict,
    annotations: list[dict],
    calibration: PixelCalibration | None,
    mask_version: str,
    sample_id: str,
    overlays: bool,
) -> tuple[list[dict], np.ndarray | None]:
    rgb = display_rgb(raw, minimum_relative_span=0.3) if overlays else None
    if not annotations:
        return [], rgb
    x0, y0, x1, y1 = image.get("valid_roi_xyxy", (0, 0, raw.shape[1], raw.shape[0]))
    if not (0 <= x0 < x1 <= raw.shape[1] and 0 <= y0 < y1 <= raw.shape[0]):
        raise ValueError(f"{image['file_name']}: invalid effective image boundary.")
    scale = (calibration.y_nm_per_px, calibration.x_nm_per_px) if calibration else None
    rows, labels, states, boxes = [], [], [], []
    for annotation in annotations:
        rle = _canonical_rle(annotation["segmentation"], raw.shape)
        x, y, width, height = map(int, coco_mask.toBbox(rle))
        if width <= 0 or height <= 0:
            raise ValueError(f"{image['file_name']}: all annotated masks must have foreground pixels.")
        inclusive = np.array([[x, y, x + width - 1, y + height - 1]])
        crop = sv.CompactMask.from_coco_rle([rle], xyxy=inclusive, image_shape=raw.shape).crop(0)
        geometry = measure_shape(crop, x=x, y=y, spacing=scale)
        area_px2, area_nm2 = geometry["area_px2"], geometry["area_nm2"]
        attrs = annotation.get("attributes", {})
        review_status = attrs.get("review_status", "automatic")
        left, top = max(x0 - x, 0), max(y0 - y, 0)
        right, bottom = min(x1 - x, width), min(y1 - y, height)
        inside = left < right and top < bottom and crop[top:bottom, left:right].any()
        reached_boundary = (
            x <= x0 or y <= y0 or x + width >= x1 or y + height >= y1
        )
        truncated = bool(attrs.get("truncated", False)) or (inside and reached_boundary)
        copper_occluded = bool(attrs.get("copper_occluded", False))
        flags = (
            truncated, not inside, bool(attrs.get("unresolved_overlap", False)), copper_occluded,
            bool(attrs.get("rejected", False)) or review_status == "rejected",
        )
        reasons = [key for key, flagged in zip(EXCLUSION_REASONS, flags, strict=True) if flagged]
        rows.append({
            "sample_id": sample_id,
            "image_id": image["id"],
            "file_name": image["file_name"],
            "annotation_id": annotation["id"],
            "category_id": annotation["category_id"],
            "mask_version": mask_version,
            "review_status": review_status,
            "included": not reasons,
            "included_in_nm_distribution": not reasons and calibration is not None,
            "exclusion_reasons": "|".join(reasons),
            "touches_grid": bool(attrs.get("touches_grid", False)) or copper_occluded,
            "calibration_source": calibration.source if calibration else None,
            "x_nm_per_px": calibration.x_nm_per_px if calibration else None,
            "y_nm_per_px": calibration.y_nm_per_px if calibration else None,
            "x_px": x, "y_px": y, "width_px": width, "height_px": height,
            **geometry,
            "ecd_px": math.sqrt(4 * area_px2 / math.pi),
            "ecd_nm": math.sqrt(4 * area_nm2 / math.pi) if area_nm2 is not None else None,
            "mean_raw_intensity": float(raw[y:y + height, x:x + width][crop].mean()),
        })
        if rgb is not None:
            flagged = bool(reasons) or review_status in {"pending", "unknown", "needs_review"}
            states.append(int(flagged))
            labels.append(f"{annotation['id']}{'?' if flagged else ''}")
            boxes.append((x, y, x + width, y + height))
            edge = crop & ~binary_erosion(crop)
            rgb[y:y + height, x:x + width][edge] = (255, 165, 52) if flagged else (72, 234, 200)
    if rgb is None:
        return rows, None
    detections = sv.Detections(xyxy=np.array(boxes), class_id=np.array(states))
    palette = sv.ColorPalette.from_hex(("#187967", "#a34b13"))
    annotator = sv.LabelAnnotator(color=palette, text_padding=2, text_scale=0.38, smart_position=True)
    preview = annotator.annotate(scene=Image.fromarray(rgb), detections=detections, labels=labels)
    return rows, np.asarray(preview)


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _aggregate(views: list[dict], particles: list[dict], version: str) -> tuple[list[dict], list[dict]]:
    rows_by_sample = defaultdict(list)
    view_counts: dict[str, int] = defaultdict(int)
    for view in views:
        view_counts[view["sample_id"]] += 1
    for row in particles:
        rows_by_sample[row["sample_id"]].append(row)
    summaries, distributions = [], []
    for sample, count in sorted(view_counts.items()):
        rows = rows_by_sample[sample]
        diameters = [row["ecd_nm"] for row in rows if row["included_in_nm_distribution"]]
        base = {"sample_id": sample, "mask_version": version}
        included = sum(row["included"] for row in rows)
        summaries.append({
            **base,
            "images": count,
            "candidate_count": len(rows),
            "included_count": included,
            "excluded_count": len(rows) - included,
            "missing_calibration_count": sum(row["calibration_source"] is None for row in rows),
            "reviewed_count": sum(row["review_status"] in {"reviewed", "approved", "rejected"} for row in rows),
            "nm_distribution_count": len(diameters),
            **{key: sum(key in row["exclusion_reasons"].split("|") for row in rows) for key in EXCLUSION_REASONS},
        })
        for lower, upper in zip(ECD_EDGES_NM[:-1], ECD_EDGES_NM[1:], strict=True):
            distributions.append({
                **base,
                "lower_nm": lower,
                "upper_nm": upper if math.isfinite(upper) else None,
                "count": sum(lower <= diameter < upper for diameter in diameters),
            })
    return summaries, distributions


def measure_dataset(
    images: Path,
    coco: Path,
    out: Path,
    *,
    mask_version: str | None = None,
    run_metadata: dict | None = None,
    overlays: bool = True,
) -> dict:
    """Publish measurements and previews for each image in an existing COCO version."""
    contents = coco.read_bytes()
    source_digest = hashlib.sha256(contents).hexdigest()
    version = mask_version or source_digest
    dataset = json.loads(contents)
    views = _indexed(dataset["images"], "image")
    categories = _indexed(dataset["categories"], "category")
    per_image = defaultdict(list)
    for annotation in _indexed(dataset["annotations"], "annotation").values():
        if annotation["image_id"] not in views or annotation["category_id"] not in categories:
            raise ValueError(f"Unrecognized image or category for annotation {annotation['id']}.")
        per_image[annotation["image_id"]].append(annotation)
    source_paths = {
        image_id: _image_path(images, record["file_name"])
        for image_id, record in views.items()
    }
    if len(set(source_paths.values())) != len(source_paths):
        raise ValueError("Multiple COCO images refer to the same source TIFF.")
    relative_paths = {
        image_id: source.relative_to(images.resolve()) for image_id, source in source_paths.items()
    }
    overlay_paths = {
        image_id: Path("overlays") / name.with_suffix(".png")
        for image_id, name in relative_paths.items()
    }
    if overlays and len(set(overlay_paths.values())) != len(overlay_paths):
        raise ValueError("Multiple source TIFFs have the same relative overlay name.")
    out.mkdir(parents=True, exist_ok=True)
    all_rows, outcomes = [], []
    for image_id, record in sorted(views.items()):
        source = source_paths[image_id]
        raw, metadata_calibration = read_tiff(source)
        if raw.shape != (record["height"], record["width"]):
            raise ValueError(f"{source.name}: TIFF dimensions do not match COCO.")
        calibration = metadata_calibration or _calibration(record, "coco_image_metadata")
        relative_name = relative_paths[image_id]
        sample_id = str(record.get("sample_id") or (relative_name.parts[0] if len(relative_name.parts) > 1 else images.resolve().name))
        rows, overlay = _measure_view(raw, record, per_image[image_id], calibration, version, sample_id, overlays)
        all_rows.extend(rows)
        overlay_path = None
        if overlay is not None:
            overlay_path = overlay_paths[image_id]
            (out / overlay_path).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(overlay).save(out / overlay_path)
        with source.open("rb") as stream:
            source_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        outcomes.append({
            "image_id": image_id, "file_name": record["file_name"], "sample_id": sample_id,
            "source_sha256": source_sha256, "status": "ok", "particles": len(rows),
            "calibration": asdict(calibration) if calibration else None,
            "valid_roi_xyxy": record.get("valid_roi_xyxy", [0, 0, raw.shape[1], raw.shape[0]]),
            "overlay": overlay_path.as_posix() if overlay_path else None,
        })
    summaries, distributions = _aggregate(outcomes, all_rows, version)
    _write_csv(out / "particles.csv", PARTICLE_COLUMNS, all_rows)
    _write_csv(out / "summary.csv", SUMMARY_COLUMNS, summaries)
    _write_csv(out / "size_distribution.csv", DISTRIBUTION_COLUMNS, distributions)
    manifest = {
        **(run_metadata or {}),
        "coco": str(coco.resolve()),
        "coco_sha256": source_digest,
        "mask_version": version,
        "measurement_rules": {
            "ecd": "sqrt(4 * area / pi)",
            "distribution_bounds": "[lower, upper)",
            "overlay_display": {"percentiles": [1, 99.8], "minimum_relative_span": 0.3} if overlays else None,
            "shape": {
                "centroid_origin": "center of pixel (0, 0)",
                "orientation": "clockwise from image +x, modulo 180 degrees",
                "connectivity": {"foreground": 4, "background": 8},
                "area": "foreground pixel count; hull area uses the raster convex hull",
                "outline": "marching squares at 0.5; Feret and oriented box use the contour convex hull",
                "unitless_shapes": "use physical spacing when available, otherwise pixels",
                "circularity": "4*pi*foreground area / total perimeter^2",
                "outer_circularity": "4*pi*filled area / outer perimeter^2",
                "invalid_circularity": "empty when the discretized estimate exceeds 1",
                "convexity": "hull perimeter / outer perimeter for a single component",
            },
        },
        "particles": len(all_rows),
        "images": outcomes,
    }
    (out / "run.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest
