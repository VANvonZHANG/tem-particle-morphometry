"""Pair four fixed SAM configurations on fully annotated images or cropped ROIs."""

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import supervision as sv
from pycocotools import mask as coco_mask
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from tem.measure import read_tiff
from tem.tiling import TileConfig, clahe_window, model_input, predict_tiled


CONDITIONS = (
    ("A", False, False),
    ("B", True, False),
    ("C", False, True),
    ("D", True, True),
)
SIZE_BINS_NM = ((60, 100), (100, 150), (150, 300))


@dataclass(frozen=True)
class Reference:
    segmentation: dict
    category_id: int
    complete: bool


def _rle(segmentation: dict | list, shape: tuple[int, int]) -> dict:
    height, width = shape
    if isinstance(segmentation, list):
        return coco_mask.merge(coco_mask.frPyObjects(segmentation, height, width))
    if tuple(segmentation["size"]) != shape:
        raise ValueError("Reference RLE canvas does not match the source image")
    if isinstance(segmentation["counts"], list):
        return coco_mask.frPyObjects(segmentation, height, width)
    return segmentation


def _prediction_rles(detections: sv.Detections, shape: tuple[int, int]) -> list[dict]:
    if len(detections) == 0:
        return []
    if detections.mask is None or detections.mask.shape[1:] != shape:
        raise ValueError("Predicted masks must match the evaluated image canvas")
    if isinstance(detections.mask, sv.CompactMask):
        return detections.mask.to_coco_rle(compressed=True)
    return [coco_mask.encode(np.asfortranarray(mask)) for mask in detections.mask]


def _match(eligible: np.ndarray, quality: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Each valid edge is worth more than any total gain from the IoU tie-break.
    rewards = np.where(eligible, 1 + quality / (min(eligible.shape) + 1), 0)
    rows, columns = linear_sum_assignment(rewards, maximize=True)
    valid = eligible[rows, columns]
    return rows[valid], columns[valid]


def _centers(rles: list[dict], shape: tuple[int, int]) -> np.ndarray:
    bounds = np.asarray(coco_mask.toBbox(rles)).reshape(-1, 4).astype(int)
    bounds[:, 2:] += bounds[:, :2] - 1
    masks = sv.CompactMask.from_coco_rle(rles, image_shape=shape, xyxy=bounds)
    centroids = []
    for index, (x0, y0) in enumerate(masks.offsets):
        y, x = np.nonzero(masks.crop(index))
        centroids.append((x0 + x.mean() + 0.5, y0 + y.mean() + 0.5))
    return np.asarray(centroids).reshape(-1, 2)


def score(
    truth: list[Reference],
    predictions: sv.Detections,
    shape: tuple[int, int],
    pixel_size_nm: tuple[float, float] | None,
    *,
    iou_threshold: float = 0.5,
    center_tolerance_nm: float = 100.0,
) -> dict:
    """Match one-to-one with mask IoU, independent of synthetic truth categories."""
    reference_rles = [reference.segmentation for reference in truth]
    prediction_rles = _prediction_rles(predictions, shape)
    reference_area = np.asarray(coco_mask.area(reference_rles))
    prediction_area = np.asarray(coco_mask.area(prediction_rles))
    if np.any(reference_area == 0) or np.any(prediction_area == 0):
        raise ValueError("Score requires nonempty reference and prediction masks")
    iou = np.asarray(coco_mask.iou(prediction_rles, reference_rles, [0] * len(truth)))
    iou = iou.reshape(len(prediction_rles), len(truth))
    rows, columns = _match(iou >= iou_threshold, iou)
    complete = np.array([item.complete for item in truth], dtype=bool)
    true_positive = len(rows)
    counts_by_category = {}
    categories = np.array([item.category_id for item in truth], dtype=int)
    for category in np.unique(categories):
        counts_by_category[int(category)] = {
            "truth": int((categories == category).sum()),
            "matched": int((categories[columns] == category).sum()),
        }
    result = {
        "truth": len(truth),
        "predicted": len(prediction_rles),
        "matched": true_positive,
        "precision": true_positive / len(prediction_rles) if prediction_rles else None,
        "recall": true_positive / len(truth) if truth else None,
        "recall_by_truth_category": counts_by_category,
        "mean_matched_iou": float(iou[rows, columns].mean()) if true_positive else None,
        "complete_truth": int(complete.sum()),
    }
    if pixel_size_nm is None:
        return result

    physical_area_per_pixel = float(np.prod(pixel_size_nm))
    reference_ecd = np.sqrt(reference_area * physical_area_per_pixel * (4 / np.pi))
    prediction_ecd = np.sqrt(prediction_area * physical_area_per_pixel * (4 / np.pi))
    matched = np.zeros(len(truth), dtype=bool)
    matched[columns] = True
    size_recall = []
    for lo, hi in SIZE_BINS_NM:
        upper = reference_ecd <= hi if hi == 300 else reference_ecd < hi
        in_bin = (reference_ecd >= lo) & upper & complete
        denominator = int(in_bin.sum())
        numerator = int((matched & in_bin).sum())
        size_recall.append(
            {
                "nm": [lo, hi],
                "truth": denominator,
                "matched": numerator,
                "recall": numerator / denominator if denominator else None,
            }
        )
    tiny = (reference_area <= 9) & complete
    center_matches = 0
    if prediction_rles and tiny.any():
        tiny_rles = [rle for rle, keep in zip(reference_rles, tiny, strict=True) if keep]
        distances = cdist(
            _centers(prediction_rles, shape) * pixel_size_nm,
            _centers(tiny_rles, shape) * pixel_size_nm,
        )
        _, matched_centers = _match(
            distances <= center_tolerance_nm, 1 / (1 + distances)
        )
        center_matches = len(matched_centers)
    valid_matches = complete[columns]
    row_ecd = prediction_ecd[rows[valid_matches]]
    col_ecd = reference_ecd[columns[valid_matches]]
    ecd_errors = (row_ecd - col_ecd) / col_ecd
    result.update(
        recall_by_ecd_nm=size_recall,
        tiny_center={"truth": int(tiny.sum()), "matched": center_matches},
        matched_relative_ecd_bias_median=float(np.median(ecd_errors)) if len(ecd_errors) else None,
    )
    return result


def _calibration(record: dict, embedded) -> tuple[float, float] | None:
    scale = record.get("nm_per_px")
    if embedded is not None:
        sizes = (embedded.x_nm_per_px, embedded.y_nm_per_px)
    elif "x_nm_per_px" in record or "y_nm_per_px" in record:
        if "x_nm_per_px" not in record or "y_nm_per_px" not in record:
            raise ValueError("Both physical pixel dimensions are required")
        sizes = (float(record["x_nm_per_px"]), float(record["y_nm_per_px"]))
    elif scale is not None:
        sizes = (float(scale), float(scale)) if np.isscalar(scale) else tuple(map(float, scale))
    else:
        return None
    if len(sizes) != 2 or not np.isfinite(sizes).all() or min(sizes) <= 0:
        raise ValueError("Physical pixel size must be positive and finite")
    return sizes


def _case_reference(coco: dict, image_id: int, shape: tuple[int, int]) -> list[Reference]:
    result = []
    for annotation in coco["annotations"]:
        if annotation["image_id"] != image_id:
            continue
        if annotation.get("iscrowd"):
            raise ValueError("Ablation requires per-particle reference masks, not crowd areas")
        attributes = annotation.get("attributes") or {}
        incomplete = ("truncated", "copper_occluded", "unresolved_overlap", "rejected")
        complete = not any(attributes.get(key) for key in incomplete)
        result.append(
            Reference(_rle(annotation["segmentation"], shape), annotation["category_id"], complete)
        )
    return result


def _blank_density(
    record: dict,
    detections: sv.Detections,
    shape: tuple[int, int],
    pixel_size_nm: tuple[float, float],
) -> float | None:
    area_px = record.get("valid_membrane_area_px2")
    if area_px is None:
        return None
    if not 0 < area_px <= shape[0] * shape[1]:
        raise ValueError("Valid membrane area must be positive and within the image")
    bounds = record.get("valid_membrane_bbox_xywh")
    if bounds is None:
        if area_px != shape[0] * shape[1]:
            return None
        false_positives = len(detections)
    else:
        x, y, width, height = bounds
        if not (
            0 <= x < x + width <= shape[1]
            and 0 <= y < y + height <= shape[0]
            and width * height == area_px
        ):
            raise ValueError("Valid membrane bounds must be an in-frame rectangle matching its area")
        rles = _prediction_rles(detections, shape)
        false_positives = 0
        if rles:
            centers = _centers(rles, shape)
            inside = (centers >= [x, y]) & (centers < [x + width, y + height])
            false_positives = int(inside.all(axis=1).sum())
    area_um2 = float(area_px) * float(np.prod(pixel_size_nm)) / 1_000_000
    return false_positives / area_um2


def evaluate_case(
    image_dir: Path,
    reference_path: Path,
    predict,
    tile_config: TileConfig,
    *,
    clahe_window_nm: float = 1024.0,
    center_tolerance_nm: float = 100.0,
    max_objects: int | None = None,
    cuda=None,
) -> dict:
    dataset = json.loads(reference_path.read_text())
    root = image_dir.resolve()
    images = []
    for record in dataset["images"]:
        path = (root / record["file_name"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Reference file_name leaves the image directory: {record['file_name']}")
        raw, embedded = read_tiff(path)
        shape = (record["height"], record["width"])
        if raw.shape != shape:
            raise ValueError(f"Reference dimensions do not match {path.name}")
        pixel_size = _calibration(record, embedded)
        reference = _case_reference(dataset, record["id"], shape)
        groups = {}
        for label, enhanced, tiled in CONDITIONS:
            call_counts = []

            def count_predict(rgb):
                detections = predict(rgb)
                call_counts.append(
                    int(detections.metadata.get("unfiltered_object_count", len(detections)))
                )
                return detections

            if cuda is not None:
                cuda.synchronize()
                cuda.reset_peak_memory_stats()
            started = perf_counter()
            rgb = model_input(
                raw, enhanced=enhanced, pixel_size_nm=pixel_size, clahe_window_nm=clahe_window_nm
            )
            detections = predict_tiled(rgb, count_predict, tile_config) if tiled else count_predict(rgb)
            if cuda is not None:
                cuda.synchronize()
            elapsed = perf_counter() - started
            metrics = score(
                reference,
                detections,
                shape,
                pixel_size,
                center_tolerance_nm=center_tolerance_nm,
            )
            if not reference and pixel_size is not None:
                metrics["blank_fp_per_um2"] = _blank_density(record, detections, shape, pixel_size)
            groups[label] = {
                "metrics": metrics,
                "preprocess_infer_merge_s": elapsed,
                "cuda_peak_allocated_bytes": cuda.max_memory_allocated() if cuda is not None else None,
                "prediction_calls": len(call_counts),
                "max_objects_observed_per_call": max(call_counts),
                "observed_capacity_reached": max(call_counts) >= max_objects
                if max_objects is not None else None,
                "clahe_window_hw": clahe_window(shape, pixel_size, clahe_window_nm)
                if enhanced else None,
            }
        recall = {key: group["metrics"]["recall"] for key, group in groups.items()}
        paired = None
        if reference:
            a, b, c, d = (recall[key] for key in "ABCD")
            paired = {"B-A": b - a, "C-A": c - a, "D-C": d - c, "interaction": (d - c) - (b - a)}
        images.append(
            {
                "image_id": record["id"],
                "file_name": record["file_name"],
                "shape_hw": shape,
                "pixel_size_xy_nm": pixel_size,
                "substrate": record.get("substrate"),
                "role": record.get("role"),
                "conditions": groups,
                "paired_recall_difference": paired,
            }
        )
    return {"images": images, "reference_categories": dataset.get("categories", [])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", nargs=3, metavar=("NAME", "IMAGES", "COCO"), required=True)
    parser.add_argument("--split", choices=("development", "holdout"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompt", default="particle")
    parser.add_argument("--score", type=float, default=0.5)
    parser.add_argument("--max-objects", type=int, default=128)
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--overlap", type=int, default=256)
    parser.add_argument("--merge", choices=("keep_all", "nms", "nmm"), default="nmm")
    parser.add_argument("--metric", choices=("iou", "ios"), default="ios")
    parser.add_argument("--merge-threshold", type=float, default=0.4)
    parser.add_argument("--clahe-window-nm", type=float, default=1024.0)
    parser.add_argument("--center-tolerance-nm", type=float, default=100.0)
    args = parser.parse_args()

    import torch

    from tem.sam_backend import Sam31Predictor

    config = TileConfig(
        (args.tile_size,) * 2, (args.overlap,) * 2, args.merge, args.metric, args.merge_threshold
    )
    if len({name for name, _, _ in args.case}) != len(args.case):
        parser.error("Case names must be unique within the report")
    if not np.isfinite(args.center_tolerance_nm) or args.center_tolerance_nm <= 0:
        parser.error("Center tolerance must be positive and finite")
    with args.checkpoint.open("rb") as checkpoint:
        checksum = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    backend = Sam31Predictor(checkpoint=args.checkpoint, score=args.score, max_objects=args.max_objects)
    predict = partial(backend.predict, prompt=args.prompt)
    reports = {}
    for name, images, reference in args.case:
        reports[name] = evaluate_case(
            Path(images),
            Path(reference),
            predict,
            config,
            clahe_window_nm=args.clahe_window_nm,
            center_tolerance_nm=args.center_tolerance_nm,
            max_objects=args.max_objects,
            cuda=torch.cuda,
        )
    report = {
        "split": args.split,
        "model": "facebook/sam3.1",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": checksum,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "prompt": args.prompt,
        "score_threshold": args.score,
        "max_objects": args.max_objects,
        "tile_config": asdict(config),
        "clahe_window_nm": args.clahe_window_nm,
        "center_tolerance_nm": args.center_tolerance_nm,
        "mask_iou_threshold": 0.5,
        "evaluation_coverage": "fully annotated input canvases",
        "conditions": {key: {"enhanced": enhanced, "tiled": tiled} for key, enhanced, tiled in CONDITIONS},
        "cases": reports,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
