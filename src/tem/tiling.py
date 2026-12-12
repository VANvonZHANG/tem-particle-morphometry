from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import supervision as sv
from scipy.ndimage import gaussian_filter
from skimage.exposure import equalize_adapthist
from supervision.config import SOURCE_IMAGE_METADATA_FIELD


Predict = Callable[[np.ndarray], sv.Detections]


@dataclass(frozen=True)
class TileConfig:
    size: tuple[int, int] = (1024, 1024)
    overlap: tuple[int, int] = (256, 256)
    merge: Literal["keep_all", "nms", "nmm"] = "nmm"
    metric: Literal["iou", "ios"] = "ios"
    threshold: float = 0.4

    def __post_init__(self) -> None:
        if any(not 0 <= o < s for s, o in zip(self.size, self.overlap, strict=True)):
            raise ValueError("Tile overlap must be nonnegative and smaller than its tile dimension")
        if len(self.size) != 2:
            raise ValueError("Tile size and overlap must each specify width and height")
        if self.merge not in {"keep_all", "nms", "nmm"}:
            raise ValueError("Tile merge must be keep_all, nms, or nmm")
        if self.metric not in {"iou", "ios"} or not 0 < self.threshold <= 1:
            raise ValueError("Tile overlap requires IoU or IoS and a threshold in (0, 1]")


def collect_tile_candidates(
    rgb: np.ndarray, predict: Predict, config: TileConfig
) -> sv.Detections:
    """Return the unfiltered set of masks in the original image coordinates."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("The tiler expects a uint8 RGB image")

    def predict_tile(tile: np.ndarray) -> sv.Detections:
        result = predict(tile)
        if len(result) and (result.mask is None or result.mask.shape[1:] != tile.shape[:2]):
            raise ValueError("Each predicted mask must match the tile canvas")
        return result

    slicer = sv.InferenceSlicer(
        callback=predict_tile,
        slice_wh=config.size,
        overlap_wh=config.overlap,
        overlap_filter=sv.OverlapFilter.KEEP_ALL,
        compact_masks=True,
        thread_workers=1,
        batch_size=1,
    )
    candidates = slicer(rgb)
    candidates.metadata.pop(SOURCE_IMAGE_METADATA_FIELD, None)
    return candidates


def merge_tile_candidates(candidates: sv.Detections, config: TileConfig) -> sv.Detections:
    if config.merge == "keep_all" or len(candidates) == 0:
        return candidates
    merge = candidates.with_nms if config.merge == "nms" else candidates.with_nmm
    return merge(
        threshold=config.threshold,
        overlap_metric=config.metric.upper(),
        overlap_on="mask",
    )


def predict_tiled(rgb: np.ndarray, predict: Predict, config: TileConfig) -> sv.Detections:
    return merge_tile_candidates(collect_tile_candidates(rgb, predict, config), config)


def clahe_window(
    shape: tuple[int, int], pixel_size_nm: tuple[float, float] | None, window_nm: float
) -> tuple[int, int]:
    if not np.isfinite(window_nm) or window_nm <= 0:
        raise ValueError("CLAHE window must be a positive finite length")
    if pixel_size_nm is None:
        return tuple(min(64, d) for d in shape)
    sx, sy = pixel_size_nm
    return tuple(min(d, max(1, round(window_nm / s))) for d, s in zip(shape, (sy, sx)))


def model_input(
    raw: np.ndarray,
    *,
    enhanced: bool = False,
    pixel_size_nm: tuple[float, float] | None = None,
    clahe_window_nm: float = 1024.0,
) -> np.ndarray:
    """Map the entire source image once, before any slices are taken."""
    from tem.measure import display_rgb

    if not enhanced:
        return display_rgb(raw)

    filtered = gaussian_filter(raw, sigma=0.8, output=np.float32)
    gray = display_rgb(filtered)[..., 0]
    if gray.min() == gray.max():
        return np.repeat(gray[..., None], 3, axis=2)
    window = clahe_window(raw.shape, pixel_size_nm, clahe_window_nm)
    gray = np.rint(255 * equalize_adapthist(gray, kernel_size=window, clip_limit=0.015))
    return np.repeat(gray.astype(np.uint8)[..., None], 3, axis=2)
