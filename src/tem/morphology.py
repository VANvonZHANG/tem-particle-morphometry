"""Measure two-dimensional shape from one bounding-box-local mask."""

import math

import numpy as np
from scipy.spatial import ConvexHull
from skimage.measure import find_contours, regionprops


OUTLINE_LENGTHS = (
    "perimeter_outer", "perimeter_holes", "perimeter_total", "convex_hull_perimeter",
    "feret_max", "feret_min", "oriented_bbox_length", "oriented_bbox_width",
)
MORPHOLOGY_COLUMNS = (
    "centroid_x_px", "centroid_y_px", "centroid_x_nm", "centroid_y_nm",
    "orientation_deg", "eccentricity",
    *(f"{name}_{unit}" for name in OUTLINE_LENGTHS for unit in ("px", "nm")),
    "feret_ratio", "convex_hull_area_px2", "convex_hull_area_nm2",
    "circularity", "outer_circularity", "solidity", "convexity", "bbox_fill_fraction",
    "component_count", "hole_count", "filled_area_px2", "filled_area_nm2",
    "hole_area_px2", "hole_area_nm2", "hole_area_fraction",
)


def _contours(mask: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    outer, holes = [], []
    for contour in find_contours(np.pad(mask, 1), 0.5, positive_orientation="high"):
        row, col = contour.T
        twice_signed_area = col[:-1] @ row[1:] - row[:-1] @ col[1:]
        (outer if twice_signed_area < 0 else holes).append(contour)
    return outer, holes


def _outline_lengths(
    outer: list[np.ndarray], holes: list[np.ndarray], hull: np.ndarray,
    spacing: tuple[float, float],
) -> dict[str, float]:
    outline = sum(float(np.linalg.norm(np.diff(c, axis=0) * spacing, axis=1).sum()) for c in outer)
    hole_outline = sum(float(np.linalg.norm(np.diff(c, axis=0) * spacing, axis=1).sum()) for c in holes)
    vertices = hull * spacing
    edges = np.roll(vertices, -1, axis=0) - vertices
    lengths = np.linalg.norm(edges, axis=1)
    feret_max_squared, feret_min = 0.0, math.inf
    best_area = math.inf
    rectangle_length = rectangle_width = 0.0
    for vertex, direction in zip(vertices, edges / lengths[:, None], strict=True):
        # Keep only one vector of differences instead of a matrix of vertex pairs.
        offsets = vertices - vertex
        feret_max_squared = max(feret_max_squared, float(np.einsum("ij,ij->i", offsets, offsets).max()))
        width = float(np.ptp(offsets @ np.array([-direction[1], direction[0]])))
        length = float(np.ptp(offsets @ direction))
        feret_min = min(feret_min, width)
        area = width * length
        if area < best_area:
            best_area = area
            rectangle_length, rectangle_width = max(length, width), min(length, width)

    return {
        "perimeter_outer": outline,
        "perimeter_holes": float(hole_outline),
        "perimeter_total": outline + hole_outline,
        "convex_hull_perimeter": float(lengths.sum()),
        "feret_max": math.sqrt(feret_max_squared),
        "feret_min": feret_min,
        "oriented_bbox_length": rectangle_length,
        "oriented_bbox_width": rectangle_width,
    }


def _circularity(area: float, perimeter: float) -> float | None:
    value = 4 * math.pi * area / perimeter**2
    # Very small masks can give incompatible raster-area and contour estimates.
    return min(value, 1.0) if value <= 1.0 + 1e-9 else None


def measure_shape(
    mask: np.ndarray, *, x: int, y: int, spacing: tuple[float, float] | None,
) -> dict[str, float | int | None]:
    """Use pixel spacing in (row, column) order when it is available."""
    # All foreground pixels belong to the same COCO instance, including disconnected parts.
    labels = mask.view(np.uint8)
    (pixel,) = regionprops(labels)
    isotropic = spacing is not None and spacing[0] == spacing[1]
    shape = regionprops(labels, spacing=spacing)[0] if spacing is not None and not isotropic else pixel
    cy, cx = pixel.centroid
    cx, cy = float(cx) + x, float(cy) + y
    sy, sx = spacing or (1.0, 1.0)
    pixel_area = sy * sx
    area = int(pixel.area)
    filled_area = int(pixel.area_filled)
    hole_area = filled_area - area
    area_convex = int(pixel.area_convex)

    outer, holes = _contours(mask)
    vertices = np.concatenate([contour[:-1] for contour in outer])
    hull = vertices[ConvexHull(vertices).vertices]
    lengths_px = _outline_lengths(outer, holes, hull, (1.0, 1.0))
    lengths_nm = None
    if isotropic:
        lengths_nm = {name: value * sx for name, value in lengths_px.items()}
    elif spacing is not None:
        lengths_nm = _outline_lengths(outer, holes, hull, spacing)
    lengths = lengths_nm or lengths_px

    major = float(shape.axis_major_length)
    minor = float(shape.axis_minor_length)
    nm_factor = sx if isotropic else 1.0
    return {
        "area_px2": area,
        "area_nm2": area * pixel_area if spacing is not None else None,
        "major_axis_px": float(pixel.axis_major_length),
        "minor_axis_px": float(pixel.axis_minor_length),
        "major_axis_nm": major * nm_factor if spacing is not None else None,
        "minor_axis_nm": minor * nm_factor if spacing is not None else None,
        "aspect_ratio": major / minor if minor else None,
        "centroid_x_px": cx,
        "centroid_y_px": cy,
        "centroid_x_nm": cx * sx if spacing is not None else None,
        "centroid_y_nm": cy * sy if spacing is not None else None,
        "orientation_deg": None if math.isclose(major, minor) else (90 - math.degrees(shape.orientation)) % 180,
        "eccentricity": float(shape.eccentricity),
        **{f"{name}_px": value for name, value in lengths_px.items()},
        **{f"{name}_nm": lengths_nm[name] if lengths_nm is not None else None for name in OUTLINE_LENGTHS},
        "feret_ratio": lengths["feret_max"] / lengths["feret_min"],
        "convex_hull_area_px2": area_convex,
        "convex_hull_area_nm2": area_convex * pixel_area if spacing is not None else None,
        "circularity": _circularity(area * pixel_area, lengths["perimeter_total"]),
        "outer_circularity": _circularity(filled_area * pixel_area, lengths["perimeter_outer"]),
        "solidity": float(pixel.solidity),
        "convexity": min(lengths["convex_hull_perimeter"] / lengths["perimeter_outer"], 1.0)
        if len(outer) == 1 else None,
        "bbox_fill_fraction": float(pixel.extent),
        "component_count": len(outer),
        "hole_count": len(holes),
        "filled_area_px2": filled_area,
        "filled_area_nm2": filled_area * pixel_area if spacing is not None else None,
        "hole_area_px2": hole_area,
        "hole_area_nm2": hole_area * pixel_area if spacing is not None else None,
        "hole_area_fraction": hole_area / filled_area,
    }
