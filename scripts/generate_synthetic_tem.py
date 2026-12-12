# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=1.26,<3", "scipy>=1.12,<2", "tifffile>=2024.1", "pillow>=10.4", "supervision[coco]==0.33.2"]
# ///
"""Generate a seeded bright-field TEM phantom. All specimen coordinates are in µm."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import supervision as sv
import tifffile
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from supervision.config import COCO_RAW_SEGMENTATION

GRID_DIAMETER = 3050.0
PITCH, OPENING, RIM = 125.0, 90.0, 100.0
ATLAS_WIDTH, ATLAS_PIXELS = 3328.0, 2048
NAMES = ["mineral_dust", "sea_salt", "soa_like"]
# Nominal footprint width before shape/aspect perturbations, not airborne diameter.
SIZE_RANGES = np.array([[0.7, 4.0], [0.45, 3.0], [0.06, 0.30]])
CATEGORIES = np.array([0.14, 0.16, 0.70])


def geometry(x, y):
    """Return disk and transmissive carbon-film windows in specimen coordinates."""
    r2 = x * x + y * y
    window_x = np.abs((x + PITCH / 2) % PITCH - PITCH / 2) < OPENING / 2
    window_y = np.abs((y + PITCH / 2) % PITCH - PITCH / 2) < OPENING / 2
    return r2 <= (GRID_DIAMETER / 2) ** 2, window_x & window_y & (
        r2 < (GRID_DIAMETER / 2 - RIM) ** 2
    )


def particles(rng, density, blank_cell):
    # Sample in the specimen square and retain only centers on the support film.
    n = rng.poisson(GRID_DIAMETER**2 * density)
    x, y = rng.uniform(-GRID_DIAMETER / 2, GRID_DIAMETER / 2, (2, n))
    _, film = geometry(x, y)
    empty_window = (np.abs(x - blank_cell[0]) < OPENING / 2) & (
        np.abs(y - blank_cell[1]) < OPENING / 2
    )
    x, y = x[film & ~empty_window], y[film & ~empty_window]
    kind = rng.choice(3, size=len(x), p=CATEGORIES)
    lo, hi = SIZE_RANGES[kind].T
    width = np.exp(rng.uniform(np.log(lo), np.log(hi)))
    return x, y, kind, width


def acquire(transmission, rng, blur):
    smooth = gaussian_filter(transmission, blur)
    counts = rng.poisson(np.maximum(smooth, 0) * 2400) + rng.normal(0, 4, smooth.shape)
    return np.clip(np.rint(counts * 20 + 380), 0, 65535).astype(np.uint16)


def save_tiff(path, raw, step):
    tifffile.imwrite(
        path,
        raw,
        photometric="minisblack",
        resolution=(10000 / step, 10000 / step),
        resolutionunit="CENTIMETER",
        metadata={"axes": "YX", "synthetic": True, "pixel_size_um": step},
    )


def make_atlas(scene, rng):
    step = ATLAS_WIDTH / ATLAS_PIXELS
    axis = (np.arange(ATLAS_PIXELS) + 0.5) * step - ATLAS_WIDTH / 2
    disk, film = geometry(axis[None, :], axis[:, None])
    x, y, kind, width = scene
    # Area-weighted low-resolution deposition. Subpixel SOA contributes only a
    # fractional attenuation. No minimum display radius is imposed.
    signal = np.zeros(film.shape)
    px = ((x + ATLAS_WIDTH / 2) / step).astype(int)
    py = ((y + ATLAS_WIDTH / 2) / step).astype(int)
    for group, strength in enumerate([0.52, 0.38, 0.07]):
        selected = kind == group
        deposit = np.zeros_like(signal)
        np.add.at(
            deposit,
            (py[selected], px[selected]),
            np.pi / 4 * (width[selected] / step) ** 2 * strength,
        )
        signal += gaussian_filter(deposit, [0.73, 0.62, 0.48][group])
    beam = (
        0.92 - 0.07 * (axis[:, None] ** 2 + axis[None, :] ** 2) / (ATLAS_WIDTH / 2) ** 2
    )
    return acquire(
        beam * np.where(film, 0.89 * np.exp(-signal), np.where(disk, 0.014, 1.0)),
        rng,
        0.65,
    )


def profile(kind, dx, dy, width, rng):
    """Return footprint and effective attenuation. This is a contrast phantom."""
    angle = rng.uniform(0, np.pi)
    aspect = rng.uniform(1.1, 2.3) if kind == 0 else rng.uniform(1.0, 1.35)
    u = (dx * np.cos(angle) + dy * np.sin(angle)) / (width / 2)
    v = (-dx * np.sin(angle) + dy * np.cos(angle)) / (width / (2 * aspect))
    if kind == 0:
        # Intersection of irregularly spaced faces with grain-to-grain contrast.
        n = rng.integers(5, 10)
        normals = (np.arange(n) + rng.uniform(-0.24, 0.24, n)) * 2 * np.pi / n
        edge = np.maximum.reduce(
            [(u * np.cos(a) + v * np.sin(a)) / rng.uniform(0.74, 0.97) for a in normals]
        )
        facet = (
            0.9
            + 0.19 * (u + 0.58 * v > rng.uniform(-0.4, 0.4))
            + 0.12 * np.sin(8 * u + 3 * v)
            + 0.07 * np.cos(15 * v - 2 * u)
        )
        depth = (
            rng.uniform(0.48, 1.7)
            * facet
            * (0.35 + 0.65 * np.sqrt(np.clip(1 - edge, 0, 1)))
        )
    elif kind == 1:
        power = rng.uniform(2.8, 8.0)
        edge = (np.abs(u) ** power + np.abs(v) ** power) ** (1 / power)
        core = rng.uniform(0.65, 0.97)
        depth = rng.uniform(0.35, 1.15) * (
            0.12 + 0.7 * (edge < core) + 0.25 * np.clip(1 - edge, 0, 1)
        )
    else:
        edge = np.hypot(u, v)
        depth = rng.uniform(0.07, 0.25) * np.sqrt(np.clip(1 - edge**2, 0, 1))
    return edge <= 1, np.where(edge <= 1, depth, 0)


def render_field(
    scene, center, size, step, seed, image_id, rng, *, whole_cell=False, cell_truth=False
):
    x, y, kind, width = scene
    origin = center - size * step / 2
    axis = (np.arange(size) + 0.5) * step
    _, film = geometry(origin[0] + axis[None, :], origin[1] + axis[:, None])
    tau = np.zeros((size, size))
    # Restrict evaluation to a conservative box around every intersecting footprint.
    near = (np.abs(x - center[0]) <= size * step / 2 + 2 * width) & (
        np.abs(y - center[1]) <= size * step / 2 + 2 * width
    )
    crop_runs, offsets, shapes, classes, attributes = [], [], [], [], []
    for idx in np.flatnonzero(near):
        pos = (np.array([x[idx], y[idx]]) - origin) / step
        radius = 2 * width[idx] / step + 1
        left, top = np.clip(np.floor(pos - radius).astype(int), 0, size)
        right, bottom = np.clip(np.ceil(pos + radius).astype(int), 0, size)
        region = np.s_[top:bottom, left:right]
        shape_rng = np.random.default_rng([seed, int(idx), 9001])
        dx = origin[0] + axis[None, left:right] - x[idx]
        dy = origin[1] + axis[top:bottom, None] - y[idx]
        if whole_cell:
            # Integrate each footprint over 4 x 4 subpixels. A faint particle
            # smaller than a detector pixel should have fractional contrast.
            delta = ((np.arange(4) + 0.5) / 4 - 0.5) * step
            fine_x = (dx.ravel()[:, None] + delta).reshape(1, -1)
            fine_y = (dy.ravel()[:, None] + delta).reshape(-1, 1)
            sampled, depth = profile(kind[idx], fine_x, fine_y, width[idx], shape_rng)
            sample_shape = (bottom - top, 4, right - left, 4)
            tau[region] += depth.reshape(sample_shape).mean(axis=(1, 3))
            if not cell_truth:
                continue
            footprint = sampled.reshape(sample_shape).sum(axis=(1, 3)) >= 8
        else:
            footprint, attenuation = profile(kind[idx], dx, dy, width[idx], shape_rng)
        visible = footprint & film[region]
        if not visible.any():
            continue
        if not whole_cell:
            tau[region] += attenuation * visible
        x0, y0, x1, y1 = sv.mask_to_xyxy(
            visible[None], coordinate_convention="exclusive"
        )[0]
        crop = visible[y0:y1, x0:x1]
        crop_runs.append(np.asarray(sv.mask_to_rle(crop), dtype=np.int32))
        offsets.append((left + x0, top + y0))
        shapes.append(crop.shape)
        classes.append(kind[idx])
        attributes.append(
            {
                "particle_id": int(idx) + 1,
                "synthetic": True,
                "center_um": [float(x[idx]), float(y[idx])],
                "nominal_width_um": float(width[idx]),
                "truncated": bool(
                    left + x0 == 0
                    or top + y0 == 0
                    or left + x1 == size
                    or top + y1 == size
                ),
                "copper_occluded": bool((footprint & ~film[region]).any()),
            }
        )
    # Carbon-film granularity, smooth thickness variation, finite PSF, shot/read noise.
    fine = gaussian_filter(rng.standard_normal(tau.shape), 0.85)
    coarse = gaussian_filter(rng.standard_normal(tau.shape), 15)
    illumination = (
        0.88
        + 0.016 * (axis / (size * step))
        + 0.028 * fine
        + 0.012 * coarse / max(coarse.std(), 1e-8)
    )
    raw = acquire(np.where(film, illumination * np.exp(-tau), 0.014), rng, 0.8)
    location = {
        "image_id": image_id,
        "origin_um": origin.tolist(),
        "nm_per_px": step * 1000,
    }
    if whole_cell and not cell_truth:
        return raw, None, [], location
    if whole_cell:
        location["valid_membrane_area_px2"] = int(film.sum())
        rows = np.flatnonzero(film.any(axis=1))
        columns = np.flatnonzero(film.any(axis=0))
        location["valid_membrane_bbox_xywh"] = [
            int(columns[0]), int(rows[0]),
            int(columns[-1] - columns[0] + 1), int(rows[-1] - rows[0] + 1),
        ]
    compact = sv.CompactMask(
        crop_runs,
        np.asarray(shapes, np.int32).reshape(-1, 2),
        np.asarray(offsets, np.int32).reshape(-1, 2),
        (size, size),
    )
    boxes = compact.bbox_xyxy.copy()
    boxes[:, 2:] += 1  # The COCO width includes the final covered pixel.
    det = sv.Detections(
        xyxy=boxes, mask=compact, class_id=np.asarray(classes, dtype=int)
    )
    return (
        raw,
        det,
        attributes,
        location,
    )


def rle_export(detections):
    encoded = np.empty(len(detections), object)
    encoded[:] = detections.mask.to_coco_rle(compressed=True)
    return sv.Detections(
        xyxy=detections.xyxy,
        class_id=detections.class_id,
        data={
            COCO_RAW_SEGMENTATION: encoded,
            "area": detections.mask.area,
            "iscrowd": np.zeros(len(detections), int),
        },
    )


def write_cell_truth(path, detections, entries, attributes, args):
    sv.DetectionDataset(NAMES, list(detections), detections).as_coco(
        annotations_path=str(path)
    )
    coco = json.loads(path.read_text())
    coco["info"] = {
        "description": "Native synthetic whole-cell truth; cells/ is the image root.",
        "foreground_rule": (
            "A membrane pixel belongs to a particle when at least 8 of its "
            "16 footprint subpixels are covered. Smaller footprints can affect "
            "intensity without leaving a reference mask."
        ),
        "particle_id_scope": "Shared by scales and local views generated with the same seed, field count and density.",
        "seed": args.seed,
        "requested_nonblank_fields": args.fields,
        "density_per_um2": args.density,
    }
    coco["licenses"] = []
    for image, entry in zip(coco["images"], entries, strict=True):
        assert image["file_name"] == entry["file_name"] and image["id"] == entry["image_id"]
        image.pop("license", None)
        image.pop("date_captured", None)
        image.update(entry)
    for annotation, attrs in zip(coco["annotations"], attributes, strict=True):
        annotation["attributes"] = attrs
    path.write_text(json.dumps(coco, indent=2) + "\n")


def preview(raw):
    return Image.fromarray(
        np.uint8(np.clip(raw.astype(float) / 48000 * 255, 0, 255))
    ).convert("RGB")


def generate(out, args):
    rng = np.random.default_rng(args.seed)
    step = args.nm_per_px / 1000
    cells = np.array(
        [
            (i * PITCH, j * PITCH)
            for i in range(-10, 11)
            for j in range(-10, 11)
            if np.hypot(i * PITCH, j * PITCH) < GRID_DIAMETER / 2 - RIM - PITCH
        ]
    )
    chosen = cells[rng.choice(len(cells), args.fields + 1, replace=False)]
    scene = particles(rng, args.density, chosen[-1])
    atlas = make_atlas(scene, rng)
    save_tiff(out / "whole_grid.tif", atlas, ATLAS_WIDTH / ATLAS_PIXELS)
    locator = preview(atlas)
    draw = ImageDraw.Draw(locator)
    images = out / "fields"
    images.mkdir()
    cell_dir = out / "cells"
    cell_dir.mkdir()
    annotations, fields, records = {}, [], []
    cell_annotations, cell_entries, cell_records = {}, [], []
    cell_views = []
    next_id = 1
    with sv.CSVSink(str(out / "particles.truth.csv")) as csv_sink:
        for i, cell_center in enumerate(chosen, 1):
            center = cell_center.copy()
            role = "film"
            if i == len(chosen):
                role = "blank_control"
            elif i == args.fields and args.fields > 1:
                offset = min(OPENING / 2, (PITCH - args.pixels * step) / 2)
                center = center + [offset, 0]
                role = "copper_edge"
            raw, det, attrs, location = render_field(
                scene, center, args.pixels, step, args.seed, i, rng
            )
            path = images / f"field_{i:03}.tif"
            save_tiff(path, raw, step)
            annotations[str(path)] = rle_export(det)
            labels = [str(j) for j in range(next_id, next_id + len(det))]
            overlay = sv.PolygonAnnotator(thickness=1).annotate(preview(raw), det)
            sv.LabelAnnotator(text_scale=0.35, text_thickness=1).annotate(
                overlay, det, labels=labels
            ).save(out / f"field_{i:03}_overlay.png")
            areas_px = det.mask.area
            areas_um = areas_px * step**2
            csv_sink.append(
                det,
                custom_data={
                    "image_id": i,
                    "file_name": path.name,
                    "annotation_id": np.arange(next_id, next_id + len(det)),
                    "synthetic_class": [NAMES[k] for k in det.class_id],
                    "area_px2": areas_px,
                    "area_um2": areas_um,
                    "ecd_um": np.sqrt(4 * areas_um / np.pi),
                    "truncated": [a["truncated"] for a in attrs],
                    "copper_occluded": [a["copper_occluded"] for a in attrs],
                },
            )
            next_id += len(det)
            records.extend(attrs)
            fields.append(
                dict(
                    **location,
                    file_name=path.name,
                    role=role,
                    count=len(det),
                    cell_id=i,
                )
            )
            cell_step = PITCH / args.cell_pixels
            cell_raw, cell_det, cell_attrs, cell_view = render_field(
                scene,
                cell_center,
                args.cell_pixels,
                cell_step,
                args.seed,
                i,
                np.random.default_rng([args.seed, i, 7251]),
                whole_cell=True,
                cell_truth=args.cell_truth,
            )
            cell_file = f"cells/cell_{i:03}.tif"
            save_tiff(out / cell_file, cell_raw, cell_step)
            if args.cell_truth:
                cell_annotations[str(out / cell_file)] = rle_export(cell_det)
                cell_entries.append(
                    dict(
                        **cell_view,
                        file_name=Path(cell_file).name,
                        role="blank_control" if i == len(chosen) else "film",
                        synthetic=True,
                    )
                )
                cell_records.extend(cell_attrs)
            cell_view.pop("image_id")
            cell_view.update(
                cell_id=i, file=cell_file, width_um=PITCH, pixels=args.cell_pixels
            )
            cell_locator = preview(cell_raw).resize(
                (1024, 1024), Image.Resampling.LANCZOS
            )
            field_xy = (
                (np.array(location["origin_um"]) - cell_view["origin_um"])
                * 1024
                / PITCH
            )
            span_px = args.pixels * step * 1024 / PITCH
            pen = ImageDraw.Draw(cell_locator)
            pen.rectangle((*field_xy, *(field_xy + span_px)), outline="red", width=2)
            pen.text(tuple(field_xy + 3), f"field {i:03}", fill="red")
            cell_view["locator"] = f"cells/cell_{i:03}_locator.png"
            cell_locator.save(out / cell_view["locator"])
            cell_views.append(cell_view)
            left, top = (
                (np.array(cell_view["origin_um"]) + ATLAS_WIDTH / 2)
                * ATLAS_PIXELS
                / ATLAS_WIDTH
            )
            span = PITCH * ATLAS_PIXELS / ATLAS_WIDTH
            draw.rectangle((left, top, left + span, top + span), outline="red", width=2)
            draw.text((left + span + 2, top), str(i), fill="red")
    locator.save(out / "grid_locator.png")
    coco_path = out / "instances.coco.json"
    sv.DetectionDataset(NAMES, list(annotations), annotations).as_coco(
        annotations_path=str(coco_path)
    )
    coco = json.loads(coco_path.read_text())
    coco["info"] = {
        "description": "Synthetic bright-field TEM phantom; fields/ is the image root."
    }
    coco["licenses"] = []
    for image, field in zip(coco["images"], fields, strict=True):
        assert (
            image["file_name"] == field["file_name"]
            and image["id"] == field["image_id"]
        )
        image.pop("license", None)
        image.pop("date_captured", None)
        image.update(synthetic=True, nm_per_px=field["nm_per_px"])
    for ann, attrs in zip(coco["annotations"], records, strict=True):
        ann["attributes"] = attrs
    coco_path.write_text(json.dumps(coco, indent=2) + "\n")
    if args.cell_truth:
        write_cell_truth(
            out / "cells.instances.coco.json", cell_annotations, cell_entries, cell_records, args
        )
    manifest = {
        "synthetic": True,
        "seed": args.seed,
        "requested_nonblank_fields": args.fields,
        "pixels": args.pixels,
        "density_per_um2": args.density,
        "scene_particle_count": len(scene[0]),
        "nominal_width_ranges_um": dict(zip(NAMES, SIZE_RANGES.tolist())),
        "grid": {
            "diameter_um": GRID_DIAMETER,
            "pitch_um": PITCH,
            "opening_um": OPENING,
            "rim_um": RIM,
        },
        "overview": {
            "file": "whole_grid.tif",
            "origin_um": [-ATLAS_WIDTH / 2] * 2,
            "nm_per_px": 1000 * ATLAS_WIDTH / ATLAS_PIXELS,
        },
        "coordinates": "upper-left pixel edge origin, +x right, +y down, units um",
        "cells": cell_views,
        "fields": fields,
    }
    (out / "scene.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--fields", type=int, default=3, help="sampled fields, plus one blank control"
    )
    parser.add_argument(
        "--cell-pixels",
        type=int,
        choices=(1024, 2048, 4096, 8192),
        default=2048,
        help="native samples across a 125 µm whole-cell view (independent of high-magnification fields)",
    )
    parser.add_argument(
        "--cell-truth",
        action="store_true",
        help="write native whole-cell COCO RLE using at least 50%% footprint coverage per pixel",
    )
    parser.add_argument("--nm-per-px", type=float, default=16)
    parser.add_argument("--pixels", type=int, default=768)
    parser.add_argument(
        "--density", type=float, default=0.16, help="mean centers per square µm of film"
    )
    args = parser.parse_args()
    if not (
        0 <= args.seed
        and 1 <= args.fields <= 64
        and 128 <= args.pixels <= 2048
        and 1 <= args.nm_per_px <= 100
        and args.pixels * args.nm_per_px <= 80_000
        and 0 < args.density <= 1
    ):
        parser.error(
            "require nonnegative seed, 1–64 fields, 128–2048 pixels, 1–100 nm/px, field ≤80 µm, density in (0, 1]"
        )
    if args.out.exists():
        parser.error("choose a new output directory")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        out = Path(tmp) / "output"
        out.mkdir()
        generate(out, args)
        out.rename(args.out)
    print(args.out.resolve())


if __name__ == "__main__":
    main()
