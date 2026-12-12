import csv
import json
import math

import numpy as np
import pytest
import tifffile
from PIL import Image
from pycocotools import mask as coco_mask
from typer.testing import CliRunner

from tem.cli import app
from tem.measure import measure_dataset


def test_measure_uses_pixels_from_original_tiff_and_exact_masks(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    raw = np.arange(63, dtype=np.uint16).reshape(7, 9)
    tifffile.imwrite(images / "marked.tif", raw, metadata={"x_nm_per_px": 3, "y_nm_per_px": 4})
    tifffile.imwrite(images / "blank.tif", raw, resolution=(300, 300), resolutionunit="INCH")
    holed = np.zeros(raw.shape, dtype=np.uint8)
    holed[2:5, 3:6] = 1
    holed[3, 4] = 0
    tiny = np.zeros_like(holed)
    tiny[2, 3] = 1
    annotations = []
    for id_, pixels in ((10, holed), (11, tiny)):
        segment = coco_mask.encode(np.asfortranarray(pixels))
        segment["counts"] = segment["counts"].decode("ascii")
        annotations.append({
            "id": id_, "image_id": 1, "category_id": 1, "segmentation": segment,
            "area": 1000, "bbox": [0, 0, 1, 1],
        })
    coco = tmp_path / "source.json"
    coco.write_text(json.dumps({
        "images": [
            {"id": 1, "file_name": "marked.tif", "width": 9, "height": 7},
            {"id": 2, "file_name": "blank.tif", "width": 9, "height": 7},
        ],
        "categories": [{"id": 1, "name": "particle"}],
        "annotations": annotations,
    }))

    out = tmp_path / "measurements"
    manifest = measure_dataset(images, coco, out)

    assert [view["particles"] for view in manifest["images"]] == [2, 0]
    assert manifest["images"][1]["calibration"] is None
    with (out / "particles.csv").open(newline="") as stream:
        ring, single = csv.DictReader(stream)
    assert ring["annotation_id"] == "10"
    assert (ring["x_px"], ring["y_px"], ring["width_px"], ring["height_px"]) == ("3", "2", "3", "3")
    assert int(ring["area_px2"]) == 8
    assert float(ring["area_nm2"]) == 96
    assert float(ring["ecd_nm"]) == pytest.approx(math.sqrt(4 * 96 / math.pi))
    assert float(ring["mean_raw_intensity"]) == raw[holed.astype(bool)].mean()
    assert float(ring["major_axis_nm"]) / float(ring["minor_axis_nm"]) == pytest.approx(4 / 3)
    assert (float(ring["centroid_x_px"]), float(ring["centroid_y_px"])) == (4, 3)
    assert (float(ring["centroid_x_nm"]), float(ring["centroid_y_nm"])) == (12, 12)
    assert float(ring["orientation_deg"]) == 90
    assert float(ring["eccentricity"]) == pytest.approx(math.sqrt(1 - (3 / 4)**2))
    assert (ring["component_count"], ring["hole_count"]) == ("1", "1")
    assert float(ring["filled_area_nm2"]) == 108
    assert float(ring["hole_area_nm2"]) == 12
    assert float(ring["hole_area_fraction"]) == pytest.approx(1 / 9)
    assert float(ring["perimeter_outer_nm"]) == 38
    assert float(ring["perimeter_holes_nm"]) == 10
    assert float(ring["perimeter_total_nm"]) == 48
    assert float(ring["circularity"]) == pytest.approx(4 * math.pi * 96 / 48**2)
    assert float(ring["outer_circularity"]) == pytest.approx(4 * math.pi * 108 / 38**2)
    assert float(ring["convex_hull_area_px2"]) == 9
    assert float(ring["convexity"]) == pytest.approx(1)
    assert float(ring["solidity"]) == pytest.approx(8 / 9)
    assert float(ring["feret_max_nm"]) == pytest.approx(math.sqrt(180))
    assert float(ring["feret_min_nm"]) == 9
    assert float(ring["feret_ratio"]) == pytest.approx(math.sqrt(180) / 9)
    assert float(ring["oriented_bbox_length_nm"]) == 12
    assert float(ring["oriented_bbox_width_nm"]) == 9
    assert (single["width_px"], single["height_px"], single["area_px2"]) == ("1", "1", "1")
    assert single["circularity"] == single["orientation_deg"] == ""
    with Image.open(out / "overlays" / "blank.png") as blank_overlay:
        blank = np.asarray(blank_overlay)
        assert np.array_equal(blank[:, :, 0], blank[:, :, 1])
    with (out / "size_distribution.csv").open(newline="") as stream:
        assert sum(int(row["count"]) for row in csv.DictReader(stream)) == 2


def test_measure_marks_outside_and_cut_masks_and_rejects_overlay_collision(tmp_path):
    raw = np.arange(64, dtype=np.uint16).reshape(8, 8)
    for filename in ("source.tif", "source.tiff"):
        tifffile.imwrite(tmp_path / filename, raw)
    image = {
        "id": 1, "file_name": "source.tif", "width": 8, "height": 8,
        "valid_roi_xyxy": [2, 2, 7, 7],
    }
    annotations = []
    for id_, (y, x) in enumerate(((0, 0), (1, 3)), start=1):
        pixels = np.zeros_like(raw, dtype=np.uint8)
        pixels[y:y + 2, x:x + 2] = 1
        rle = coco_mask.encode(np.asfortranarray(pixels))
        rle["counts"] = rle["counts"].decode("ascii")
        annotations.append({"id": id_, "image_id": 1, "category_id": 1, "segmentation": rle})
    dataset = {
        "images": [image], "categories": [{"id": 1, "name": "particle"}],
        "annotations": annotations,
    }
    coco = tmp_path / "source.json"
    coco.write_text(json.dumps(dataset))
    out = tmp_path / "measurements"
    measure_dataset(tmp_path, coco, out)
    with (out / "particles.csv").open(newline="") as stream:
        outside, truncated = csv.DictReader(stream)
    assert outside["exclusion_reasons"] == "outside_valid_roi"
    assert truncated["exclusion_reasons"] == "truncated"
    assert outside["area_px2"] == truncated["area_px2"] == "4"

    dataset["images"].append({**image, "id": 2, "file_name": "source.tiff"})
    coco.write_text(json.dumps(dataset))
    with pytest.raises(ValueError, match="same relative overlay name"):
        measure_dataset(tmp_path, coco, tmp_path / "collision")
    assert not (tmp_path / "collision").exists()


def test_measure_cli_without_overlays_can_measure_rotated_and_disconnected_masks(tmp_path):
    rows, cols = np.indices((13, 15))
    diamond = (abs(rows - 6) + abs(cols - 7) <= 3).astype(np.uint8)
    detached = (abs(rows - 2) + abs(cols - 2) == 0) | (abs(rows - 3) + abs(cols - 3) == 0)
    tifffile.imwrite(tmp_path / "view.tif", (rows + cols).astype(np.uint16))
    annotations = []
    for id_, mask in enumerate((diamond, detached), start=1):
        rle = coco_mask.encode(np.asfortranarray(mask, dtype=np.uint8))
        rle["counts"] = rle["counts"].decode("ascii")
        annotations.append({"id": id_, "image_id": 1, "category_id": 1, "segmentation": rle})
    coco = tmp_path / "source.json"
    coco.write_text(json.dumps({
        "images": [{"id": 1, "file_name": "view.tif", "height": 13, "width": 15}],
        "categories": [{"id": 1, "name": "particle"}],
        "annotations": annotations,
    }))
    output = tmp_path / "output"
    result = CliRunner().invoke(app, [
        "measure", "--images", str(tmp_path), "--coco", str(coco), "--out", str(output), "--no-overlays",
    ])

    assert result.exit_code == 0, result.output
    assert not (output / "overlays").exists()
    assert json.loads((output / "run.json").read_text())["images"][0]["overlay"] is None
    with (output / "particles.csv").open(newline="") as stream:
        rotated, disconnected = csv.DictReader(stream)
    assert rotated["area_nm2"] == rotated["feret_max_nm"] == ""
    assert float(rotated["feret_max_px"]) == 7
    assert float(rotated["feret_min_px"]) == pytest.approx(7 / math.sqrt(2))
    assert float(rotated["oriented_bbox_length_px"]) == pytest.approx(7 / math.sqrt(2))
    assert float(rotated["oriented_bbox_width_px"]) == pytest.approx(7 / math.sqrt(2))
    assert disconnected["component_count"] == "2"
    assert disconnected["hole_count"] == "0"
    assert disconnected["convexity"] == ""
