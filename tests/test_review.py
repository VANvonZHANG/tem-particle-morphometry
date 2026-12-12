import csv
import hashlib
import json

import numpy as np
import pytest
import supervision as sv
import tifffile
from PIL import Image

from tem.review import review_dataset
from tem import refine


def _polygon(id_, image_id, category_id, x, y, side):
    return {
        "id": id_, "image_id": image_id, "category_id": category_id,
        "segmentation": [[x, y, x + side, y, x + side, y + side, x, y + side]],
        "area": 999, "bbox": [0, 0, 1, 1],
    }


def _fixture(tmp_path):
    raw = np.arange(20 * 24, dtype=np.uint16).reshape(20, 24)
    views = [{"id": i, "file_name": f"view-{i}.tif", "height": 20, "width": 24} for i in (1, 2)]
    for view in views:
        tifffile.imwrite(tmp_path / view["file_name"], raw, metadata={"nm_per_px": 8})
    first = _polygon(7, 1, 1, 2, 2, 3)
    first["attributes"] = {"touches_grid": True}
    parent = {
        "images": views, "categories": [{"id": 1, "name": "particle"}],
        "annotations": [first, _polygon(8, 1, 1, 9, 9, 2), _polygon(30, 2, 1, 12, 12, 4)],
    }
    source = tmp_path / "parent.json"
    source.write_text(json.dumps(parent))
    return source, parent


def test_review_remeasures_changes_and_preserves_other_views(tmp_path):
    source, parent = _fixture(tmp_path)
    edited = tmp_path / "edited.json"
    edited.write_text(json.dumps({
        "images": [{**parent["images"][0], "id": 42}],
        "categories": [{"id": 4, "name": "particle"}],
        "annotations": [
            _polygon(7, 42, 4, 2, 2, 5), _polygon(99, 42, 4, 11, 11, 2),
            _polygon(100, 42, 4, 14, 14, 3),
        ],
    }))
    dest = tmp_path / "reviewed"
    result = review_dataset(tmp_path, source, edited, dest, stable_ids=True)

    assert json.loads(source.read_text()) == parent
    assert result["particles"] == 4
    assert result["parent_coco_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert result["coco"] == str(dest / "instances.coco.json")
    revised = json.loads((dest / "instances.coco.json").read_text())
    assert revised["images"] == parent["images"]
    records = {ann["id"]: ann for ann in revised["annotations"]}
    assert set(records) == {7, 30, 31, 32}
    assert records[30] == parent["annotations"][2]
    assert records[7]["area"] == 25 and records[7]["bbox"] == [2, 2, 5, 5]
    assert records[31]["area"] == 4 and records[31]["category_id"] == 1
    report = json.loads((dest / "review.json").read_text())
    assert [change["action"] for change in report["changes"]] == ["reshaped", "added", "added", "removed"]
    assert report["changes"][0]["editor_dropped_attributes"] == ["touches_grid"]
    with (dest / "particles.csv").open() as stream:
        rows = {int(row["annotation_id"]): row for row in csv.DictReader(stream)}
    assert set(rows) == set(records)
    assert float(rows[7]["area_nm2"]) == 1600
    assert rows[7]["review_status"] == "reviewed"
    with (dest / "size_distribution.csv").open() as stream:
        assert sum(int(row["count"]) for row in csv.DictReader(stream)) == 4
    with Image.open(dest / "overlays" / "view-1.png") as overlay:
        assert overlay.size == (24, 20)
    with pytest.raises(FileExistsError):
        review_dataset(tmp_path, source, edited, dest, stable_ids=True)
    assert json.loads((dest / "instances.coco.json").read_text()) == revised


def test_review_tracks_renumbered_masks_and_leaves_uncertain_identity_pending(tmp_path):
    source, parent = _fixture(tmp_path)
    edited = tmp_path / "renumbered.json"
    edited.write_text(json.dumps({
        "images": [{**parent["images"][0], "id": 10}], "categories": parent["categories"],
        "annotations": [_polygon(9, 10, 1, 2, 2, 3), _polygon(7, 10, 1, 9, 9, 3)],
    }))
    dest = tmp_path / "pending"
    review_dataset(tmp_path, source, edited, dest)
    report = json.loads((dest / "review.json").read_text())
    pending, exact = report["changes"]
    assert pending["action"] == "identity_pending"
    assert pending["annotation_id"] == 31 and pending["possible_parent_ids"] == [8]
    assert exact["annotation_id"] == 7 and exact["editor_annotation_id_changed"]
    confirmed = json.loads((dest / "instances.coco.json").read_text())
    assert confirmed["annotations"][-1]["attributes"]["review_status"] == "pending"


def test_refine_point_prompt_replaces_only_selected_annotation(tmp_path, monkeypatch):
    source, parent = _fixture(tmp_path)
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"fixture")
    guidance = tmp_path / "prompts.json"
    guidance.write_text(json.dumps({"view-1.tif": {"points": [[3, 4, 1], [15, 16, 0]]}}))

    class Predictor:
        def __init__(self, path, **options):
            assert path == checkpoint

        def predict(self, rgb, *, prompt, guidance):
            assert rgb.shape == (20, 24, 3) and prompt == "particle"
            assert guidance.points == ((3, 4, 1), (15, 16, 0))
            masks = np.zeros((1, 20, 24), dtype=bool)
            masks[0, 2:8, 2:6] = True
            return sv.Detections(xyxy=np.array([[2, 2, 6, 8]]), mask=masks)

    monkeypatch.setattr(refine, "Sam31Predictor", Predictor)
    out = tmp_path / "refined"
    result = refine.refine_dataset(
        tmp_path, source, guidance, out, checkpoint, image_id=1, annotation_id=7,
    )
    revised = json.loads((out / "instances.coco.json").read_text())
    assert result["particles"] == 3
    assert result["refinement"]["annotation_id"] == 7
    assert revised["images"] == parent["images"]
    reshaped, nearby, other_view = revised["annotations"]
    assert reshaped["id"] == 7 and reshaped["area"] == 24
    assert nearby == parent["annotations"][1]
    assert other_view == parent["annotations"][2]
    assert (out / "edited.coco.json").is_file()
