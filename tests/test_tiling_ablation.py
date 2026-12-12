import json
from dataclasses import replace

import numpy as np
import supervision as sv
import tifffile
from pycocotools import mask as coco_mask

from tem.ablation import Reference, evaluate_case, score
from tem.tiling import TileConfig, collect_tile_candidates, merge_tile_candidates


def detections(masks):
    if len(masks) == 0:
        return sv.Detections.empty()
    return sv.Detections(
        xyxy=sv.mask_to_xyxy(masks, coordinate_convention="exclusive"),
        mask=masks,
        confidence=np.ones(len(masks)),
        class_id=np.zeros(len(masks), dtype=int),
    )


def test_tile_masks_merge_in_source_coordinates():
    source = np.zeros((48, 112, 3), dtype=np.uint8)
    source[5:15, 7:18, 0] = 1
    source[18:35, 36:74, 0] = 2
    source[25:29, 48:53, 0] = 0
    source[40, 101, 0] = 3

    def predict(tile):
        plane = tile[..., 0]
        return detections(np.asarray([plane == token for token in np.unique(plane) if token]))

    config = TileConfig(size=(64, 48), overlap=(16, 0))
    candidates = collect_tile_candidates(source, predict, config)
    assert isinstance(candidates.mask, sv.CompactMask)
    assert len(candidates) == 4
    nms = merge_tile_candidates(candidates, replace(config, merge="nms"))
    nmm = merge_tile_candidates(candidates, config)
    assert len(nms) == len(nmm) == 3
    assert sorted(map(int, nmm.mask.area)) == [1, 110, 626]
    assert sorted(map(int, nms.mask.area))[-1] < 626
    exported = [coco_mask.decode(rle) for rle in nmm.mask.to_coco_rle(compressed=True)]
    assert all(any(np.array_equal(mask, source[..., 0] == key) for mask in exported) for key in (1, 2, 3))


def test_duplicate_predictions_receive_only_one_match():
    mask = np.zeros((9, 10), dtype=bool)
    mask[4:6, 3:5] = True
    rle = coco_mask.encode(np.asfortranarray(mask))
    result = score(
        [Reference(rle, 2, True)],
        detections(np.stack([mask, mask])),
        mask.shape,
        (30.0, 45.0),
    )
    assert result["matched"] == 1
    assert result["precision"] == 0.5
    assert result["recall_by_ecd_nm"][0] == {"nm": [60, 100], "truth": 1, "matched": 1, "recall": 1.0}
    assert result["tiny_center"] == {"truth": 1, "matched": 1}


def test_paired_ablation_reports_blank_input_and_true_negatives(tmp_path):
    raw = np.full((16, 24), 100, dtype=np.uint16)
    tifffile.imwrite(tmp_path / "blank.tif", raw)
    reference = tmp_path / "truth.json"
    reference.write_text(json.dumps({
        "images": [{
            "id": 1, "file_name": "blank.tif", "width": 24, "height": 16,
            "nm_per_px": 10, "role": "blank_control", "valid_membrane_area_px2": 384,
        }],
        "annotations": [],
    }))

    def blank_predict(rgb):
        assert rgb.dtype == np.uint8
        assert rgb.shape[-1] == 3
        return sv.Detections.empty()

    case = evaluate_case(tmp_path, reference, blank_predict, TileConfig((16, 16), (4, 4)))
    result = case["images"][0]
    assert result["paired_recall_difference"] is None
    assert result["conditions"]["A"]["prediction_calls"] == 1
    assert result["conditions"]["C"]["prediction_calls"] == 2
    for group in result["conditions"].values():
        assert group["metrics"]["predicted"] == 0
        assert group["metrics"]["blank_fp_per_um2"] == 0


def test_blank_density_counts_only_centroids_inside_membrane(tmp_path):
    raw = np.full((12, 20), 100, dtype=np.uint16)
    tifffile.imwrite(tmp_path / "blank.tif", raw)
    image = {
        "id": 1, "file_name": "blank.tif", "width": 20, "height": 12,
        "nm_per_px": 100, "role": "blank_control", "valid_membrane_area_px2": 64,
        "valid_membrane_bbox_xywh": [6, 2, 8, 8],
    }
    reference = tmp_path / "truth.json"
    config = TileConfig((20, 12), (4, 4))
    masks = np.zeros((2, 12, 20), dtype=bool)
    masks[0, 3, 7] = True
    masks[1, 9, 14] = True

    def evaluate():
        reference.write_text(json.dumps({"images": [image], "annotations": []}))
        report = evaluate_case(tmp_path, reference, lambda rgb: detections(masks), config)
        return report["images"][0]["conditions"]["A"]["metrics"]

    result = evaluate()
    assert result["predicted"] == 2
    assert result["blank_fp_per_um2"] == 1 / 0.64
    del image["valid_membrane_bbox_xywh"]
    assert evaluate()["blank_fp_per_um2"] is None
