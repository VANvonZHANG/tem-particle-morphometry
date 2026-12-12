import numpy as np
from pycocotools import mask as coco_mask
import pytest
import supervision as sv

from tem.run import ImageInfo, coco_view
from tem.sam_backend import Guidance, _detections


@pytest.mark.parametrize("use_compact", [False, True])
def test_sam_coco_preserves_holes_single_pixels_and_original_dimensions(use_compact):
    shape = (10, 17)
    full = np.zeros((3, *shape), dtype=np.bool_)
    full[0, 1:7, 2:7] = True
    full[0, 3:5, 3:5] = False
    full[1, -1, -1] = True
    full[2, 0, 0] = True
    detections = _detections({
        "out_binary_masks": full,
        "out_probs": [.9, .9, .1],
        "out_obj_ids": [7, 3, 5],
    }, shape, .5)
    assert detections.metadata["unfiltered_object_count"] == 3
    if use_compact:
        detections.mask = sv.CompactMask.from_dense(full[:2], sv.mask_to_xyxy(full[:2]), shape)

    record, annotations = coco_view(
        detections, ImageInfo(17, 10, None),
        image_id=3, name="test.tif", first_annotation_id=1,
    )
    assert (record["height"], record["width"]) == shape
    assert [annotation["bbox"] for annotation in annotations] == [[2, 1, 5, 6], [16, 9, 1, 1]]
    for image, annotation in zip(full[:2], annotations, strict=True):
        np.testing.assert_array_equal(coco_mask.decode(annotation["segmentation"]), image)
        assert annotation["area"] == int(np.sum(image))


def test_pixel_box_and_point_prompts_are_normalized_for_rectangular_frames():
    box = Guidance(boxes=((12, 6, 18, 9),)).request_fields(60, 30, "particle")
    assert box["bounding_boxes"] == [[.2, .2, .3, .3]]
    assert box["bounding_box_labels"] == [1]
    assert box["text"] == "particle"

    points = Guidance(points=((12, 6, 1), (30, 18, 0))).request_fields(60, 30, "particle")
    assert points["points"] == [[.2, .2], [.5, .6]]
    assert points["point_labels"] == [1, 0]
    assert "text" not in points
