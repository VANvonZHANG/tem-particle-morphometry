from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import supervision as sv
from PIL import Image

MODEL_REPOSITORY = "facebook/sam3.1"
MODEL_FILENAME = "sam3.1_multiplex.pt"
SAM_COMMIT = "e5c4f025d249bee7882e25251e6c331f3830d101"


@dataclass(frozen=True)
class Guidance:
    text: str | None = None
    boxes: tuple[tuple[float, float, float, float], ...] = ()
    points: tuple[tuple[float, float, int], ...] = ()

    def request_fields(self, width: int, height: int, default_text: str) -> dict:
        if self.points:
            if self.boxes or self.text is not None:
                raise ValueError("Point prompts use their own session and cannot be combined with text or boxes.")
            if not any(label == 1 for _, _, label in self.points):
                raise ValueError("A point prompt needs a positive point.")
            points = []
            labels = []
            for x, y, label in self.points:
                if not (0 <= x < width and 0 <= y < height and label in (0, 1)):
                    raise ValueError("Point prompts must be inside the image and use a label of 0 or 1.")
                points.append([x / width, y / height])
                labels.append(label)
            return {"points": points, "point_labels": labels, "obj_id": 1}

        fields = {"text": self.text if self.text is not None else default_text}
        if self.boxes:
            boxes = []
            for x, y, w, h in self.boxes:
                if not (x >= 0 and y >= 0 and w > 0 and h > 0 and x + w <= width and y + h <= height):
                    raise ValueError("Prompt boxes must be positive-area XYWH boxes inside the image.")
                boxes.append([x / width, y / height, w / width, h / height])
            fields.update(bounding_boxes=boxes, bounding_box_labels=[1] * len(boxes))
        return fields


class Sam31Predictor:
    def __init__(self, checkpoint: Path, *, score: float = 0.5, max_objects: int = 128):
        if not checkpoint.is_file():
            raise FileNotFoundError(f"SAM 3.1 checkpoint does not exist: {checkpoint}")
        if not isfinite(score) or not 0 <= score <= 1 or max_objects < 1:
            raise ValueError("SAM score must be in [0, 1] and maximum objects must be positive.")
        try:
            import torch
            from sam3.model_builder import build_sam3_predictor
        except ImportError as exc:
            raise RuntimeError(f"Install the uv GPU extra to run SAM 3.1: {exc}") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("SAM 3.1 needs an available CUDA device.")
        self.torch = torch
        self.score = score
        self.max_objects = max_objects
        self.device = torch.cuda.get_device_name()
        torch.cuda.reset_peak_memory_stats()
        self._predictor = build_sam3_predictor(
            version="sam3.1",
            checkpoint_path=str(checkpoint),
            max_num_objects=max_objects,
            use_fa3=False,
            compile=False,
            async_loading_frames=False,
        )

    @property
    def peak_cuda_bytes(self) -> int:
        return self.torch.cuda.max_memory_allocated()

    def predict(
        self,
        rgb: np.ndarray,
        *,
        prompt: str = "particle",
        guidance: Guidance | None = None,
    ) -> sv.Detections:
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("SAM expects an H×W RGB uint8 input.")
        height, width = rgb.shape[:2]
        fields = (guidance or Guidance()).request_fields(width, height, prompt)
        with TemporaryDirectory(prefix="tem-sam31-") as temp:
            frame = Path(temp) / "frame.png"
            Image.fromarray(rgb).save(frame)
            request = self._predictor.handle_request
            session_id = request({"type": "start_session", "resource_path": str(frame)})["session_id"]
            try:
                result = request({
                    "type": "add_prompt",
                    "session_id": session_id,
                    "frame_index": 0,
                    "output_prob_thresh": self.score,
                    **fields,
                })["outputs"]
            finally:
                request({"type": "close_session", "session_id": session_id})
        return _detections(result, (height, width), self.score)


def _detections(outputs: dict, shape: tuple[int, int], threshold: float) -> sv.Detections:
    masks = np.asarray(outputs["out_binary_masks"], dtype=bool)
    scores = np.asarray(outputs["out_probs"], dtype=np.float32)
    object_ids = np.asarray(outputs["out_obj_ids"])
    if masks.ndim != 3 or masks.shape[1:] != shape or scores.shape != (len(masks),) or object_ids.shape != scores.shape:
        raise ValueError("SAM returned masks, scores, or object IDs that do not match the input frame.")
    metadata = {"unfiltered_object_count": len(scores)}
    keep = masks.any(axis=(1, 2)) & np.isfinite(scores) & (scores >= threshold)
    if not np.any(keep):
        detections = sv.Detections.empty()
        detections.metadata.update(metadata)
        return detections
    masks = masks[keep]
    return sv.Detections(
        xyxy=sv.mask_to_xyxy(masks, coordinate_convention="exclusive"),
        mask=masks,
        confidence=scores[keep],
        class_id=np.zeros(len(masks), dtype=np.int32),
        data={"sam_object_id": object_ids[keep]},
        metadata=metadata,
    )
