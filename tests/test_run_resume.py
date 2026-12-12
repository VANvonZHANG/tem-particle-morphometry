import csv
import json
from types import SimpleNamespace

import numpy as np
import supervision as sv
import tifffile
from typer.testing import CliRunner

from tem import run
from tem.cli import app


def test_resume_recovers_interruption_and_failed_view_with_stable_ids(tmp_path, monkeypatch):
    images = tmp_path / "images"
    images.mkdir()
    for name in ("film.tif", "retry.tif", "s_late.tif", "z_blank.tif"):
        tifffile.imwrite(images / name, np.zeros((16, 16), dtype=np.uint16))
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"test-only model identity")
    out = tmp_path / "out"
    args = ["run", "--input", str(images), "--out", str(out), "--checkpoint", str(checkpoint)]

    attempts = []
    fail = {"retry.tif": RuntimeError("temporary failure"), "z_blank.tif": KeyboardInterrupt()}
    model_starts = []

    def predictor(*args, **kwargs):
        model_starts.append(True)
        return SimpleNamespace(
            device="test stand-in",
            torch=SimpleNamespace(__version__="test", version=SimpleNamespace(cuda=None)),
            peak_cuda_bytes=0,
        )

    def infer(path, predictor, **kwargs):
        name = path.name
        attempts.append(name)
        if name in fail:
            raise fail[name]
        boxes = {"film.tif": (4, 4, 6, 6), "retry.tif": (5, 7, 8, 10), "s_late.tif": (5, 5, 7, 8)}
        detections = sv.Detections.empty()
        if name in boxes:
            x0, y0, x1, y1 = boxes[name]
            mask = np.zeros((1, 16, 16), dtype=bool)
            mask[0, y0:y1, x0:x1] = True
            detections = sv.Detections(xyxy=np.array([boxes[name]]), mask=mask)
        return detections, run.ImageInfo(16, 16, None)

    monkeypatch.setattr(run, "Sam31Predictor", predictor)
    monkeypatch.setattr(run, "infer_image", infer)
    runner = CliRunner()

    first = runner.invoke(app, args)
    assert first.exit_code == 130
    assert json.loads((out / "progress.json").read_text())["status"] == "incomplete"

    del fail["z_blank.tif"]
    attempts.clear()
    partial = runner.invoke(app, [*args, "--resume"])
    assert partial.exit_code != 0
    assert "temporary failure" in partial.output
    assert attempts == ["retry.tif", "z_blank.tif"]
    partial_data = json.loads((out / "instances.coco.json").read_text())
    assert [view["id"] for view in partial_data["images"]] == [1, 3, 4]
    assert [item["id"] for item in partial_data["annotations"]] == [1, 2]
    assert json.loads((out / "run.json").read_text())["status"] == "partial"

    fail.clear()
    attempts.clear()
    completed = runner.invoke(app, [*args, "--resume"])
    assert completed.exit_code == 0, completed.output
    assert attempts == ["retry.tif"]
    final = json.loads((out / "instances.coco.json").read_text())
    assert [view["id"] for view in final["images"]] == [1, 2, 3, 4]
    assert [final["annotations"][0], final["annotations"][2]] == partial_data["annotations"]
    assert [item["id"] for item in final["annotations"]] == [1, 3, 2]
    with (out / "particles.csv").open() as stream:
        assert [(row["image_id"], row["area_px2"]) for row in csv.DictReader(stream)] == [
            ("1", "4"), ("2", "9"), ("3", "6"),
        ]
    assert json.loads((out / "run.json").read_text())["status"] == "complete"

    attempts.clear()
    assert runner.invoke(app, [*args, "--resume"]).exit_code == 0
    assert not attempts and len(model_starts) == 3
    assert json.loads((out / "instances.coco.json").read_text()) == final

    changed_settings = runner.invoke(app, [*args, "--resume", "--score", "0.7"])
    assert changed_settings.exit_code != 0
    assert "original input inventory, model, and inference settings" in changed_settings.output

    checkpoint.write_bytes(b"changed model")
    changed_checkpoint = runner.invoke(app, [*args, "--resume"])
    assert changed_checkpoint.exit_code != 0
    assert "original input inventory, model, and inference settings" in changed_checkpoint.output
    checkpoint.write_bytes(b"test-only model identity")

    tifffile.imwrite(images / "film.tif", np.ones((16, 16), dtype=np.uint16))
    changed_source = runner.invoke(app, [*args, "--resume"])
    assert changed_source.exit_code != 0
    assert "Source changed since the successful inference" in changed_source.output
    assert json.loads((out / "instances.coco.json").read_text()) == final
