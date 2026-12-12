"""Import edited COCO masks into a new measured version."""

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import typer
from pycocotools import mask as coco_mask

from .measure import _canonical_rle, _indexed, measure_dataset


@dataclass(frozen=True)
class Mask:
    annotation: dict
    category: int
    rle: dict
    area: int
    bbox: list[float]

    @property
    def identity(self) -> tuple[int, str]:
        return self.category, self.rle["counts"]


def _named(records: dict[int, dict], key: str) -> dict[str, int]:
    names = {record[key]: id_ for id_, record in records.items()}
    if len(names) != len(records):
        raise ValueError(f"Duplicate COCO {key} values.")
    return names


def _masks(dataset: dict, views: dict, category_map: dict) -> dict[int, dict[int, Mask]]:
    by_view: dict[int, dict[int, Mask]] = defaultdict(dict)
    for id_, annotation in _indexed(dataset["annotations"], "annotation").items():
        image_id = annotation["image_id"]
        view = views[image_id]
        shape = (view["height"], view["width"])
        rle = _canonical_rle(annotation["segmentation"], shape)
        area = int(coco_mask.area(rle))
        bbox = coco_mask.toBbox(rle).tolist()
        x, y, width, height = bbox
        if not (0 < area <= shape[0] * shape[1] and 0 <= x < x + width <= shape[1]
                and 0 <= y < y + height <= shape[0]):
            raise ValueError(f"Annotation {id_} has an empty or out-of-bounds mask.")
        counts = rle["counts"]
        by_view[image_id][id_] = Mask(
            annotation, category_map[annotation["category_id"]],
            {"size": list(shape), "counts": counts.decode("ascii") if isinstance(counts, bytes) else counts},
            area, bbox,
        )
    return by_view


def _matches(previous: dict[int, Mask], edited: dict[int, Mask], stable_ids: bool) -> dict[int, int]:
    if stable_ids:
        return {id_: id_ for id_ in edited.keys() & previous.keys()}
    parents_by_mask = defaultdict(list)
    for id_, mask in previous.items():
        parents_by_mask[mask.identity].append(id_)
    edit_counts = Counter(mask.identity for mask in edited.values())
    return {
        id_: parents_by_mask[mask.identity][0]
        for id_, mask in edited.items()
        if edit_counts[mask.identity] == len(parents_by_mask[mask.identity]) == 1
    }


def _revise_view(
    previous: dict[int, Mask], edited: dict[int, Mask], image_id: int,
    new_ids: Iterator[int], stable_ids: bool, preserve_unchanged: bool,
) -> tuple[list[dict], list[dict]]:
    matches = _matches(previous, edited, stable_ids)
    remaining = previous.keys() - set(matches.values())
    possible_parents = defaultdict(list)
    for id_ in sorted(remaining):
        possible_parents[previous[id_].category].append(id_)
    ambiguous_parents = set()
    revised, changes = [], []
    for edited_id, mask in sorted(edited.items()):
        parent_id = matches.get(edited_id)
        old_mask = previous.get(parent_id)
        old = old_mask.annotation if old_mask else {}
        status = "reviewed"
        details = {"image_id": image_id, "editor_id": edited_id, "parent_id": parent_id}
        if old_mask is not None:
            output_id = parent_id
            action = "unchanged" if old_mask.rle == mask.rle else "reshaped"
            details["category_changed"] = old_mask.category != mask.category
            details["editor_annotation_id_changed"] = edited_id != parent_id
            if preserve_unchanged and old == mask.annotation:
                revised.append(old)
                changes.append({**details, "annotation_id": output_id, "action": action})
                continue
        else:
            output_id = next(new_ids)
            action = "added"
            candidates = possible_parents[mask.category]
            if candidates and not stable_ids:
                action, status = "identity_pending", "pending"
                details["possible_parent_ids"] = candidates
                ambiguous_parents.update(candidates)
        previous_attributes = old.get("attributes", {})
        edited_attributes = mask.annotation.get("attributes", {})
        dropped = sorted(previous_attributes.keys() - edited_attributes.keys())
        if dropped:
            details["editor_dropped_attributes"] = dropped
        attributes = {**previous_attributes, **edited_attributes}
        if status == "reviewed" and attributes.get("review_status") == "rejected":
            status = "rejected"
        attributes["review_status"] = status
        revised.append({
            **old, **mask.annotation, "id": output_id, "image_id": image_id,
            "category_id": mask.category, "segmentation": mask.rle, "area": mask.area,
            "bbox": mask.bbox, "iscrowd": int(mask.annotation.get("iscrowd", old.get("iscrowd", 0))),
            "attributes": attributes,
        })
        changes.append({**details, "annotation_id": output_id, "action": action})
    changes.extend({"image_id": image_id, "parent_id": id_, "action": "removed"}
                   for id_ in sorted(remaining - ambiguous_parents))
    return revised, changes


def _combine(parent: dict, edited: dict, stable_ids: bool, preserve_unchanged: bool) -> tuple[dict, dict]:
    parent_views = _indexed(parent["images"], "parent image")
    edited_views = _indexed(edited["images"], "edited image")
    parent_names = _named(parent_views, "file_name")
    _named(edited_views, "file_name")
    if not edited_views:
        raise ValueError("Edited COCO must contain at least one image.")
    image_map = {id_: parent_names[view["file_name"]] for id_, view in edited_views.items()}
    for id_, parent_id in image_map.items():
        edited_view, known_view = edited_views[id_], parent_views[parent_id]
        if any(edited_view[key] != known_view[key] for key in ("height", "width")):
            raise ValueError(f"Edited COCO dimensions changed for {known_view['file_name']}.")

    parent_categories = _indexed(parent["categories"], "parent category")
    edited_categories = _indexed(edited["categories"], "edited category")
    category_names = _named(parent_categories, "name")
    _named(edited_categories, "name")
    category_map = {id_: category_names[cat["name"]] for id_, cat in edited_categories.items()}
    old_masks = _masks(parent, parent_views, {id_: id_ for id_ in parent_categories})
    new_masks = _masks(edited, edited_views, category_map)
    selected = set(image_map.values())
    annotations = [ann for ann in parent["annotations"] if ann["image_id"] not in selected]
    new_ids = iter(range(max((ann["id"] for ann in parent["annotations"]), default=0) + 1, 2**63))
    changes = []
    for id_, parent_id in sorted(image_map.items(), key=lambda item: item[1]):
        revised, events = _revise_view(
            old_masks[parent_id], new_masks[id_], parent_id, new_ids, stable_ids, preserve_unchanged,
        )
        annotations.extend(revised)
        changes.extend(events)

    report = {"stable_editor_ids": stable_ids, "editor_image_ids": image_map,
              "editor_category_ids": category_map, "changes": changes}
    return {**parent, "annotations": sorted(annotations, key=lambda annotation: annotation["id"])}, report


def review_dataset(
    images: Path, parent: Path, edited: Path, out: Path, *, stable_ids: bool = False,
    preserve_unchanged: bool = False, retain_edited: bool = False, run_metadata: dict | None = None,
) -> dict:
    """Apply an edited COCO export to its parent and measure the new version."""
    parent_bytes, edited_bytes = parent.read_bytes(), edited.read_bytes()
    dataset, review = _combine(
        json.loads(parent_bytes), json.loads(edited_bytes), stable_ids, preserve_unchanged,
    )
    retained_edit = out / "edited.coco.json"
    review.update(parent=str(parent.resolve()), parent_sha256=hashlib.sha256(parent_bytes).hexdigest(),
                  edited=str((retained_edit if retain_edited else edited).resolve()),
                  edited_sha256=hashlib.sha256(edited_bytes).hexdigest())
    out.mkdir(parents=True, exist_ok=False)
    coco = out / "instances.coco.json"
    report = out / "review.json"
    try:
        with TemporaryDirectory(prefix=".review-", dir=out) as staging:
            work = Path(staging)
            staged_coco = work / coco.name
            _write_json(staged_coco, dataset)
            _write_json(work / report.name, review)
            if retain_edited:
                (work / retained_edit.name).write_bytes(edited_bytes)
            manifest = measure_dataset(images, staged_coco, work, run_metadata={
                **(run_metadata or {}), "review": str(report.resolve()),
                "parent_coco_sha256": review["parent_sha256"],
            })
            manifest["coco"] = str(coco.resolve())
            _write_json(work / "run.json", manifest)
            for artifact in sorted(work.iterdir(), key=lambda path: path.name == "run.json"):
                artifact.rename(out / artifact.name)
    except Exception:
        if not any(out.iterdir()):
            out.rmdir()
        raise
    return manifest


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def review_command(
    images: Path = typer.Option(..., exists=True, file_okay=False, help="Source TIFF directory."),
    parent: Path = typer.Option(..., exists=True, dir_okay=False, help="Parent COCO version."),
    edited: Path = typer.Option(..., exists=True, dir_okay=False, help="Edited COCO export."),
    out: Path = typer.Option(..., file_okay=False, help="New output directory."),
    stable_ids: bool = typer.Option(False, "--stable-ids", help="Trust editor annotation IDs to identify parent masks."),
) -> None:
    """Import an edited COCO export and measure the new version."""
    try:
        result = review_dataset(images, parent, edited, out, stable_ids=stable_ids)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"Measured {result['particles']} particles across {len(result['images'])} views.")


if __name__ == "__main__":
    typer.run(review_command)
