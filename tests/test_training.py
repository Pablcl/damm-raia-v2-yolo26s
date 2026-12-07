import importlib.util
from pathlib import Path
import cv2
import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "prepare", Path(__file__).resolve().parents[1] / "training/prepare.py"
)
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)
spec2 = importlib.util.spec_from_file_location(
    "evaluate_counting",
    Path(__file__).resolve().parents[1] / "training/evaluate_counting.py",
)
evaluation = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(evaluation)


def test_missing_annotations_are_not_negatives(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    labels = tmp_path / "labels"
    labels.mkdir()
    cv2.imwrite(str(images / "a.png"), np.zeros((20, 20, 3), np.uint8))
    manifest = tmp_path / "groups.csv"
    manifest.write_text("filename,group\na.png,source-a\n")
    with pytest.raises(ValueError, match="Falta anotación"):
        prepare.audit(images, labels, manifest)
    (labels / "a.txt").write_text("")
    _, summary = prepare.audit(images, labels, manifest)
    assert summary["negative_images"] == 1


def test_invalid_yolo_box_rejected(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    labels = tmp_path / "labels"
    labels.mkdir()
    cv2.imwrite(str(images / "a.png"), np.zeros((20, 20, 3), np.uint8))
    manifest = tmp_path / "groups.csv"
    manifest.write_text("filename,group\na.png,g\n")
    (labels / "a.txt").write_text("0 .9 .9 .9 .9")
    with pytest.raises(ValueError, match="fuera de rango"):
        prepare.audit(images, labels, manifest)


def test_split_protects_original_directory(tmp_path):
    with pytest.raises(ValueError, match="fuera de los directorios"):
        prepare.prepare(tmp_path, tmp_path, tmp_path / "groups.csv", tmp_path / "split")


def test_counting_evaluation_detects_misses_and_double_counts():
    truth = {
        "events": [
            {"kind": "placed", "sku": "SKU-001", "time": 1},
            {"kind": "removed", "sku": "SKU-001", "time": 4},
        ],
        "alerts": [],
    }
    prediction = {
        "events": [
            {"kind": "placed", "sku": "SKU-001", "time": 1},
            {"kind": "placed", "sku": "SKU-001", "time": 1.2},
        ],
        "alerts": [{"kind": "excess", "sku": "SKU-001", "time": 1.2}],
    }
    result = evaluation.evaluate(truth, prediction)
    assert result["missed_removals"] == 1 and result["possible_double_counts"] == 1
    assert result["total_absolute_count_error"] == 2 and result["false_alerts"] == 1


def test_grouped_split_keeps_exact_duplicates_together(tmp_path):
    import json

    images = tmp_path / "images"
    images.mkdir()
    labels = tmp_path / "labels"
    labels.mkdir()
    rng = np.random.default_rng(31)
    rows = ["filename,group"]
    for i in range(12):
        image = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
        for variant in range(2):
            filename = f"g{i}_v{variant}.png"
            cv2.imwrite(str(images / filename), image)
            (labels / Path(filename).with_suffix(".txt")).write_text(
                "0 .2 .2 .1 .1\n1 .5 .5 .1 .1\n2 .8 .8 .1 .1"
            )
            rows.append(f"{filename},group-{i}-{variant}")
    manifest = tmp_path / "groups.csv"
    manifest.write_text("\n".join(rows))
    output = tmp_path / "prepared"
    prepare.prepare(images, labels, manifest, output)
    assignments = json.loads((output / "split_manifest.json").read_text())
    for i in range(12):
        assert (
            len({r["split"] for r in assignments if r["filename"].startswith(f"g{i}_")})
            == 1
        )
    assert {r["split"] for r in assignments} == {"train", "val", "test"}


def test_retraining_preserves_previously_held_out_scenes(tmp_path):
    import json

    images = tmp_path / "images"
    images.mkdir()
    labels = tmp_path / "labels"
    labels.mkdir()
    rng = np.random.default_rng(9)
    rows = ["filename,group"]
    for i in range(12):
        filename = f"{i}.png"
        cv2.imwrite(
            str(images / filename), rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
        )
        (labels / f"{i}.txt").write_text("0 .2 .2 .1 .1\n1 .5 .5 .1 .1\n2 .8 .8 .1 .1")
        rows.append(f"{filename},g{i}")
    manifest = tmp_path / "groups.csv"
    manifest.write_text("\n".join(rows))
    first = tmp_path / "first"
    prepare.prepare(images, labels, manifest, first)
    prior = json.loads((first / "split_manifest.json").read_text())
    held = next(r for r in prior if r["split"] == "test")
    (images / "derivative.png").write_bytes((images / held["filename"]).read_bytes())
    (labels / "derivative.txt").write_text(
        (labels / Path(held["filename"]).with_suffix(".txt")).read_text()
    )
    rows.append("derivative.png,new-group")
    manifest.write_text("\n".join(rows))
    second = tmp_path / "second"
    prepare.prepare(
        images, labels, manifest, second, previous_split=first / "split_manifest.json"
    )
    actual = {
        r["filename"]: r["split"]
        for r in json.loads((second / "split_manifest.json").read_text())
    }
    assert actual["derivative.png"] == "test"
    assert all(actual[r["filename"]] == r["split"] for r in prior)
