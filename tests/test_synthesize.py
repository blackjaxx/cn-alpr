import csv
import random
from pathlib import Path

import cv2
import numpy as np

from cn_alpr.plate_rules import validate_plate
from training.rec_dataset import read_labels_csv
from training.synthesize import (
    build_synthetic_dataset,
    make_plate_text,
    make_scene,
    render_plate,
    split_double_render,
)


def test_render_plate_and_text():
    rng = random.Random(1)
    for kind in ["blue", "green", "yellow", "white", "black", "double_yellow"]:
        text = make_plate_text(rng, kind)
        assert validate_plate(text).valid, text
        plate = render_plate(text, kind)
        assert plate.ndim == 3 and plate.shape[2] == 3
        assert plate.dtype == np.uint8
        if kind == "double_yellow":
            top, bottom = split_double_render(plate)
            assert top.shape[0] > 0 and bottom.shape[0] > 0


def test_make_scene():
    rng = random.Random(7)
    scene, anns = make_scene(rng, scene_size=(480, 360), max_plates=2)
    assert scene.shape == (360, 480, 3)
    assert 1 <= len(anns) <= 2
    for ann in anns:
        assert validate_plate(ann["text"]).valid
        assert ann["layer"] in ("single", "double")
        assert len(ann["quad"]) == 4
        x1, y1, x2, y2 = ann["bbox"]
        assert x2 > x1 and y2 > y1


def test_build_tiny_dataset(tmp_path: Path):
    out = tmp_path / "ds"
    stats = build_synthetic_dataset(
        out,
        scenes_train=3,
        scenes_val=1,
        rec_train=12,
        rec_val=4,
        seed=7,
        scene_size=(480, 360),
    )
    assert (out / "det" / "data.yaml").exists()
    assert (out / "rec" / "charset.json").exists()
    rows = read_labels_csv(out / "rec" / "labels.csv")
    assert len(rows) == stats["rec_train"] + stats["rec_val"]
    for row in rows:
        assert Path(row["path"]).exists()
        img = cv2.imread(row["path"])
        assert img is not None and img.shape[0] > 0
    label_files = list((out / "det" / "labels" / "train").glob("*.txt"))
    assert len(label_files) == 3
    for lf in label_files:
        lines = [ln for ln in lf.read_text().splitlines() if ln.strip()]
        assert lines
        for ln in lines:
            parts = ln.split()
            assert len(parts) == 5 and parts[0] in ("0", "1")
    with open(out / "rec" / "labels.csv", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["path", "text", "split"]
