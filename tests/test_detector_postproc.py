import numpy as np

from cn_alpr.config import DetectorConfig
from cn_alpr.detector import OnnxYoloDetector, resolve_providers
from cn_alpr.image_ops import (
    estimate_plate_color,
    letterbox,
    nms,
    order_quad_points,
    scale_boxes,
    splice_double_layer,
    split_double_layer,
)
from training.synthesize import render_plate


def _detector(**kwargs):
    det = object.__new__(OnnxYoloDetector)
    base = dict(num_classes=2, class_names=["single", "double"], conf_threshold=0.25, iou_threshold=0.45)
    base.update(kwargs)
    det.cfg = DetectorConfig(**base)
    return det


def test_letterbox_and_scale_boxes():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    out, ratio, pad = letterbox(img, (416, 416), stride=32)
    assert out.shape == (416, 416, 3)
    assert abs(ratio - 0.65) < 1e-6
    assert pad == (0.0, 52.0)
    boxes = scale_boxes(np.array([[100.0, 200.0, 300.0, 400.0]]), ratio, pad, (480, 640))
    assert np.allclose(boxes[0], [100 / 0.65, (200 - 52) / 0.65, 300 / 0.65, 480.0], atol=1e-3)


def test_nms():
    boxes = np.array([[0, 0, 100, 100], [10, 10, 110, 110], [200, 200, 300, 300]], dtype=float)
    scores = np.array([0.9, 0.8, 0.7])
    keep = nms(boxes, scores, 0.45)
    assert keep == [0, 2]


def test_order_quad_points():
    pts = np.array([[386, 473], [177, 454], [154, 383], [363, 402]], dtype=float)
    ordered = order_quad_points(pts)
    assert ordered.tolist() == [[154.0, 383.0], [363.0, 402.0], [386.0, 473.0], [177.0, 454.0]]


def test_parse_v8_output():
    det = _detector()
    arr = np.zeros((1, 6, 2), dtype=np.float32)
    arr[0, :, 0] = [100, 100, 40, 20, 0.9, 0.1]
    arr[0, :, 1] = [200, 150, 50, 20, 0.1, 0.8]
    dets = det._parse_output(arr, 1.0, (0.0, 0.0), (480, 640))
    assert len(dets) == 2
    by_score = sorted(dets, key=lambda d: -d.score)
    assert by_score[0].class_id == 0 and abs(by_score[0].score - 0.9) < 1e-6
    assert np.allclose(by_score[0].box, [80, 90, 120, 110])
    assert by_score[1].class_id == 1 and np.allclose(by_score[1].box, [175, 140, 225, 160])


def test_parse_end2end_output():
    det = _detector()
    arr = np.array([[[80, 90, 120, 110, 0.9, 0], [175, 140, 225, 160, 0.8, 1]]], dtype=np.float32)
    dets = det._parse_output(arr, 1.0, (0.0, 0.0), (480, 640))
    assert len(dets) == 2
    assert dets[0].class_id == 0 and dets[1].class_id == 1
    assert np.allclose(dets[1].box, [175, 140, 225, 160])


def test_parse_pose_output():
    det = _detector(num_classes=1, class_names=["plate"], keypoints=4)
    arr = np.zeros((1, 13, 1), dtype=np.float32)
    arr[0, :, 0] = [100, 100, 40, 20, 0.9, 80, 90, 120, 90, 120, 110, 80, 110]
    dets = det._parse_output(arr, 1.0, (0.0, 0.0), (480, 640))
    assert len(dets) == 1
    assert dets[0].keypoints is not None and len(dets[0].keypoints) == 4
    assert np.allclose(dets[0].keypoints[0], [80, 90])


def test_estimate_color_and_split_double():
    blue = render_plate("京A12345", "blue")
    yellow = render_plate("京A12345", "yellow")
    green = render_plate("京AD12345", "green")
    assert estimate_plate_color(blue[:, :, ::-1])[0] == "blue"
    assert estimate_plate_color(yellow[:, :, ::-1])[0] == "yellow"
    assert estimate_plate_color(green[:, :, ::-1])[0] == "green"
    double = render_plate("京A12345", "double_yellow")
    top, bottom = split_double_layer(double[:, :, ::-1])
    assert top.shape[0] > 0 and bottom.shape[0] > 0
    assert 0.35 * double.shape[0] <= top.shape[0] <= 0.65 * double.shape[0]
    spliced = splice_double_layer(double[:, :, ::-1])
    assert spliced.shape == (48, 160, 3)


def test_resolve_providers_has_cpu():
    assert "CPUExecutionProvider" in resolve_providers(["cpu"])
    assert "CPUExecutionProvider" in resolve_providers(["not-a-provider"])
