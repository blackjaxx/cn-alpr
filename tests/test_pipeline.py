import cv2
import numpy as np

from cn_alpr.config import AppConfig
from cn_alpr.detector import BaseDetector
from cn_alpr.pipeline import PlatePipeline
from cn_alpr.recognizer import BaseRecognizer
from cn_alpr.types import Detection, Recognition
from training.synthesize import render_plate


class FakeDetector(BaseDetector):
    def __init__(self, dets):
        self.dets = dets

    def detect(self, image_bgr):
        return list(self.dets)


class FakeRecognizer(BaseRecognizer):
    def __init__(self, texts, conf=0.95):
        self.texts = list(texts)
        self.conf = conf
        self.calls = 0

    def recognize(self, crop_bgr):
        text = self.texts[min(self.calls, len(self.texts) - 1)]
        self.calls += 1
        return Recognition(text=text, raw_text=text, confidence=self.conf, char_probs=[self.conf] * len(text))


def _scene(kind="blue", text="京A12345", box=(100, 100, 320, 170)):
    scene = np.full((480, 640, 3), 245, dtype=np.uint8)
    plate = render_plate(text, kind)[:, :, ::-1]
    x1, y1, x2, y2 = box
    plate = cv2.resize(plate, (x2 - x1, y2 - y1))
    scene[y1:y2, x1:x2] = plate
    return scene


def test_pipeline_accepts_single_plate():
    cfg = AppConfig()
    cfg.rules.min_confidence = 0.8
    det = Detection(box=(100, 100, 320, 170), score=0.9, class_id=0)
    rec = FakeRecognizer(["京A12345"])
    pipe = PlatePipeline(FakeDetector([det]), rec, cfg)
    image = _scene()
    results = pipe.recognize(image)
    assert len(results) == 1
    r = results[0]
    assert r.accepted and r.text == "京A12345"
    assert r.color == "blue" and r.layer == "single" and r.plate_kind == "standard"
    assert r.reason == "ok"


def test_pipeline_rejects_low_confidence():
    cfg = AppConfig()
    cfg.rules.min_confidence = 0.8
    det = Detection(box=(100, 100, 320, 170), score=0.9, class_id=0)
    pipe = PlatePipeline(FakeDetector([det]), FakeRecognizer(["京A12345"], conf=0.5), cfg)
    results = pipe.recognize(_scene())
    assert len(results) == 1 and not results[0].accepted
    assert results[0].reason == "low_confidence"


def test_pipeline_double_layer():
    cfg = AppConfig()
    cfg.rules.min_confidence = 0.8
    det = Detection(box=(100, 100, 320, 210), score=0.9, class_id=1)
    rec = FakeRecognizer(["京A12345"], conf=0.93)
    pipe = PlatePipeline(FakeDetector([det]), rec, cfg)
    image = _scene("double_yellow", "京A12345", box=(100, 100, 320, 210))
    results = pipe.recognize(image)
    assert len(results) == 1
    r = results[0]
    assert r.layer == "double" and r.text == "京A12345" and r.accepted
    assert rec.calls == 1  # 双层牌拼接成一行后只调用一次识别器


def test_pipeline_with_keypoints_and_no_detection():
    cfg = AppConfig()
    cfg.rules.min_confidence = 0.8
    kps = [(100, 100), (320, 100), (320, 170), (100, 170)]
    det = Detection(box=(100, 100, 320, 170), score=0.9, class_id=0, keypoints=kps)
    pipe = PlatePipeline(FakeDetector([det]), FakeRecognizer(["京A12345"]), cfg)
    results = pipe.recognize(_scene())
    assert len(results) == 1 and results[0].quad is not None and results[0].accepted
    pipe_empty = PlatePipeline(FakeDetector([]), FakeRecognizer(["京A12345"]), cfg)
    assert pipe_empty.recognize(_scene()) == []
