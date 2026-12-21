import cv2
import numpy as np
from fastapi.testclient import TestClient

from cn_alpr.config import AppConfig
from cn_alpr.service import create_app
from cn_alpr.types import PlateResult


class FakePipeline:
    def recognize(self, image_bgr, min_confidence=None):
        return [
            PlateResult(
                box=(10.0, 20.0, 110.0, 60.0),
                quad=[[10, 20], [110, 20], [110, 60], [10, 60]],
                text="京A12345",
                raw_text="京A12345",
                confidence=0.96,
                color="blue",
                color_confidence=0.85,
                plate_kind="standard",
                layer="single",
                accepted=True,
                reason="ok",
                detector_score=0.92,
                class_id=0,
            )
        ]


def _client():
    app = create_app(pipeline=FakePipeline(), cfg=AppConfig())
    return TestClient(app)


def _jpeg_bytes():
    img = np.full((120, 200, 3), 240, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_health_and_index():
    client = _client()
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["version"]
    r = client.get("/")
    assert r.status_code == 200 and "CN-ALPR" in r.text


def test_recognize_endpoint():
    client = _client()
    r = client.post(
        "/api/recognize?return_image=true",
        files={"file": ("test.jpg", _jpeg_bytes(), "image/jpeg")},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["count"] == 1 and body["accepted"] == 1
    assert body["results"][0]["text"] == "京A12345"
    assert "annotated_image" in body and len(body["annotated_image"]) > 100


def test_recognize_bad_image():
    client = _client()
    r = client.post("/api/recognize", files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")})
    assert r.status_code == 400
