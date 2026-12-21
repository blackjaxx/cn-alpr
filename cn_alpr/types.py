"""公共数据结构。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Detection:
    """车牌检测结果，坐标均为原图像素坐标。"""

    box: tuple[float, float, float, float]  # x1, y1, x2, y2
    score: float
    class_id: int = 0
    keypoints: list[tuple[float, float]] | None = None  # 四角点: 左上、右上、右下、左下

    @property
    def width(self) -> float:
        return max(0.0, self.box[2] - self.box[0])

    @property
    def height(self) -> float:
        return max(0.0, self.box[3] - self.box[1])

    @property
    def aspect_ratio(self) -> float:
        return self.width / max(self.height, 1e-6)


@dataclass
class Recognition:
    """字符识别结果（规则纠正前）。"""

    text: str
    raw_text: str
    confidence: float
    char_probs: list[float] = field(default_factory=list)


@dataclass
class PlateResult:
    """单块车牌的最终结果。"""

    box: tuple[float, float, float, float]
    quad: list[list[float]] | None
    text: str
    raw_text: str
    confidence: float
    color: str
    color_confidence: float
    plate_kind: str  # standard / new_energy / embassy / special / invalid
    layer: str  # single / double
    accepted: bool
    reason: str
    detector_score: float
    class_id: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["box"] = [round(float(v), 2) for v in self.box]
        data["confidence"] = round(float(self.confidence), 4)
        data["color_confidence"] = round(float(self.color_confidence), 4)
        data["detector_score"] = round(float(self.detector_score), 4)
        return data
