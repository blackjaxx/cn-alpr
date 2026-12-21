"""配置加载。

所有相对路径都相对于项目根目录（即 cn_alpr 包的上一级目录）解析，
这样无论从哪个工作目录启动服务，都能找到 models/ 与 configs/。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class DetectorConfig:
    model_path: str = "models/plate_detector.onnx"
    input_size: int = 416
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    num_classes: int = 2
    class_names: list[str] = field(default_factory=lambda: ["single", "double"])
    output_format: str = "auto"  # auto / v8 / end2end
    keypoints: int = 0  # 0 或 4（YOLO-pose 四角点）
    providers: list[str] = field(default_factory=lambda: ["cpu"])
    max_detections: int = 20
    double_layer_aspect: float = 2.0  # 单类模型下，宽高比小于该值按双层牌处理


@dataclass
class RecognizerConfig:
    model_path: str = "models/lprnet.onnx"
    meta_path: str = "models/lprnet_meta.json"
    img_height: int = 32
    img_width: int = 128
    providers: list[str] = field(default_factory=lambda: ["cpu"])
    double_layer_split: bool = True


@dataclass
class RulesConfig:
    min_confidence: float = 0.80
    require_valid_pattern: bool = True
    accept_green: bool = True
    accept_special: bool = True
    crop_margin: float = 0.04


@dataclass
class ServiceConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    max_upload_mb: int = 10


@dataclass
class AppConfig:
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    recognizer: RecognizerConfig = field(default_factory=RecognizerConfig)
    rules: RulesConfig = field(default_factory=RulesConfig)
    service: ServiceConfig = field(default_factory=ServiceConfig)
    project_root: str = str(PROJECT_ROOT)

    def resolve(self, path: str | Path) -> Path:
        p = Path(path).expanduser()
        if not p.is_absolute():
            p = Path(self.project_root) / p
        return p

    def to_dict(self) -> dict[str, Any]:
        return {
            "detector": _dc_to_dict(self.detector),
            "recognizer": _dc_to_dict(self.recognizer),
            "rules": _dc_to_dict(self.rules),
            "service": _dc_to_dict(self.service),
            "project_root": self.project_root,
        }


def _dc_to_dict(obj: Any) -> dict[str, Any]:
    if is_dataclass(obj):
        return {f.name: getattr(obj, f.name) for f in fields(obj)}
    return dict(obj)


def _apply_section(cls: type, base: Any, data: dict[str, Any] | None) -> Any:
    data = data or {}
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name in data:
            kwargs[f.name] = data[f.name]
        else:
            kwargs[f.name] = getattr(base, f.name)
    return cls(**kwargs)


def load_config(path: str | Path | None = None) -> AppConfig:
    """加载 YAML 配置；未提供的字段使用默认值。"""
    cfg = AppConfig()
    if path is None:
        candidate = Path(os.environ.get("CN_ALPR_CONFIG", PROJECT_ROOT / "configs" / "default.yaml"))
    else:
        candidate = Path(path)
    if candidate.exists():
        raw = yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
        if "detector" in raw:
            cfg.detector = _apply_section(DetectorConfig, cfg.detector, raw["detector"])
        if "recognizer" in raw:
            cfg.recognizer = _apply_section(RecognizerConfig, cfg.recognizer, raw["recognizer"])
        if "rules" in raw:
            cfg.rules = _apply_section(RulesConfig, cfg.rules, raw["rules"])
        if "service" in raw:
            cfg.service = _apply_section(ServiceConfig, cfg.service, raw["service"])
    return cfg
