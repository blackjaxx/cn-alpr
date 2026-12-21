"""命令行入口：识别、启动服务、查看配置。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from . import __version__
from .config import load_config
from .pipeline import PlatePipeline
from .visualize import draw_results


def _cmd_info(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    info = cfg.to_dict()
    for section, key in (("detector", "model_path"), ("recognizer", "model_path"), ("recognizer", "meta_path")):
        p = cfg.resolve(getattr(cfg, section).__dict__[key])
        info[section][key + "_exists"] = p.exists()
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


def _cmd_recognize(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    image_path = Path(args.image)
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"无法读取图片: {image_path}", file=sys.stderr)
        return 2
    pipeline = PlatePipeline.from_config(cfg)
    results = pipeline.recognize(image, min_confidence=args.min_confidence)
    if args.save_annotated:
        out = draw_results(image, results)
        Path(args.save_annotated).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.save_annotated), out)
    if args.json:
        print(json.dumps([r.to_dict() for r in results], ensure_ascii=False, indent=2))
    else:
        print(f"图片: {image_path}  尺寸: {image.shape[1]}x{image.shape[0]}  车牌数: {len(results)}")
        for i, r in enumerate(results, 1):
            flag = "通过" if r.accepted else f"拒识({r.reason})"
            print(
                f"[{i}] {r.text or '--'}  conf={r.confidence:.3f}  color={r.color}({r.color_confidence:.2f})  "
                f"layer={r.layer}  kind={r.plate_kind}  det={r.detector_score:.3f}  {flag}  "
                f"box=({r.box[0]:.1f},{r.box[1]:.1f},{r.box[2]:.1f},{r.box[3]:.1f})"
            )
        if not results:
            print("未检测到车牌。")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import os

    import uvicorn

    cfg = load_config(args.config)
    host = args.host or cfg.service.host
    port = args.port or cfg.service.port
    if args.config:
        # 让 uvicorn 导入 cn_alpr.service:app 时读取同一份配置，避免重复加载模型
        os.environ["CN_ALPR_CONFIG"] = str(Path(args.config).resolve())
    uvicorn.run("cn_alpr.service:app", host=host, port=port, log_level="info")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cn-alpr", description="中国车牌检测与识别（YOLO + LPRNet + 规则后处理）")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command")

    p_info = sub.add_parser("info", help="查看当前配置与模型文件状态")
    p_info.add_argument("--config", default=None)
    p_info.set_defaults(func=_cmd_info)

    p_rec = sub.add_parser("recognize", help="识别单张图片")
    p_rec.add_argument("--image", required=True, help="输入图片路径")
    p_rec.add_argument("--config", default=None)
    p_rec.add_argument("--json", action="store_true", help="输出 JSON")
    p_rec.add_argument("--save-annotated", default=None, help="保存标注图路径")
    p_rec.add_argument("--min-confidence", type=float, default=None, help="覆盖配置中的最低置信度")
    p_rec.set_defaults(func=_cmd_recognize)

    p_serve = sub.add_parser("serve", help="启动 FastAPI 服务")
    p_serve.add_argument("--config", default=None)
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.set_defaults(func=_cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
