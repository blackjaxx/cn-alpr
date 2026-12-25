#!/usr/bin/env python3
"""消融：识别裁剪外扩比例（margin）对 oracle 识别准确率的影响。

对 test 的 GT 框按 margin ∈ {0, 0.02, 0.04, 0.08, 0.12} 重新裁剪（双层牌 2:5 拼接），
用 LPRNet-CN 32×128 微调模型识别，统计 clean 整牌准确率 / CER / 分类型准确率。
输出 results/ablation_margin.json
"""
from __future__ import annotations

import os

import json
import sys
from pathlib import Path

import cv2

CN_ALPR = Path(__file__).resolve().parents[2]  # 仓库根目录（cn-alpr 工程）
sys.path.insert(0, str(CN_ALPR))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cn_alpr.config import RecognizerConfig  # noqa: E402
from cn_alpr.image_ops import crop_box, splice_double_layer  # noqa: E402
from cn_alpr.plate_rules import postprocess_plate  # noqa: E402
from cn_alpr.recognizer import OnnxLprnetRecognizer  # noqa: E402
import metrics as M  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work" / "crpd_double"
SRC = Path(os.environ.get("CRPD_DOUBLE_DIR", str(Path(__file__).resolve().parents[2] / "data" / "CRPD_double")))
MARGINS = [0.0, 0.02, 0.04, 0.08, 0.12]


def main() -> int:
    gt = json.loads((WORK / "gt.json").read_text(encoding="utf-8"))["test"]
    MODELS = ROOT / "work" / "models"
    cfg = RecognizerConfig(model_path=str(MODELS / "lprnet_crpd.onnx"), meta_path=str(MODELS / "lprnet_crpd_meta.json"))
    rec = OnnxLprnetRecognizer(cfg, "/")
    out = {}
    for margin in MARGINS:
        records = []
        for img_name in sorted(gt.keys()):
            image = cv2.imread(str(SRC / "test" / "images" / img_name))
            if image is None:
                continue
            for idx, it in enumerate(gt[img_name]):
                crop, _ = crop_box(image, tuple(it["bbox"]), margin=margin)
                if crop is None or crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4:
                    continue
                if it["type"] == 2:
                    crop = splice_double_layer(crop, (160, 48))
                else:
                    crop = cv2.resize(crop, (160, 48), interpolation=cv2.INTER_LINEAR)
                res = rec.recognize(crop)
                layer = "double" if it["type"] == 2 else "single"
                accepted, text, _v, reason = postprocess_plate(res.text, res.confidence, layer=layer, min_confidence=0.80, require_valid_pattern=True)
                records.append({"gt": it["text"], "raw": res.text, "conf": float(res.confidence), "accepted": bool(accepted),
                                "text": text, "type": it["type"], "clean": bool(it["clean"]), "reason": reason})
        r = M.evaluate_recognition(records, clean_only=True)
        out[str(margin)] = {
            "n": r["n"], "exact_raw": r["exact_raw"], "cer": r["cer"],
            "per_type": {k: {"n": v["n"], "exact_raw": v["exact_raw"]} for k, v in r["per_type"].items()},
        }
        print(f"margin {margin:.2f}: n={r['n']} exact={r['exact_raw']:.4f} CER={r['cer']:.4f} "
              f"types={ {k: round(v['exact_raw'], 3) for k, v in r['per_type'].items()} }", flush=True)
    (ROOT / "results" / "ablation_margin.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
