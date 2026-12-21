"""FastAPI 服务：上传图片，返回结构化车牌结果与可选标注图。"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

from . import __version__
from .config import AppConfig, load_config
from .pipeline import PlatePipeline
from .visualize import draw_results, encode_image_base64

logger = logging.getLogger(__name__)

_INDEX_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CN-ALPR · 中国车牌识别</title>
<style>
 body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",sans-serif;background:#f5f7fb;color:#1f2937;margin:0}
 .wrap{max-width:920px;margin:40px auto;padding:0 20px}
 h1{font-size:26px;margin:0 0 6px} p{color:#6b7280}
 .card{background:#fff;border-radius:14px;padding:22px;box-shadow:0 6px 24px rgba(15,23,42,.08);margin-top:18px}
 input[type=file]{margin-right:12px} button{background:#2563eb;color:#fff;border:0;border-radius:8px;padding:10px 18px;cursor:pointer}
 button:disabled{opacity:.5;cursor:not-allowed}
 table{width:100%;border-collapse:collapse;margin-top:14px;font-size:14px} th,td{padding:8px;border-bottom:1px solid #eef2f7;text-align:left}
 .ok{color:#059669;font-weight:600}.bad{color:#dc2626;font-weight:600}
 pre{background:#0f172a;color:#e2e8f0;padding:14px;border-radius:10px;overflow:auto;font-size:12px}
 img{max-width:100%;border-radius:10px;margin-top:14px;border:1px solid #e5e7eb}
</style></head>
<body><div class="wrap">
<h1>CN-ALPR · 中国车牌检测与识别</h1>
<p>YOLO 车牌检测 + LPRNet(CTC) 识别 + 中国车牌规则后处理 + ONNX Runtime。上传图片即可试用。</p>
<div class="card">
  <input id="file" type="file" accept="image/*">
  <label><input id="ret" type="checkbox" checked> 返回标注图</label>
  <button id="go" onclick="run()">开始识别</button>
  <span id="msg" style="margin-left:10px;color:#6b7280"></span>
</div>
<div id="out"></div>
<script>
async function run(){
  const f=document.getElementById('file').files[0]; if(!f){alert('请选择图片');return}
  const btn=document.getElementById('go'); btn.disabled=true; document.getElementById('msg').textContent='识别中…';
  const fd=new FormData(); fd.append('file',f);
  try{
    const ret=document.getElementById('ret').checked;
    const r=await fetch('/api/recognize?return_image='+ret,{method:'POST',body:fd});
    const d=await r.json(); if(!r.ok) throw new Error(d.detail||JSON.stringify(d));
    let html='<div class="card"><b>结果</b>：'+d.count+' 块车牌，'+d.accepted+' 块通过校验，耗时 '+d.elapsed_ms+' ms';
    html+='<table><tr><th>#</th><th>车牌</th><th>置信度</th><th>颜色/层</th><th>类型</th><th>状态</th><th>框</th></tr>';
    d.results.forEach((x,i)=>{html+='<tr><td>'+(i+1)+'</td><td><b>'+x.text+'</b></td><td>'+x.confidence+'</td><td>'+x.color+' / '+x.layer+'</td><td>'+x.plate_kind+'</td><td class="'+(x.accepted?'ok':'bad')+'">'+(x.accepted?'通过':x.reason)+'</td><td>'+x.box.join(', ')+'</td></tr>'});
    html+='</table>'; if(d.annotated_image){html+='<img src="data:image/jpeg;base64,'+d.annotated_image+'">'}
    html+='</div>'; document.getElementById('out').innerHTML=html;
  }catch(e){document.getElementById('out').innerHTML='<div class="card bad">'+e.message+'</div>'}
  btn.disabled=false; document.getElementById('msg').textContent='';
}
</script></div></body></html>"""


def create_app(
    config_path: str | Path | None = None,
    pipeline: PlatePipeline | None = None,
    cfg: AppConfig | None = None,
) -> FastAPI:
    app = FastAPI(title="CN-ALPR", version=__version__, description="中国车牌检测与识别服务")
    app.state.cfg = cfg or load_config(config_path)
    app.state.pipeline = pipeline
    app.state.error = None
    if app.state.pipeline is None:
        try:
            app.state.pipeline = PlatePipeline.from_config(app.state.cfg)
        except Exception as exc:  # 模型缺失时服务仍可启动，/health 返回 degraded
            app.state.error = str(exc)
            logger.warning("流水线初始化失败: %s", exc)

    def _health_payload() -> dict:
        cfg: AppConfig = app.state.cfg
        return {
            "status": "ok" if app.state.pipeline is not None else "degraded",
            "version": __version__,
            "error": app.state.error,
            "detector": {
                "model": str(cfg.resolve(cfg.detector.model_path)),
                "input_size": cfg.detector.input_size,
                "num_classes": cfg.detector.num_classes,
                "class_names": cfg.detector.class_names,
                "providers": cfg.detector.providers,
            },
            "recognizer": {
                "model": str(cfg.resolve(cfg.recognizer.model_path)),
                "img_height": cfg.recognizer.img_height,
                "img_width": cfg.recognizer.img_width,
                "providers": cfg.recognizer.providers,
            },
            "rules": {
                "min_confidence": cfg.rules.min_confidence,
                "require_valid_pattern": cfg.rules.require_valid_pattern,
            },
        }

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _INDEX_HTML

    @app.get("/health")
    def health() -> JSONResponse:
        payload = _health_payload()
        return JSONResponse(payload, status_code=200 if payload["status"] == "ok" else 503)

    @app.post("/api/recognize")
    async def api_recognize(
        file: UploadFile = File(...),
        return_image: bool = Query(False),
        min_confidence: float | None = Query(None, ge=0.0, le=1.0),
    ) -> JSONResponse:
        if app.state.pipeline is None:
            raise HTTPException(status_code=503, detail=f"模型未就绪: {app.state.error}")
        data = await file.read()
        cfg: AppConfig = app.state.cfg
        max_bytes = int(cfg.service.max_upload_mb) * 1024 * 1024
        if len(data) > max_bytes:
            raise HTTPException(status_code=413, detail=f"图片超过 {cfg.service.max_upload_mb} MB 限制")
        arr = np.frombuffer(data, dtype=np.uint8)
        image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(status_code=400, detail="无法解码图片，请上传 JPG/PNG 图片")
        t0 = time.perf_counter()
        try:
            results = await run_in_threadpool(
                app.state.pipeline.recognize, image, min_confidence
            )
        except Exception as exc:  # pragma: no cover - 运行时兜底
            logger.exception("识别失败")
            raise HTTPException(status_code=500, detail=f"识别失败: {exc}") from exc
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        payload = {
            "filename": file.filename,
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
            "count": len(results),
            "accepted": sum(1 for r in results if r.accepted),
            "elapsed_ms": elapsed_ms,
            "results": [r.to_dict() for r in results],
        }
        if return_image:
            payload["annotated_image"] = encode_image_base64(draw_results(image, results))
        return JSONResponse(payload)

    return app


# 供 `uvicorn cn_alpr.service:app` 直接使用；模型缺失时不会崩溃，/health 返回 degraded。
app = create_app()
