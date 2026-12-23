# CN-ALPR Validation on Real-World Data (CRPD_double)

> Language: [简体中文](README.md) | **English**

This directory documents the full validation of **CN-ALPR** on the real-world road-surveillance dataset **CRPD_double**: validation protocol, metric definitions, all result tables and comparison figures, head-to-head comparison against comparable baselines (HyperLPR3, FastALPR, classical CV, ClearLPR, the repo's demo weights), and conclusions plus improvement directions.

| Document / directory | Content |
|---|---|
| [`crpd_double_report.en.md`](crpd_double_report.en.md) | **Full validation report** (read this first): protocol, metrics, experimental setup, all result tables, 17 comparison figures, error analysis, conclusions and improvement directions |
| [`VERIFY.en.md`](VERIFY.en.md) | **How to independently verify these results**: 4 verification levels (file integrity → metric recomputation → inference re-run → training re-run), evidence chain, what is not shipped, known caveats |
| [`results/tables.md`](results/tables.md) | Markdown source of all result tables (auto-generated; Chinese labels) |
| [`results/summary.json`](results/summary.json) | Structured results for every method and metric (detection / end-to-end / recognition / latency) |
| `results/raw/` | **Raw outputs per method**: per-box detection/E2E predictions (`*_{val,test}_preds.json`) and per-plate recognition records (`*_test_rec.json`), 24 files ≈ 12 MB; used directly for metric recomputation and plotting |
| `results/dataset_stats.json` | Aggregate statistics of the CRPD_double splits / plate types / character distribution |
| `figures/` | 17 comparison figures (`01`–`17`, embedded in the report) |
| `logs/` | Training logs (YOLO per-epoch `yolo26n_crpd_results.csv`, cleaned training log, LPRNet logs, `eval_all.log`) |
| `env/` | Environment: `system-info.txt` (OS / hardware / Python / dependencies / timing methodology), `pip-freeze-cn-alpr.txt`, `pip-freeze-baseline.txt` |
| `MANIFEST.sha256` | SHA-256 manifest of figures, results, raw outputs, logs, environment, configs, scripts and docs (88 files) |
| `scripts/` | Data preparation, inference, evaluation, verification, plotting and timing scripts (22 scripts, see table below) |
| `configs/crpd_finetuned.example.yaml` | Inference config template for the fine-tuned CN-ALPR weights |

---

## 1. Results at a glance (CRPD_double test: 1,102 images / 2,204 plates)

| Aspect | Best method | Key metric | CN-ALPR fine-tuned | CN-ALPR demo weights (zero-shot) |
|---|---|---:|---:|---:|
| Detection | YOLO26n fine-tuned | AP50 **0.983** / AP50:95 0.804 / F1 0.964 | same (trained here) | AP50 0.039 / F1 0.138 |
| End-to-end (IoU>0.6 & exact text) | YOLO26n + ClearLPR | P 0.866 / R 0.979 / **F1 0.919** | F1 **0.703** (P 0.558 / R 0.952) | F1 0.012 |
| Recognition (oracle crops, clean n=2,188) | ClearLPR (CCPD+CBLPRD) | **92.2%** / CER 0.016 | LPRNet-CN 32×128: 58.2% / CER 0.063 | 4.0% / CER 0.359 |
| Per-image latency (M4 Max CPU, ONNX RT) | — | — | 17.6 ms (det 10.6 + rec 2×1.6) | 9.7 ms |

**Key findings**

1. **The demo weights cannot be used on real scenes** (detection AP50 0.039, E2E F1 0.012, recognition 4.0%): the synthetic-to-real domain gap is far larger than expected.
2. **After fine-tuning, detection is SOTA-level** (AP50 0.983 / AP75 0.970 / AP50:95 0.804, above the HyperLPR3 detection head at 0.948 / 0.857 / 0.675); for small plates (<30 px) AP50 rises from 0.720 to 0.887.
3. **The end-to-end bottleneck is the recognizer, not detection or the architecture**: failure attribution shows 95% of errors are "box correct, text wrong" (n=2,204: 1,243 correct, 898 text wrong, 21 rejected, 39 missed, 3 localization error). Swapping in the ClearLPR recognizer raises E2E F1 from 0.703 to 0.919 (above HyperLPR3's 0.854).
4. **90.4% of recognition errors are province-character errors** (826/914). The root cause is that **the official CRPD split is region-grouped, so test provinces do not overlap with train** (Sichuan accounts for 60.4% of train; Yunnan/Guangxi/Ningxia/Shanghai/Jiangxi/Chongqing are almost absent from train): LPRNet-CN reaches 92.4% on Sichuan plates vs 22.0% on non-Sichuan plates.
5. **Rejection strategy**: the whole-plate mean confidence is barely calibrated; using the province-character entropy `h0≤0.1` yields 87.4% accuracy at 60.1% coverage (58.2% without rejection).
6. **Efficiency**: the fine-tuned pipeline runs at 17.6 ms/image, ~25% faster than HyperLPR3 (22.1 ms); YOLO26n+ClearLPR is estimated at 13.2 ms/image.

---

## 2. Dataset

- **Name**: CRPD (Chinese Road Plate Dataset) `CRPD_double`, real road-surveillance scenes, ~2 plates per image, mostly 1920×1080.
- **Size**: train 4,000 images / 7,999 plates; val 1,000 / 1,997; test 1,102 / 2,204.
- **Annotation**: each line `x1 y1 x2 y2 x3 y3 x4 y4 type content`; `type`: 0 blue / 1 single-layer yellow / 2 double-layer yellow / 3 white; `字` in `content` is a placeholder for an illegible character.
- **clean subset**: text contains no `字`, length 7/8 and structurally valid (province + letter + alphanumerics): train 7,664 / val 1,932 / test 2,188. Used for the recognition metric.
- **Split caveat**: the official CRPD split is region-grouped; test provinces do not appear in train. Therefore every test number for models fine-tuned on CRPD train is a **cross-province generalization** result; read it together with the "Sichuan vs non-Sichuan" breakdown in the report.
- **Obtaining the data**: CRPD is not redistributed in this repository. Download it from the official CRPD release and arrange it as (read by `crpd_prepare.py`):

```
$CRPD_DOUBLE_DIR/
├── train/{images,labels}/
├── val/{images,labels}/
└── test/{images,labels}/
```

---

## 3. Metric definitions

| Stage | Metric | Definition |
|---|---|---|
| Detection | AP50 / AP75 / AP50:95 | COCO-style, 101-point interpolation, greedy matching by score, each GT matched at most once per image (no ignore region); AP50:95 averages IoU 0.50:0.05:0.95 |
| Detection | P / R / F1 @val_thr | Confidence threshold chosen on **val** (best F1) and fixed for test; PR curve and F1–confidence curve also reported |
| Detection | Stratified AP50 / Recall | Grouped by GT box height (<30 / 30–45 / ≥45 px) and plate type (blue / single-yellow / double-yellow / white) |
| End-to-end | CRPD official P / R / F1 | Predicted box vs GT **IoU > 0.6** and **exact text match after normalization** (keep alphanumerics only); reported as accepted (after rule-based rejection) and raw (all outputs) |
| End-to-end | Failure attribution / recall by size | Correct / text wrong / rejected / box localization error (0.3≤IoU<0.6) / missed (IoU<0.3) |
| Recognition (oracle) | Plate exact-match accuracy, CER | Input = GT box expanded by 4% (double-layer plates spliced 2:5 into 160×48), decoupled from the detector; clean subset n=2,188 |
| Recognition (oracle) | Acceptance rate, accuracy on accepted, coverage–accuracy | Calibration and benefit of the confidence threshold / rejection policy |
| Efficiency | Per-image / per-plate latency | Apple M4 Max CPU, ONNX Runtime, clean environment; 150 test images for E2E, 400 crops for recognition; combined pipeline latency estimated as `detection + 2.4 × per-plate recognition` |

**Leakage prevention**: thresholds are chosen on val only; model selection (best YOLO epoch, best LPRNet val_acc) uses val only; test is evaluated once, with no threshold search or hyper-parameter tuning; all baselines use the same test images and GT.

---

## 4. Validation protocol

```
CRPD_double raw annotations
  │ crpd_prepare.py: polygon → axis-aligned box; 4% crop margin; double-layer 2:5 splice to 160×48
  ▼
validation/work/crpd_double/{det, rec, gt.json, stats.json}
  ├─ Detection: YOLO26n (init from yolo26n.pt) fine-tuned on train → ONNX
  ├─ Recognition: LPRNet-CN init from lprnet.pt via --init, fine-tuned on train clean → ONNX
  ▼
Threshold selection on val (best F1) → single evaluation on test (detection / E2E / recognition / latency)
  ▼
results/*.json → summary.json → results/tables.md → figures/01–17 → report
```

Methods (details in report Section 3):

| Method | Description |
|---|---|
| cn-alpr demo weights | Synthetic-data weights shipped in the repo, zero-shot |
| cn-alpr fine-tuned pipeline | YOLO26n (fine-tuned on CRPD train) + LPRNet-CN (fine-tuned on CRPD train clean, 32×128) |
| YOLO26n + ClearLPR | Same fine-tuned detector + ClearLPR recognizer (combined method, tests the "bottleneck is the recognizer" hypothesis) |
| HyperLPR3 | pip `hyperlpr3==0.1.3`, end-to-end, zero-shot |
| FastALPR | YOLOv9-t detector + CCT Latin OCR, zero-shot (wrong script, E2E = 0) |
| Classical CV | HSV color segmentation + morphology + contour geometry, self-written, no learning |
| ClearLPR | Recognizer, two weight sets (CCPD-only / CCPD+CBLPRD), evaluated on oracle crops |

---

## 5. Reproducing

### 5.1 Environment

```bash
# repository root (cn-alpr)
python -m venv .venv && source .venv/bin/activate
pip install -e . -r requirements-train.txt
pip install onnxruntime matplotlib pandas pycocotools pillow
# third-party baselines (optional, only for the comparison)
pip install hyperlpr3 fast-alpr fast-plate-ocr
```

Scripts locate data exclusively through environment variables — **no hard-coded absolute paths**:

```bash
export CRPD_DOUBLE_DIR=/path/to/CRPD_double     # required
export CRPD_SINGLE_DIR=/path/to/CRPD_single     # optional, only for crpd_single_crops.py
```

### 5.2 Training (to produce the fine-tuned weights)

```bash
# 1) data preparation (run inside validation/, writes validation/work/crpd_double/)
python scripts/crpd_prepare.py

# 2) detector (YOLO26n, CRPD train)
python ../training/train_detector.py \
  --data work/crpd_double/det/data.yaml --model yolo26n.pt \
  --imgsz 640 --epochs 30 --batch 32 --device mps --seed 42 \
  --out-pt work/models/yolo26n_crpd.pt --export-onnx work/models/yolo26n_crpd.onnx

# 3) recognizer (LPRNet-CN, initialized from an existing checkpoint)
python ../training/train_recognizer.py \
  --labels work/crpd_double/rec/labels_clean.csv \
  --init ../models/lprnet.pt \
  --out work/models/lprnet_crpd.pt --meta-out work/models/lprnet_crpd_meta.json \
  --img-height 32 --img-width 128 --epochs 24 --batch-size 128 --lr 0.0008 \
  --device auto --export-onnx work/models/lprnet_crpd.onnx
```

> Hyper-parameters follow the actual script defaults and report Section 3; `--init` initializes from an existing checkpoint (fine-tuning).

### 5.3 Inference and evaluation

```bash
cd validation
# config: copy the template and replace /ABS/PATH with the absolute path of validation/
cp configs/crpd_finetuned.example.yaml configs/crpd_finetuned.yaml

python scripts/run_cn_alpr.py --config configs/crpd_finetuned.yaml --split test \
    --out-preds results/finetuned_test_preds.json --out-rec results/finetuned_test_rec.json
python scripts/run_hyperlpr.py
python scripts/run_fastalpr.py
python scripts/run_classical.py
python scripts/run_oracle_rec.py
python scripts/run_clearlpr.py
python scripts/run_hybrid.py

python scripts/eval_all.py
python scripts/apply_timing.py
python scripts/make_report_tables.py
python scripts/fig_dataset.py && python scripts/fig_compare.py
python scripts/fig_province.py && python scripts/fig_rejection.py
python scripts/fig_qualitative.py
```

**Third-party assets**

- ClearLPR weights and vocabulary are not redistributed here. Obtain them from the official ClearLPR release and place them as:

```
validation/research/clearlpr/
├── tools/vocab.py
└── weights/
    ├── ccpd_cblprd_spatial_auxctc_20261217-222454.onnx   # default (CCPD+CBLPRD)
    └── ccpd_spatial_auxctc_20261217-222454.onnx          # CCPD-only
```

- HyperLPR3 and FastALPR are pip packages; their models are downloaded on first run (under their own licenses).
- Figure fonts: macOS uses `STHeiti Medium.ttc` / `Heiti SC`; on Linux switch to Noto Sans CJK (edit the font settings at the top of `scripts/fig_*.py`).

### 5.4 Scripts

| Script | Purpose |
|---|---|
| `crpd_prepare.py` | CRPD_double → YOLO detection set (`work/.../det`) + recognition crops (`rec/crops`) + `gt.json` / `stats.json` / `labels.csv` |
| `crpd_single_crops.py` | Balanced province sampling from CRPD_single train for extra recognition crops (4,912 crops; for improving province coverage; not used in these results) |
| `run_cn_alpr.py` | Run the cn-alpr pipeline (E2E + oracle recognition) |
| `run_det_only.py` | Run the detector ONNX only, save predictions in the unified format |
| `run_hyperlpr.py` / `run_fastalpr.py` / `run_classical.py` | Inference for the three external / classical baselines |
| `run_oracle_rec.py` | Oracle-crop recognition evaluation for any LPRNet-compatible ONNX |
| `run_clearlpr.py` / `run_hybrid.py` | ClearLPR recognition evaluation / YOLO26n + ClearLPR combined pipeline |
| `metrics.py` | Shared evaluation library: detection AP / P-R-F1 / stratification, E2E under the CRPD protocol, recognition metrics |
| `verify_results.py` | **Independent recomputation**: recomputes every metric from `results/raw` + local CRPD annotations and diffs against `summary.json`; `--checksums-only` checks the SHA-256 manifest |
| `eval_all.py` | Aggregate all methods: pick thresholds on val → evaluate test → `results/summary.json` and CSVs |
| `apply_timing.py` | Merge clean-environment latency measurements |
| `make_report_tables.py` | Generate `results/tables.md` |
| `fig_dataset.py` / `fig_compare.py` / `fig_province.py` / `fig_rejection.py` / `fig_qualitative.py` | Generate `figures/01`–`17` |
| `measure_timing_ours.py` / `measure_timing_ext.py` | Latency measurement (our side / external baselines) |

---

## 6. Independent verification (how to confirm these results are real)

Full instructions in [`VERIFY.en.md`](VERIFY.en.md). Shortest path:

```bash
cd validation
# Level 0: file integrity (no dataset needed, seconds)
python scripts/verify_results.py --checksums-only      # 88 files, SHA-256 all pass

# Level 1: independent metric recomputation (needs your own CRPD_double download)
export CRPD_DOUBLE_DIR=/path/to/CRPD_double
python scripts/crpd_prepare.py                         # builds work/crpd_double/gt.json
python scripts/verify_results.py                       # recomputes 310 metrics and diffs summary.json
#   → [PASS] 310 metrics compared, 0 mismatches (tolerance 1e-6)
```

- **Evidence chain**: CRPD annotations → `crpd_prepare.py` → training (`logs/`) → raw inference outputs (`results/raw/`) → `eval_all.py` → `summary.json` / `tables.md` → `fig_*.py` → `figures/`; every link has an artifact on disk and is covered by `MANIFEST.sha256`.
- **Level 2/3** (optional): re-run inference (`run_*.py`) and training (`docs/TRAINING.md`); metrics should match (floating-point / dependency differences are discussed in `VERIFY.en.md` Section 3).
- **Not shipped**: CRPD images and annotations, fine-tuned model weights, ClearLPR weights (reasons and how to obtain them are in `VERIFY.en.md` Section 5).

---

## 7. Caveats and limitations

1. **The official CRPD split is cross-province** (Section 2): test metrics of fine-tuned models are a lower bound for cross-province generalization; in-distribution deployment will be higher, but **deploying to provinces not covered by training data causes recognition accuracy to collapse** — use province-balanced data or a recognizer with broader province coverage.
2. **Only 12 double-layer yellow plates and 2 white plates** in test: statistically noisy, treat as qualitative only.
3. **The demo weights are zero-shot and FastALPR is a Latin OCR** (wrong script): their E2E numbers reflect "out-of-the-box" performance, not the ceiling of their architectures.
4. **Latency is a single-threaded CPU mean**, without batching or quantization; ordering may change on other hardware; timing is from a single run, not repeated trials.
5. **YOLO26n completed 18 of 30 planned epochs** (interrupted at epoch 19 by a transient file-read error; test AP50 at epoch 17 vs 18 is 0.9830 vs 0.9833, i.e. plateaued); the remaining epochs can be resumed with a physical copy of the data.
6. **No same-protocol evaluation on CCPD / CBLPRD**: ClearLPR was trained on CCPD/CBLPRD, so its advantage would shrink on a CCPD test set.
7. **Shipped**: summary results, figures, per-box/per-plate raw outputs, training logs, environment manifest, SHA-256 manifest and verification script. **Not shipped**: CRPD images and annotations, fine-tuned model weights, ClearLPR weights (see `VERIFY.en.md` Section 5).
