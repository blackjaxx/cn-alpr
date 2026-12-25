# How to Verify These Results (VERIFY)

> Language: [简体中文](VERIFY.md) | **English**

This document answers one question: **how can a third party confirm that the numbers, tables and figures in `validation/` are real and reproducible, rather than merely "written down"?**

Verification has 4 levels, from lightest to heaviest: **① file integrity (seconds, no dataset) → ② independent metric recomputation (minutes, needs CRPD) → ③ inference re-run → ④ training re-run**.

---

## 0. Evidence chain at a glance

| Stage | Artifact | Location | How to verify |
|---|---|---|---|
| Raw data | CRPD_double (images + annotations) | **Not shipped** (dataset license); download it yourself | Prepare as described in `README.en.md` Sections 2 and 5 |
| Data conversion | `gt.json`, `stats.json`, YOLO / recognition crops | Aggregate `stats.json` is shipped (`results/dataset_stats.json`); `gt.json` is generated from your local data | `scripts/crpd_prepare.py` |
| Training | Training logs, per-epoch metrics, hyper-parameters | `logs/` (YOLO per-epoch `yolo26n_crpd_results.csv`, cleaned training log, LPRNet logs, multi-seed / in-distribution / single-class detector logs, `eval_all.log`) | Re-run per report Section 3 and `docs/TRAINING.md` |
| Raw outputs | Per-box detections and per-plate recognition records for every method on val/test (including multi-seed, in-distribution, CRPD_single) | `results/raw/*.json` (42 files, ≈18.3 MB) | Open them directly; read by `verify_results.py` |
| Summary | Structured results for all metrics | `results/summary.json` (main), `results/summary_single.json` / `summary_indist.json` / `summary_multiseed.json` / `bootstrap_ci.json` / `ablation_margin.json` (supplementary), `results/tables.md`, `results/*_table.csv` | Recompute with `scripts/eval_all.py` and `eval_single.py` / `eval_indist.py` / `eval_multiseed.py` / `bootstrap_ci.py` / `ablation_margin.py`; diff with `verify_results.py` |
| Figures | 22 figures (numbered 01–21, incl. 10b) | `figures/01–21*.png` | Regenerate with `scripts/fig_*.py` and `fig_extra.py` from `summary*.json` + `results/raw` |
| Environment | Dependency versions, hardware, timing methodology | `env/system-info.txt`, `env/pip-freeze-*.txt` | Reproduce against them |
| Integrity | SHA-256 of figures, results, raw outputs, logs, environment, scripts and docs | `MANIFEST.sha256` (141 files) | `sha256sum -c` or `verify_results.py --checksums-only` |

**Raw output format** (for manual spot checks):

- Detection / E2E: `results/raw/<method>_{val,test}_preds.json`
  ```json
  {"method": "...", "split": "test", "conf": 0.05, "timing_ms": {...},
   "images": {"37_0019.jpg": [{"bbox": [x1,y1,x2,y2], "score": 0.867, "text": "云C75W12",
                               "raw_text": "云C75W12", "confidence": 0.971,
                               "accepted": true, "reason": "ok", "type/class_id": 0, ...}]}}
  ```
- Recognition (oracle crops): `results/raw/<recognizer>_test_rec.json`
  ```json
  {"tag": "lprnet_crpd", "split": "test", "min_conf": 0.8, "timing_ms": {...},
   "records": [{"image": "37_0019.jpg", "plate_idx": 0, "type": 0, "clean": true,
                "gt": "沪C75W12", "raw": "云C75W12", "conf": 0.890,
                "accepted": true, "text": "云C75W12", "reason": "ok"}]}
  ```
  `raw` is the recognizer's decoded text before rule-based edits, `gt` is the CRPD annotation, `clean` marks membership in the clean subset.

---

## 1. Level 0: file integrity (no dataset needed)

```bash
cd validation
sha256sum -c MANIFEST.sha256            # Linux; on macOS: shasum -a 256 -c MANIFEST.sha256
# or
python scripts/verify_results.py --checksums-only
```

Expected: `141 files checked, 0 failed`. The manifest covers `figures/`, `results/` (including `raw/`), `logs/`, `env/`, `configs/`, `scripts/`, and the documents `README*.md`, `VERIFY*.md`, `crpd_double_report*.md`, `PUBLICATION*.md`, `references.bib`.

> Purpose: confirm that the figures, tables, raw predictions and logs you received are identical to what `MANIFEST.sha256` was generated from — nothing altered or replaced.

---

## 2. Level 1: independent metric recomputation (recommended, minutes)

**Core idea**: the repository stores the **raw predictions** of every method on every image. All you need is `gt.json` generated from your own CRPD download; then you can recompute every metric with the evaluation library and diff it item by item against `results/summary.json`.

```bash
cd validation
export CRPD_DOUBLE_DIR=/path/to/CRPD_double       # your local CRPD_double download
python scripts/crpd_prepare.py                    # builds validation/work/crpd_double/gt.json (no training)
python scripts/verify_results.py                  # recompute and compare
```

Actual output recorded in this repository (2026-12-23; the script prints its summary in Chinese):

```
[gt] test 图像 1102 张 / GT 牌 2204 个；val 图像 1000 张 / GT 牌 1997 个

== 检测（COCO AP + val 阈值固定后的 P/R/F1）==
  OK   demo       AP50=0.0387 AP50-95=0.0202 val_thr=0.10 F1@thr=0.1385
  OK   classical  AP50=0.4705 AP50-95=0.2848 val_thr=0.50 F1@thr=0.5911
  OK   fastalpr   AP50=0.9025 AP50-95=0.5736 val_thr=0.25 F1@thr=0.8754
  OK   hyperlpr3  AP50=0.9478 AP50-95=0.6747 val_thr=0.85 F1@thr=0.9195
  OK   yolo26n    AP50=0.9830 AP50-95=0.8036 val_thr=0.70 F1@thr=0.9643

== 端到端（CRPD 口径：IoU>0.6 且文本完全一致）==
  OK   hyperlpr3  thr=0.85 accepted P=0.7660 R=0.9640 F1=0.8536
  OK   fastalpr   thr=0.25 accepted P=0.0000 R=0.0000 F1=0.0000
  OK   demo       thr=0.10 accepted P=0.0985 R=0.0062 F1=0.0117
  OK   finetuned  thr=0.70 accepted P=0.5579 R=0.9518 F1=0.7035
  OK   hybrid     thr=0.70 accepted P=0.8663 R=0.9792 F1=0.9193

== 识别（oracle GT 裁剪，clean 子集）==
  OK   demo             n=2188 exact=0.0398 CER=0.3594 accepted=0.384
  OK   lprnet32         n=2188 exact=0.5823 CER=0.0633 accepted=0.991
  OK   lprnet48         n=2188 exact=0.5731 CER=0.0648 accepted=0.981
  OK   clearlpr_ccpd    n=2188 exact=0.7943 CER=0.0919 accepted=1.000
  OK   clearlpr_cblprd  n=2188 exact=0.9223 CER=0.0159 accepted=1.000

== 补充实验（多种子、单类检测消融、同分布对照、CRPD_single 跨数据集）==
  OK   det  yolo26n_seed42     AP50=0.9830 AP50-95=0.8036 F1@0.70=0.9643
  OK   det  yolo26n_seed0      AP50=0.9862 AP50-95=0.8176 F1@0.70=0.9713
  OK   det  yolo26n_seed1      AP50=0.9871 AP50-95=0.8189 F1@0.70=0.9720
  OK   det  yolo26n_singlecls  AP50=0.9874 AP50-95=0.8171 F1@0.70=0.9770
  OK   e2e  seed42             P=0.5579 R=0.9518 F1=0.7035
  OK   e2e  seed0              P=0.5628 R=0.9208 F1=0.6986
  OK   e2e  seed1              P=0.5664 R=0.9183 F1=0.7006
  OK   rec  lprnet32_seed42    n=2188 exact=0.5823 CER=0.0633
  OK   rec  lprnet32_seed0     n=2188 exact=0.5567 CER=0.0680
  OK   rec  lprnet32_seed1     n=2188 exact=0.5667 CER=0.0659
  OK   indist det  test_in n_img=800 AP50=0.9840 AP50-95=0.7764 F1=0.9662
  OK   indist e2e  P=0.8837 R=0.9325 F1=0.9074
  OK   indist rec  lprnet32_full_on_test_in   n=1525 exact=0.9974 CER=0.0019
  OK   indist rec  lprnet_indist_on_test_in   n=1525 exact=0.9174 CER=0.0159
  OK   indist rec  lprnet_indist_on_test      n=2188 exact=0.5439 CER=0.0701
  OK   single rec  lprnet32           n=1062 exact=0.1949 CER=0.1188
  OK   single rec  clearlpr_cblprd    n=1062 exact=0.9331 CER=0.0110
  OK   single det  AP50=0.9901 AP50-95=0.8232
  OK   single e2e  hyperlpr3    P=0.8208 R=0.9910 F1=0.8979
  OK   single e2e  finetuned    P=0.1633 R=0.9415 F1=0.2783
  OK   single e2e  hybrid       P=0.7958 R=0.9970 F1=0.8851

[summary] 共比对 391 个指标，不一致 0 个（容差 1e-06）
[PASS] 所有指标均可由仓库内原始预测 + CRPD 标注独立复算复现。
```

**What is compared** (391 items): main experiment (310 items) — detection AP50/AP75/AP50:95, val threshold, P/R/F1 at that threshold, best F1, stratified recall by size/type, prediction counts; E2E accepted/raw P/R/F1/TP/FP/FN, recall by type, clean recall, match statistics (text_ok / text_wrong / unmatched_fp); recognition n, exact-match accuracy, CER, acceptance rate, accuracy on accepted, coverage×accuracy, per-type accuracy, and full-set accuracy. Supplementary experiments — multi-seed / single-class detector ablation (`summary_multiseed.json`: AP50, AP50:95, F1@0.70 of YOLO seeds 42/0/1 and the single-class detector, E2E F1, LPRNet seeds 42/0/1 accuracy and CER); in-distribution control (`summary_indist.json`: AP50 / AP50:95 / F1 of the retrained detector on test_in, E2E P/R/F1 of the retrained pipeline, recognition metrics of the retrained and full LPRNet on test_in and on the official test); CRPD_single (`summary_single.json`: detection AP50 / AP50:95 / F1, E2E P/R/F1 of HyperLPR3 / cn-alpr / hybrid, recognition of LPRNet and ClearLPR). Recomputing CRPD_single detection / E2E needs `work/crpd_single/gt.json` produced by `scripts/crpd_single_prepare.py`; without it the script skips those two blocks with a notice (recognition metrics are still recomputed).

**Manual spot-check examples** (you can check these without any script):

- End-to-end (`finetuned`, threshold 0.70): TP=1243, FP=985, FN=63 → P = 1243/(1243+985) = **0.5579**, R = 1243/(1243+63) = **0.9518**, F1 = 2PR/(P+R) = **0.7035**.
- Recognition (`lprnet32`, clean n=2188): 1274 plates fully correct → 1274/2188 = **0.5823**; "correct" means exact string equality between `raw` and `gt` (CRPD text is already uppercase alphanumerics).
- Detection (`yolo26n`, score≥0.5): TP=2188, FP=225, FN=16 → R = 2188/2204 = 0.9927, P = 2188/(2188+225) = 0.9068.

**Two honest caveats**

1. `verify_results.py` reuses `scripts/metrics.py` (the same implementation `eval_all.py` used to produce `summary.json`). What it proves is that **the published numbers are self-consistent with the raw predictions**; whether the metric definitions themselves are reasonable is covered in report Section 2 — and you can audit `metrics.py` (~400 lines; AP uses COCO 101-point interpolation; E2E follows the CRPD protocol IoU>0.6 and exact text match) against the manual formulas above.
2. `gt.json` is generated by `crpd_prepare.py` from your local CRPD annotations (polygon → axis-aligned box; clean rule in the script and report Section 1.1). If your CRPD version/annotations match the official release, recomputation should match to the last digit; the default tolerance is `1e-6` and can be changed with `--tol`.

---

## 3. Level 2: inference re-run (needs model weights, optional)

To verify that the raw predictions were really produced by the models, re-run inference (fine-tuned weights and ClearLPR weights are not shipped; train per `README.en.md` 5.2 or obtain them yourself):

```bash
cd validation
# fine-tuned pipeline (needs configs/crpd_finetuned.yaml and ONNX under work/models/)
python scripts/run_cn_alpr.py --config configs/crpd_finetuned.yaml --split test \
    --out-preds results/finetuned_test_preds.json --out-rec results/finetuned_test_rec.json
# external baselines (after pip install hyperlpr3 fast-alpr)
python scripts/run_hyperlpr.py
python scripts/run_fastalpr.py
# re-aggregate (rewrites summary.json / CSVs — back them up first)
python scripts/eval_all.py
```

Expected: the re-run `summary.json` matches the shipped version. Reasonable sources of differences:

- Floating-point differences from a different ONNX Runtime / hardware may flip a few boxes whose score sits right at a threshold (e.g. 0.70); AP changes are typically within 1e-3;
- Newer HyperLPR3 / FastALPR releases may change default models or preprocessing (versions used here are pinned in `env/pip-freeze-baseline.txt`: `hyperlpr3==0.1.3`, `fast-alpr==0.4.0`);
- Image-decoder version differences (OpenCV 5.1.0).

> The raw predictions in `results/raw/` were produced in the environment described in `env/system-info.txt` (macOS 27.3.1 / Apple M4 Max / Python 3.13.12 / onnxruntime 1.32.0 / numpy 2.5.5 / opencv 5.1.0).

---

## 4. Level 3: training re-run (heaviest, full reproduction)

Data preparation and training commands are in `README.en.md` Section 5.2. Key points:

| Item | Setting | Evidence |
|---|---|---|
| Detector | YOLO26n (init from `yolo26n.pt`), input 640, 2 classes, batch 32, 30 planned epochs, seed 42, MPS | `logs/yolo26n_crpd_results.csv` (per-epoch P/R/mAP50/mAP50-95, 18 epochs), `logs/train_yolo26n_clean.log` (including the epoch-19 abort due to a transient file-read error) |
| Recognizer 32×128 | LPRNet-CN init from `models/lprnet.pt` (`--init`), train clean 7,664 / val 1,932, 24 epochs, best val_acc 61.75% | `logs/train_lprnet_crpd.log` |
| Recognizer 48×160 | Same, 36 epochs, best val_acc 58.70% | `logs/train_lprnet_crpd48.log` |
| Multi-seed | YOLO seed 0/1 (18 epochs, same hyper-parameters); LPRNet seed 0/1 (24 epochs, same) | `logs/train_yolo26n_seed{0,1}.log`, `logs/train_lprnet_crpd_seed{0,1}.log`; `results/summary_multiseed.json` |
| In-distribution control | train re-split by image 70/10/20 (seed 0), YOLO26n (18 epochs) and LPRNet (24 epochs) retrained | `logs/train_yolo26n_indist.log`, `logs/train_lprnet_indist.log`; `results/summary_indist.json` |
| Single-class detector ablation | labels merged into 1 class, 12 epochs | `logs/train_yolo26n_singlecls.log`; `results/summary_multiseed.json` |
| Threshold selection | For each detection/E2E method, pick the F1-optimal confidence on val and fix it for test | `val_thr` in `results/summary.json`; `eval_all.log` |

**Disclosed deviation**: YOLO26n planned 30 epochs but completed 18 (epoch 19 was interrupted by a transient read error; test AP50 at epoch 17 and 18 is 0.9830 and 0.9833, i.e. plateaued, and epoch 17 `best.pt` was used). A full 30-epoch run may yield slightly higher metrics.

---

## 5. What is not shipped, and why

| Item | Reason | How to obtain |
|---|---|---|
| CRPD_double / CRPD_single images and annotations | Dataset license; the repo does not redistribute data | Download from the official CRPD release; arrange per `README.en.md` Section 2 |
| Fine-tuned weights (`yolo26n_crpd.*`, `lprnet_crpd*.onnx/.pt`) | Size (~80 MB) and reproducible from the training scripts | Train per `README.en.md` 5.2; or skip inference re-run (Level 1 needs no weights) |
| ClearLPR weights and vocabulary | Third-party assets under their own license | Obtain from the official ClearLPR release; placement in `README.en.md` 5.3 |
| HyperLPR3 / FastALPR models | Auto-downloaded by the pip packages on first run | `pip install hyperlpr3==0.1.3 fast-alpr==0.4.0` |
| Recognition crops | Derived from CRPD images | `scripts/crpd_prepare.py` |

---

## 6. Verifying latency numbers

- Method: clean environment (no concurrent jobs), single-process sequential inference; 150 test images for E2E, 400 crops for recognition; **3 repeated rounds**, pooled mean / p50 / p95 plus the standard deviation of the three per-round means (repeatability); images preloaded into memory, **excluding decoding and any network/service overhead**; ONNX Runtime `CPUExecutionProvider`, default thread count.
- Raw data: `results/timing_ours.json`, `results/timing_ext.json` (merged into `timing_ms` in `summary.json`).
- Re-measure: `python scripts/measure_timing_ours.py`, `python scripts/measure_timing_ext.py`.
- Combined pipeline (YOLO26n + ClearLPR) latency is an **estimate**: detection mean + 2.4 × ClearLPR per-plate mean (CRPD_double averages 2.4 plates/image), flagged `"estimated": true` in `summary.json`.
- Hardware / dependency differences change absolute values, but the relative ordering and order of magnitude should be stable on the same machine.

---

## 7. If your recomputation disagrees, check these first

1. **CRPD version / split**: make sure you use the official `CRPD_double` `train/val/test` split (test 1,102 images / 2,204 plates, clean 2,188); any other split or re-split necessarily changes the metrics.
2. **`gt.json` generation rule**: this repo converts 4-point polygons to axis-aligned boxes; other conversions (rotated boxes, different margin) change E2E IoU matching.
3. **Text normalization**: E2E keeps alphanumerics only before comparison (strips `·`, `-`, spaces; uppercases); recognition exact match compares raw strings directly.
4. **Threshold rule**: thresholds come from the F1 optimum on val (`best_f1.conf` in `eval_all.py` / `verify_results.py`), not a fixed 0.5.
5. **Dependency versions**: see `env/pip-freeze-*.txt`; major onnxruntime / opencv changes can cause differences around 1e-3.
6. **Dataset extraction / filenames**: CRPD_double annotation lines must correspond one-to-one with image filenames (e.g. `37_0019.jpg`).

---

## 8. Summary: the credibility boundary of this validation

**What it proves**

- Every published metric can be recomputed item by item from the raw predictions shipped in the repo + CRPD annotations (391 items, 0 mismatches, covering main and supplementary experiments).
- All figures, tables, logs and raw predictions are covered by a SHA-256 manifest, so any later modification is detectable.
- Training procedure, environment versions, threshold-selection rule and timing methodology are fully public and can be re-run with the given commands.

**What it cannot prove automatically / what readers should judge themselves**

- Whether the metric definitions and evaluation code are reasonable (definitions and manual formulas are given; `metrics.py` can be audited).
- The absolute ceiling of the data and models (affected by the cross-province CRPD split, only 12 double-layer plates, YOLO 18/30 epochs, etc. — disclosed in report Section 14, Appendix B and `README.en.md` Section 7).
- Latency numbers are from a single machine (3 repeated rounds, but no multi-hardware comparison); statistical uncertainty of the supplementary experiments (bootstrap 95% CIs and multi-seed std are reported in report Section 12).
