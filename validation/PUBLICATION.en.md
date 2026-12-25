# Publication Package: Availability, Licenses, Attribution & Statements

> Language: [简体中文](PUBLICATION.md) | [**English**](PUBLICATION.en.md)
>
> This file provides ready-to-adapt statements for a paper: data/code/weights availability, licenses and third-party components, academic attribution, AI-use disclosure, ethics, reproducibility, and a pre-submission checklist. All statements reflect the actual repository content and the CRPD_double validation (December 2026).

## 1. Availability Statement (template)

> The code, validation scripts, figures, raw predictions, training logs, environment manifests and SHA-256 checksums of this work are publicly available at `https://github.com/blackjaxx/cn-alpr` (directory `validation/`, commit `<commit>`). Experiments use the public CRPD dataset (Chinese Road Plate Dataset, `https://github.com/yxgong0/CRPD`); we do not redistribute its images or annotations. Fine-tuned detector/recognizer weights are not redistributed, but training commands, random seeds, hyper-parameters and logs are provided for full reproduction. Third-party baselines (HyperLPR3, FastALPR, ClearLPR) were used through their publicly released pip packages or ONNX weights and are not redistributed here.

## 2. Assets and distribution status

| Asset | In repo? | Location / how to obtain | License |
|---|---|---|---|
| cn-alpr source (detection / recognition / rules / service / training / evaluation) | Yes | repo root, `cn_alpr/`, `training/`, `validation/scripts/` | **MIT** (`LICENSE`) |
| Synthetic-data demo weights (`models/plate_detector.onnx`, `models/lprnet.onnx`) | Yes | `models/` | distributed with the MIT repository (trained on our synthetic data) |
| CRPD images & annotations | No | `https://github.com/yxgong0/CRPD` (Google Drive / Baidu Netdisk) | no standard OSS license declared by the publisher; research use only, cite the CRPD paper |
| CRPD_double fine-tuned detector / recognizer weights (`.pt` / `.onnx`) | No | retrain with `validation/README.md` §5.2 (≈3 min LPRNet / ≈35 min YOLO26n on M4 Max) | subject to Ultralytics AGPL-3.0 and CRPD terms, see §3 |
| ClearLPR ONNX weights (CCPD-only, CCPD+CBLPRD) | No | `https://github.com/SunlifeV/ClearLPR` | **GPL-2.0** |
| HyperLPR3 (pip `hyperlpr3==0.1.3`) | No | PyPI / `https://github.com/szad670401/HyperLPR` | **Apache-2.0** |
| FastALPR (pip `fast-alpr`) | No | `https://github.com/ankandrew/fast-alpr` | **MIT** (check package metadata for its `fast-plate-ocr` dependency) |
| Validation evidence (figures, `summary.json`, `results/raw/`, `logs/`, `env/`, `MANIFEST.sha256`) | Yes | `validation/` | with the repo (MIT); raw predictions were produced by the tools above, so redistribution must also respect their licenses |
| Bibliography | Yes | `validation/references.bib` | BibTeX entries, no copyright restriction |

## 3. License and compliance notes (for Limitations / License section)

1. **Ultralytics YOLO is AGPL-3.0**: detector training and ONNX export were done through Ultralytics, so the exported YOLO26n weights may be treated as AGPL-3.0 derivatives. Academic use and reproduction are fine, but **closed-source commercial deployment requires replacing the detector (e.g., YOLOX, RT-DETR, PaddleDetection) or obtaining a commercial Ultralytics license**. The paper should state that the detector is based on Ultralytics YOLO26n.
2. **ClearLPR is GPL-2.0**: used only as an evaluation **baseline** through its ONNX weights; not modified, not linked into `cn_alpr`, not redistributed. Reporting numbers as a baseline is fine, but integrating ClearLPR into a product requires GPL-2.0 compliance.
3. **CRPD dataset**: the publisher's repo (`yxgong0/CRPD`) declares no standard license; cite Gong et al. (arXiv:2205.03582), do not redistribute images, and in the data-availability statement say "available from the original publisher".
4. **CRPD official split is province-disjoint** (report §1.2), so results on CRPD_double test are **not in-distribution accuracy**. The paper must disclose this; we added an in-distribution control and a CRPD_single cross-dataset experiment (report §10–11).
5. **Attribution to ECCV 2018**: this project was inspired by the "detect → rectify → recognize" idea of Silva & Jung (ECCV 2018), but detection, recognition, rule-based post-processing, training and deployment are independently re-implemented for Chinese plates; no code, weights or data from the original paper/repo are used (original repo is GPL-3.0; this project is MIT). Cite the paper in Related Work and state "independent re-implementation" in Implementation. See `docs/ATTRIBUTION.md`.
6. **Architecture provenance**: the recognizer is our LPRNet-CN (CNN + CTC, 73-class Chinese charset), inspired by LPRNet (Zherzdev & Gruzdev, arXiv:1806.10447) and CRNN (Shi et al., TPAMI 2017); the detector is YOLO26n public weights fine-tuned on CRPD. Cite these works and state the initialization source.

## 4. Attribution

**Must-cite works**

- Gong et al., *Unified Chinese License Plate Detection and Recognition with High Efficiency*, arXiv:2205.03582, 2022 — CRPD dataset and end-to-end protocol (IoU > 60% and exact text match, R/P/F).
- Silva & Jung, *License Plate Detection and Recognition in Unconstrained Scenarios*, ECCV 2018 — conceptual source (declared independent re-implementation).
- Xu et al., *Towards End-to-End License Plate Detection and Recognition: A Large Dataset and Baseline*, ECCV 2018 — CCPD dataset (its province bias motivates our province-coverage discussion).
- Zherzdev & Gruzdev, *LPRNet*, arXiv:1806.10447, 2018; Shi et al., *An End-to-End Trainable Neural Network for Image-Based Sequence Recognition*, IEEE TPAMI 2017 — CTC recognition paradigm.
- Software/baselines: Ultralytics YOLO; HyperLPR3 (Apache-2.0); FastALPR (MIT); ClearLPR / CBLPRD-330k (GPL-2.0) — cite with versions.

BibTeX: [`references.bib`](references.bib).

## 5. AI-Use Disclosure (template)

> AI coding assistants (WorkBuddy AI) were used to help write and revise code and documentation. All experiments were actually executed by the authors in a local environment, and every reported number can be recomputed from the raw predictions, training logs and the independent verification script (`validation/scripts/verify_results.py`) shipped with the repository. The authors take full responsibility for the content and integrity of the paper.

Adjust wording to the target venue's template (Elsevier / IEEE / Springer).

## 6. Ethics, privacy and dual-use statement

- Only public academic data (CRPD) is used; no newly collected personal data, no faces/identities, no identity linkage or trajectory tracking.
- License plate numbers may constitute personal information under China's Personal Information Protection Law (PIPL); deployment must follow notice, data minimization, access control and anonymization requirements (see `docs/ATTRIBUTION.md` §6).
- The system provides explicit rejection (low confidence / invalid structure / high province-character entropy) to reduce false accepts; it **must not be used for enforcement, billing or identity decisions without human review**.
- No generative forgery or evasion content is involved; all baselines are public open-source tools.

## 7. Reproducibility statement

| Item | Details |
|---|---|
| Code & version | `cn-alpr` commit `<commit>`; `validation/` is part of the repository |
| Data | CRPD_double official split (train 4000 / val 1000 / test 1102 images); in-distribution control: train re-split by image 70/10/20 (fit 2800 / val_fit 400 / test_in 800, seed 0, report §10); CRPD_single official test (1070 images, report §11) |
| Environment | `validation/env/system-info.txt`, `pip-freeze-baseline.txt`, `pip-freeze-cn-alpr.txt` (macOS / Apple M4 Max / Python 3.13.12 / onnxruntime 1.32.0 / torch 2.16.0 / ultralytics 8.4.251) |
| Hyper-parameters & seeds | Report §3 and §12; detector `seed 42` (main), `seed 0/1` (multi-seed); recognizer `seed 42` (main), `seed 0/1`; in-distribution and single-class ablations use the same recipe |
| Threshold policy | All confidence thresholds are selected on val (best F1) and fixed for test; end-to-end protocol: IoU > 0.6 and exact text match |
| Raw evidence | `validation/results/raw/` (per-box / per-plate outputs), `validation/logs/`, `validation/MANIFEST.sha256` (141 files) |
| Independent verification | `python scripts/verify_results.py --checksums-only`; `python scripts/verify_results.py` (391 metrics recomputed, 0 mismatches, covering main and supplementary results: in-distribution / CRPD_single / multi-seed / single-class ablation) |
| Not redistributed | CRPD images/annotations, fine-tuned weights, ClearLPR weights (reasons and how to obtain: `VERIFY.md` §5) |

## 8. Pre-submission checklist

- [ ] Every number in the paper maps to `validation/results/summary.json` (main results), `summary_single.json` / `summary_indist.json` / `summary_multiseed.json` / `bootstrap_ci.json` / `ablation_margin.json` (supplementary) or `tables.md`, with test set and protocol stated.
- [ ] Clearly separate **literature-reported numbers** (CRPD paper Table 9) from **reproduced/self-measured numbers** (report §13); never mix them in one table without labels.
- [ ] Disclose the province-disjoint CRPD split; main table shows both cross-province test and in-distribution control.
- [ ] Disclose YOLO26n 18/30 epochs (best at epoch 17), only 12 double-layer plates and 2 white plates in test.
- [ ] Report multi-seed mean±std and bootstrap 95% CIs; report multi-round latency p50/p95 with hardware/thread settings.
- [ ] License statement: Ultralytics AGPL-3.0, ClearLPR GPL-2.0, CRPD terms; distribution status of demo and fine-tuned weights.
- [ ] Cite everything in `references.bib`; explain the ECCV 2018 (Silva & Jung) relationship in Related Work.
- [ ] Include the AI-use disclosure (§5 template).
- [ ] Use the repository URL and commit hash in the availability statement.
