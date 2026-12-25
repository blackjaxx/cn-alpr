# 论文投稿材料：可用性、许可、归属与声明

> 语言：[**简体中文**](PUBLICATION.md) | [English](PUBLICATION.en.md)
>
> 本文件给出撰写论文时可直接改写使用的「数据/代码/权重可用性声明」「许可与第三方组件」「学术归属」「AI 工具使用声明」「伦理与合规」「复现性声明」与投稿检查清单。所有陈述均以仓库实际内容与本次验证（CRPD_double，2026-12）为准。

## 1. 可用性声明（Availability Statement，可直接改写）

**中文模板**

> 本工作的代码、验证脚本、图表、原始预测输出、训练日志、环境清单与 SHA-256 校验清单公开于 `https://github.com/blackjaxx/cn-alpr`（`validation/` 目录，提交 `<commit>`）。实验使用公开数据集 CRPD（Chinese Road Plate Dataset，`https://github.com/yxgong0/CRPD`），本研究不再分发其图像与标注。微调得到的检测/识别权重未随仓库分发，但训练命令、随机种子、超参数与日志均已给出，可完整复现。第三方对比方法（HyperLPR3、FastALPR、ClearLPR）使用其公开发布的 pip 包或 ONNX 权重，不随本仓库分发。

**English template**

> The code, validation scripts, figures, raw predictions, training logs, environment manifests and SHA-256 checksums of this work are publicly available at `https://github.com/blackjaxx/cn-alpr` (directory `validation/`, commit `<commit>`). Experiments use the public CRPD dataset (Chinese Road Plate Dataset, `https://github.com/yxgong0/CRPD`); we do not redistribute its images or annotations. Fine-tuned detector/recognizer weights are not redistributed, but training commands, random seeds, hyper-parameters and logs are provided for full reproduction. Third-party baselines (HyperLPR3, FastALPR, ClearLPR) were used through their publicly released pip packages or ONNX weights and are not redistributed here.

## 2. 资产清单与分发状态

| 资产 | 是否随仓库分发 | 位置 / 获取方式 | 许可 |
|---|---|---|---|
| cn-alpr 源代码（检测/识别/后处理/服务/训练/评测） | 是 | 仓库根目录，`cn_alpr/`、`training/`、`validation/scripts/` | **MIT**（见 `LICENSE`） |
| 合成数据演示权重（`models/plate_detector.onnx`、`models/lprnet.onnx`） | 是 | `models/` | 随 MIT 仓库分发（由本工程合成数据训练） |
| CRPD 图像与标注 | 否 | `https://github.com/yxgong0/CRPD`（Google Drive / 百度网盘） | 发布方未在仓库声明标准开源许可；仅限研究用途，需遵守原发布方条款并引用其论文 |
| CRPD_double 微调检测器 / 识别器权重（`.pt` / `.onnx`） | 否 | 用 `validation/README.md` 第 5.2 节命令重训（约 3 分钟 LPRNet / 约 35 分钟 YOLO26n，M4 Max） | 权重受 Ultralytics AGPL-3.0 与 CRPD 条款约束，见第 3 节 |
| ClearLPR ONNX 权重（CCPD-only、CCPD+CBLPRD） | 否 | `https://github.com/SunlifeV/ClearLPR` | **GPL-2.0** |
| HyperLPR3（pip `hyperlpr3==0.1.3`） | 否 | PyPI / `https://github.com/szad670401/HyperLPR` | **Apache-2.0** |
| FastALPR（pip `fast-alpr`） | 否 | `https://github.com/ankandrew/fast-alpr` | **MIT**（其依赖 `fast-plate-ocr` 以包元数据为准） |
| 验证证据（图表、`summary.json`、`results/raw/`、`logs/`、`env/`、`MANIFEST.sha256`） | 是 | `validation/` | 随仓库（MIT）；原始预测由上述工具产生，再分发请同时遵守对应工具许可 |
| 论文参考文献 | 是 | `validation/references.bib` | BibTeX 条目本身无版权限制 |

## 3. 许可与合规注意事项（写进论文的 Limitations / License 小节）

1. **Ultralytics YOLO 为 AGPL-3.0**：本工程的检测器训练与 ONNX 导出通过 Ultralytics 完成，导出的 YOLO26n 权重可能被视为 AGPL-3.0 衍生作品。**学术论文使用与复现无碍，但闭源商用前需替换检测器（如 YOLOX、RT-DETR、PaddleDetection 等）或取得 Ultralytics 商业许可**。论文中应如实写明检测器基于 Ultralytics YOLO26n。
2. **ClearLPR 为 GPL-2.0**：本工作仅将其作为**对比基线**调用其 ONNX 权重，未修改、未链接进 `cn_alpr` 代码，也未随仓库分发权重；论文中作为 baseline 报告结果属于合理使用，但若将 ClearLPR 集成进产品需遵守 GPL-2.0。
3. **CRPD 数据集**：发布方仓库（`yxgong0/CRPD`）未声明标准许可，论文中应写明数据来源与引用（Gong et al., arXiv:2205.03582），不分发原图；若期刊要求数据可用性声明，写明「数据可从原发布方获取」。
4. **CRPD 官方划分的跨省现象**（见报告 1.2 节）意味着在 CRPD_double 上的结果**不是同分布精度**；论文中必须披露这一点，否则审稿人会质疑。本工作已补充「同分布对照」与「CRPD_single 跨数据集」实验，口径见报告第 10–11 节。
5. **参考论文归属**：本工程参考了 Silva & Jung（ECCV 2018）「检测→矫正→识别」的**学术思想**，但检测、识别、规则后处理、训练与部署全部针对中国车牌重新实现，未使用原论文或原仓库的代码、权重与数据；原仓库为 GPL-3.0，本工程为独立编写的 MIT 代码（详见 `docs/ATTRIBUTION.md`）。论文中应在 Related Work 引用该文，并在 Implementation 处注明「独立重实现」。
6. **结构来源**：识别网络为自研 LPRNet-CN（CNN + CTC，73 类中文字符集），结构思路受 LPRNet（Zherzdev & Gruzdev, arXiv:1806.10447）与 CRNN（Shi et al., TPAMI 2017）启发，属常见 CTC 识别范式；检测器使用 YOLO26n 公开权重初始化后在 CRPD 上微调。论文中应引用上述文献并写明初始化来源。

## 4. 学术归属与致谢（Attribution）

**必须引用的工作**

- Gong et al., *Unified Chinese License Plate Detection and Recognition with High Efficiency*, arXiv:2205.03582, 2022 —— CRPD 数据集与端到端评测口径（IoU>60% 且文本完全一致，R/P/F）。
- Silva & Jung, *License Plate Detection and Recognition in Unconstrained Scenarios*, ECCV 2018 —— 本工程的思想来源（已声明为独立重实现）。
- Xu et al., *Towards End-to-End License Plate Detection and Recognition: A Large Dataset and Baseline*, ECCV 2018 —— CCPD 数据集（CCPD 的省份偏置是本工作讨论「省份覆盖」的背景）。
- Zherzdev & Gruzdev, *LPRNet: License Plate Recognition via Deep Neural Networks*, arXiv:1806.10447, 2018；Shi et al., *An End-to-End Trainable Neural Network for Image-Based Sequence Recognition*, IEEE TPAMI 2017 —— CTC 识别范式。
- Ultralytics YOLO（软件）；HyperLPR3（Apache-2.0）；FastALPR（MIT）；ClearLPR / CBLPRD-330k（GPL-2.0）—— 作为工具与对比基线引用，并写明版本。

BibTeX 见 [`references.bib`](references.bib)。

## 5. AI 工具使用声明（AI-Use Disclosure，模板）

**中文**

> 本工作的代码实现、验证脚本编写与文档整理过程中使用了 AI 编程助手（WorkBuddy AI）辅助生成与修订代码和文本。所有实验均由作者在本地环境实际运行，全部指标可由仓库内原始预测、训练日志与独立复算脚本（`validation/scripts/verify_results.py`）核验；作者对论文内容与结果真实性负责。

**English**

> AI coding assistants (WorkBuddy AI) were used to help write and revise code and documentation. All experiments were actually executed by the authors in a local environment, and every reported number can be recomputed from the raw predictions, training logs and the independent verification script (`validation/scripts/verify_results.py`) shipped with the repository. The authors take full responsibility for the content and integrity of the paper.

> 注：不同期刊/会议要求不同（Elsevier、IEEE、Springer 均有各自模板），投稿时按目标模板调整措辞即可。

## 6. 伦理、隐私与双用途声明（Ethics Statement）

- 本研究仅使用公开学术数据集（CRPD），不涉及新采集的个人数据、不包含人脸/身份信息；未进行任何个人身份关联或轨迹追踪。
- 车牌号码在《中华人民共和国个人信息保护法》下可能构成个人信息；实际部署需遵循采集告知、最小化存储、访问控制与脱敏要求（详见 `docs/ATTRIBUTION.md` 第 6 节）。
- 系统具备拒识机制（低置信度/结构不合法/省份字符熵高时不放行），可降低错牌放行风险；但**不应在无人工复核的情况下用于执法、计费或身份认定**。
- 本工作不涉及生成式伪造或规避识别的内容；对比基线均为公开开源工具，未用于攻击任何系统。

## 7. 复现性声明（Reproducibility Statement）

| 项目 | 内容 |
|---|---|
| 代码与版本 | `cn-alpr` 仓库 commit `<commit>`（`validation/` 目录随仓库分发） |
| 数据 | CRPD_double 官方划分（train 4000 图 / val 1000 / test 1102）；同分布对照：train 按图 70/10/20 重划（fit 2800 / val_fit 400 / test_in 800，seed 0，报告第 10 节）；CRPD_single 官方 test（1070 图，报告第 11 节） |
| 环境 | `validation/env/system-info.txt`、`pip-freeze-baseline.txt`、`pip-freeze-cn-alpr.txt`（macOS / Apple M4 Max / Python 3.13.12 / onnxruntime 1.32.0 / torch 2.16.0 / ultralytics 8.4.251） |
| 超参数与种子 | 见报告第 3 节与第 12 节；检测器 `seed 42`（主）、`seed 0/1`（多种子）；识别器 `seed 42`（主）、`seed 0/1`；同分布对照与单类消融同超参 |
| 阈值选择 | 所有置信度阈值在 val 上按 F1 最优选定后固定用于 test；端到端口径 IoU>0.6 且文本完全一致 |
| 原始证据 | `validation/results/raw/`（逐框/逐牌输出）、`validation/logs/`（训练与评测日志）、`validation/MANIFEST.sha256`（141 个文件校验和） |
| 独立核验 | `python scripts/verify_results.py --checksums-only`（完整性）；`python scripts/verify_results.py`（391 项指标复算，0 不一致，覆盖主结果与同分布 / CRPD_single / 多种子 / 单类消融等补充结果） |
| 未分发内容 | CRPD 图像/标注、微调权重、ClearLPR 权重（原因与获取方式见 `VERIFY.md` 第 5 节） |

## 8. 投稿前检查清单

- [ ] 论文中的每个数字都能在 `validation/results/summary.json`（主结果）、`summary_single.json` / `summary_indist.json` / `summary_multiseed.json` / `bootstrap_ci.json` / `ablation_margin.json`（补充实验）或 `tables.md` 找到对应项，并写明测试集与口径。
- [ ] 明确区分「**文献报告数字**（CRPD 原论文 Table 9）」与「**本工作复现/自测数字**」，不要混在一张表里不加标注（见报告第 13 节）。
- [ ] 披露 CRPD 官方划分跨省；主表同时给出「跨省 test」与「同分布对照」两列。
- [ ] 披露 YOLO26n 实际训练 18/30 轮（epoch 17 best）、双层黄牌仅 12 张、白牌 2 张。
- [ ] 报告多种子均值±标准差与 bootstrap 95% 置信区间；延迟报告多轮 p50/p95 与硬件/线程设置。
- [ ] 许可声明：Ultralytics AGPL-3.0、ClearLPR GPL-2.0、CRPD 数据条款；演示权重与微调权重的分发状态。
- [ ] 引用 `references.bib` 中全部文献；在 Related Work 说明与 ECCV 2018（Silva & Jung）的「思想参考、独立实现」关系。
- [ ] 加入 AI 工具使用声明（第 5 节模板）。
- [ ] 代码/数据/权重可用性声明使用仓库 URL 与 commit hash。
- [ ] 若投中文期刊：补充中文摘要、关键词（车牌识别；端到端；省份泛化；拒识；可复现评测）与基金信息。
