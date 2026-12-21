"""CN-ALPR: 面向中国车牌场景的检测、矫正、识别与部署工程。

学术致谢：本方案参考了 ECCV 2018 论文
"License Plate Detection and Recognition in Unconstrained Scenarios"
（Silva & Jung）的核心思想（检测 → 矫正 → 字符识别），但针对中国大陆车牌
场景进行了完整的重新设计与工程实现，未复用原论文代码或权重。
"""

__version__ = "0.1.0"

ATTRIBUTION = (
    "本方案参考了 ECCV 2018 论文《License Plate Detection and Recognition in "
    "Unconstrained Scenarios》（Silva & Jung），吸收了其“检测 → 矫正 → 字符识别”"
    "的核心思想；但该思路已针对中国国内车牌场景进行工程落地，适配国内车牌的"
    "整个工程（检测、矫正、识别、规则后处理、训练、部署）均为重新编写与实现，"
    "而非直接套用原论文方案。"
)
