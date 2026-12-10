# 基于测井曲线的储层参数容差感知预测 (Tolerance-Aware Reservoir Property Prediction)

[English](README.md) | **简体中文**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)
[![Reproducibility](https://img.shields.io/badge/Reproducibility-Verified-success.svg)](reproducibility/public_volve/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.10411-b31b1b.svg)](https://arxiv.org/abs/2612.10411)
[![Source of Truth: paper/current](https://img.shields.io/badge/Manuscript-paper%2Fcurrent-orange.svg)](paper/current/)

> **Tolerance-Aware Reservoir Property Prediction from Wireline Logs: Representation Complementarity, Decision Sensitivity, and Offline Transfer**  
> *陈旻杰（Minjie Chen），辛嘉威（Jiawei Xin），吴乘风（Chengfeng Wu），Linzhu Li*  
> 预印本：[arXiv:2612.10411](https://arxiv.org/abs/2612.10411)

---

## 概述

在地下储层表征中，利用电缆测井曲线定量预测储层物性参数——孔隙度（$\mathrm{POR}$）、渗透率（$\mathrm{PERM}$）与含水饱和度（$\mathrm{SW}$）——需要同时兼顾连续回归目标与离散默认态边界，并应对实际工程容差评价准则与传统均方误差（MSE）损失函数之间的偏差。

本仓库归档了论文的研究代码、公开 Volve/PDDA 基准复现流程、受控消融与敏感性分析脚本，以及完整的中英文手稿。所提模块化框架通过解耦**离散默认态门控分类**、**分位数条件目标分布估计**与**指标对齐期望效用解码**，在两个实测油田基准（公开北海 Volve/PDDA 基准与包含 80 口开发井、10 口盲测井的内部工业基准）上开展了系统评测与受控消融。

---

## 核心发现

1. **地质剖面上的表征互补与功能分工**：
   - **薄互层与界面分界（时序网络占优）**：传统逐点决策树受限于测井仪器纵向分辨率与围岩肩效应，在薄互层（$<0.5\,\mathrm{m}$）、岩性陡变过渡带及储层流体边界处易发生误判；深层时序网络结合纵向沉积上下文，将 $\mathrm{SW}$ 默认态分类准确率从 `0.867`（v2 决策树）提高至 `0.922`（特征增强网络）与 `0.923`（纯曲线网络）。
   - **均质厚储层段回归（决策树占优）**：在连续有效储层段内部，梯度提升决策树（GBDT）在非默认区间的连续数值效用上表现更佳（$\mathrm{POR}$：`0.438` 对比 `0.299`/`0.208`；$\mathrm{PERM}$：`0.792` 对比 `0.777`/`0.736`）。
2. **受控消融与参数稳定性**：
   - 在基学习器完全冻结且保持五折按井分组一致的条件下，分层树--时序融合将内部复合评分从 `80.88` 提升至 `81.63`。留一模块消融显示，剔除表格树分布导致最大降幅（`-1.3100`），其次为时序门控（`-0.2718`）、时序分布（`-0.1268`）与联合状态门控（`-0.0404`），且模块贡献具有目标选择性（时序分布对 $\mathrm{POR}$ 增量为零）。
   - 对连续融合权重、门控阈值、外部门控混合权重与渗透率分位数分箱数（$K \in \{30, 60, 120\}$）的系统遍历量化了局部稳定性及 $\mathrm{SW}$ 的阈值敏感性。
3. **跨工区迁移边界**：
   - 在仅包含 9 口训练井的公开 Volve/PDDA 基准上，从头训练的目标专用树模型配合 $\mathrm{SW}$ 联合门控取得 `0.10619` 的合并 RMSE，优于五曲线随机森林基线（`0.11082`）。
   - 在同一小井网训练集上从头训练高容量 18 阶段双主干时序流水线（`v4`），测试 RMSE 升至 `0.14695`（根双主干为 `0.13794`），划定了深度时序架构在小样本井网条件下的迁移边界。

---

## 目录结构

```text
welllog-reservoir-hybrid/
├── README.md                       # 英文文档（默认首页）
├── README.zh.md                    # 简体中文文档
├── paper/                          # 论文手稿与补充材料
│   ├── current/                    # 英文手稿（Source of Truth，21 页主文 + 7 页补充材料）
│   │   ├── main.pdf / main.tex     # 英文主论文 PDF 与 LaTeX 源码
│   │   ├── supplement.pdf / .tex   # 英文补充材料 PDF 与源码
│   │   ├── figures/                # 论文全部矢量图件与绘图源数据
│   │   └── manifest.json           # 稿件文件 SHA-256 完整性清单
│   ├── chinese/                    # 中文完整对照版本（20 页主文 + 6 页补充材料）
│   │   ├── main_zh.pdf / .tex      # 中文主论文 PDF 与源码
│   │   └── supplement_zh.pdf / .tex# 中文补充材料 PDF 与源码
│   └── README.md                   # 论文目录说明
├── reproducibility/                # 公开 Volve/PDDA 基准复现管线
│   └── public_volve/               # 一键复现脚本、评测指标、运行环境与生成图件
├── experiments/                    # 实验源码与消融分析
│   ├── ablation_sensitivity/       # 留一模块消融 (LOMO)、门控敏感性、分箱分辨率实验
│   └── public_v4/                  # 公开 Volve 上的 v4 双主干从头训练流水线
├── tools/                          # 图件渲染、发布审计与去敏感化工具
├── docs/                           # 技术备忘、审稿回应与历史演进记录
│   └── history/                    # 早期历史草稿与阶段性工作记录
├── CITATION.cff                    # Citation File Format 引用元数据
├── RELEASE_AUDIT.md                # 发布审计与完整性报告
└── RELEASE_MANIFEST.json           # 全库文件发布哈希清单
```

---

## 快速开始：公开 Volve/PDDA 基准复现

公开北海 Volve/PDDA 基准可在常规 CPU/GPU 环境下独立复现，无需任何非公开数据：

### 1. 环境准备

```bash
git clone https://github.com/whiteicey/welllog-reservoir-hybrid.git
cd welllog-reservoir-hybrid
pip install -r requirements.txt
```

### 2. 获取公开数据

从 [SPWLA PDDA SIG 官方仓库](https://github.com/pddasig/Machine-Learning-Competition-2021) 下载公开竞赛数据，放置于 `external/pdda2021/` 目录：
- `train.csv`（9 口训练井）
- `test.csv`（4 口测试井）
- `test_labels.csv`（已公开发布的测试井标签）

### 3. 执行复现与敏感性分析

```bash
# 1. 运行五模型公开基准复验（生成测试集分井与合并 RMSE）
python reproducibility/public_volve/reproduce_public_validation.py

# 2. 运行 SW 联合门控阈值敏感性遍历
python reproducibility/public_volve/public_gate_sensitivity.py

# 3. 重新绘制补充材料图 S1（fig_public_volve_paper.pdf）
python tools/make_public_figure.py
```

运行产物与图件将自动保存至 `reproducibility/public_volve/output/`。

---

## 数据政策与规范

- **公开基准**：Volve/PDDA 数据遵循 Equinor Volve 开源协议，测试代码与公开真值标签完全开放。
- **内部工业数据**：内部 80 口井工业数据集（原始测井曲线、解释标签与训练模型权重）受企业保密协议限制，不包含在本仓库中。`experiments/ablation_sensitivity/` 完整归档了所有受控消融与超参数遍历脚本、冻结配置、环境记录、聚合 JSON 结果与输出哈希。拥有数据访问权限的研究人员可通过设置 `WELLLOG_ROOT` 环境变量在本地重跑全部实验。

---

## 引用

```bibtex
@misc{chen2026tolerance,
  title={Tolerance-Aware Reservoir Property Prediction from Wireline Logs: Representation Complementarity, Decision Sensitivity, and Offline Transfer},
  author={Chen, Minjie and Xin, Jiawei and Wu, Chengfeng and Li, Linzhu},
  year={2026},
  eprint={2612.10411},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2612.10411},
  note={Minjie Chen and Jiawei Xin contributed equally to this work.}
}
```

---

## 许可证

本仓库源代码遵循 [Apache 2.0 License](LICENSE)。论文手稿与图件版权归作者所有。
