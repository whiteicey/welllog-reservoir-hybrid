# Tolerance-Aware Reservoir Property Prediction from Wireline Logs

**English** | [简体中文](README.zh.md)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)
[![Reproducibility](https://img.shields.io/badge/Reproducibility-Verified-success.svg)](reproducibility/public_volve/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.10411-b31b1b.svg)](https://arxiv.org/abs/2612.10411)
[![Source of Truth: paper/current](https://img.shields.io/badge/Manuscript-paper%2Fcurrent-orange.svg)](paper/current/)

> **Tolerance-Aware Reservoir Property Prediction from Wireline Logs: Representation Complementarity, Decision Sensitivity, and Offline Transfer**  
> *Minjie Chen, Jiawei Xin, Chengfeng Wu, Linzhu Li*  
> Preprint: [arXiv:2612.10411](https://arxiv.org/abs/2612.10411)

---

## Overview

Quantitative estimation of petrophysical reservoir properties---porosity ($\mathrm{POR}$), permeability ($\mathrm{PERM}$), and water saturation ($\mathrm{SW}$)---from wireline logs requires handling continuous regression targets alongside discrete default-state intervals under operational tolerance metrics that often diverge from standard squared-error loss.

This repository archives the research code, public Volve/PDDA reproducibility pipeline, controlled ablation and sensitivity analysis scripts, and full English and Chinese manuscripts. The modular framework decouples **discrete default-state gating**, **quantile-binned conditional distribution estimation**, and **metric-aligned expected-utility decoding**, and evaluates representation complementarity across two field-measured wireline benchmarks: the public North Sea Volve/PDDA dataset and an 80-well internal industrial benchmark.

---

## Key Empirical Findings

1. **Functional Division of Labor Across Geological Intervals**:
   - **Thin beds, lithologic transitions, and fluid boundaries (sequence-favored)**: Point-wise tree models are affected by shoulder-bed distortions and vertical resolution limits across thin beds ($<0.5\,\mathrm{m}$), sharp lithologic contacts, and reservoir boundaries. Deep sequence networks integrate broader vertical stratigraphic context, raising $\mathrm{SW}$ default-state classification accuracy from `0.867` (v2 tree) to `0.922` (feature-augmented network) and `0.923` (curve-only network).
   - **Thick, homogeneous pay zones (tree-favored)**: Within continuous reservoir intervals away from boundary transitions, gradient-boosted decision trees achieve higher non-default continuous utility (`POR`: `0.438` vs. `0.299`/`0.208`; `PERM`: `0.792` vs. `0.777`/`0.736`).
2. **Controlled Ablations and Parameter Stability**:
   - Under frozen base-learner predictions and identical five-fold well-grouped splits, hierarchical tree--sequence fusion improves the internal composite score from `80.88` to `81.63`. Leave-one-module-out ablations isolate the largest drop upon removing tabular tree distributions (`-1.3100`), followed by sequence gates (`-0.2718`), sequence distributions (`-0.1268`), and the joint-state gate (`-0.0404`), with target-selective effects (zero sequence-distribution gain for `POR`).
   - Parameter sweeps across continuous fusion weights, gating thresholds, external gating weights, and matched $\mathrm{PERM}$ quantile resolutions ($K \in \{30, 60, 120\}$) quantify local stability and threshold sensitivity in $\mathrm{SW}$.
3. **Cross-Regime Transfer Limits**:
   - Trained from scratch on the nine public Volve/PDDA training wells, a target-specific tree model with a joint $\mathrm{SW}$ gate reaches a pooled RMSE of `0.10619` (vs. `0.11082` for the five-log random-forest baseline).
   - Training a high-capacity 18-stage dual-backbone sequence pipeline (`v4`) from scratch on the same nine training wells yields `0.14695` test RMSE (`0.13794` for the root dual-backbone), defining a clear small-well transfer boundary.

---

## Repository Structure

```text
welllog-reservoir-hybrid/
├── README.md                       # English documentation (default)
├── README.zh.md                    # Simplified Chinese documentation
├── paper/                          # Manuscripts and supplementary material
│   ├── current/                    # English manuscript (Source of Truth: 21-page main + 7-page supplement)
│   │   ├── main.pdf / main.tex     # English main manuscript PDF & LaTeX source
│   │   ├── supplement.pdf / .tex   # English supplementary material PDF & LaTeX source
│   │   ├── figures/                # Vector PDFs, PNG previews, and plotting data JSONs
│   │   └── manifest.json           # File-level SHA-256 verification manifest
│   ├── chinese/                    # Complete Chinese translation (20-page main + 6-page supplement)
│   │   ├── main_zh.pdf / .tex      # Chinese main manuscript PDF & XeLaTeX source
│   │   └── supplement_zh.pdf / .tex# Chinese supplementary material PDF & XeLaTeX source
│   └── README.md                   # Manuscript directory index
├── reproducibility/                # Public Volve/PDDA reproduction pipeline
│   └── public_volve/               # Reproduction scripts, metrics, environment & outputs
├── experiments/                    # Experimental code & controlled ablation artifacts
│   ├── ablation_sensitivity/       # Leave-one-module-out ablations, sweeps & K-bin experiments
│   └── public_v4/                  # From-scratch v4 dual-backbone evaluation on Volve
├── tools/                          # Figure generation, release verification & sanitization scripts
├── docs/                           # Technical notes, audits & contact-sheet previews
│   └── history/                    # Historical drafts & competition notes
├── CITATION.cff                    # Citation metadata
├── RELEASE_AUDIT.md                # Release integrity audit
└── RELEASE_MANIFEST.json           # Repository-wide SHA-256 manifest
```

---

## Quickstart: Public Volve/PDDA Benchmark

The public North Sea Volve/PDDA benchmark can be reproduced end-to-end without proprietary data:

### 1. Environment Setup

```bash
git clone https://github.com/whiteicey/welllog-reservoir-hybrid.git
cd welllog-reservoir-hybrid
pip install -r requirements.txt
```

### 2. Download Public Data

Obtain the benchmark CSV files from the [SPWLA PDDA SIG official repository](https://github.com/pddasig/Machine-Learning-Competition-2021) and place them under `external/pdda2021/`:
- `train.csv` (9 training wells)
- `test.csv` (4 released test wells)
- `test_labels.csv` (public test labels)

### 3. Run Reproduction & Sensitivity Scripts

```bash
# 1. Reproduce the five-variant public Volve benchmark (pooled and per-well RMSE)
python reproducibility/public_volve/reproduce_public_validation.py

# 2. Run the SW joint-gate threshold sensitivity sweep on Volve
python reproducibility/public_volve/public_gate_sensitivity.py

# 3. Regenerate Supplementary Figure S1 (fig_public_volve_paper.pdf)
python tools/make_public_figure.py
```

Outputs and generated artifacts are written to `reproducibility/public_volve/output/`.

---

## Data Policy & Governance

- **Public Benchmark**: Volve/PDDA data follow the Equinor Volve open license; all reproduction scripts and public benchmark labels/predictions are self-contained.
- **Internal Industrial Dataset**: Raw wireline curves, interpreted labels, and trained model weights from the 80-well industrial dataset are subject to organizational confidentiality agreements and are excluded from this repository. Complete ablation and sweep scripts, frozen configurations, environment records, fold-level summary JSONs, and output hashes are archived under `experiments/ablation_sensitivity/`. Authorized researchers can set `WELLLOG_ROOT` to rerun the controlled experiments against local data.

---

## Citation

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

## License

Source code in this repository is licensed under the [Apache 2.0 License](LICENSE). Manuscripts and figures remain under author copyright.
