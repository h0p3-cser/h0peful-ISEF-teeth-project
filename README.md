# h0peful-ISEF-teeth-project

Research code for RGB and quantitative light-induced fluorescence (QLF) experiments on dental images.

| Project | Scope |
| --- | --- |
| [Stage 1 — RGB baseline](stage1/README.md) | Caries detection, enamel-caries staging, and cross-dataset evaluation on public RGB datasets |
| [Stage 2 — Red fluorescence of dental plaque](stage2/README.md) | [v0.1.0](stage2/results/v0.1.0/README.md) · Fixed and handheld repeatability, before-and-after brushing measurements, and spatial comparison with plaque disclosure |
| [Stage 3 — QLF and white-light stage classification](stage3/README.md) | [v1.2.0](stage3/CHANGELOG.md) · Signed reference-255 QLF measurements, four-feature export at 30%, and paired original RGB/grayscale three-model evaluation with leave-one-tooth-out validation |

## [Research datasets · 研究数据集](datasets/README.md)

| Download | Contents | Tables |
| --- | --- | --- |
| [Stage 2 · Oral fluorescence ZIP](https://github.com/h0p3-cser/h0peful-ISEF-teeth-project/releases/download/datasets-v1.0.0/stage2-plaque-qlf-v1.0.zip) | 244 de-identified images from 4 participants, arch masks and 86 manually outlined regions | [Frame-level measurements](datasets/stage2/) |
| [Stage 3 · Bovine teeth ZIP](https://github.com/h0p3-cser/h0peful-ISEF-teeth-project/releases/download/datasets-v1.0.0/stage3-bovine-rgb-qlf-v1.0.zip) | 945 RGB/QLF pairs from 9 teeth, masks and registration data. 873 pairs passed quality control. | [Pair index](datasets/stage3/research_pairs.csv) · [QLF features](datasets/stage3/training-features-255-thr30.csv) |

[Download instructions and verification](datasets/README.md) · [Release v1.0](https://github.com/h0p3-cser/h0peful-ISEF-teeth-project/releases/tag/datasets-v1.0.0) · [Data license CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

Each stage has its own software license, installation steps and reproduction commands.
