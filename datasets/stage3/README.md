# 终点三 · 离体牛牙白光与荧光图像

[下载图像与标注 ZIP](https://github.com/h0p3-cser/h0peful-ISEF-teeth-project/releases/download/datasets-v1.0.0/stage3-bovine-rgb-qlf-v1.0.zip) · [配对清单](research_pairs.csv) · [四特征表](training-features-255-thr30.csv)

9 颗离体牛牙，每颗牙 3 个处理阶段、5 个角度、每个角度 7 对技术重复。统计与验证以牙为单位。固定 30% 阈值的研究结果用于九颗牙内部比较。

| 阶段 | 处理状态 | 登记图像对 | 通过质控 | 合并连拍后的采集组 |
| --- | --- | ---: | ---: | ---: |
| S0 | 未脱矿 | 315 | 293 | 44 |
| S1 | 较轻脱矿，24小时左右 | 315 | 287 | 41 |
| S2 | 较重度脱矿，72 小时 | 315 | 293 | 42 |
| 合计 | | 945 | 873 | 127 |

## 查找照片和标注

1. 打开 `catalog/research_pairs.csv`。每行一对白光与荧光图像，`tooth_id` 为复核后的研究牙号。T004 和 T005 已调换并复核。S1 按 `duration_label` 记录近似时长，旧目录名仅供文件定位。
2. 按 `qlf_image_id` 和 `rgb_image_id` 查 `workspace/local-photo-bindings.csv` 的 `image_id`。从 `workspace/` 拼接 `workspace_path`。荧光图使用 `Data/`，白光图使用 `Data_rgb_corrected/` 下的项目白光原图。兼容旧流程的白光副本不计入样本数。
3. `workspace/QLF_GPTadvice/QLF_GPTadvice_S0_S1_S2_C04.csv` 列出图像、掩膜、参考帧和质控读数。路径相对于 `workspace/Data/`。`workspace/stage3-author-transforms.zip` 含 140 条复核配准记录，测量代码直接读取该压缩包。
4. `catalog/images.csv` 与 `catalog/pairs.csv` 用于追溯采集编号。实际研究图像按审核表和 `local-photo-bindings.csv` 读取，S1 荧光图的采集目录版本与审核版文件指纹有区别。

## 复用已核验的特征

`reference/training-features-255-thr30.csv` 包含 873 对合格帧的四项 QLF 特征。按 `sample_id` 关联研究配对表，用 `group_id` 合并技术重复，使用 `test_fold` 执行留一牙验证。`reference/frames.csv` 记录 945 帧的质控、配准及测量结果。核验记录在同一目录的 JSON 文件中。测量流程可重新生成逐像素损失图。

## 运行

将本压缩包解压到项目 `stage3/data/` 下，在 `stage3/` 目录按照项目说明安装 Python 环境。请使用支持 UTF-8 文件名的解压程序。

```sh
python -m qlf_stage3 check-data --data data/current
python -m qlf_stage3 endpoint --data data/current --out runs/reproduction --seeds 42 123 2024
python -m qlf_stage3 verify --run runs/reproduction --reference-study
```

可直接从四特征表开始训练，输出目录须另选新位置。

```sh
python -m qlf_stage3 stability --data data/current --features data/current/reference/training-features-255-thr30.csv --out runs/from-reference --seeds 42 123 2024
```

本包未随附第三方模型权重。首次训练会从 Torchvision 获取 ResNet-18 ImageNet V1 权重。离线时可用 `--weights` 指定本地权重文件。[项目和运行说明](https://github.com/h0p3-cser/h0peful-ISEF-teeth-project/tree/main/stage3)

## 数据许可

本项目有权许可的研究数据按 [CC BY-NC 4.0 国际许可协议](https://creativecommons.org/licenses/by-nc/4.0/) 提供。署名请注明 [h0p3-cser/h0peful-ISEF-teeth-project](https://github.com/h0p3-cser/h0peful-ISEF-teeth-project)、终点三离体牛牙白光与荧光图像数据集、许可链接及所做修改。代码和第三方材料遵循各自的许可条款。
