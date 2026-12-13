# 终点二与终点三研究数据集

[数据发布页 · v1.0](https://github.com/h0p3-cser/h0peful-ISEF-teeth-project/releases/tag/datasets-v1.0.0) · [SHA-256 校验清单](SHA256SUMS.txt) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

| 研究 | 图像、标注及复现输入 | 浏览或单独下载小表 |
| --- | --- | --- |
| 终点二 · 牙面红色荧光 | [下载 ZIP，67.9 MiB](https://github.com/h0p3-cser/h0peful-ISEF-teeth-project/releases/download/datasets-v1.0.0/stage2-plaque-qlf-v1.0.zip) | [逐帧读数、人工标注来源和汇总结果](stage2/) |
| 终点三 · 牛牙三阶段分类 | [下载 ZIP，499.9 MiB](https://github.com/h0p3-cser/h0peful-ISEF-teeth-project/releases/download/datasets-v1.0.0/stage3-bovine-rgb-qlf-v1.0.zip) | [945 对研究清单](stage3/research_pairs.csv) · [873 对四特征表](stage3/training-features-255-thr30.csv) |

完整影像放在 GitHub Releases。克隆仓库即可查看表格和程序。复跑影像分析时，另行下载对应 ZIP 并保留包内目录结构。各阶段的命令应在独立的 Python 3.11 环境中运行，每次使用新的输出目录。

## 终点二 · 从公开影像复算 37 张结果表

4 位受试者，各有上、中、下 3 个视角。244 张去标识化图像中，180 张用于三项实验，64 张为辅助记录。86 个局部观察区由人工在刷前参考帧手绘，配准后共得到 516 条逐帧标注。包内有 180 张牙弓掩膜和 516 张局部掩膜。

63 张手持图仅保留口内像素，其中 36 张实验帧按牙弓掩膜保留，27 张辅助图按口内矩形保留。181 张装置近景保留原图像素。公开包已移除原文件名、拍摄时间、设备标识、位置和缩略图。仅 P004 固定荧光图保留复算所需的快门时间与 ISO。请尊重受试者隐私。

将终点二 ZIP 解压到 `stage2/data/`，进入 [stage2](../stage2/) 运行下列命令。公开版清单 `study.json` 随包提供。

```sh
python -m pip install .
python -m qlf_stage2 v2-study --study data/stage2-public/study.json --data-root data/stage2-public --out runs/public-replay --verify
```

公开版核验覆盖 1,000 个输入文件。发布前复跑的 37/37 张表与 v0.1.0 参考表逐字节一致。只需复核汇总结果时，可以直接在仓库根目录运行 `python datasets/stage2/verify.py`。

## 终点三 · 从九颗离体牛牙重建配对数据

每颗牙 3 个处理阶段、5 个角度、每个角度 7 对技术重复。按复核后的研究牙号留一牙验证。945 对中有 873 对通过质控，合并成 127 个采集组。研究清单中的 S1 记录为“24小时左右，较轻脱矿”。[图像查找、质控与分组说明](stage3/)

将终点三 ZIP 解压到 `stage3/data/`，进入 [stage3](../stage3/) 运行下列命令。

```sh
python -m pip install .
python -m qlf_stage3 check-data --data data/current
python -m qlf_stage3 endpoint --data data/current --out runs/public-replay --seeds 42 123 2024
python -m qlf_stage3 verify --run runs/public-replay --reference-study
```

公开包包含 8,037 个列入校验的文件，附带审核配对和预计算特征。发布前重建的 873 行训练输入与 v1.2.0 基准完全一致。第三方模型权重单独获取，离线加载见[复现说明](../stage3/docs/reproducibility.md)。

## 许可与引用

本项目有权许可的研究数据和标注以 [知识共享署名—非商业性使用 4.0 国际许可协议](https://creativecommons.org/licenses/by-nc/4.0/deed.zh-hans) 提供。请保留项目、数据集名称和版本，附上发布页与许可链接，注明所做修改。代码和第三方材料适用各自条款。

建议署名为 h0p3-cser/h0peful-ISEF-teeth-project，终点二牙面红色荧光影像及标注或终点三离体牛牙白光与荧光图像数据集，v1.0，2026，CC BY-NC 4.0。
