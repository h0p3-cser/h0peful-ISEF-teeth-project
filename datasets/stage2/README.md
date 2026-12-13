# 终点二 · 红色荧光测量数据 v0.1.0

这组数据覆盖 4 位受试者的 12 个视角。三个实验依次比较拍摄方式的重复性、刷牙前后的荧光变化，以及 QLF 红区与显色区的空间重合。按受试者等权计算，刷前和刷后红区面积占比分别为 16.99% 和 6.06%。按视角统计，12 个视角中有 8 个在刷后下降。

[下载去标识化影像与标注 ZIP](https://github.com/h0p3-cser/h0peful-ISEF-teeth-project/releases/download/datasets-v1.0.0/stage2-plaque-qlf-v1.0.zip) · [影像复现步骤](../README.md)

## 复核结果

下载本目录后用 Python 3.9 或更高版本运行，无需第三方库。

```sh
python verify.py
```

脚本先用 [SHA256SUMS.txt](SHA256SUMS.txt) 校验 8 张 CSV 表，再从逐帧读数复算逐视角、逐人和四人等权的主要指标，包括 ICC(A,1) 和 86 个局部区域的变化方向。它不读取照片。

## 数据表

| 表 | 行数 | 每行的含义 |
| --- | ---: | --- |
| [experiment_1_frames.csv](experiment_1_frames.csv) | 72 | 1 个视角、1 种拍摄方式下的 1 张刷前荧光图 |
| [experiment_2_frames.csv](experiment_2_frames.csv) | 72 | 1 个视角刷前或刷后的 1 张固定装置 QLF 图，在共同可见牙面测量 |
| [roi_annotations.csv](roi_annotations.csv) | 86 | 1 个局部观察区的人工标注来源及传播帧数 |
| [experiment_2_roi_frames.csv](experiment_2_roi_frames.csv) | 516 | 1 个局部观察区在 1 帧上的读数，每区刷前、刷后各 3 帧 |
| [experiment_3_pairs.csv](experiment_3_pairs.csv) | 36 | 同视角、同帧号的一对刷前 QLF 与显色白光图，另用未显色白光作参照 |
| [research_results.csv](research_results.csv) | 12 | 每位受试者每个视角的主要指标 |
| [subjects.csv](subjects.csv) | 4 | 每位受试者的视角均值与计数 |
| [cohort.csv](cohort.csv) | 1 | 四人等权结果、计数和一致性指标 |

## 字段与口径

- `subject` 为研究编号。每人有上牙弓 `upper`、中位牙列 `middle`、下牙弓 `lower` 三个 `view`。在视角内按拍法 `mode` 或刷牙状态 `brush` 区分各组。`frame` 为组内序号 1–3。多项实验会复用同一帧。
- `pixels` 为测量面积，`rg_pixels` 为绿通道大于零的有效像素数。`mean_r_dn` 为红通道均值，`mean_rg`、`median_rg` 为有效像素红绿比的均值和中位数。`rfp_pct` 为红区像素数 `red_pixels` 除以测量面积再乘以 100。红区判据为 R > 1.2 × q₀ × G。
- 实验一按固定装置 `fixed` 与手持 `handheld` 分组，q₀ 取每帧自身的红绿比中位数。在同一视角内计算样本标准差和变异系数。均值为零时无法计算变异系数，RFP 变异系数共有 11 个可比视角。ICC(A,1) 使用 12 个“受试者与视角”组合，各有 3 次重复。
- 实验二和三的 `q0` 取该视角三张刷后 QLF 图红绿比中位数的均值。刷前 `pre` 与刷后 `post` 各取三帧中位数，`rfp_drop_pp` 为刷前减刷后，单位为百分点。P004 下牙弓的曝光差异较大，已统一曝光再测量。这个视角约占四人平均下降量的 76%。
- `subject + view + roi` 标识一个局部观察区。86 个区域都由人工在上、下牙弓的第 1 张刷前 QLF 原图手绘。`annotation_method` 中 `source_freehand` 为 86 条手绘记录，`green_structure_affine_candidate` 为 430 条配准传播记录。区域读数按区域原始轮廓逐帧计算。
- 实验三按两张图共同可见的牙面测量。`qlf_supported_pct` 和 `stain_detected_pct` 分别用交集面积除以红区和显色区面积，再乘以 100。`dice` 为两倍交集除以两区面积和，`iou` 为交集除以并集。每个视角取三对图的中位数。

## 许可与署名

本目录的数据采用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/deed.zh-hans)。引用时请注明 [h0peful-ISEF-teeth-project](https://github.com/h0p3-cser/h0peful-ISEF-teeth-project)、终点二红色荧光测量数据 v0.1.0、许可链接和改动情况。
