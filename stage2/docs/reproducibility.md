# V2 初版复现

初版使用四个采集包的 244 张原片、交付的牙弓及局部掩膜、108 张补充分割掩膜，以及对应的分组和提示。装置 QLF 各视角使用刷前后三张。计算沿用 20% 红绿比增强阈值，P004 下位用 EXIF 统一曝光。

## 公开版复跑

在 [数据发布页](../../datasets/README.md) 下载终点二 ZIP，解压到 `stage2/data/`，在 `stage2/` 下运行以下命令。

```sh
python -m qlf_stage2 v2-study --study data/stage2-public/study.json --data-root data/stage2-public --out runs/public-replay --verify
```

公开清单核验 1,000 个文件。36 张手持实验图仅保留牙弓内像素，27 张手持辅助图仅保留口内区域。公开版合并了图像分组信息并替换了原始文件名。每个区域在第一帧人工手绘，在其余五帧配准传播。37 张结果表均与原始输入复算一致。

## 原始受控快照复跑

安装软件后，将授权的输入快照完整放在一个目录。研究清单通过相对路径查找这些文件。

```text
data/v2-initial-0.1.0/
├── SHA256SUMS.txt
├── participants/
│   └── P001/ … P004/
│       ├── bundle/
│       ├── arch_masks/
│       ├── arch_prompts.json
│       └── pairings.json     部分原图需要补充分组时提供
└── expected/
    ├── research_results.csv
    └── subjects/
```

```sh
python -m qlf_stage2 v2-study --study studies/v0.1.0-initial.json --data-root data/v2-initial-0.1.0 --out runs/v0.1.0-replay --verify
```

初版清单固定数据快照的 SHA-256。程序逐一核对清单中的 1,037 个文件，复用冻结的掩膜，在新目录重新计算 37 张参考表。逐表先比较文件指纹，字节有差异时比较字段。浮点数的相对和绝对容差均为 `1e-10`，表头顺序、记录顺序、文本及像素计数保持一致。输出目录在计算和核验成功后生成。

基线验收在 Windows x64、Python 3.11.4、NumPy 2.2.6、OpenCV Python 4.12.0.88、Pillow 11.3.0 完成。另在 Windows 上用 Apple 芯片配置对应的 NumPy 2.3.5、OpenCV Python 4.13.0.92 复算并通过字段校验。平台依赖的后续检查由 GitHub Actions 运行。[验证记录](../results/v0.1.0/verification.json)

## 输出

| 文件 | 内容 |
| --- | --- |
| `research_results.md` 和 `research_results.csv` | 上、中、下按受试者逐视角的八列主结果 |
| `subjects.csv` 和 `cohort.csv` | 各人结果、按人等权汇总及 ICC 的实际参与视角数和帧数 |
| `study_run.json` | 代码版本、源码 SHA-256、依赖版本、清单指纹和逐表比对 |
| `subjects/<受试者>/inputs.csv` 和 `input_hashes.json` | 原图、补充分组、原图及各类掩膜指纹 |
| `subjects/<受试者>/experiment_*.csv` | 三项分析的逐帧、逐 ROI、逐视角和逐配对结果 |
| `subjects/<受试者>/experiment_3_maps/` | 共同牙面、红区、显色候选、交集和叠加图 |

## 追加一次采集

将新的受试者目录放到本地数据根目录，按 [研究清单示例](../studies/example.json) 加入 `participants`，为新一轮指定新的 `--out`。例如复制初版清单至 `data/study-extended.json`，保留原有四人条目并增加 P005。

```sh
python -m qlf_stage2 v2-study --study data/study-extended.json --data-root data/v2-initial-0.1.0 --out runs/v2-expanded
```

初版的 `integrity` 可保留以继续核对原始快照。扩展研究生成自己的结果，初版清单和参考表用于冻结版本的 `--verify`。如果新包已有相同字段及掩膜，新增一条清单即可。需要补分割时，在新条目提供 `prompts`，并按 [模型安装](models.md) 准备权重。

合成测试实际先跑四位，再增加一位四帧受试者，检查新增三项数据、输入路径和前四人结果。
