# QLF Stage 2 · 牙面红色荧光测量

**v0.1.0** 冻结 P001–P004 的初版试算。V2 流程用原图与牙弓掩膜比较固定和手持的帧间波动、刷牙前后的荧光变化，以及 QLF 红区和菌斑显色候选的空间重合。[四人初版结果](results/v0.1.0/README.md)

## 安装和试跑

使用 64 位 Python 3.11 或 3.12。macOS 基础测量支持 macOS 13 及以上的 Apple 芯片与 Intel 芯片。已有掩膜与合成演示可用 CPU 运行。

从主仓库克隆时先进入 `stage2/`，在该目录建立虚拟环境。Windows 使用 `py -3.11 -m venv .venv`，然后在 PowerShell 运行 `./.venv/Scripts/Activate.ps1`。macOS 或 Linux 使用 `python3.11 -m venv .venv`，再运行 `source .venv/bin/activate`。

```sh
python -m pip install .
python -m qlf_stage2 --version
python -m qlf_stage2 demo-v2 --out runs/demo-v2
```

演示生成两位合成受试者，结果在 `runs/demo-v2/results/research_results.md`。需要自行分割或训练时，按 [SAM 与 U-Net 安装说明](docs/models.md) 加装依赖。

## 复跑四人初版

将[公开数据包](https://github.com/h0p3-cser/h0peful-ISEF-teeth-project/releases/download/datasets-v1.0.0/stage2-plaque-qlf-v1.0.zip)解压到 `stage2/data/`。在 `stage2/` 下运行下列命令。公开版包含 244 张去标识化口腔图像、180 张牙弓掩膜和 86 个人工标注观察区的 516 张逐帧掩膜。[逐帧数据与统计复算](../datasets/stage2/) · [数据许可与下载校验](../datasets/README.md)

```sh
python -m qlf_stage2 v2-study --study data/stage2-public/study.json --data-root data/stage2-public --out runs/v0.1.0-replay --verify
```

`--verify` 核验输入快照并主动与 37 张参考 CSV 比对。输出目录包含合并主表、逐人汇总、逐帧读数、空间叠加图和运行记录。[复现手册](docs/reproducibility.md)

## 添加受试者

按 [V2 数据规范](docs/v2-data.md) 整理新采集包，在研究清单的 `participants` 加一条，指定新输出目录运行同一个命令。用 [研究清单示例](studies/example.json) 新建研究，或复制初版清单以扩展四人。单人也可使用 `python -m qlf_stage2 v2 --help`。

## 项目目录

| 路径 | 内容 |
| --- | --- |
| `src/qlf_stage2/` | V2 三项分析、批量汇总、分割与命令行 |
| `studies/` | 固定的初版清单和新增样例 |
| [`results/v0.1.0/`](results/v0.1.0/) | 四人逐视角主表、逐人及等权汇总、复现验证记录 |
| `docs/` | [数据格式](docs/v2-data.md)、[分析方法](docs/v2-methods.md)、[复现](docs/reproducibility.md)和[早期单牙面流程](docs/legacy.md) |
| `tests/`、`.github/` | 单元测试、合成追加测试、GitHub Actions 和协作模板 |
| `data/`、`runs/` | 本地研究数据和生成结果，由 Git 忽略 |

贡献与测试见 [CONTRIBUTING.md](CONTRIBUTING.md)。版本变更见 [CHANGELOG.md](CHANGELOG.md)。项目来源与许可状态见 [NOTICE.md](NOTICE.md)。
