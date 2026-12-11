# 贡献

使用 Python 3.11 或 3.12，在虚拟环境安装项目。请将每个改动聚焦于具体问题，并附随改动范围的验证结果。

```sh
python -m pip install -e .
python -X utf8 -m unittest discover -s tests -v
python -m qlf_stage2 demo-v2 --out runs/contributor-demo
```

调整算法时，补充能区分旧行为与新行为的合成输入，说明实际分母、聚合层级与阈值来源。初版快照用于复算，后续研究结果使用新的研究清单和输出目录。

交流请遵守 [协作准则](CODE_OF_CONDUCT.md)。报告问题可用合成样例与数值摘要。原片、实际掩膜和带私人路径的采集记录保存在本地数据目录。
