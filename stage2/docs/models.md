# 可选的 SAM 分割与 U-Net

有原图尺寸的牙弓掩膜即可运行 V2。用 SAM 生成手持荧光及两种装置白光的掩膜时，在数据包外准备 `arch_prompts.json`。每个图号对应原图坐标的 `box`、`positive` 和 `negative`。边界框为 `[x0,y0,x1,y1]`，点为 `[x,y]`。前景点覆盖可见牙齿，背景点用于约束牙龈、舌和邻近组织。

## SAM 2.1 tiny

Apple 芯片使用原生 Python 3.11 或 3.12。Windows 和 Linux 可先安装 [PyTorch 官方 CPU 构建](https://pytorch.org/get-started/previous-versions/)，再安装项目扩展。

```sh
python -m pip install ".[sam]"
python -m qlf_stage2 fetch-sam --out models/sam2.1_t.pt
```

下载入口使用 [固定的上游检查点](https://github.com/ultralytics/assets/releases/download/v8.4.0/sam2.1_t.pt)，检查文件大小与 SHA-256。已有同版本权重会直接核验。Intel Mac 可使用已有牙弓掩膜测量三项实验，当前固定的 PyTorch 版本提供 Apple 芯片的 macOS 安装包。[PyTorch 2.9.0 文件](https://pypi.org/project/torch/2.9.0/#files)

单人运行示例。

```sh
python -m qlf_stage2 v2 --bundle data/P005/bundle --prompts data/P005/arch_prompts.json --weights models/sam2.1_t.pt --out runs/P005
```

## U-Net

早期单牙面训练使用 `python -m pip install ".[unet]"`。训练和单牙分析命令见 [早期单牙面流程](legacy.md)。
