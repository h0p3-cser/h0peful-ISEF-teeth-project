# 来源与许可

Stage 2 源码按本仓库 Stage 3 的方式采用 [AGPL-3.0-only](LICENSE)。[公开数据集](../datasets/README.md)提供去标识化影像、掩膜、标注和数值表。项目有权许可的研究数据采用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)。原始采集文件、未遮挡的手持照片和私人元数据保留在项目受控目录。

单牙 SAM 提示与掩膜清理参考本项目提供的「口内牙齿分割项目」。V2 使用交付的牙弓及局部区域掩膜，另对手持与白光补充分割。检查点从上游获取并校验指纹。[模型说明](docs/models.md)

第三方程序与模型按各自来源条款使用。

- [NumPy](https://numpy.org/doc/stable/license.html)
- [OpenCV Python](https://github.com/opencv/opencv-python) · [OpenCV](https://opencv.org/license/)
- [Pillow](https://github.com/python-pillow/Pillow/blob/main/LICENSE)
- [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) · [torchvision](https://github.com/pytorch/vision/blob/main/LICENSE)
- [Ultralytics](https://www.ultralytics.com/license) · [Meta SAM 2](https://github.com/facebookresearch/sam2)
