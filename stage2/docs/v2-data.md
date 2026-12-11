# V2 输入格式与配对

每位受试者使用独立的采集包。原图、掩膜和坐标使用解码原图的像素网格。

```text
P005/
├── bundle/
│   ├── raw/
│   ├── masks/final/
│   ├── metadata/
│   │   ├── images.json
│   │   ├── mask_records.json
│   │   └── registration_candidates.json
│   └── annotations/
│       ├── project.json
│       └── roi_masks/<image_id>/<roi_id>.png
├── arch_masks/<image_id>.png
├── arch_prompts.json
└── pairings.json
```

## 图像索引

`images.json` 为数组。每条记录含 `image_id`、`subject`、`session`、`path`、`camera`、`brush`、`modality`、`view` 和 `frame`。同一包为一个受试者与采集批次。可附 `sha256`，有值时程序与原片核对。图号在包内唯一，`path` 以包为起点。

| 分组 | `camera` | `brush` | `modality` |
| --- | --- | --- | --- |
| 固定刷前 QLF | `device` | `pre` | `QLF` |
| 固定刷后 QLF | `device` | `post` | `QLF` |
| 刷前手持荧光 | `handheld` | `pre` | `fluorescence_reference` |
| 装置刷前白光 | `device` | `pre` | `RGB` |
| 装置显色白光 | `device` | `pre` | `disclosing_RGB` |

上、中、下分别记为 `upper`、`middle`、`lower`。每个视角和条件至少有两个不同帧号，支持三帧和更多帧。每种拍法的刷前三个视角使用统一的帧编号。实验三的刷前 QLF、装置刷前白光、显色白光在同视角下使用相同的帧号。辅助照片可在索引中保留。

如原索引标为 `unassigned`，可以在独立的 `pairings.json` 按图号补齐。该文件的 `session` 可给原索引补记当前批次。

```json
{
  "session": "P005_V2",
  "images": {
    "P005_reference_001": {
      "view": "middle",
      "frame": 1,
      "modality": "fluorescence_reference"
    }
  }
}
```

## 牙弓和局部观察区

- `mask_records.json` 每条用 `image_id` 与 `mask_path` 指向固定装置 QLF 的牙弓掩膜。
- `registration_candidates.json` 按目标图号索引。每条登记 `source`、`target` 和 `matrix_source_to_target`，以本视角第一张刷前 QLF 为源。矩阵使用原图坐标。
- `project.json` 的 `groups` 登记组 `id` 与 `view`，`rois` 登记观察区 `id`、所属 `group` 和各帧的 `method`、`confirmed`。原始确认状态随读数输出。可用空的 `rois` 数组表示只做整体测量。
- 局部和牙弓掩膜都是原图尺寸的二值 PNG。固定 QLF 直接用交付的牙弓掩膜。手持荧光、装置刷前白光与显色白光可提供 `arch_masks/<image_id>.png`，或用 [SAM 提示文件](models.md) 生成。

每位受试者的清单条目填写 `id` 和 `bundle`，再填写 `arch_masks` 或 `prompts`。这些路径均相对于 `--data-root`。启用 `match_exposure` 时，装置 QLF 原片须带快门和 ISO。
