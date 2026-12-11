# 早期单牙面流程

本页记录 V2 之前的单牙面入口及方法。V2 四人初版使用 [V2 复现流程](reproducibility.md)。

## 从照片开始

在已有项目依赖的电脑上，进入本目录即可运行 `python run_stage2.py --help`。也可以用 Python 3.11 或 3.12 安装成独立包。将原图与标注分目录保存，下列命令使用示例数据路径。

```powershell
python -m pip install -e .
python -m qlf_stage2 --help
python -m qlf_stage2 index --images data/raw --out runs/index.csv
```

例如 `P001_D1_刷前未显色_中位_11唇面_手持_定位01_QLF_帧02.jpg`。两张 QLF 共用 `定位01`，帧号分别为 `01` 和 `02`。支持 JPEG、PNG 和 TIFF 三通道彩色原图，也可读取省略上中下部位的旧文件名。清单每张照片一行，路径可相对于 CSV 或使用绝对路径。白光图用于核对牙位和构图。

## 用已有的 SAM 2.1 分割单颗牙

在本目录运行以下命令。权重来自所提供的“口内牙齿分割项目”，本地文件为 `models/sam2.1_t.pt`。独立安装时启用 `sam` 可选依赖，权重也可以用 `--weights` 指定。

```powershell
python -m pip install -e ".[sam]"
python run_stage2.py segment --manifest data/index.csv --weights models/sam2.1_t.pt --out runs/teeth
```

每行需有牙号、牙面和本张照片的 `target_box`，坐标使用原始像素。允许 `split` 留空。程序对每张白光、未显色 QLF 和显色图分别运行模型。它在牙位框周围保留邻牙和软组织作为上下文，以框中心为前景点、框外为背景点，再按原项目的方法保留包含前景点的连通区域、填充外轮廓并检查面积和位置。原项目的 12 点模板对应一张正面参考照片，这里使用清单中实际选定的牙位。输出覆盖该视角下可见的单颗牙冠，咬合面与颊侧面的分界仍需结合原片判断。

| 分割输出 | 如何使用 |
| --- | --- |
| `review.html`、`previews/` | 每帧并排显示原图局部和轮廓叠加图，方便发现邻牙混入、分割到牙龈或明显漏圈。预览按 EXIF 正向显示。 |
| `masks/` | 每张成功照片对应一张与解码原图同尺寸、同坐标的二值 PNG。原始 16 位图仅在送入分割模型时映射到 8 位，荧光读数继续来自原图。 |
| `manifest.csv` | 后续计算使用这份清单。`sam_tooth_mask` 指向自动掩膜，`tooth_mask` 继续保存原有的独立轮廓。保留原始采集字段、逐帧质控和待填项目，路径相对于这份新清单。 |
| `segmentation.csv`、`method.json` | 逐图记录候选状态、失败原因、面积与框内比例，记录权重 SHA-256、推理库版本和补充提示数量。几何检查通过的状态为 `candidate`。 |

发现轮廓并入邻牙时，可在那张图的邻牙上指定少量背景点，再输出到新目录。将 `--background-points data/background_points.json` 加到 `segment` 命令。JSON 按图号给出原图像素坐标，例如 `{"P001_D1_刷前未显色_中位_固定_定位01_QLF_帧01": [[865, 714]]}`。实际坐标按本张图选取。模型必须排除这些点才能登记候选掩膜，结果目录保留用到的提示。分割命令只处理牙冠轮廓，红区阈值在后续测量步骤确定。

## 填写牙位、质控与掩膜

| 列 | 填写方法 |
| --- | --- |
| `view`、`tooth_surface` | `view` 记录上、中、下（`upper/middle/lower`），`tooth_surface` 记录实际牙号、牙面，例如 `11唇面`。只按部位命名的原图先建表，再补全牙号、牙面。旧清单可省略 `view`。 |
| `split` | 按人填。开发用 `dev`，独立验证用 `validation`，应用已锁定方法的新受试者用 `study`。同一人的所有牙面和帧使用同一值。 |
| `qc`、`reason` | 建表时标为 `pending`。核对图像后填 `pass` 或 `exclude`，排除或补拍原因记入 `reason`。 |
| `capture_order` | 每个牙面、访次、刷牙状态、显色状态、拍法和成像类别内的拍摄先后。程序先按定位号和帧号排序。有补拍或顺序调整时，按实拍顺序修正。第二天显色图共用一套顺序编号。 |
| `target_box` | 单牙特写可留空。多牙同框时，根据白光和牙号填写 QLF 原图中的目标框 `x0,y0,x1,y1`，右、下边界不包含在内。训练和推理都以该框定位目标牙。 |
| `calibration_id` | 每张未显色 QLF 填写拍摄时适用的相机配置名，例如 `camera1`。按设备、曝光及颜色设置选择经过核对的配置。 |
| `tooth_mask` | 使用已有分割程序时，可将与原图对齐、经核对的单牙面二值掩膜填入本列。使用 Stage 2 的 U-Net 时，由模型在目标框内分割牙面。训练和独立评分的人工轮廓按对应任务填写。 |
| `sam_tooth_mask`、`sam_method` | `segment` 输出的候选轮廓和方法标识，独立于训练和红区评分所用的人工轮廓。 |
| `clean_mask` | 采用刷后自动基准（`post_brush_fixed`）时留空。沿用洁净小区基准（`clean_roi`）时，每人每牙面每访次指定一张未显色 QLF 并提供洁净区域掩膜。 |
| `exclude_mask` | 标出遮挡、局部反光等需剔除的位置。通过质控且没有此类区域时可留空。程序另按配置剔除饱和像素和 QLF 绿通道低信号。 |
| `red_label` | 在未显色 QLF 上独立勾画可见红光，并填写同帧的人工牙面。开发图用于标定阈值，留出图用于计算红区 Dice 和 RFP 绝对误差。已判读的全阴性用全零掩膜，尚未标注则留空。 |
| `stain_mask` | 第二天显色图上的独立染色区。按拍摄顺序选择第一张通过质控的显色图，再读取其标注。该图缺标注时，配对表保留图号和原因。 |
| `roi_mask` | 可选。同一牙面选定一张第一天固定刷前 QLF，标出要追踪的区域。程序将第一张合格固定刷后 QLF 对齐，比较共同区域的平均增强量及校准红通道。 |

掩膜使用与解码原图同宽高的单通道二值 PNG，0 为背景，1 或 255 为前景。坐标按原始像素顺序记录，标注时统一照片方向。清单的 `visit` 取 `D1/D2`，`brush` 取 `pre/post`，`disclosure` 取 `plain/disclosed`，`mode` 取 `fixed/handheld`。普通显色白光图记为 `RGB`，专用显色荧光图可记为 `DYE`。

## 训练、标定和分析

```powershell
python -m qlf_stage2 train --manifest runs/index.csv --out runs/tooth.pt
python -m qlf_stage2 init-settings --out runs/settings.json
```

在 `settings.json` 登记相机标定和方法版本，按开发数据选定质控范围、最低有效像素数、定位最低合格帧数、轮廓配准条件和候选红区阈值。示例数值用于试跑。相机值按满量程换算至 0–255，`clip_at` 作用于原始通道。依 `transfer` 保留记录值或将 sRGB 线性化，再分别应用红、绿通道增益和偏置。校准绿通道需大于 `min_green`。只有转换到同一已知颜色尺度的配置才能共用 `scale`。示例中的单位增益和零偏置适用于已经确认尺度一致的输入。

### 先计算每个牙面的刷后相对基准

新生成的设置使用 `"reference_mode": "post_brush_fixed"`。程序在同一受试者、牙面和访次内，按拍摄顺序选同一定位、同一校准尺度下最先凑齐的两张合格刷后固定未显色 QLF。每张图在目标牙面分割内排除饱和、低绿信号和排除掩膜标出的像素，然后分别算像素红绿比 `R/G` 的中位数。两张图的中位数等权平均得到 `q₀`，当天同牙面、同尺度的固定和手持图共用。两个文件须对应不同帧号，字节相同的副本只计一次。两帧不足时，`q₀` 留空并记录原因。第二天有独立的访次记录，第一天的基准只用于第一天。

此时 `E = 100 × ((R/G)/q₀ − 1)` 表示相对刷后该牙面典型信号的增强量。刷后仍高于基准的局部可以继续呈现正增强。牙面定位框用于寻找目标牙，有效牙面来自分割。应核对两帧是否覆盖同一牙面，尤其是被舌、邻牙或反光遮挡的位置。

```powershell
python -m qlf_stage2 references --manifest runs/index.csv --settings runs/settings.json --out runs/references.csv
```

这条命令可在选红区阈值、划分开发和验证受试者之前运行。要统一使用 SAM 牙面，用 `--manifest runs/teeth/manifest.csv --sam-teeth`。省略牙面选项时，优先使用已有 `tooth_mask`，该字段为空时采用本行的 SAM 结果。使用 Stage 2 的 U-Net 时追加 `--model runs/tooth.pt`。参考表记录两个图号、两张图的中位数、有效像素总数、校准尺度和 `q₀`。已有设置或已锁定文件省略 `reference_mode` 时，程序沿用原来的洁净小区标定。改变基准后须在新尺度上重新选阈值。

### 标定红区阈值并分析

```powershell
python -m qlf_stage2 calibrate --manifest runs/index.csv --settings runs/settings.json --model runs/tooth.pt --out runs/locked.json
python -m qlf_stage2 analyze --manifest runs/index.csv --lock runs/locked.json --model runs/tooth.pt --out runs/result
```

现有 `calibrate` 命令按人工红区的 Dice 选择阈值。每个候选阈值按受试者分别累积人工和预测红区的交集与面积，再对各人的 Dice 等权取均值。开发时某人两侧全空按完全匹配计分。选择最高分，平分取较小阈值。锁定文件保存阈值、基准算法、参数、模型指纹、开发受试者和参与标定的图号。后续用同一锁定文件和权重分析新受试者即可。

先用人工牙面核对计算时，`calibrate` 把 `--model ...` 换成 `--manual-teeth`，`analyze` 省略 `--model`。改用 U-Net 后，重新标定并保存对应的锁定文件。各命令写入新的输出路径。

使用 SAM 候选掩膜做上述标定时，`calibrate` 选择 `--sam-teeth` 并传分割输出清单，`analyze` 从锁定文件读取 SAM 方法标识。人工红区的 Dice 评分继续读取独立牙面轮廓。

### 按刷前后红区面积变化选候选阈值

单定位数据可以用 `area-sweep`。开发受试者设为 `dev`，在分析清单记录逐图质控。设置使用 `post_brush_fixed`，将 `threshold_candidates_pct` 设为等距正阈值，例如从 5 到 100、步长 5。`area_sweep_example_pct` 可指定预先展示的一档，例如 20。可用 `area_sweep_noise_exclusions` 按图号记录已知无法确认原位连拍的帧及原因，这些帧所在的帧对仍可贡献刷前或刷后读数。

```powershell
python run_stage2.py area-sweep --manifest runs/analysis_index.csv --settings runs/settings.json --sam-teeth --out runs/sweep
python run_stage2.py analyze --manifest runs/analysis_index.csv --lock runs/sweep/analysis_method.json --out runs/result
```

程序取每个牙面最先通过质控的固定刷前、刷后各两张不同实拍，以第一张刷前图为坐标系，按牙冠轮廓配准四帧。在共同有效区域内对每帧计算满足 `E > T` 的面积占比，分别取两张刷前和两张刷后的中位数。每个牙面的变化量为刷前减刷后，帧间波动取可用的刷前、刷后两对帧内绝对差的中位数。每位受试者先对牙面变化取均值，对牙面波动取中位数，再按人等权汇总。

候选区间要求至少两人有配准数据、至少三档相邻阈值、各档均有过半人数下降且总体下降大于帧间波动。区间内最大与最小下降幅度之差须小于或等于该区间波动的中位数。取档数最多的区间，平局取较低区间，候选阈值为区间中间一档（偶数档取较低一档）。`selection.json` 保留选择结果。没有区间通过时，候选阈值留空，`analysis_method.json` 的 `threshold_role` 为 `descriptive_example_only`，便于在指定展示档运行逐牙面描述。

`sweep/site_curves.csv`、`subject_curves.csv`、`cohort_curve.csv` 和 `registration.csv` 对应四帧共同区域的逐牙面、逐人、总体曲线和配准记录。`leave_one_subject_out.csv` 给出逐人留出后还能否选出候选阈值。后续 `analyze` 的 `frames.csv` 与 `surfaces.csv` 按每张图自身的有效牙面计数，可用来核对视角和纳入牙面改变后的读数。

## 运行后看哪些结果

| 文件 | 用途 |
| --- | --- |
| `surfaces.csv` | 主表，每人每牙面一行。报告刷前固定、手持 RFP 及配对读数差（手持减固定），固定组刷前后 RFP 及下降量（刷前减刷后），显色重合比例和 Dice。单定位时重新定位标准差留空，`repeatability_status` 记为 `insufficient_positions`。既有多定位数据仍可分别计算各拍法的样本标准差，两边各有至少两个有效定位时可比较它们的差值。 |
| `frames.csv`、`frames/` | 逐图的参考图号、q₀、有效像素数、红区像素数、RFP、全有效牙面的平均有符号 E 和校准后的 R、G。PNG 保存轮廓、有效牙面和严格满足 `E > T` 的红区。每帧的 `maps.npz` 包含 `enhancement`、`red`、`green` 三张原尺寸浮点图，无效像素为 NaN。合格且无红区时 RFP 为 0，无法测量时留空并给出原因。 |
| `positions.csv` | 每轮每个独立定位一行，列出白光与 QLF 帧数及图号。两张合格 QLF 的 RFP 中位数是定位读数，`frame_pair_abs_diff_pp` 是这两张原位图的绝对差（百分点）。示例配置要求至少两张合格 QLF，一张缺失或质控失败时保留原因和帧数，定位读数留空。 |
| `spatial_pairs.csv`、`pairs/` | 同一牙面各取第二天拍摄顺序第一张合格图，按牙面轮廓估计平移、旋转和等比例缩放，记录变换、轮廓 Dice 和共同有效面积。在共同区域计算交集÷QLF 红区、交集÷染色区和红区 Dice。比例分母为零则留空。叠加图橙红色代表仅 QLF，蓝色代表仅显色，黄色代表交集。可选刷牙 ROI 在刷前坐标系以最近邻对应共同有效像素。 |
| `validation.csv` | 留出人员有人工红光标注的逐图 Dice 和 RFP 绝对误差（百分点）。人工面积以独立人工牙面为分母，预测漏圈的区域仍计入误差。双侧无红区时 Dice 留空。 |
| `subjects.csv`、`cohort.csv` | 各指标先在每人内对有效牙面取均值，再按人等权汇总。按开发、验证、应用组分别列出有效人数、牙面数及 95% 区间。区间按人有放回重抽 2,000 次，只有一人时留空。 |
| `index.csv`、`references.csv`、`locked_method.json`、`summary.json` | 用于追溯原图和标注、参考牙面及基准值、分析参数和有效记录数。 |

用合成图复核本机实现可运行 `python -m unittest discover -s tests -p test_stage2.py -v`。

## 单独运行 7.1 原位重复测量

使用带单牙掩膜的完整归档清单。每人三个部位，固定和手持各有两张白光和两张 QLF，每人 24 张。白光用作牙位参照，每张 QLF 用自己的完整分割牙面作为分母，包含高亮像素。以 20% 为展示阈值时，红区为红绿比超过本图牙面中位数 1.20 倍的像素，平均强度为整块牙面红通道记录值的均值（0–255 DN）。

```text
python run_stage2.py repeatability --manifest "data/采集整理_20261207/单牙分割/manifest.csv" --threshold 20 --out repeatability_run
```

`frames.csv` 收录全部白光与 QLF 的编号、牙面像素数和平均 R，另含 QLF 的红区像素数和 RFP。`pairs.csv` 将同人、同部位、同拍法两张白光和两张 QLF 放在同一行，列出两次荧光读数、绝对差和样本 CV。`summary.csv` 给出两种拍法各自的帧差与 CV 中位数、单次测量绝对一致性 ICC(A,1)。`summary_by_scope.csv` 分别汇总方案指定的恒前牙（FDI 各象限第 1–3 牙）和所有采集部位。同牙面的相对波动按 CV 比较。内容相同的归档帧照常进入计算。两帧均为零时，绝对差为零，CV 无定义。

`masks/` 保存 QLF 红区。`r_threshold_pairs.csv` 和 `r_threshold_icc.csv` 可按任意整数 R 阈值（0–255 DN）查看仅由红通道定义的亮区面积与重复性。早期带质控的试算可用其原清单和配置，加 `--screened --settings settings.json` 显式复算。

### 用原片快门和 ISO 统一曝光后复算 7.1

```text
python run_stage2.py normalize-exposure --manifest "data/采集整理_20261207/单牙分割/manifest.csv" --out exposure_run
python run_stage2.py repeatability --manifest exposure_run/manifest.csv --threshold 20 --out exposure_run/analysis
```

固定和手持共用同一规则。将快门时间乘以 ISO/100，分别在 QLF 和白光中取最小值为基准。按原片的 sRGB 或 Display P3 传递曲线把像素转到线性尺度，三通道同乘「基准 ÷ 本图等效曝光」，再转回显示尺度。无颜色配置的 JPEG 按 sRGB 解释。输出的 16 位 PNG 保留原图坐标、牙面掩膜和显示方向。原片像素已经达到 255 的部分只能换算亮度，丢失的强度差异无法重建。[sRGB 与 Display P3 传递曲线](https://www.w3.org/TR/css-color-4/#predefined-display-p3)

`images/` 是曝光校正照片，`exposure.csv` 逐图记录快门、ISO、校正倍数及原牙面达到 255 的像素数。`manifest.csv` 将校正照片、原片、哈希和原有掩膜对应起来。用它运行上面的 `repeatability` 即可复算实际保存的图像。结果强度为曝光校正后的红通道均值（0–255 尺度）。
