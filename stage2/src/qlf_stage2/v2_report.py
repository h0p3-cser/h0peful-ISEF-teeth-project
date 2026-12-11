"""Research result table for one V2 session."""

from statistics import median

from .files import write_csv


VIEW_NAMES = {"upper": "上位牙弓", "middle": "中位牙列", "lower": "下位牙弓"}


def number(value, suffix="", digits=2):
    return "—" if value is None else f"{value:.{digits}f}{suffix}"


def write_report(root, method, results):
    repeats = {(row["view"], row["mode"]): row for row in results["experiment_1_by_view"]}
    brushing = {row["view"]: row for row in results["experiment_2_by_view"]}
    disclosure = {row["view"]: row for row in results["experiment_3_by_view"]}
    main = [
        f"# {method['subject']} V2 三项实验结果",
        "",
        f"本次分析 {method['session']} 的三种视角。红区展示阈值为相对红绿比基准增加 {method['threshold_pct']:g}%。",
        "",
        "| 视角 | 固定 RFP 标准差（百分点） | 手持 RFP 标准差（百分点） | 刷前 RFP | 刷后 RFP | 下降量（百分点） | QLF 红区获显色支持 | 显色区被 QLF 检出 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    research_rows = []
    intensities = [
        "",
        "## 实验一 · 平均红通道的帧间波动",
        "",
        "每组使用同一视角下的全部刷前荧光帧。CV 是帧间样本标准差除以该组均值。",
        "",
        "| 视角 | 固定平均 R 的 CV | 手持平均 R 的 CV | 固定 RFP 的 CV | 手持 RFP 的 CV |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    arch = [
        "",
        "## 实验二 · 刷牙前后",
        "",
        "整牙弓使用刷前后全部帧的共同牙面。局部读数取数据包各帧原尺寸观察区，刷前、刷后分别取帧中位数。下降量为刷前减刷后。",
        "",
        "| 视角 | 共同牙面（像素） | 刷前平均 R（DN） | 刷后平均 R（DN） | R 下降量（DN） | 刷前 R/G | 刷后 R/G |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    pairs = [
        "",
        "## 实验三 · 刷前 QLF 与显色白光配对",
        "",
        "未显色 QLF 与显色白光按同视角、同序号配对。显色区取比同视角未显色白光更偏紫红的像素候选。比例和 Dice 用每个视角的帧对中位数。",
        "",
        "| 视角 | 有交集／总帧对 | 共同区域像素之和 | 红区像素之和 | 显色区像素之和 | 交集像素之和 | Dice | 配准轮廓 Dice |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for view, label in VIEW_NAMES.items():
        fixed, hand = repeats[view, "fixed"], repeats[view, "handheld"]
        brush, dye = brushing[view], disclosure[view]
        research_rows.append(dict(
            subject=method["subject"], view=view, fixed_rfp_sd_pp=fixed["rfp_sd"],
            handheld_rfp_sd_pp=hand["rfp_sd"], pre_rfp_pct=brush["pre_rfp_pct"],
            post_rfp_pct=brush["post_rfp_pct"], rfp_drop_pp=brush["drop_rfp_pct"],
            qlf_supported_pct=dye["qlf_supported_pct"], stain_detected_pct=dye["stain_detected_pct"],
        ))
        main.append("| " + " | ".join((label, number(fixed["rfp_sd"]), number(hand["rfp_sd"]),
            number(brush["pre_rfp_pct"], "%"), number(brush["post_rfp_pct"], "%"), number(brush["drop_rfp_pct"]),
            number(dye["qlf_supported_pct"], "%"), number(dye["stain_detected_pct"], "%"))) + " |")
        intensities.append("| " + " | ".join((label, number(fixed["r_dn_cv_pct"], "%"), number(hand["r_dn_cv_pct"], "%"),
            number(fixed["rfp_cv_pct"], "%"), number(hand["rfp_cv_pct"], "%"))) + " |")
        arch.append("| " + " | ".join((label, f'{brush["common_pixels"]:,}', number(brush["pre_mean_r_dn"]),
            number(brush["post_mean_r_dn"]), number(brush["drop_mean_r_dn"]),
            number(brush["pre_mean_rg"], digits=4), number(brush["post_mean_rg"], digits=4))) + " |")
        pairs.append("| " + " | ".join((label, f'{dye["pairs_with_overlap"]}／{dye["pairs"]}',
            *(f'{dye[f"pooled_{key}"]:,}' for key in ("common_pixels", "red_pixels", "stain_pixels", "intersection_pixels")),
            number(dye["dice"], digits=3), number(dye["outline_dice"], digits=3))) + " |")
    for metric, label, units in (("mean_r_dn", "平均 R", " DN"), ("mean_rg", "平均 R/G", "")):
        values = [row[f"drop_{metric}"] for row in results["experiment_2_roi"] if row[f"drop_{metric}"] is not None]
        if values:
            arch.extend(("", f"{len(values)} 个局部观察区中，{label}下降的有 {sum(x > 0 for x in values)} 个，区域下降量中位数为 {number(median(values), units, digits=4)}。"))
    pairs.extend(("", "叠加图的橙色为 QLF 红区，蓝色为显色候选，黄色为重合像素。"))
    if method.get("matched_exposure"):
        arch.extend(("", "固定 QLF 按各视角最低等效曝光换算，用于实验二和实验三。"
                         "[逐帧曝光换算](matched_exposure.csv)"))
    links = [
        "",
        "## 明细",
        "",
        "- [实验一逐帧](experiment_1_frames.csv) · [按视角和拍法](experiment_1_by_view.csv)",
        "- [实验二整牙弓逐帧](experiment_2_frames.csv) · [局部观察区逐区](experiment_2_roi.csv) · [局部观察区逐帧](experiment_2_roi_frames.csv)",
        "- [实验三逐帧对及叠加图索引](experiment_3_pairs.csv) · [三视角汇总](experiment_3_by_view.csv)",
        "- [合并结果 CSV](research_results.csv) · [图像索引](inputs.csv) · [方法和视角级 ICC](method.json)",
        "",
    ]
    write_csv(root / "research_results.csv", research_rows)
    (root / "research_results.md").write_text("\n".join(main + intensities + arch + pairs + links), encoding="utf-8")
