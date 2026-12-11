"""Combine whole-view V2 results, weighting each participant equally."""

from statistics import mean

from .files import load, read_csv, write_csv
from .repeatability import icc_a1
from .v2_report import VIEW_NAMES, number


def numeric(row, key):
    return float(row[key]) if row[key] != "" else None


def mean_present(values):
    present = [value for value in values if value is not None]
    return mean(present) if present else None


def smaller_count(repeats, key):
    views = dict.fromkeys(row["view"] for row in repeats)
    values = {(row["view"], row["mode"]): numeric(row, key) for row in repeats}
    pairs = [(values[view, "fixed"], values[view, "handheld"]) for view in views]
    comparable = [(fixed, hand) for fixed, hand in pairs if fixed is not None and hand is not None]
    return sum(fixed < hand for fixed, hand in comparable), len(comparable)


def participant_summary(folder, main):
    method = load(folder / "method.json")
    repeats = read_csv(folder / "experiment_1_by_view.csv")
    rois = read_csv(folder / "experiment_2_roi.csv")
    disclosure = read_csv(folder / "experiment_3_pairs.csv")
    disclosure_by_view = read_csv(folder / "experiment_3_by_view.csv")
    summary = dict(subject=method["subject"], views=len(main), match_exposure=bool(method.get("matched_exposure")))
    for metric, label in (
        ("rfp_sd", "rfp_sd"),
        ("r_dn_cv_pct", "r_cv"),
        ("rfp_cv_pct", "rfp_cv"),
    ):
        lower, trials = smaller_count(repeats, metric)
        summary[f"fixed_smaller_{label}"] = lower
        summary[f"comparable_{label}"] = trials
    for key in ("pre_rfp_pct", "post_rfp_pct", "rfp_drop_pp", "qlf_supported_pct", "stain_detected_pct"):
        summary[key] = mean_present(numeric(row, key) for row in main)
    return dict(
        **summary,
        views_with_rfp_drop=sum(float(row["rfp_drop_pp"]) > 0 for row in main),
        roi_count=len(rois),
        roi_r_down=sum(row["drop_mean_r_dn"] != "" and float(row["drop_mean_r_dn"]) > 0 for row in rois),
        roi_rg_down=sum(row["drop_mean_rg"] != "" and float(row["drop_mean_rg"]) > 0 for row in rois),
        disclosure_pairs=len(disclosure),
        pairs_with_overlap=sum(int(row["intersection_pixels"]) > 0 for row in disclosure),
        mean_view_dice=mean_present(numeric(row, "dice") for row in disclosure_by_view),
    )


def combined_icc(root, subjects, mode):
    targets = []
    for subject in subjects:
        rows = read_csv(root / "subjects" / subject / "experiment_1_frames.csv")
        for view in VIEW_NAMES:
            target = {int(row["frame"]): row for row in rows if row["mode"] == mode and row["view"] == view}
            if target:
                targets.append(target)
    occasions = sorted(set.intersection(*(set(target) for target in targets))) if targets else []
    result = {"targets": len(targets), "occasions": len(occasions)}
    for key in ("rfp_pct", "mean_r_dn"):
        result[key] = icc_a1([[float(target[i][key]) for i in occasions] for target in targets]) if len(occasions) >= 2 else None
    return result


def summarize_study(root, subjects, threshold):
    all_views, subject_results = [], []
    for subject in subjects:
        folder = root / "subjects" / subject
        rows = read_csv(folder / "research_results.csv")
        all_views.extend(rows)
        subject_results.append(participant_summary(folder, rows))
    count_fields = (
        "views", "fixed_smaller_rfp_sd", "fixed_smaller_r_cv", "fixed_smaller_rfp_cv",
        "comparable_rfp_sd", "comparable_r_cv", "comparable_rfp_cv", "views_with_rfp_drop",
        "roi_count", "roi_r_down", "roi_rg_down", "disclosure_pairs", "pairs_with_overlap",
    )
    cohort = dict(subjects=len(subject_results), threshold_pct=threshold)
    for key in count_fields:
        cohort[key] = sum(row[key] for row in subject_results)
    for key in ("pre_rfp_pct", "post_rfp_pct", "rfp_drop_pp",
                "qlf_supported_pct", "stain_detected_pct", "mean_view_dice"):
        cohort[key] = mean_present(row[key] for row in subject_results)
    for mode in ("fixed", "handheld"):
        for key, value in combined_icc(root, subjects, mode).items():
            cohort[f"{mode}_icc_{key}"] = value
    write_csv(root / "research_results.csv", all_views)
    write_csv(root / "subjects.csv", subject_results)
    write_csv(root / "cohort.csv", [cohort])
    write_study_report(root, all_views, subject_results, cohort)
    return cohort


def write_study_report(root, views, subjects, cohort):
    def table_row(*columns):
        return "| " + " | ".join(columns) + " |"

    lines = [
        "# Stage 2 三项实验结果", "",
        f'{cohort["subjects"]} 位受试者，{cohort["views"]} 个视角，红绿比增强阈值 {cohort["threshold_pct"]:g}%。',
        "",
        "| 受试者／视角 | 固定 RFP 标准差（百分点） | 手持 RFP 标准差（百分点） | 刷前 RFP | 刷后 RFP | 下降（百分点） | QLF 红区获显色支持 | 显色区被 QLF 检出 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in views:
        lines.append(table_row(
            row["subject"] + "／" + VIEW_NAMES[row["view"]], number(numeric(row, "fixed_rfp_sd_pp")),
            number(numeric(row, "handheld_rfp_sd_pp")), number(numeric(row, "pre_rfp_pct"), "%"),
            number(numeric(row, "post_rfp_pct"), "%"), number(numeric(row, "rfp_drop_pp")),
            number(numeric(row, "qlf_supported_pct"), "%"), number(numeric(row, "stain_detected_pct"), "%"),
        ))
    lines.extend((
        "", "## 逐人与合计", "",
        "RFP 和显色比例先在同一受试者内按视角汇总，再按人等权汇总。正的下降量表示刷后 RFP 降低。",
        "",
        "| 范围 | 固定 RFP 标准差较小 | 固定平均 R 的 CV 较小 | 刷前 RFP | 刷后 RFP | R 下降 ROI | R/G 下降 ROI | 显色交集配对 | 平均 Dice |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ))
    for row in [*subjects, cohort]:
        name = row.get("subject", "合计")
        if "subject" in row:
            name = f'[{name}](subjects/{name}/research_results.md)'
        lines.append(table_row(
            name, f'{row["fixed_smaller_rfp_sd"]}/{row["comparable_rfp_sd"]}',
            f'{row["fixed_smaller_r_cv"]}/{row["comparable_r_cv"]}',
            number(row["pre_rfp_pct"], "%"), number(row["post_rfp_pct"], "%"),
            f'{row["roi_r_down"]}/{row["roi_count"]}', f'{row["roi_rg_down"]}/{row["roi_count"]}',
            f'{row["pairs_with_overlap"]}/{row["disclosure_pairs"]}', number(row["mean_view_dice"], digits=3),
        ))
    lines.extend(("", "[逐视角主表](research_results.csv) · [逐人汇总](subjects.csv) · "
                  "[等权汇总与 ICC](cohort.csv) · [输入与运行记录](study_run.json)", ""))
    (root / "research_results.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
