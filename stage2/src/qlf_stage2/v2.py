"""Run repeatability, brushing and disclosure for an indexed V2 image bundle."""

from dataclasses import dataclass, replace
from pathlib import Path
import shutil
from statistics import mean, median, stdev

import cv2
import numpy as np

from .data import new_output, read_bgr, read_mask, relative_path, write_mask
from .exposure import exposure_lut, read_capture
from .files import dump, load, sha, write_csv
from .repeatability import icc_a1
from .spatial import homogeneous, warp
from .v2_disclosure import disclosure_pair, red_area
from .v2_masks import generate_arch_masks
from .v2_report import write_report


VIEWS = ("upper", "middle", "lower")


@dataclass
class Frame:
    image_id: str
    view: str
    frame: int
    bgr: np.ndarray
    mask: np.ndarray


def group(images, camera, brush, modality, view):
    selected = sorted(
        (row for row in images if (row["camera"], row["brush"], row["modality"], row["view"])
         == (camera, brush, modality, view)),
        key=lambda row: row["frame"],
    )
    if len(selected) < 2 or len({row["frame"] for row in selected}) != len(selected):
        raise ValueError(f"{view}/{camera}/{brush}/{modality} 需至少两张帧号不同的图")
    return selected


def read_frames(bundle, rows, masks):
    frames = []
    for row in rows:
        bgr = read_bgr(bundle / row["path"])
        mask = read_mask(masks[row["image_id"]], bgr.shape[:2])
        if not mask.any():
            raise ValueError(f"牙弓掩膜为空：{row['image_id']}")
        frames.append(Frame(row["image_id"], row["view"], row["frame"], bgr, mask))
    return frames


def match_qlf_exposure(bundle, records, pre, post):
    frames = [*pre, *post]
    captures = {f.image_id: read_capture(bundle / records[f.image_id]["path"]) for f in frames}
    target = min(capture.iso100_s for capture in captures.values())
    corrected, log = [], []
    for frame in frames:
        capture = captures[frame.image_id]
        factor = target / capture.iso100_s
        log.append(dict(
            view=frame.view, image_id=frame.image_id, shutter_s=capture.shutter_s, iso=capture.iso,
            iso100_s=capture.iso100_s, matched_iso100_s=target, linear_factor=factor,
        ))
        if factor != 1:
            if frame.bgr.dtype != np.uint8:
                raise ValueError(f"曝光换算需要 8 位原始 JPEG：{frame.image_id}")
            values = exposure_lut(factor)[frame.bgr].astype(np.float32) / np.float32(257)
            frame = replace(frame, bgr=values)
        corrected.append(frame)
    return corrected[:len(pre)], corrected[len(pre):], log


def signal_stats(pixels):
    g = pixels[:, 1].astype(np.float64)
    r = pixels[:, 2].astype(np.float64)
    positive = g > 0
    ratio = r[positive] / g[positive]
    return dict(
        pixels=len(pixels),
        rg_pixels=int(positive.sum()),
        mean_r_dn=float(r.mean()),
        mean_rg=float(ratio.mean()) if len(ratio) else None,
        median_rg=float(np.median(ratio)) if len(ratio) else None,
    )


def rfp_stats(bgr, mask, q0, threshold):
    if q0 is None or q0 <= 0:
        raise ValueError("计算相对红区面积需要正的红绿比基准")
    red = mask & red_area(bgr, q0, threshold)
    return red, dict(red_pixels=int(red.sum()), rfp_pct=100 * int(red.sum()) / int(mask.sum()))


def repeat_view(frames, mode, threshold, dest):
    rows = []
    for frame in frames:
        stats = signal_stats(frame.bgr[frame.mask])
        red, area = rfp_stats(frame.bgr, frame.mask, stats["median_rg"], threshold)
        path = f"experiment_1_red/{frame.image_id}.png"
        write_mask(dest / path, red)
        rows.append(dict(
            view=frame.view, mode=mode, frame=frame.frame, image_id=frame.image_id,
            threshold_pct=threshold, red_mask=path, **stats, **area,
        ))
    summary = dict(view=frames[0].view, mode=mode, frames=len(frames))
    for column, key in (("rfp_pct", "rfp"), ("mean_r_dn", "r_dn")):
        values = [row[column] for row in rows]
        average, sd = mean(values), stdev(values)
        summary.update({f"{key}_mean": average, f"{key}_sd": sd, f"{key}_cv_pct": 100*sd/average if average else None})
    return rows, summary


def brushing_view(pre, post, registration, threshold, dest):
    anchor = pre[0]
    common = anchor.mask.copy()
    aligned = []
    for frame in [*pre, *post]:
        if frame.image_id == anchor.image_id:
            aligned.append(frame.bgr)
            continue
        link = registration[frame.image_id]
        if link["source"] != anchor.image_id or link["target"] != frame.image_id:
            raise ValueError(f"装置 QLF 配准索引错配：{frame.image_id}")
        inverse = np.linalg.inv(homogeneous(link["matrix_source_to_target"]))
        common &= warp(frame.mask.astype(np.uint8), inverse, common.shape) > 0
        aligned.append(warp(frame.bgr, inverse, common.shape))
    if not common.any():
        raise ValueError(f"{anchor.view} 的刷前后帧无共同牙面")
    stats = [signal_stats(bgr[common]) for bgr in aligned]
    q0 = mean(row["median_rg"] for row in stats[len(pre):])
    folder = dest / "experiment_2_maps" / anchor.view
    folder.mkdir(parents=True)
    write_mask(folder / "common.png", common)
    rows = []
    for phase, frames, indices in (
        ("pre", pre, range(len(pre))),
        ("post", post, range(len(pre), len(aligned))),
    ):
        for frame, i in zip(frames, indices):
            red, area = rfp_stats(aligned[i], common, q0, threshold)
            path = folder / f"{frame.image_id}_red.png"
            write_mask(path, red)
            rows.append(dict(
                view=frame.view, brush=phase, frame=frame.frame, image_id=frame.image_id,
                anchor_image=anchor.image_id, q0=q0, threshold_pct=threshold,
                common_mask=f"experiment_2_maps/{anchor.view}/common.png",
                red_mask=path.relative_to(dest).as_posix(), **stats[i], **area,
            ))
    summary = dict(view=anchor.view, common_pixels=int(common.sum()), q0=q0)
    return rows, paired_changes(summary, rows, ("mean_r_dn", "mean_rg", "rfp_pct"))


def paired_changes(summary, rows, metrics):
    groups = {phase: [row for row in rows if row["brush"] == phase] for phase in ("pre", "post")}
    for phase, items in groups.items():
        summary[f"{phase}_frames"] = len(items)
    for metric in metrics:
        values = [[row[metric] for row in groups[phase] if row[metric] is not None] for phase in ("pre", "post")]
        first, last = (median(items) if items else None for items in values)
        change = first - last if first is not None and last is not None else None
        summary.update({f"pre_{metric}": first, f"post_{metric}": last, f"drop_{metric}": change})
    return summary


def local_rois(bundle, annotations, frames):
    rows, summaries = [], []
    views = {group["id"]: group["view"] for group in annotations["groups"]}
    view = frames[0][1].view
    for roi in annotations["rois"]:
        if views[roi["group"]] != view:
            continue
        roi_id = roi["id"]
        track = []
        for phase, frame in frames:
            candidate = roi["frames"][frame.image_id]
            path = f"annotations/roi_masks/{frame.image_id}/{roi_id}.png"
            mask = read_mask(bundle / path, frame.bgr.shape[:2])
            if not mask.any():
                raise ValueError(f"观察区无像素：{frame.image_id}/{roi_id}")
            track.append(dict(
                view=frame.view, roi=roi_id, brush=phase, frame=frame.frame, image_id=frame.image_id,
                roi_mask=path, annotation_method=candidate["method"], confirmed=candidate["confirmed"],
                **signal_stats(frame.bgr[mask]),
            ))
        rows.extend(track)
        summaries.append(paired_changes(dict(
            view=view, roi=roi_id, confirmed_frames=sum(row["confirmed"] for row in track),
        ), track, ("mean_r_dn", "mean_rg")))
    return rows, summaries


def disclosure_view(pre, stained, controls, q0, threshold, dest):
    frame_numbers = [[row.frame for row in frames] for frames in (pre, stained, controls)]
    if any(numbers != frame_numbers[0] for numbers in frame_numbers[1:]):
        raise ValueError(f"{pre[0].view} 的显色、未显色 QLF 和白光帧号未对应")
    rows = [disclosure_pair(qlf, dye, control, q0, threshold, dest / "experiment_3_maps")
            for qlf, dye, control in zip(pre, stained, controls)]
    summary = dict(view=pre[0].view, pairs=len(rows), pairs_with_overlap=sum(row["intersection_pixels"] > 0 for row in rows))
    for key in ("qlf_supported_pct", "stain_detected_pct", "dice", "iou", "outline_dice"):
        values = [row[key] for row in rows if row[key] is not None]
        summary[key] = median(values) if values else None
    for key in ("common_pixels", "red_pixels", "stain_pixels", "intersection_pixels"):
        summary[f"pooled_{key}"] = sum(row[key] for row in rows)
    return rows, summary


def apply_pairings(records, pairings):
    assignments = pairings.get("images", {})
    identifiers = {row["image_id"] for row in records}
    if assignments.keys() - identifiers:
        raise ValueError("配对文件包含原图索引中没有的图号")
    result = []
    for row in records:
        image_id = row["image_id"]
        assignment = assignments.get(image_id)
        if assignment is None:
            result.append(row)
            continue
        if row["view"] != "unassigned" or set(assignment) != {"view", "frame", "modality"}:
            raise ValueError(f"配对只应补充未分组图像的视角、帧号和成像类别：{image_id}")
        options = ("RGB", "fluorescence_reference") if row["modality"] == "handheld_reference" else (row["modality"],)
        if (assignment["view"] not in VIEWS or assignment["modality"] not in options
                or type(assignment["frame"]) is not int or assignment["frame"] < 1):
            raise ValueError(f"配对字段值无效：{image_id}")
        result.append({**row, **assignment})
    return result


def run_v2(bundle, out, threshold, *, arch_masks=None, prompts_path=None, weights=None, pairings_path=None,
           match_exposure=False, published_path=None):
    bundle, out = Path(bundle).resolve(), Path(out).resolve()
    published_path = Path(published_path).resolve() if published_path else out
    index = bundle / "metadata/images.json"
    source_records = load(index)
    pairings = load(pairings_path) if pairings_path else {}
    records = apply_pairings(source_records, pairings)
    source_by_id = {row["image_id"]: row for row in source_records}
    qlf_masks = {row["image_id"]: bundle / row["mask_path"] for row in load(bundle / "metadata/mask_records.json")}
    annotations = load(bundle / "annotations/project.json")
    registration = load(bundle / "metadata/registration_candidates.json")
    subjects = {row["subject"] for row in records}
    sessions = {row.get("session") or pairings.get("session") for row in records}
    if len(sessions) != 1 or None in sessions or len(subjects) != 1:
        raise ValueError("V2 每次接受一个受试者的一个图像标注包")
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("增强阈值须为有限正数")
    source_hashes = {}
    for row in records:
        fingerprint = sha(bundle / row["path"])
        if row.get("sha256") and row["sha256"] != fingerprint:
            raise ValueError(f"原片与索引的 SHA-256 不一致：{row['image_id']}")
        source_hashes[row["image_id"]] = fingerprint
    needed = [row for row in records if row["brush"] == "pre" and (
        (row["camera"] == "device" and row["modality"] in ("RGB", "disclosing_RGB"))
        or (row["camera"] == "handheld" and row["modality"] == "fluorescence_reference")
    )]
    with new_output(out, directory=True) as root:
        mask_dir = root / "arch_masks"
        if arch_masks:
            mask_dir.mkdir()
            extra_masks = {}
            for row in needed:
                image_id = row["image_id"]
                extra_masks[image_id] = mask_dir / f"{image_id}.png"
                shutil.copyfile(Path(arch_masks) / f"{image_id}.png", extra_masks[image_id])
        else:
            if prompts_path is None or weights is None or not weights.is_file():
                raise ValueError("请提供牙弓提示与本地 SAM 权重，或已有牙弓掩膜目录")
            extra_masks = generate_arch_masks(bundle, needed, load(prompts_path), weights, mask_dir)
        if prompts_path:
            shutil.copyfile(prompts_path, root / "arch_prompts.json")
        if pairings_path:
            shutil.copyfile(pairings_path, root / "pairings.json")
        (root / "experiment_1_red").mkdir()
        masks = {**qlf_masks, **extra_masks}
        result = {key: [] for key in (
            "experiment_1_frames", "experiment_1_by_view", "experiment_2_frames", "experiment_2_by_view",
            "experiment_2_roi_frames", "experiment_2_roi", "experiment_3_pairs", "experiment_3_by_view",
        )}
        exposure_rows = []
        for view in VIEWS:
            pre = read_frames(bundle, group(records, "device", "pre", "QLF", view), masks)
            post = read_frames(bundle, group(records, "device", "post", "QLF", view), masks)
            hand = read_frames(bundle, group(records, "handheld", "pre", "fluorescence_reference", view), masks)
            white = read_frames(bundle, group(records, "device", "pre", "RGB", view), masks)
            dye = read_frames(bundle, group(records, "device", "pre", "disclosing_RGB", view), masks)
            for mode, frames in (("fixed", pre), ("handheld", hand)):
                rows, summary = repeat_view(frames, mode, threshold, root)
                result["experiment_1_frames"].extend(rows)
                result["experiment_1_by_view"].append(summary)
            if match_exposure:
                pre, post, found = match_qlf_exposure(bundle, source_by_id, pre, post)
                exposure_rows.extend(found)
            frames, summary = brushing_view(pre, post, registration, threshold, root)
            result["experiment_2_frames"].extend(frames)
            result["experiment_2_by_view"].append(summary)
            tracks = [("pre", row) for row in pre] + [("post", row) for row in post]
            frames, rois = local_rois(bundle, annotations, tracks)
            result["experiment_2_roi_frames"].extend(frames)
            result["experiment_2_roi"].extend(rois)
            pairs, summary = disclosure_view(pre, dye, white, summary["q0"], threshold, root)
            result["experiment_3_pairs"].extend(pairs)
            result["experiment_3_by_view"].append(summary)
        for name, rows in result.items():
            write_csv(root / f"{name}.csv", rows)
        if exposure_rows:
            write_csv(root / "matched_exposure.csv", exposure_rows)
        icc = {}
        for mode in ("fixed", "handheld"):
            rows = [row for row in result["experiment_1_frames"] if row["mode"] == mode]
            per_view = [[row for row in rows if row["view"] == view] for view in VIEWS]
            frame_ids = [[row["frame"] for row in group_rows] for group_rows in per_view]
            if any(ids != frame_ids[0] for ids in frame_ids[1:]):
                raise ValueError(f"{mode} 的三个视角跨帧编号未对应")
            icc[mode] = {metric: icc_a1([[row[metric] for row in group_rows] for group_rows in per_view])
                         for metric in ("rfp_pct", "mean_r_dn")}
        method = dict(
            session=next(iter(sessions)), subject=next(iter(subjects)), source_images=len(records),
            source_index=relative_path(index, published_path), source_index_sha256=sha(index),
            pairings_sha256=sha(pairings_path) if pairings_path else None,
            matched_exposure=match_exposure,
            files_used=len(masks), threshold_pct=threshold, weights_sha256=sha(weights) if weights and weights.is_file() else None,
            stable_measurement="native JPEG, image-wise median R/G, sample SD and CV across capture frames",
            brushing="delivered green-affine registration, all-frame common arch; "
                     "q0 is mean of post-frame median R/G, summaries are median per phase",
            roi="appended original observation masks in their native grid; use full ROI in R, G>0 for R/G",
            disclosure="same V2 bundle and view, equal frame ordinal; 99th percentile of control magenta "
                       "with zero floor and silhouette similarity transform",
            view_scope="three whole visible dental views in one participant",
            icc_a1_by_view=icc,
        )
        dump(root / "method.json", method)
        dump(root / "input_hashes.json", dict(
            raw_images=source_hashes,
            bundle_manifest_files={name: sha(bundle / name) for name in (
                "metadata/images.json", "metadata/mask_records.json",
                "metadata/registration_candidates.json", "annotations/project.json",
            )},
            arch_masks={image_id: sha(path) for image_id, path in masks.items()},
            roi_masks={row["roi_mask"]: sha(bundle / row["roi_mask"]) for row in result["experiment_2_roi_frames"]},
        ))
        write_csv(root / "inputs.csv", [dict(
            image_id=row["image_id"], view=row["view"], camera=row["camera"], brush=row["brush"],
            modality=row["modality"], frame=row["frame"], path=relative_path(bundle / row["path"], published_path),
            sha256=source_hashes[row["image_id"]],
            source_view=source_by_id[row["image_id"]]["view"],
            source_frame=source_by_id[row["image_id"]]["frame"],
            source_modality=source_by_id[row["image_id"]]["modality"],
            arch_mask=(f"arch_masks/{row['image_id']}.png" if row["image_id"] in extra_masks
                       else relative_path(qlf_masks[row["image_id"]], published_path) if row["image_id"] in qlf_masks else ""),
        ) for row in records])
        write_report(root, method, result)
    return dict(
        output=str(out), session=method["session"], fixed_and_handheld_frames=len(result["experiment_1_frames"]),
        brushing_frames=len(result["experiment_2_frames"]), roi_frames=len(result["experiment_2_roi_frames"]),
        rois=len(result["experiment_2_roi"]), disclosure_pairs=len(result["experiment_3_pairs"]),
    )
