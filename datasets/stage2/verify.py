"""Validate the public CSV files and recompute Stage 2 v0.1.0 summaries."""
import csv
import hashlib
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean, median, stdev

ROOT = Path(__file__).resolve().parent
MODES = ("fixed", "handheld")
PHASES = ("pre", "post")


def check(ok, context):
    if not ok:
        raise ValueError(context)


def read(name, size):
    with (ROOT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as main:
        rows = list(csv.DictReader(main))
    check(len(rows) == size, name)
    return rows


def group(rows, *keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return groups


def compare(row, result):
    for key, value in result.items():
        check(isclose(float(row[key]), value, abs_tol=1e-10, rel_tol=1e-10),
              f"{key} expected {row[key]}, found {value}")


def numbers(rows, key):
    return [float(row[key]) for row in sorted(rows, key=lambda r: int(r["frame"]))]


def cv(xs):
    return 100 * stdev(xs) / mean(xs) if mean(xs) else None


def icc(matrix):
    """Two-way, single-measurement, absolute agreement ICC(A,1)."""
    n, k = len(matrix), len(matrix[0])
    targets = list(map(mean, matrix))
    occasions = list(map(mean, zip(*matrix)))
    center = mean(targets)
    a = k * sum((x - center) ** 2 for x in targets) / (n - 1)
    b = n * sum((x - center) ** 2 for x in occasions) / (k - 1)
    residual = sum((v - t - o + center) ** 2 for row, t in zip(matrix, targets)
                   for v, o in zip(row, occasions)) / ((n - 1) * (k - 1))
    return (a - residual) / (a + (k - 1) * residual + k * (b - residual) / n)


def main():
    files = (ROOT / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines()
    check(len(files) == 8, "CSV count")
    for item in files:
        digest, name = item.split("  ", 1)
        check(Path(name).name == name and name.endswith(".csv"), name)
        check(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)

    one = read("experiment_1_frames", 72)
    two = read("experiment_2_frames", 72)
    three = read("experiment_3_pairs", 36)
    for r in one + two:
        compare(r, {"rfp_pct": 100 * int(r["red_pixels"]) / int(r["pixels"]), "threshold_pct": 20})
    for r in three:
        a, b, hit = (int(r[key]) for key in ("red_pixels", "stain_pixels", "intersection_pixels"))
        compare(r, {"union_pixels": a + b - hit, "threshold_pct": 20, "iou": hit / (a + b - hit),
                    "dice": 2 * hit / (a + b), "qlf_supported_pct": 100 * hit / a,
                    "stain_detected_pct": 100 * hit / b})

    key = ("subject", "view")
    repeats = group(one, *key, "mode")
    brushing = group(two, *key, "brush")
    disclosure = group(three, *key)
    local = group(read("experiment_2_roi_frames", 516), *key, "roi", "brush")
    for table in (repeats, brushing, disclosure, local):
        for k, rows in table.items():
            check(sorted(x["frame"] for x in rows) == ["1", "2", "3"], k)

    views = read("research_results", 12)
    roi = read("roi_annotations", 86)
    summaries = read("subjects", 4)
    matrices = {(mode, field): [] for mode in MODES for field in ("rfp_pct", "mean_r_dn")}
    counts = ("views fixed_smaller_rfp_sd fixed_smaller_r_cv fixed_smaller_rfp_cv "
              "comparable_rfp_sd comparable_r_cv comparable_rfp_cv views_with_rfp_drop "
              "roi_count roi_r_down roi_rg_down disclosure_pairs pairs_with_overlap").split()
    averages = "pre_rfp_pct post_rfp_pct rfp_drop_pp qlf_supported_pct stain_detected_pct mean_view_dice".split()
    for s in summaries:
        sid = s["subject"]
        stats = dict.fromkeys(counts, 0)
        values = defaultdict(list)
        for row in (r for r in views if r["subject"] == sid):
            p = sid, row["view"]
            stats["views"] += 1
            scores = defaultdict(list)
            for mode in MODES:
                frames = repeats[p + (mode,)]
                a, b = numbers(frames, "rfp_pct"), numbers(frames, "mean_r_dn")
                matrices[mode, "rfp_pct"].append(a)
                matrices[mode, "mean_r_dn"].append(b)
                scores["rfp_sd"].append(stdev(a))
                scores["rfp_cv"].append(cv(a))
                scores["r_cv"].append(cv(b))
                compare(row, {mode + "_rfp_sd_pp": stdev(a)})
            for field, (fixed, hand) in scores.items():
                if fixed is not None and hand is not None:
                    stats["comparable_" + field] += 1
                    stats["fixed_smaller_" + field] += fixed < hand
            pre, post = [median(numbers(brushing[p + (phase,)], "rfp_pct")) for phase in PHASES]
            stats["views_with_rfp_drop"] += pre > post
            pairs = disclosure[p]
            stats["disclosure_pairs"] += len(pairs)
            stats["pairs_with_overlap"] += sum(int(x["intersection_pixels"]) > 0 for x in pairs)
            metrics = {k: median(numbers(pairs, k)) for k in ("qlf_supported_pct", "stain_detected_pct")}
            metrics.update(pre_rfp_pct=pre, post_rfp_pct=post, rfp_drop_pp=pre - post)
            compare(row, metrics)
            for k, v in metrics.items():
                values[k].append(v)
            values["mean_view_dice"].append(median(numbers(pairs, "dice")))
        for r in (r for r in roi if r["subject"] == sid):
            p = sid, r["view"], r["roi"]
            groups = [local[p + (phase,)] for phase in PHASES]
            manual = [(x["brush"], x["frame"]) for g in groups for x in g
                      if x["annotation_method"] == "source_freehand"]
            check(manual == [("pre", "1")] and r["origin"] == "human_freehand_on_original_qlf", p)
            compare(r, {"manual_frames": 1, "propagated_frames": 5})
            stats["roi_count"] += 1
            for field, name in [("mean_r_dn", "roi_r_down"), ("mean_rg", "roi_rg_down")]:
                before, after = [median(numbers(g, field)) for g in groups]
                stats[name] += before > after
        compare(s, {**stats, **{k: mean(values[k]) for k in averages}})

    overall = {"subjects": len(summaries), "threshold_pct": 20}
    overall.update({k: sum(int(s[k]) for s in summaries) for k in counts})
    overall.update({k: mean(float(s[k]) for s in summaries) for k in averages})
    for (mode, field), matrix in matrices.items():
        overall[mode + "_icc_targets"] = len(matrix)
        overall[mode + "_icc_occasions"] = len(matrix[0])
        overall[mode + "_icc_" + field] = icc(matrix)
    compare(read("cohort", 1)[0], overall)
    print("Verified 8 CSV files, 12 views, 86 manually marked regions, 4 participants and all cohort statistics.")


if __name__ == "__main__":
    main()
