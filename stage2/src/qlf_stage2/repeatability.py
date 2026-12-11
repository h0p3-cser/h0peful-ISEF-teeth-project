"""Section 7.1: technical repeats in one position, measured on each native QLF."""

import math
import re
from collections import defaultdict
from datetime import datetime
from statistics import mean, stdev

import numpy as np

from .data import new_output, read_rgb, write_mask
from .files import dump, load, read_csv, sha, write_csv
from .measurement import usable_pixels
from .sam_teeth import read_sam_mask


def pair_cv(first, second):
    center = mean((first, second))
    return 100 * stdev((first, second)) / center if center > 0 else None


def is_anterior_surface(surface):
    """Permanent anterior tooth in the FDI two-digit notation used in the index."""
    return bool(re.match(r'^[1-4][1-3](?!\d)', surface))


def icc_a1(values):
    """Two-way absolute agreement, single measurement, same two occasions per target."""
    if len(values) < 2:
        return None
    matrix = np.asarray(values, dtype=float)
    n, k = matrix.shape
    target = matrix.mean(axis=1, keepdims=True)
    occasion = matrix.mean(axis=0, keepdims=True)
    grand = matrix.mean()
    ms_target = k * ((target - grand) ** 2).sum() / (n - 1)
    ms_occasion = n * ((occasion - grand) ** 2).sum() / (k - 1)
    residual = matrix - target - occasion + grand
    ms_error = (residual ** 2).sum() / ((n - 1) * (k - 1))
    denominator = ms_target + (k - 1) * ms_error + k * (ms_occasion - ms_error) / n
    return float((ms_target - ms_error) / denominator) if denominator != 0 else None


def frame_measure(shot, extra, cfg, thresholds, root):
    rgb = read_rgb(shot.path)
    tooth = read_sam_mask(shot, rgb.shape[:2])
    valid = tooth & usable_pixels(shot, rgb, cfg['clip_at']) & (rgb[:, :, 1] > cfg['min_green'])
    total, count = int(tooth.sum()), int(valid.sum())
    fraction = count / total
    quality = []
    if shot.qc != 'pass':
        quality.append(shot.reason or shot.qc)
    if count < cfg['min_valid_pixels'] or fraction < cfg['min_fraction']:
        if not quality:
            quality.append('有效牙面不足')
    row = dict(
        subject=shot.subject, tooth_surface=shot.tooth_surface, view=shot.view, mode=shot.mode,
        position=shot.position, frame=shot.frame, capture_order=shot.capture_order, image_id=shot.image_id,
        path=str(shot.path), tooth_mask=str(shot.masks['sam_tooth_mask']), sha256=sha(shot.path),
        timestamp=extra.get('exif_datetime_original', ''), camera=extra.get('camera_model', ''),
        exposure_s=extra.get('exposure_s', ''), iso=extra.get('iso', ''), manifest_qc=shot.qc,
        tooth_pixels=total, valid_pixels=count, valid_fraction=fraction,
        q_median=None, mean_r_dn=None, red_pixels=None, rfp_pct=None,
        valid_mask=f'masks/{shot.image_id}_valid.png', red_mask='',
    )
    if extra.get('sha256') and extra['sha256'] != row['sha256']:
        raise ValueError(f'原图与清单校验和不匹配：{shot.image_id}')
    write_mask(root / row['valid_mask'], valid)
    coverage = {level: None for level in thresholds}
    if count:
        red = rgb[:, :, 0][valid].astype(np.float64)
        green = rgb[:, :, 1][valid].astype(np.float64)
        ratio = red / green
        row['mean_r_dn'] = float(red.mean())
        row['q_median'] = float(np.median(ratio))
        if row['q_median'] > 0:
            enhancement = (100 * (ratio / row['q_median'] - 1)).astype(np.float32)
            for level in thresholds:
                coverage[level] = 100 * int((enhancement > level).sum()) / count
            red_mask = np.zeros_like(valid)
            red_mask[valid] = enhancement > cfg['threshold']
            row['red_pixels'] = int(red_mask.sum())
            row['rfp_pct'] = coverage[cfg['threshold']]
            row['red_mask'] = f'masks/{shot.image_id}_red.png'
            write_mask(root / row['red_mask'], red_mask)
        else:
            quality.append('牙面红绿比中位数为零')
    row['status'] = 'exclude' if quality else 'ok'
    row['reason'] = ' / '.join(quality)
    return row, coverage


def timestamp_gap(a, b):
    try:
        times = [datetime.strptime(v, '%Y:%m:%d %H:%M:%S') for v in (a, b)]
    except ValueError:
        return None
    return (times[1] - times[0]).total_seconds()


def paired(frames, curves, threshold):
    groups = defaultdict(list)
    for row in frames:
        groups[row['subject'], row['tooth_surface'], row['mode'], row['position']].append(row)
    result = []
    for (subject, surface, mode, pos), group in sorted(groups.items()):
        real = [r for r in group if r['status'] != 'duplicate']
        good = sorted((r for r in real if r['status'] == 'ok'), key=lambda r: r['capture_order'])
        row = dict(
            subject=subject, tooth_surface=surface, mode=mode, position=pos,
            anterior=is_anterior_surface(surface),
            unique_frames=len(real), accepted_frames=len(good), status='insufficient_frames',
            image_1='', image_2='', gap_seconds=None, rfp_1=None, rfp_2=None, rfp_abs_diff_pp=None,
            rfp_cv_pct=None, mean_r_1=None, mean_r_2=None, mean_r_abs_diff_dn=None, mean_r_cv_pct=None,
        )
        if good:
            first = good[0]
            row.update(image_1=first['image_id'], rfp_1=curves[first['image_id']][threshold],
                       mean_r_1=first['mean_r_dn'])
        if len(good) >= 2:
            second = good[1]
            rfp, red = curves[second['image_id']][threshold], second['mean_r_dn']
            row.update(status='ok', image_2=second['image_id'], rfp_2=rfp, mean_r_2=red,
                       gap_seconds=timestamp_gap(first['timestamp'], second['timestamp']),
                       rfp_abs_diff_pp=abs(row['rfp_1'] - rfp), rfp_cv_pct=pair_cv(row['rfp_1'], rfp),
                       mean_r_abs_diff_dn=abs(row['mean_r_1'] - red), mean_r_cv_pct=pair_cv(row['mean_r_1'], red))
        result.append(row)
    return result


def matched_pairs(pairs):
    sites = defaultdict(dict)
    for row in pairs:
        if row['status'] == 'ok':
            sites[row['subject'], row['tooth_surface'], row['position']][row['mode']] = row
    result = []
    for (subject, surface, pos), by_mode in sorted(sites.items()):
        if len(by_mode) != 2:
            continue
        row = dict(subject=subject, tooth_surface=surface, position=pos)
        for metric in ('rfp_abs_diff_pp', 'rfp_cv_pct', 'mean_r_abs_diff_dn', 'mean_r_cv_pct', 'gap_seconds'):
            for mode, pair in by_mode.items():
                row[f'{mode}_{metric}'] = pair[metric]
        result.append(row)
    return result


def reliability(pairs):
    result = []
    for mode in ('fixed', 'handheld'):
        complete = [r for r in pairs if r['mode'] == mode and r['status'] == 'ok']
        for scope, group in [('anterior', [r for r in complete if r['anterior']]), ('all_teeth', complete)]:
            for metric in ('rfp', 'mean_r'):
                readings = [(r[f'{metric}_1'], r[f'{metric}_2']) for r in group]
                estimate = icc_a1(readings)
                result.append(dict(scope=scope, mode=mode, metric=metric, model='ICC(A,1)',
                                   targets=len(group), subjects=len({r['subject'] for r in group}),
                                   icc=estimate, status='ok' if estimate is not None else 'not_estimable'))
    return result


def repeatability(shots, manifest, settings_path, out, threshold, sensitivity, position):
    settings = load(settings_path)
    levels = sorted({threshold, *sensitivity})
    if not all(math.isfinite(t) and t >= 0 for t in levels):
        raise ValueError('红色增强阈值必须为有限非负值')
    cfg = dict(threshold=threshold, clip_at=settings['clip_at'], min_green=settings['min_green'],
               min_valid_pixels=settings['min_valid_pixels'],
               min_fraction=settings.get('min_valid_tooth_fraction_for_pilot', 0.5))
    if not (0 <= cfg['min_green'] < cfg['clip_at'] <= 255 and 0 < cfg['min_fraction'] <= 1
            and cfg['min_valid_pixels'] >= 1):
        raise ValueError('无效的牙面质控配置')
    selected = sorted((s for s in shots if s.visit == 'D1' and s.brush == 'pre' and s.untreated_qlf
                       and s.position == position), key=lambda s: (*s.surface, s.mode, s.capture_order))
    if not selected:
        raise ValueError('没有指定定位的第一天刷前未显色 QLF')
    metadata = {r['image_id']: r for r in read_csv(manifest)}
    frames, curves, seen = [], {}, {}
    with new_output(out, directory=True) as root:
        (root / 'masks').mkdir()
        for shot in selected:
            row, cover = frame_measure(shot, metadata[shot.image_id], cfg, levels, root)
            digest = row['sha256']
            if digest in seen:
                original = seen[digest]
                if (shot.subject, shot.tooth_surface, shot.mode) != original[:3]:
                    raise ValueError(f'相同原片被登记到不同组：{shot.image_id} / {original[-1]}')
                row.update(status='duplicate', reason=f'与 {original[-1]} 内容相同')
            else:
                seen[digest] = (shot.subject, shot.tooth_surface, shot.mode, shot.image_id)
            frames.append(row)
            curves[shot.image_id] = cover
        pairs = paired(frames, curves, threshold)
        matches = matched_pairs(pairs)
        write_csv(root / 'frames.csv', frames)
        write_csv(root / 'pairs.csv', pairs)
        match_columns = ['subject', 'tooth_surface', 'position']
        for metric in ('rfp_abs_diff_pp', 'rfp_cv_pct', 'mean_r_abs_diff_dn', 'mean_r_cv_pct', 'gap_seconds'):
            match_columns.extend([f'fixed_{metric}', f'handheld_{metric}'])
        write_csv(root / 'matched.csv', matches, match_columns)
        write_csv(root / 'icc.csv', reliability(pairs))
        sweep_rows = [dict(threshold_pct=t, **r) for t in levels for r in matched_pairs(paired(frames, curves, t))]
        write_csv(root / 'sensitivity.csv', sweep_rows, ['threshold_pct', *match_columns])
        dump(root / 'method.json', dict(**cfg, thresholds=levels, position=position,
             reference='per-image median R/G of valid tooth pixels', rule='100*((R/G)/median-1) > threshold',
             intensity='arithmetic mean of recorded red channel over valid tooth, 0-255 DN',
             pair='first two QC-passed distinct captures in one position', cv='100 * sample SD / pair mean',
             icc='two-way mixed absolute agreement single measure ICC(A,1); rows=subject/surface',
             input_manifest=str(manifest.resolve()), manifest_sha256=sha(manifest),
             input_settings=str(settings_path.resolve()), settings_sha256=sha(settings_path)))
    return dict(unique_frames=len(seen), accepted_frames=sum(r['status'] == 'ok' for r in frames),
                complete_pairs=sum(p['status'] == 'ok' for p in pairs), matched_surfaces=len(matches),
                output=str(out))
