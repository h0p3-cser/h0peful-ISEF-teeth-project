"""Section 7.1 with the two archived frames and the whole visible tooth as denominator."""

from collections import defaultdict
from statistics import median

import numpy as np

from .data import new_output, read_mask, read_rgb, write_mask
from .files import dump, sha, write_csv
from .repeatability import icc_a1, is_anterior_surface, pair_cv


def measure(shot, thresholds, root):
    rgb = read_rgb(shot.path)
    mask_path = shot.masks.get('sam_tooth_mask') or shot.masks.get('tooth_mask')
    tooth = read_mask(mask_path, rgb.shape[:2])
    pixels = rgb[tooth]
    total = len(pixels)
    row = dict(subject=shot.subject, view=shot.view, tooth_surface=shot.tooth_surface, mode=shot.mode,
               position=shot.position, modality=shot.modality, frame=shot.frame, image_id=shot.image_id,
               source=str(shot.path), sha256=sha(shot.path), tooth_mask=str(mask_path), tooth_pixels=total,
               mean_r_dn=None, median_rg=None, red_pixels=None, rfp_pct=None, red_mask='')
    if not total:
        return row, {}, None
    r = pixels[:, 0].astype(np.float64)
    row['mean_r_dn'] = float(r.mean())
    if shot.modality == 'RGB':
        return row, {}, None

    # A full distribution gives the result at any 8-bit R threshold without prescribing one.
    red_curve = 100 * (total - np.searchsorted(np.sort(r), np.arange(256), side='right')) / total
    g = pixels[:, 1].astype(np.float64)
    positive = g > 0
    if not positive.any():
        return row, {}, red_curve
    ref = float(np.median(r[positive] / g[positive]))
    row['median_rg'] = ref
    if ref == 0:
        return row, {}, red_curve
    fractions = {}
    for threshold in thresholds:
        exceeds = 100 * r > (100 + threshold) * ref * g
        count = int(exceeds.sum())
        fractions[threshold] = 100 * count / total
        if threshold == thresholds[0]:
            mask = np.zeros_like(tooth)
            mask[tooth] = exceeds
            row.update(red_pixels=count, rfp_pct=fractions[threshold], red_mask=f'masks/{shot.image_id}.png')
            write_mask(root / row['red_mask'], mask)
    return row, fractions, red_curve


def two_readings(a, b):
    if a is None or b is None:
        return None, None
    return abs(a - b), pair_cv(a, b)


def make_pair(key, group):
    subject, view, surface, position, mode = key
    row = dict(subject=subject, view=view, tooth_surface=surface, position=position, mode=mode,
               rgb_images=sum(f['modality'] == 'RGB' for f in group),
               qlf_images=sum(f['modality'] == 'QLF' for f in group))
    for modality in ('RGB', 'QLF'):
        by_frame = {f['frame']: f for f in group if f['modality'] == modality}
        for frame in (1, 2):
            record = by_frame.get(frame, {})
            row[f'{modality.lower()}_image_{frame}'] = record.get('image_id', '')
            if modality == 'QLF':
                row[f'rfp_{frame}'] = record.get('rfp_pct')
                row[f'mean_r_{frame}'] = record.get('mean_r_dn')
    row['rfp_abs_diff_pp'], row['rfp_cv_pct'] = two_readings(row['rfp_1'], row['rfp_2'])
    row['mean_r_abs_diff_dn'], row['mean_r_cv_pct'] = two_readings(row['mean_r_1'], row['mean_r_2'])
    return row


def summarize(pairs):
    results = []
    for mode in ('fixed', 'handheld'):
        subset = [p for p in pairs if p['mode'] == mode]
        for name, difference in [('rfp', 'rfp_abs_diff_pp'), ('mean_r', 'mean_r_abs_diff_dn')]:
            complete = [p for p in subset if p[difference] is not None]
            cv = [p[name + '_cv_pct'] for p in complete if p[name + '_cv_pct'] is not None]
            readings = [(p[name + '_1'], p[name + '_2']) for p in complete]
            results.append(dict(mode=mode, metric=name, subjects=len({p['subject'] for p in complete}),
                                pairs=len(complete), defined_cv=len(cv), median_pair_cv_pct=median(cv) if cv else None,
                                median_pair_abs_diff=median(p[difference] for p in complete) if complete else None,
                                icc_a1=icc_a1(readings)))
    return results


def threshold_tables(pairs, curves, levels):
    """Pair and ICC tables for a prescribed sequence of absolute or relative cutoffs."""
    per_pair, per_mode = [], []
    for level in levels:
        readings = defaultdict(list)
        for p in pairs:
            a, b = (curves.get(p[f'qlf_image_{i}']) for i in (1, 2))
            first = None if a is None else a[level]
            second = None if b is None else b[level]
            absolute, cv = two_readings(first, second)
            key = {k: p[k] for k in ('subject', 'view', 'tooth_surface', 'position', 'mode')}
            per_pair.append(dict(**key, threshold=level, area_1_pct=first, area_2_pct=second,
                                 abs_diff_pp=absolute, cv_pct=cv))
            if absolute is not None:
                readings[p['mode']].append((first, second))
        for mode in ('fixed', 'handheld'):
            per_mode.append(dict(threshold=level, mode=mode, pairs=len(readings[mode]), icc_a1=icc_a1(readings[mode])))
    return per_pair, per_mode


def repeatability_shots(shots, position):
    selected = [s for s in shots if s.visit == 'D1' and s.brush == 'pre' and s.disclosure == 'plain'
                and s.position == position and s.modality in ('RGB', 'QLF')]
    if not selected:
        raise ValueError('清单中没有该定位的刷前未显色照片')
    return selected


def full_tooth_repeats(shots, manifest, out, threshold, sensitivity, position):
    thresholds = list(dict.fromkeys([threshold, *sensitivity]))
    if not all(np.isfinite(t) and t >= 0 for t in thresholds):
        raise ValueError('红区阈值必须为有限非负数')
    selected = repeatability_shots(shots, position)
    frames, relative_curves, r_curves = [], {}, {}
    groups = defaultdict(list)
    with new_output(out, directory=True) as root:
        (root / 'masks').mkdir()
        for shot in selected:
            row, fractions, red_curve = measure(shot, thresholds, root)
            frames.append(row)
            groups[shot.subject, shot.view, shot.tooth_surface, shot.position, shot.mode].append(row)
            if fractions:
                relative_curves[shot.image_id] = fractions
            if red_curve is not None:
                r_curves[shot.image_id] = red_curve
        pairs = [make_pair(k, group) for k, group in sorted(groups.items())]
        write_csv(root / 'frames.csv', frames)
        write_csv(root / 'pairs.csv', pairs)
        all_sites = summarize(pairs)
        anterior = summarize([p for p in pairs if is_anterior_surface(p['tooth_surface'])])
        write_csv(root / 'summary.csv', all_sites)
        write_csv(root / 'summary_by_scope.csv', [
            dict(scope=scope, **row)
            for scope, summary in [('anterior', anterior), ('all_sites', all_sites)]
            for row in summary
        ])
        if sensitivity:
            areas, iccs = threshold_tables(pairs, relative_curves, thresholds)
            write_csv(root / 'relative_threshold_pairs.csv', areas)
            write_csv(root / 'relative_threshold_icc.csv', iccs)
        areas, iccs = threshold_tables(pairs, r_curves, range(256))
        write_csv(root / 'r_threshold_pairs.csv', areas)
        write_csv(root / 'r_threshold_icc.csv', iccs)
        dump(root / 'method.json', dict(
            manifest=str(manifest.resolve()), manifest_sha256=sha(manifest), position=position,
            selection='all archived D1 pre-brush undisclosed RGB and QLF frames in the specified position',
            denominator='whole tooth mask on each image, including all recorded intensities',
            rgb_role='identify the tooth and pair the reference photographs; mean R is a white-light reading',
            rfp_rule='100*R > (100+T)*median(R/G)*G; denominator=all tooth pixels; median uses G>0',
            threshold_pct=threshold, other_thresholds_pct=thresholds[1:],
            intensity='mean of all recorded tooth R values (0-255 DN)',
            r_only='R>T for every integer T from 0 to 255 DN, denominator=all tooth pixels',
            pair='archived frame 1 and frame 2 within subject, tooth, mode and position',
            cv='100 * sample standard deviation / mean; undefined if both readings are zero',
            icc='two-way mixed, absolute agreement, single measure ICC(A,1); row=subject/tooth',
        ))
    return dict(images=len(frames), rgb_images=sum(f['modality'] == 'RGB' for f in frames),
                qlf_images=sum(f['modality'] == 'QLF' for f in frames), groups=len(pairs), output=str(out))
