"""Frame → reposition → surface → participant. All coverage differences are percentage points."""

from collections import defaultdict
from statistics import mean, median, stdev

import numpy as np

from .spatial import brush_roi_pair, stain_pair


def positions(shots, frames, minimum):
    groups = defaultdict(list)
    for s in shots:
        if (
            s.visit == 'D1'
            and s.disclosure == 'plain'
            and s.modality in ('RGB', 'QLF')
            and (s.brush == 'pre' or s.mode == 'fixed')
        ):
            groups[(*s.surface, s.brush, s.mode, s.position)].append(s)
    rows = []
    for (subject, surface, brush, mode, position), group in sorted(groups.items()):
        qlf = sorted((s for s in group if s.modality == 'QLF'), key=lambda s: s.capture_order)
        rgb = sorted((s for s in group if s.modality == 'RGB'), key=lambda s: s.capture_order)
        good = [s for s in qlf if frames[s.image_id]['status'] == 'ok']
        ok = len(good) >= minimum
        values = [frames[s.image_id]['rfp_pct'] for s in good]
        rows.append(
            dict(
                subject=subject,
                tooth_surface=surface,
                view=next((s.view for s in group if s.view), ''),
                split=group[0].split,
                brush=brush,
                mode=mode,
                position=position,
                frames=len(qlf),
                rgb_frames=len(rgb),
                valid_frames=len(good),
                status='ok' if ok else 'insufficient_frames',
                rfp_pct=median(values) if ok else None,
                frame_pair_abs_diff_pp=abs(values[1] - values[0]) if ok and len(values) == 2 else None,
                image_ids='|'.join(s.image_id for s in qlf),
                rgb_image_ids='|'.join(s.image_id for s in rgb),
                used_ids='|'.join(s.image_id for s in good) if ok else '',
            )
        )
    return rows


def difference(a, b):
    return a - b if a is not None and b is not None else None


def surfaces(shots, frames, pos, validations, root, policy):
    groups, readings, validation = defaultdict(list), defaultdict(list), defaultdict(list)
    for shot in shots:
        groups[shot.surface].append(shot)
    for p in pos:
        if p['status'] == 'ok':
            readings[p['subject'], p['tooth_surface'], p['brush'], p['mode']].append(p['rfp_pct'])
    for v in validations:
        if v['status'] == 'ok':
            validation[v['subject'], v['tooth_surface']].append(v)
    rows, pairs = [], []
    for surface, group in sorted(groups.items()):
        subject, tooth = surface
        fixed = readings[subject, tooth, 'pre', 'fixed']
        hand = readings[subject, tooth, 'pre', 'handheld']
        post = readings[subject, tooth, 'post', 'fixed']
        fixed_sd, hand_sd = (stdev(g) if len(g) >= 2 else None for g in (fixed, hand))
        before, handheld_before, after = (median(g) if g else None for g in (fixed, hand, post))
        repeatability = 'missing_mode'
        if fixed and hand:
            repeatability = 'ok' if min(len(fixed), len(hand)) >= 2 else 'insufficient_positions'
        row = dict(
            subject=subject,
            tooth_surface=tooth,
            view=next((s.view for s in group if s.view), ''),
            split=group[0].split,
            pre_fixed_positions=len(fixed),
            pre_handheld_positions=len(hand),
            post_fixed_positions=len(post),
            repeatability_status=repeatability,
            fixed_sd_pp=fixed_sd,
            handheld_sd_pp=hand_sd,
            sd_difference_pp=difference(hand_sd, fixed_sd),
            pre_rfp_pct=before,
            pre_handheld_rfp_pct=handheld_before,
            handheld_minus_fixed_rfp_pp=difference(handheld_before, before),
            post_rfp_pct=after,
            drop_rfp_pp=difference(before, after),
        )
        stain = stain_pair(group, frames, root, policy)
        roi = brush_roi_pair(group, frames, root, policy)
        for pair in [stain, roi]:
            if pair is not None:
                pairs.append(dict(subject=subject, tooth_surface=tooth, split=group[0].split, **pair))
        for key in ('supported_pct', 'detected_pct', 'dice'):
            row[key] = stain.get(key)
        row['disclosure_status'] = stain['status']
        row['brush_roi_status'] = roi['status'] if roi else 'not_requested'
        row['roi_drop_e'] = roi.get('drop_e') if roi else None
        row['roi_drop_r'] = roi.get('drop_r') if roi else None
        scores = validation[surface]
        row['scored_validation_frames'] = len(scores)
        for key in ('red_dice', 'rfp_abs_error_pp'):
            values = [v[key] for v in scores if v[key] is not None]
            row[key] = mean(values) if values else None
        rows.append(row)
    return rows, pairs


METRICS = (
    'handheld_minus_fixed_rfp_pp',
    'sd_difference_pp',
    'drop_rfp_pp',
    'supported_pct',
    'detected_pct',
    'dice',
    'roi_drop_e',
    'roi_drop_r',
    'red_dice',
    'rfp_abs_error_pp',
)


def participants_and_cohort(surfaces):
    groups = defaultdict(list)
    for s in surfaces:
        groups[s['split'], s['subject']].append(s)
    people = []
    for (split, subject), teeth in sorted(groups.items()):
        row = dict(subject=subject, split=split, surfaces=len(teeth))
        for metric in METRICS:
            values = [s[metric] for s in teeth if s[metric] is not None]
            row[metric] = mean(values) if values else None
            row[metric + '_surfaces'] = len(values)
        people.append(row)
    cohort = []
    for split in sorted({p['split'] for p in people}):
        group = [p for p in people if p['split'] == split]
        for metric in METRICS:
            values = np.array([p[metric] for p in group if p[metric] is not None])
            low, high = None, None
            if len(values) >= 2:
                rng = np.random.default_rng(7301)
                means = [rng.choice(values, size=len(values), replace=True).mean() for _ in range(2000)]
                low, high = map(float, np.quantile(means, [0.025, 0.975]))
            cohort.append(
                dict(
                    split=split,
                    metric=metric,
                    subjects=len(values),
                    surfaces=sum(p[metric + '_surfaces'] for p in group),
                    mean=float(values.mean()) if values.size else None,
                    ci95_low=low,
                    ci95_high=high,
                )
            )
    return people, cohort
