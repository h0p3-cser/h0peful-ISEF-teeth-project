"""Select an exploratory red-area threshold from paired, fixed, single-placement captures."""

from collections import defaultdict
from dataclasses import dataclass
from statistics import mean, median

import cv2
import numpy as np

from .data import Shot, new_output, settings, write_mask
from .files import dump, sha, write_csv
from .measurement import IMAGE_ERRORS, Measurement, check_split
from .sam_teeth import manifest_method
from .spatial import align, warp


@dataclass
class LocalFrame:
    shot: Shot
    origin: tuple
    tooth: np.ndarray
    valid: np.ndarray
    enhancement: np.ndarray
    red: np.ndarray
    green: np.ndarray


def local_frame(engine, shot, reference):
    frame, e = engine.measure(shot, reference)
    x, y, w, h = cv2.boundingRect(frame.tooth.astype(np.uint8))
    # All four transforms are fitted to tooth outlines. Keep their native offsets for replay.
    x0, y0 = max(x - 12, 0), max(y - 12, 0)
    crop = np.s_[y0 : y + h + 12, x0 : x + w + 12]
    return LocalFrame(
        shot, (x0, y0), *(a[crop].copy() for a in (frame.tooth, frame.valid, e, frame.red, frame.green))
    )


def paired_shots(group):
    ordered = []
    fingerprints = set()
    for brush in ('pre', 'post'):
        captures = sorted(
            (s for s in group if s.brush == brush and s.qc == 'pass'), key=lambda s: s.capture_order
        )
        if len({s.position for s in captures}) > 1:
            raise ValueError('面积曲线命令用于每种条件一次定位的采集')
        distinct = []
        for s in captures:
            digest = sha(s.path)
            if digest not in fingerprints:
                fingerprints.add(digest)
                distinct.append(s)
            if len(distinct) == 2:
                break
        if len(distinct) != 2 or distinct[0].frame == distinct[1].frame:
            raise ValueError(f'{brush} 需要同一定位两张合格的不同实拍 QLF')
        ordered.extend(distinct)
    return ordered


def register_four(frames, policy):
    anchor = frames[0]
    shape = anchor.tooth.shape
    transforms = [np.eye(3)]
    scores = [1.0]
    common = anchor.valid.copy()
    projected_areas = [int(common.sum())]
    for f in frames[1:]:
        try:
            matrix, pair_common, info = align(f.tooth, anchor.tooth, f.valid, anchor.valid, policy)
        except IMAGE_ERRORS as exc:
            raise ValueError(f'{f.shot.image_id} 对齐 {anchor.shot.image_id} 失败：{exc}') from exc
        transforms.append(matrix)
        scores.append(info['outline_dice'])
        projected_areas.append(float(f.valid.sum() * np.linalg.det(matrix[:2, :2])))
        common &= pair_common
    fraction = common.sum() / max(projected_areas)
    if common.sum() < policy['min_valid_pixels'] or fraction < policy['min_common_fraction']:
        raise ValueError(f'四帧共同有效面积不足，比例 {fraction:.4f}，像素数 {common.sum()}')
    arrays = {
        key: np.stack(
            [warp(getattr(f, key).astype(np.float32), m, shape) for f, m in zip(frames, transforms)]
        )
        for key in ('enhancement', 'red', 'green')
    }
    if not all(np.isfinite(a[:, common]).all() for a in arrays.values()):
        raise ValueError('共同区域存在无效读数')
    return common, float(fraction), scores, transforms, arrays


def site_curves(ids, signals, grid, noise_exclusions):
    """Four native or co-registered valid pixel arrays, in pre/pre/post/post order."""
    keep_pre = not any(k in noise_exclusions for k in ids[:2])
    keep_post = not any(k in noise_exclusions for k in ids[2:])
    # Strict E > T. Registration yields exactly the same denominator in all four frames.
    rfps = np.array(
        [100 * (v.size - np.searchsorted(np.sort(v), grid, side='right')) / v.size for v in signals]
    )
    rows = []
    for j, t in enumerate(grid):
        a, b, c, d = map(float, rfps[:, j])
        pre, post = (a + b) / 2, (c + d) / 2
        pre_diff, post_diff = abs(a - b), abs(c - d)
        diffs = ([pre_diff] if keep_pre else []) + ([post_diff] if keep_post else [])
        rows.append(
            dict(
                threshold_pct=float(t),
                pre1_pct=a,
                pre2_pct=b,
                post1_pct=c,
                post2_pct=d,
                pre_pct=pre,
                post_pct=post,
                drop_pp=pre - post,
                pre_pair_diff_pp=pre_diff if keep_pre else None,
                post_pair_diff_pp=post_diff if keep_post else None,
                noise_pp=median(diffs) if diffs else None,
            )
        )
    return rows


def summarize(curves):
    groups = defaultdict(list)
    for r in curves:
        groups[r['subject'], r['threshold_pct']].append(r)
    subjects = []
    for (sub, t), rows in sorted(groups.items()):
        noise = [r['noise_pp'] for r in rows if r['noise_pp'] is not None]
        subjects.append(
            dict(
                subject=sub,
                threshold_pct=t,
                surfaces=len(rows),
                pre_pct=mean(r['pre_pct'] for r in rows),
                post_pct=mean(r['post_pct'] for r in rows),
                drop_pp=mean(r['drop_pp'] for r in rows),
                noise_pp=median(noise) if noise else None,
            )
        )
    per_threshold = defaultdict(list)
    for r in subjects:
        per_threshold[r['threshold_pct']].append(r)
    cohort = []
    for t, rows in sorted(per_threshold.items()):
        noise = [r['noise_pp'] for r in rows if r['noise_pp'] is not None]
        cohort.append(
            dict(
                threshold_pct=t,
                subjects=len(rows),
                surfaces=sum(r['surfaces'] for r in rows),
                pre_pct=mean(r['pre_pct'] for r in rows),
                post_pct=mean(r['post_pct'] for r in rows),
                drop_pp=mean(r['drop_pp'] for r in rows),
                noise_pp=mean(noise) if len(noise) == len(rows) else None,
                positive_subjects=sum(r['drop_pp'] > 0 for r in rows),
            )
        )
    return subjects, cohort


def select_band(cohort):
    """Longest eligible contiguous window; ties use the lower window and lower grid midpoint."""
    best = []
    for start in range(len(cohort)):
        for end in range(start, len(cohort)):
            row = cohort[end]
            if (
                row['subjects'] < 2
                or row['noise_pp'] is None
                or row['drop_pp'] <= row['noise_pp']
                or 2 * row['positive_subjects'] <= row['subjects']
            ):
                break
            window = cohort[start : end + 1]
            if len(window) < 3 or len(window) <= len(best):
                continue
            drops = [r['drop_pp'] for r in window]
            if max(drops) - min(drops) <= median(r['noise_pp'] for r in window):
                best = window
    return [r['threshold_pct'] for r in best]


def area_sweep(shots, policy_path, dest, weights=None, device='auto', *, sam_teeth=False):
    policy = settings(policy_path)
    if policy.get('reference_mode') != 'post_brush_fixed':
        raise ValueError('刷前后面积选阈值需要 post_brush_fixed 基准')
    grid = np.array(sorted(set(policy['threshold_candidates_pct'])), dtype=float)
    if len(grid) < 3 or grid[0] <= 0 or not np.allclose(np.diff(grid), grid[1] - grid[0]):
        raise ValueError('请指定至少三档等距的正增强阈值')
    example = float(policy.get('area_sweep_example_pct', grid[(len(grid) - 1) // 2]))
    if example not in grid:
        raise ValueError('描述用阈值应在候选序列内')
    source = 'sam2' if sam_teeth else ('unet' if weights else 'manual')
    dev = [s for s in shots if s.split == 'dev']
    sam_method = manifest_method(dev) if sam_teeth else ''
    if not dev or (sam_teeth and (weights or not sam_method)):
        raise ValueError('需要开发受试者及指定的牙面来源')
    engine = Measurement(policy, weights, device, tooth_source=source)
    training = engine.predictor.subjects if engine.predictor else []
    check_split(shots, training)
    group = defaultdict(list)
    for s in dev:
        if s.visit == 'D1' and s.mode == 'fixed' and s.untreated_qlf:
            group[s.ref_group].append(s)
    ref = engine.references([s for g in group.values() for s in g])
    curves, registrations, used = [], [], []
    exclusions = policy.get('area_sweep_noise_exclusions', {})
    with new_output(dest, directory=True) as root:
        (root / 'regions').mkdir()
        for key, items in sorted(group.items()):
            sub, tooth, visit = key
            base = dict(subject=sub, tooth_surface=tooth, view=items[0].view)
            record = dict(**base, status='excluded', reason='', q0=ref[key].q0)
            registrations.append(record)
            try:
                if ref[key].q0 is None:
                    raise ValueError(ref[key].reason)
                four = paired_shots(items)
                ids = [s.image_id for s in four]
                record.update(dict(zip(('pre1', 'pre2', 'post1', 'post2'), ids)))
                frames = [local_frame(engine, s, ref[key]) for s in four]
                common, fraction, scores, matrices, arrays = register_four(frames, policy)
            except IMAGE_ERRORS as exc:
                record['reason'] = str(exc)
                continue
            prefix = 'regions/i_' + ids[0]
            write_mask(root / (prefix + '_common.png'), common)
            np.savez_compressed(
                root / (prefix + '.npz'),
                common=common,
                image_ids=ids,
                origins=[f.origin for f in frames],
                local_to_anchor=matrices,
                **arrays,
            )
            record.update(
                status='ok',
                reason='',
                common_pixels=int(common.sum()),
                common_fraction=fraction,
                min_outline_dice=min(scores),
                anchor_x=frames[0].origin[0],
                anchor_y=frames[0].origin[1],
                common_mask=prefix + '_common.png',
                registered_maps=prefix + '.npz',
            )
            for name in ('red', 'green'):
                values = arrays[name][:, common].mean(axis=1, dtype=np.float64)
                record['pre_mean_' + name] = float(np.median(values[:2]))
                record['post_mean_' + name] = float(np.median(values[2:]))
            curves.extend(
                dict(**base, **r)
                for r in site_curves(ids, arrays['enhancement'][:, common], grid, exclusions)
            )
            used.extend(ids)
        subjects, cohort = summarize(curves)
        band = select_band(cohort)
        t = band[(len(band) - 1) // 2] if band else None
        role = 'development_candidate' if band else 'descriptive_example_only'
        actual = t if band else example
        folds = []
        for sub in sorted({s.subject for s in dev}):
            _, training_curve = summarize([r for r in curves if r['subject'] != sub])
            other_band = select_band(training_curve)
            cut = other_band[(len(other_band) - 1) // 2] if other_band else None
            held = next((r for r in subjects if r['subject'] == sub and r['threshold_pct'] == cut), {})
            folds.append(
                dict(
                    held_out=sub,
                    training_band=','.join(map(str, other_band)),
                    threshold_pct=cut,
                    held_surfaces=held.get('surfaces', 0),
                    held_drop_pp=held.get('drop_pp'),
                    status=(
                        'evaluated' if held else 'no_held_sites' if other_band else 'no_training_band'
                    ),
                )
            )
        reg_columns = [
            'subject',
            'tooth_surface',
            'view',
            'status',
            'reason',
            'q0',
            'pre1',
            'pre2',
            'post1',
            'post2',
            'common_pixels',
            'common_fraction',
            'min_outline_dice',
            'anchor_x',
            'anchor_y',
            'common_mask',
            'registered_maps',
            'pre_mean_red',
            'post_mean_red',
            'pre_mean_green',
            'post_mean_green',
        ]
        write_csv(root / 'registration.csv', registrations, reg_columns)
        write_csv(
            root / 'site_curves.csv',
            curves,
            [
                'subject',
                'tooth_surface',
                'view',
                'threshold_pct',
                'pre1_pct',
                'pre2_pct',
                'post1_pct',
                'post2_pct',
                'pre_pct',
                'post_pct',
                'drop_pp',
                'pre_pair_diff_pp',
                'post_pair_diff_pp',
                'noise_pp',
            ],
        )
        write_csv(
            root / 'subject_curves.csv',
            subjects,
            ['subject', 'threshold_pct', 'surfaces', 'pre_pct', 'post_pct', 'drop_pp', 'noise_pp'],
        )
        write_csv(
            root / 'cohort_curve.csv',
            cohort,
            [
                'threshold_pct',
                'subjects',
                'surfaces',
                'pre_pct',
                'post_pct',
                'drop_pp',
                'noise_pp',
                'positive_subjects',
            ],
        )
        write_csv(root / 'leave_one_subject_out.csv', folds)
        outcome = dict(
            candidate_pct=t,
            candidate_band_pct=band,
            report_threshold_pct=actual,
            threshold_role=role,
            registered_surfaces=sum(r['status'] == 'ok' for r in registrations),
            attempted_surfaces=len(registrations),
            development_subjects=sorted({s.subject for s in dev}),
            grid_pct=grid.tolist(),
            rule='subject_equal_majority_positive_drop_above_repeat_noise_longest_stable_window_min_3_v1',
        )
        dump(root / 'selection.json', outcome)
        method = dict(
            format='stage2-red-v1',
            settings=policy,
            threshold_pct=actual,
            threshold_role=role,
            threshold_method='paired_fixed_common_area_v1',
            selection=outcome,
            tooth_source=source,
            weight_sha256=sha(weights) if weights else None,
            development_subjects=sorted({s.subject for s in dev} | set(training)),
            calibration_images=used,
            sam_method=sam_method,
        )
        dump(root / 'analysis_method.json', method)
    return outcome
