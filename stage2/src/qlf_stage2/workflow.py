"""Apply a frozen model, calibration and QC policy to a new acquisition index."""

from pathlib import Path

import numpy as np

from .files import dump, load, sha, write_csv
from .analysis import participants_and_cohort, positions, surfaces
from .data import COLUMNS, new_output, read_rgb, write_mask
from .sam_teeth import manifest_method
from .measurement import (
    IMAGE_ERRORS,
    Measurement,
    Reference,
    annotated_red,
    check_split,
    usable_pixels,
    write_references,
)


def export_table(path, rows, columns):
    # Include optional fields even if all pairs failed, and keep stable core columns first.
    columns = list(dict.fromkeys([*columns, *(k for row in rows for k in row)]))
    write_csv(path, rows, columns)


def score_label(shot, frame, red, rfp):
    label, area = annotated_red(shot, frame)
    predicted, truth = int(red.sum()), int(label.sum())
    hits = int((red & label).sum())
    manual_rfp = 100 * truth / area
    return dict(
        status='ok',
        reason='',
        truth_pixels=truth,
        manual_valid_pixels=area,
        manual_rfp_pct=manual_rfp,
        predicted_rfp_pct=rfp,
        rfp_abs_error_pp=abs(rfp - manual_rfp),
        red_dice=2 * hits / (predicted + truth) if predicted + truth else None,
    )


def process_frames(shots, engine, refs, threshold, root):
    frames, validation = {}, []
    for s in shots:
        row = dict(**s.metadata(), status='context', qc_reason=s.reason)
        frames[s.image_id] = row
        if s.visit == 'D2' and s.disclosure == 'disclosed' and s.mode == 'fixed' and s.brush == 'pre':
            row['status'] = 'disclosure_excluded'
            if s.qc != 'pass':
                row['qc_reason'] = s.reason or s.qc
                continue
            try:
                rgb = read_rgb(s.path)
                usable = usable_pixels(s, rgb, engine.policy['clip_at'])
                if usable.sum() < engine.policy['min_valid_pixels']:
                    raise ValueError('显色图有效像素不足')
                row.update(status='disclosure_ready', qc_reason='')
            except IMAGE_ERRORS as exc:
                row['qc_reason'] = str(exc)
            continue
        if not s.untreated_qlf:
            continue
        ref = refs.get(s.ref_group, Reference())
        row.update(
            reference_id=ref.image_id,
            reference_id_2=ref.second_image_id,
            reference_mode=ref.method,
            reference_mask=ref.mask_path,
            reference_pixels=ref.pixels,
            q0=ref.q0,
            scale=ref.scale,
            threshold_pct=threshold,
        )
        evaluate = s.split == 'validation' and s.masks['red_label'] is not None
        score = dict(subject=s.subject, tooth_surface=s.tooth_surface, image_id=s.image_id)
        try:
            f, e = engine.measure(s, ref)
        except IMAGE_ERRORS as exc:
            row.update(status='excluded', qc_reason=str(exc))
            if evaluate:
                validation.append(dict(**score, status='excluded', reason=str(exc)))
            continue
        red = np.zeros_like(f.valid)
        red[f.valid] = e[f.valid].astype(np.float64) > threshold
        n, nr = int(f.valid.sum()), int(red.sum())
        location = Path('frames') / ('i_' + s.image_id)
        folder = root / location
        folder.mkdir(parents=True)
        for key, mask in [('tooth', f.tooth), ('valid', f.valid), ('red', red)]:
            write_mask(folder / (key + '.png'), mask)
            row[key + '_path'] = (location / (key + '.png')).as_posix()
        np.savez_compressed(
            folder / 'maps.npz',
            enhancement=e,
            red=np.where(f.valid, f.red, np.nan).astype(np.float32),
            green=np.where(f.valid, f.green, np.nan).astype(np.float32),
        )
        rfp = 100 * nr / n
        row.update(
            status='ok',
            qc_reason='',
            valid_pixels=n,
            red_pixels=nr,
            rfp_pct=rfp,
            mean_e=float(np.mean(e[f.valid], dtype=np.float64)),
            mean_r=float(f.red[f.valid].mean()),
            mean_g=float(f.green[f.valid].mean()),
            maps_path=(location / 'maps.npz').as_posix(),
        )
        if evaluate:
            try:
                score.update(score_label(s, f, red, rfp))
            except IMAGE_ERRORS as exc:
                score.update(status='excluded', reason=str(exc))
            validation.append(score)
    return frames, validation


def analyze(shots, manifest, lock_file, weights, dest, device):
    lock = load(lock_file)
    if lock.get('format') != 'stage2-red-v1' or lock.get('tooth_source') not in ('unet', 'manual', 'sam2'):
        raise ValueError('请输入 Stage 2 calibrate 生成的锁定参数文件')
    if bool(weights) != (lock['tooth_source'] == 'unet') or (
        weights and sha(weights) != lock['weight_sha256']
    ):
        raise ValueError('牙面来源或模型权重与阈值开发时不同')
    if lock['tooth_source'] == 'sam2' and (
        not lock.get('sam_method') or manifest_method(shots) != lock['sam_method']
    ):
        raise ValueError('SAM 分割方法或权重与标定时不同')
    check_split(shots, lock['development_subjects'])
    policy = lock['settings']
    engine = Measurement(policy, weights, device, tooth_source=lock['tooth_source'])
    refs = engine.references(shots)
    with new_output(dest, directory=True) as root:
        (root / 'pairs').mkdir()
        frames, validation = process_frames(shots, engine, refs, lock['threshold_pct'], root)
        pos = positions(shots, frames, policy['min_position_frames'])
        teeth, pairs = surfaces(shots, frames, pos, validation, root, policy)
        people, cohort = participants_and_cohort(teeth)
        inputs = [
            dict(**s.metadata(), **{k: str(v) if v else '' for k, v in s.masks.items()}) for s in shots
        ]
        write_csv(root / 'index.csv', inputs, COLUMNS)
        write_references(root / 'references.csv', refs)
        export_table(
            root / 'frames.csv',
            list(frames.values()),
            (
                'image_id',
                'subject',
                'visit',
                'tooth_surface',
                'status',
                'qc_reason',
                'reference_id',
                'q0',
                'valid_pixels',
                'red_pixels',
                'mean_e',
                'mean_r',
                'mean_g',
                'rfp_pct',
                'tooth_path',
                'valid_path',
                'red_path',
                'maps_path',
            ),
        )
        export_table(
            root / 'positions.csv',
            pos,
            (
                'subject',
                'tooth_surface',
                'split',
                'brush',
                'mode',
                'position',
                'frames',
                'rgb_frames',
                'valid_frames',
                'status',
                'rfp_pct',
                'frame_pair_abs_diff_pp',
                'view',
                'image_ids',
                'rgb_image_ids',
                'used_ids',
            ),
        )
        export_table(
            root / 'spatial_pairs.csv',
            pairs,
            (
                'subject',
                'tooth_surface',
                'analysis',
                'target_id',
                'source_id',
                'status',
                'reason',
                'common_pixels',
                'outline_dice',
                'overlap_pixels',
                'qlf_pixels',
                'stain_pixels',
                'supported_pct',
                'detected_pct',
                'dice',
                'overlay_path',
                'source_to_target',
            ),
        )
        export_table(
            root / 'validation.csv',
            validation,
            (
                'subject',
                'tooth_surface',
                'image_id',
                'status',
                'reason',
                'manual_rfp_pct',
                'predicted_rfp_pct',
                'red_dice',
                'rfp_abs_error_pp',
            ),
        )
        write_csv(root / 'surfaces.csv', teeth)
        write_csv(root / 'subjects.csv', people)
        write_csv(root / 'cohort.csv', cohort)
        dump(root / 'locked_method.json', lock)
        summary = dict(
            output=str(Path(dest).resolve()),
            method=policy['version'],
            tooth_source=lock['tooth_source'],
            manifest_sha256=sha(manifest),
            lock_sha256=sha(lock_file),
            images=len(shots),
            qlf_measured=sum(r['status'] == 'ok' for r in frames.values()),
            qlf_excluded=sum(r['status'] == 'excluded' for r in frames.values()),
            usable_positions=sum(p['status'] == 'ok' for p in pos),
            surfaces_with_paired_capture_readings=sum(
                t['handheld_minus_fixed_rfp_pp'] is not None for t in teeth
            ),
            surfaces_with_reposition_sd_comparison=sum(t['repeatability_status'] == 'ok' for t in teeth),
            surfaces=len(teeth),
            subjects=len(people),
            valid_disclosure_pairs=sum(t['disclosure_status'] == 'ok' for t in teeth),
            scored_validation_frames=sum(v['status'] == 'ok' for v in validation),
            cohort_ci='subject percentile bootstrap, 2000 resamples, seed 7301',
        )
        dump(root / 'summary.json', summary)
    return summary
