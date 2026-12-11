"""Per-surface reference, signed enhancement map and development-only calibration."""

from collections import defaultdict
from dataclasses import asdict, dataclass, fields

import cv2
import numpy as np

from .files import dump, sha, write_csv
from .data import box_slice, new_output, read_mask, read_rgb, settings
from .sam_teeth import manifest_method, read_sam_mask


IMAGE_ERRORS = (ValueError, OSError, cv2.error)


def check_split(shots, development):
    overlap = {s.subject for s in shots if s.split != 'dev'} & set(development)
    if overlap:
        raise ValueError('已用于开发的受试者进入验证或研究组：' + ', '.join(sorted(overlap)))


def usable_pixels(shot, rgb, clip):
    usable = rgb.max(axis=2) < clip
    if shot.masks['exclude_mask']:
        usable &= ~read_mask(shot.masks['exclude_mask'], usable.shape)
    return usable


def manual_tooth(shot, shape):
    tooth = read_mask(shot.masks['tooth_mask'], shape)
    crop = box_slice(shot, shape)
    if not tooth.any() or tooth[crop].sum() != tooth.sum():
        raise ValueError('牙面掩膜为空或超出目标框')
    return tooth


def supplied_tooth(shot, shape, source=None):
    if source == 'sam2' or (
        source is None and not shot.masks['tooth_mask'] and shot.masks.get('sam_tooth_mask')
    ):
        return read_sam_mask(shot, shape)
    return manual_tooth(shot, shape)


@dataclass
class Frame:
    tooth: np.ndarray
    usable: np.ndarray
    valid: np.ndarray
    red: np.ndarray
    green: np.ndarray
    scale: str

    def enhancement(self, q0):
        signal = np.full(self.valid.shape, np.nan, dtype=np.float32)
        signal[self.valid] = 100 * (self.red[self.valid] / self.green[self.valid] / q0 - 1)
        return signal


@dataclass
class Reference:
    image_id: str = ''
    mask_path: str = ''
    scale: str = ''
    q0: float | None = None
    pixels: int = 0
    reason: str = '本牙面本访次未指定洁净参考区'
    method: str = 'clean_roi'
    second_image_id: str = ''
    first_median: float | None = None
    second_median: float | None = None


def write_references(path, refs):
    columns = ['subject', 'tooth_surface', 'visit', *(f.name for f in fields(Reference))]
    rows = [dict(subject=g[0], tooth_surface=g[1], visit=g[2], **asdict(ref)) for g, ref in refs.items()]
    write_csv(path, rows, columns)


class Measurement:
    def __init__(self, policy, weights=None, device='auto', *, tooth_source=None):
        self.policy = policy
        self.tooth_source = tooth_source
        self.predictor = None
        if weights is not None:
            from .model import Predictor

            self.predictor = Predictor(weights, device)

    def frame(self, shot):
        cal = self.policy['profiles'].get(shot.calibration_id)
        if cal is None:
            raise ValueError('缺少匹配的相机校准配置')
        rgb = read_rgb(shot.path)
        if self.predictor:
            tooth = self.predictor(shot, rgb)
        else:
            tooth = supplied_tooth(shot, rgb.shape[:2], self.tooth_source)
        channels = rgb[:, :, :2].astype(np.float64)
        if cal['transfer'] == 'srgb_linear':
            unit = channels / 255
            channels = 255 * np.where(unit <= 0.04045, unit / 12.92, ((unit + 0.055) / 1.055) ** 2.4)
        red = channels[:, :, 0] * cal['r_gain'] + cal['r_offset']
        green = channels[:, :, 1] * cal['g_gain'] + cal['g_offset']
        usable = usable_pixels(shot, rgb, self.policy['clip_at'])
        usable &= np.isfinite(green) & np.isfinite(red) & (green > self.policy['min_green']) & (red >= 0)
        valid = tooth & usable
        if valid.sum() < self.policy['min_valid_pixels']:
            raise ValueError('目标牙面有效像素不足')
        return Frame(tooth, usable, valid, red, green, cal['scale'])

    def references(self, shots):
        mode = self.policy.get('reference_mode', 'clean_roi')
        if mode == 'post_brush_fixed':
            groups = defaultdict(list)
            for shot in shots:
                groups[shot.ref_group].append(shot)
            return {key: self.post_brush_reference(group) for key, group in groups.items()}
        if mode != 'clean_roi':
            raise ValueError(f'无法识别参考方法 {mode}')
        refs = {}
        for shot in shots:
            if not shot.masks['clean_mask']:
                continue
            if not shot.untreated_qlf or shot.ref_group in refs:
                raise ValueError(f'洁净参考须为每人每牙面每访次唯一一张未显色 QLF：{shot.image_id}')
            ref = Reference(shot.image_id, str(shot.masks['clean_mask']))
            refs[shot.ref_group] = ref
            try:
                if shot.qc != 'pass':
                    raise ValueError(shot.reason or shot.qc)
                f = self.frame(shot)
                pixels = read_mask(shot.masks['clean_mask'], f.valid.shape) & f.valid
                ref.pixels = int(pixels.sum())
                if ref.pixels < self.policy['min_reference_pixels']:
                    raise ValueError('洁净参考区有效像素不足')
                q0 = float(np.median(f.red[pixels] / f.green[pixels]))
                if not np.isfinite(q0) or q0 <= 0:
                    raise ValueError('洁净参考区红绿比无效')
                ref.q0, ref.scale, ref.reason = q0, f.scale, ''
            except IMAGE_ERRORS as exc:
                ref.reason = f'洁净参考区无法使用：{exc}'
        return refs

    def post_brush_reference(self, group):
        candidates = sorted(
            (s for s in group if s.untreated_qlf and s.brush == 'post' and s.mode == 'fixed'),
            key=lambda s: s.capture_order,
        )
        ref = Reference(method='post_brush_fixed', reason='本访次没有刷后固定未显色 QLF')
        if not candidates:
            return ref
        first_by_position_scale = {}
        seen_files = set()
        problems = []
        for shot in candidates:
            try:
                if shot.qc != 'pass':
                    raise ValueError(shot.reason or shot.qc)
                fingerprint = sha(shot.path)
                if fingerprint in seen_files:
                    raise ValueError('重复文件')
                frame = self.frame(shot)
                n = int(frame.valid.sum())
                if n < self.policy['min_reference_pixels']:
                    raise ValueError('刷后参考牙面有效像素不足')
                q = float(np.median(frame.red[frame.valid] / frame.green[frame.valid]))
                if not np.isfinite(q) or q <= 0:
                    raise ValueError('刷后参考牙面的红绿比无效')
            except IMAGE_ERRORS as exc:
                problems.append(f'{shot.image_id} ({exc})')
                continue
            seen_files.add(fingerprint)
            key = (shot.position, frame.scale)
            if key not in first_by_position_scale:
                first_by_position_scale[key] = shot, q, n
                continue
            first, q_first, n_first = first_by_position_scale[key]
            if first.frame == shot.frame:
                problems.append(f'{shot.image_id} (与首张帧号相同)')
                continue
            return Reference(
                image_id=first.image_id,
                second_image_id=shot.image_id,
                method='post_brush_fixed',
                first_median=q_first,
                second_median=q,
                q0=(q_first + q) / 2,
                pixels=n_first + n,
                scale=frame.scale,
                reason='',
            )
        ref.reason = '同一定位需要两张同尺度且通过质控的独立刷后固定未显色 QLF'
        if problems:
            ref.reason += '。' + '、'.join(problems)
        return ref

    def measure(self, shot, reference):
        if shot.qc != 'pass':
            raise ValueError(shot.reason or shot.qc)
        if reference.q0 is None:
            raise ValueError(reference.reason)
        f = self.frame(shot)
        if f.scale != reference.scale:
            raise ValueError('照片与该牙面参考的校准尺度不一致')
        return f, f.enhancement(reference.q0)


def annotated_red(shot, frame):
    """Independent human denominator; an omitted part of the tooth counts against prediction."""
    tooth = manual_tooth(shot, frame.valid.shape)
    label = read_mask(shot.masks['red_label'], tooth.shape)
    if (label & ~tooth).any():
        raise ValueError('人工红光标注超出人工目标牙面')
    valid = tooth & frame.usable
    if not valid.any():
        raise ValueError('人工标注牙面无有效像素')
    return label & valid, int(valid.sum())


def calibrate(shots, policy_file, weights, dest, device, *, sam_teeth=False):
    policy = settings(policy_file)
    dev = [s for s in shots if s.split == 'dev']
    tooth_source = 'sam2' if sam_teeth else ('unet' if weights else 'manual')
    sam_method = manifest_method(dev) if sam_teeth else ''
    if sam_teeth and (weights or not sam_method):
        raise ValueError('SAM 牙面模式需要开发集的 segment 掩膜和对应方法记录')
    engine = Measurement(policy, weights, device, tooth_source=tooth_source)
    training = engine.predictor.subjects if engine.predictor else []
    check_split(shots, training)
    refs = engine.references(dev)
    thresholds = np.array(sorted(set(policy['threshold_candidates_pct'])), dtype=np.float64)
    # Per subject and candidate accumulate intersection, prediction area and human area.
    counts = defaultdict(lambda: np.zeros((len(thresholds), 3), dtype=np.int64))
    used, skipped = [], {}
    for shot in dev:
        if not shot.untreated_qlf or not shot.masks['red_label'] or shot.qc != 'pass':
            continue
        try:
            f, e = engine.measure(shot, refs.get(shot.ref_group, Reference()))
            label, _ = annotated_red(shot, f)
        except IMAGE_ERRORS as exc:
            skipped[shot.image_id] = str(exc)
            continue
        all_values = np.sort(e[f.valid])
        hit_values = np.sort(e[f.valid & label])
        stats = counts[shot.subject]
        stats[:, 0] += hit_values.size - np.searchsorted(hit_values, thresholds, side='right')
        stats[:, 1] += all_values.size - np.searchsorted(all_values, thresholds, side='right')
        stats[:, 2] += int(label.sum())
        used.append(shot.image_id)
    if not counts or not any(c[0, 2] > 0 for c in counts.values()):
        raise ValueError(f'校准需要开发集内有效的人工红光阳性像素。无法测量的标注：{skipped}')
    scores = []
    for c in counts.values():
        denominator = c[:, 1] + c[:, 2]
        scores.append(np.divide(2 * c[:, 0], denominator, out=np.ones(len(c)), where=denominator > 0))
    mean_dice = np.mean(scores, axis=0)
    t = float(thresholds[np.argmax(mean_dice)])
    lock = dict(
        format='stage2-red-v1',
        settings=policy,
        threshold_pct=t,
        tooth_source=tooth_source,
        weight_sha256=sha(weights) if weights else None,
        development_subjects=sorted(set(counts) | set(training)),
        calibration_images=used,
        skipped=skipped,
        candidates=[
            dict(threshold_pct=float(x), subject_mean_dice=float(y)) for x, y in zip(thresholds, mean_dice)
        ],
    )
    if sam_teeth:
        lock['sam_method'] = sam_method
    with new_output(dest) as output:
        dump(output, lock)
    return dict(
        lock=str(dest),
        threshold_pct=t,
        used=len(used),
        skipped=len(skipped),
        development_subjects=lock['development_subjects'],
    )
