"""Anatomical registration. Red fluorescence and stain labels never drive alignment."""

import json
import math

import cv2
import numpy as np
from PIL import Image

from .data import read_mask, read_rgb, write_mask
from .measurement import IMAGE_ERRORS, supplied_tooth, usable_pixels


def homogeneous(affine):
    """Lift a 2-by-3 affine transform so that native/canonical transforms can be composed."""
    matrix = np.asarray(affine, dtype=float)
    return np.vstack((matrix, [0.0, 0.0, 1.0])) if matrix.shape == (2, 3) else matrix.copy()


def warp(array, matrix, shape):
    return cv2.warpAffine(array, matrix[:2], (shape[1], shape[0]), flags=cv2.INTER_NEAREST)


def outline_geometry(mask):
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    if min(w, h) < 3:
        raise ValueError('轮廓像素不足，无法配准')
    return x, y, w, h


def canonical_outline(mask, box, scale, size):
    x, y, w, h = box
    mat = homogeneous(
        [[scale, 0, size / 2 - scale * (x + (w - 1) / 2)], [0, scale, size / 2 - scale * (y + (h - 1) / 2)]]
    )
    canvas = warp(mask.astype(np.float32), mat, (size, size))
    return cv2.GaussianBlur(canvas, (0, 0), 2), mat


def align(source, target, source_valid, target_valid, policy):
    """Similarity transform from source native pixels to target native pixels."""
    sa, sb = int(source.sum()), int(target.sum())
    box_a, box_b = outline_geometry(source), outline_geometry(target)
    size = 192
    # Equalise silhouette areas. A rotated tooth can have a different bounding-box width.
    side = 0.8 * size * min(math.sqrt(sa) / max(box_a[2:]), math.sqrt(sb) / max(box_b[2:]))
    a, ca = canonical_outline(source, box_a, side / math.sqrt(sa), size)
    b, cb = canonical_outline(target, box_b, side / math.sqrt(sb), size)
    identity = np.eye(2, 3, dtype=np.float32)
    candidates = [identity]
    try:
        _, ecc = cv2.findTransformECC(
            a,
            b,
            identity.copy(),
            cv2.MOTION_EUCLIDEAN,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-6),
        )
        if np.isfinite(ecc).all():
            candidates.append(ecc)
    except cv2.error:
        pass  # The outline-centred solution is still scored independently.
    best = None
    for candidate in candidates:
        angle = math.degrees(math.atan2(candidate[1, 0], candidate[0, 0]))
        if abs(angle) > policy['max_rotation_deg']:
            continue
        matrix = np.linalg.inv(cb) @ homogeneous(candidate) @ ca
        moved = warp(source.astype(np.uint8), matrix, target.shape) != 0
        area_scale = np.linalg.det(matrix[:2, :2])
        # Include projected area outside the target canvas in the denominator.
        area = max(moved.sum(), sa * area_scale)
        dice = float(2 * (moved & target).sum() / (area + sb))
        if best is None or dice > best[0]:
            best = dice, matrix, area_scale
    dice, matrix, area_scale = best
    common = target_valid & (warp(source_valid.astype(np.uint8), matrix, target.shape) != 0)
    fraction = float(common.sum() / max(source_valid.sum() * area_scale, target_valid.sum(), 1))
    info = dict(
        outline_dice=dice,
        common_fraction=min(fraction, 1.0),
        common_pixels=int(common.sum()),
        source_to_target=json.dumps(matrix[:2].tolist()),
    )
    if dice < policy['min_outline_dice'] or not common.any() or fraction < policy['min_common_fraction']:
        raise ValueError(f'配准未通过，轮廓 Dice={dice:.4f}，共同有效比例={fraction:.4f}')
    return matrix, common, info


def saved_mask(root, frame, key, shape):
    return read_mask(root / frame[key], shape)


def first(items):
    return min(items, key=lambda s: s.capture_order, default=None)


def stain_pair(shots, frames, root, policy):
    relevant = [s for s in shots if s.visit == 'D2' and s.brush == 'pre' and s.mode == 'fixed']
    qlf = first(s for s in relevant if s.untreated_qlf and frames[s.image_id]['status'] == 'ok')
    dye = first(s for s in relevant if frames[s.image_id]['status'] == 'disclosure_ready')
    result = dict(
        analysis='disclosure',
        target_id=qlf.image_id if qlf else '',
        source_id=dye.image_id if dye else '',
        status='missing',
    )
    if not qlf or not dye:
        return dict(**result, reason='缺少第二天合格未显色 QLF 或显色图')
    try:
        qr = frames[qlf.image_id]
        base = read_rgb(qlf.path)
        shape = base.shape[:2]
        qt = saved_mask(root, qr, 'tooth_path', shape)
        qv = saved_mask(root, qr, 'valid_path', shape)
        red = saved_mask(root, qr, 'red_path', shape)
        rgb = read_rgb(dye.path)
        tooth = supplied_tooth(dye, rgb.shape[:2])
        dv = tooth & usable_pixels(dye, rgb, policy['clip_at'])
        stain = read_mask(dye.masks['stain_mask'], tooth.shape)
        if (stain & ~tooth).any():
            raise ValueError('显色标注超出显色图的目标牙面')
        matrix, common, info = align(tooth, qt, dv, qv, policy)
    except IMAGE_ERRORS as exc:
        result.update(status='failed', reason=str(exc))
        return result
    stain = common & (warp(stain.astype(np.uint8), matrix, shape) != 0)
    red &= common
    hit = red & stain
    nh, nr, ns = int(hit.sum()), int(red.sum()), int(stain.sum())
    rgb = (np.clip(base, 0, 255) * 0.35).astype(np.uint8)
    rgb[common] = np.clip(base[common], 0, 255).astype(np.uint8)
    rgb[red], rgb[stain], rgb[hit] = (235, 70, 40), (40, 150, 245), (255, 215, 0)
    overlay = f'pairs/i_{qlf.image_id}_overlay.png'
    common_path = f'pairs/i_{qlf.image_id}_common.png'
    Image.fromarray(rgb).save(root / overlay)
    write_mask(root / common_path, common)
    result.update(
        **info,
        status='ok',
        reason='',
        overlap_pixels=nh,
        qlf_pixels=nr,
        stain_pixels=ns,
        supported_pct=100 * nh / nr if nr else None,
        detected_pct=100 * nh / ns if ns else None,
        dice=2 * nh / (nr + ns) if nr + ns else None,
        overlay_path=overlay,
        common_path=common_path,
    )
    return result


def brush_roi_pair(shots, frames, root, policy):
    pre = [
        s
        for s in shots
        if s.masks['roi_mask']
        and s.visit == 'D1'
        and s.mode == 'fixed'
        and s.brush == 'pre'
        and s.untreated_qlf
    ]
    if not pre:
        return None
    post = first(
        s
        for s in shots
        if s.visit == 'D1'
        and s.mode == 'fixed'
        and s.brush == 'post'
        and s.untreated_qlf
        and frames[s.image_id]['status'] == 'ok'
    )
    target = pre[0]
    result = dict(analysis='brush_roi', target_id=target.image_id, source_id=post.image_id if post else '')
    if len(pre) != 1 or not post or frames[target.image_id]['status'] != 'ok':
        return dict(**result, status='missing', reason='同一区域分析需要一张预指定的合格刷前图和合格刷后图')
    a, b = frames[post.image_id], frames[target.image_id]
    try:
        with np.load(root / a['maps_path']) as am, np.load(root / b['maps_path']) as bm:
            av, bv = np.isfinite(am['enhancement']), np.isfinite(bm['enhancement'])
            at = saved_mask(root, a, 'tooth_path', av.shape)
            bt = saved_mask(root, b, 'tooth_path', bv.shape)
            matrix, common, info = align(at, bt, av, bv, policy)
            roi = common & read_mask(target.masks['roi_mask'], bv.shape)
            if not roi.any():
                raise ValueError('预指定区域无共同有效像素')
            result.update(**info, roi_pixels=int(roi.sum()))
            for channel, key in [('enhancement', 'e'), ('red', 'r')]:
                before = float(bm[channel][roi].mean(dtype=np.float64))
                after = float(warp(am[channel], matrix, bv.shape)[roi].mean(dtype=np.float64))
                result.update({f'pre_{key}': before, f'post_{key}': after, f'drop_{key}': before - after})
    except IMAGE_ERRORS as exc:
        return dict(**result, status='failed', reason=str(exc))
    roi_path = f'pairs/i_{target.image_id}_brush_roi.png'
    write_mask(root / roi_path, roi)
    return dict(**result, status='ok', reason='', common_path=roi_path)
