"""Pair stained white-light images with fluorescence from the same V2 session."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .data import write_mask
from .spatial import align, warp


def magenta(bgr):
    b, g, r = bgr.astype(np.float32).transpose(2, 0, 1)
    score = (np.minimum(r, b) - g) / np.maximum(r + g + b, 1)
    return cv2.medianBlur(score, 3)


def red_area(bgr, q0, threshold):
    red = bgr[:, :, 2].astype(np.float64)
    return 100 * red > (100 + threshold) * q0 * bgr[:, :, 1]


def overlap_metrics(red, stain):
    n_red, n_stain = (int(m.sum()) for m in (red, stain))
    hit = int((red & stain).sum())
    union = n_red + n_stain - hit
    return dict(
        red_pixels=n_red,
        stain_pixels=n_stain,
        intersection_pixels=hit,
        union_pixels=union,
        qlf_supported_pct=100 * hit / n_red if n_red else None,
        stain_detected_pct=100 * hit / n_stain if n_stain else None,
        dice=2 * hit / (n_red + n_stain) if union else None,
        iou=hit / union if union else None,
    )


def disclosure_pair(qlf, stained, control, q0, threshold, folder):
    cutoff = max(0., float(np.quantile(magenta(control.bgr)[control.mask], .99)))
    stain = stained.mask & (magenta(stained.bgr) > cutoff)
    matrix, common, alignment = align(
        stained.mask,
        qlf.mask,
        stained.mask,
        qlf.mask,
        {"max_rotation_deg": 20., "min_outline_dice": 0., "min_common_fraction": 0.},
    )
    red = common & red_area(qlf.bgr, q0, threshold)
    registered = common & (warp(stain.astype(np.uint8), matrix, common.shape) > 0)
    hit = red & registered
    counts = overlap_metrics(red, registered)
    pair_dir = Path(folder) / qlf.image_id
    pair_dir.mkdir(parents=True)
    for name, mask in (("common", common), ("red", red), ("stain", registered), ("intersection", hit)):
        write_mask(pair_dir / f"{name}.png", mask)
    rgb = np.rint(cv2.cvtColor(qlf.bgr, cv2.COLOR_BGR2RGB)).astype(np.uint8)
    for mask, color in (
        (red & ~registered, (245, 92, 48)),
        (registered & ~red, (67, 151, 240)),
        (hit, (255, 219, 54)),
    ):
        rgb[mask] = np.rint(.30 * rgb[mask] + .70 * np.array(color)).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(qlf.mask.astype(np.uint8))
    Image.fromarray(rgb[y:y+h, x:x+w]).save(pair_dir / "overlay.png")
    return dict(
        view=qlf.view,
        frame=qlf.frame,
        qlf_image=qlf.image_id,
        stain_image=stained.image_id,
        control_image=control.image_id,
        q0=q0,
        threshold_pct=threshold,
        magenta_cutoff=cutoff,
        **alignment,
        **counts,
        overlay=f"experiment_3_maps/{qlf.image_id}/overlay.png",
    )
