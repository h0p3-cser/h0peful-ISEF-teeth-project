"""Multi-point SAM masks for the V2 tooth-arch photographs."""

from pathlib import Path

import cv2
import numpy as np

from .data import read_bgr, write_mask


def supported_mask(raw, points):
    """Preserve each foreground component supported by a tooth prompt."""
    _, labels = cv2.connectedComponents(raw.astype(np.uint8), connectivity=8)
    anchors = np.unique(labels[points[:, 1], points[:, 0]])
    supported = np.isin(labels, anchors[anchors != 0])
    if not supported.any():
        raise ValueError("SAM 掩膜与所有牙面提示点错开")
    background = np.pad((~supported).astype(np.uint8), 1, constant_values=1)
    cv2.floodFill(background, None, (0, 0), 2, flags=4)
    return background[1:-1, 1:-1] != 2


def predict_arch(model, bgr, prompt):
    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = np.asarray(prompt["box"], dtype=int)
    pos = np.asarray(prompt["positive"], dtype=int)
    neg = np.asarray(prompt["negative"], dtype=int).reshape(-1, 2)
    points = np.concatenate((pos, neg))
    if (
        not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h)
        or not len(pos)
        or np.any(points < 0)
        or np.any(points >= (w, h))
    ):
        raise ValueError("牙弓提示框或提示点超出原图")
    pad = max(x1 - x0, y1 - y0) // 6
    left = max(0, min(x0, int(points[:, 0].min())) - pad)
    top = max(0, min(y0, int(points[:, 1].min())) - pad)
    right = min(w, max(x1, int(points[:, 0].max()) + 1) + pad)
    bottom = min(h, max(y1, int(points[:, 1].max()) + 1) + pad)
    local_points = points - (left, top)
    crop = np.ascontiguousarray(bgr[top:bottom, left:right])
    result = model.predict(
        crop,
        bboxes=[[int(x0-left), int(y0-top), int(x1-left), int(y1-top)]],
        points=[local_points.tolist()],
        labels=[[1] * len(pos) + [0] * len(neg)],
        device="cpu",
        imgsz=1024,
        conf=0.0,
        retina_masks=True,
        verbose=False,
        save=False,
    )[0]
    if result.masks is None or len(result.masks.data) != 1:
        raise ValueError("SAM 未返回根据牙弓提示生成的单个掩膜")
    raw = result.masks.data[0].cpu().numpy() > 0
    if raw.shape != crop.shape[:2]:
        raise ValueError("SAM 掩膜尺寸与原图裁剪不符")
    fixed = supported_mask(raw, local_points[:len(pos)])
    mask = np.zeros((h, w), dtype=bool)
    mask[top:bottom, left:right] = fixed
    return mask


def generate_arch_masks(bundle, images, prompts, weights, destination):
    """Generate masks in native coordinates using the recorded anatomical prompts."""
    import torch
    from ultralytics import SAM

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = SAM(str(weights))
    masks = {}
    for image in images:
        image_id = image["image_id"]
        try:
            mask = predict_arch(model, read_bgr(bundle / image["path"]), prompts[image_id])
        except (KeyError, ValueError) as error:
            raise ValueError(f"{image_id}: {error}") from error
        path = destination / f"{image_id}.png"
        write_mask(path, mask)
        masks[image_id] = path
    return masks
