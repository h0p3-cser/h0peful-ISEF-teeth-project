"""Box-prompted single-tooth adaptation of 口内牙齿分割项目/segment_12_teeth.py."""

import html
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from .data import box_slice, new_output, read_bgr, read_mask, relative_path, write_mask
from .files import dump, load, read_csv, sha, write_csv


def target_box(shot, shape):
    if not shot.target_box:
        raise ValueError('多牙照片需在 target_box 指定目标牙的位置')
    y, x = box_slice(shot, shape)
    return x.start, y.start, x.stop, y.stop


def box_center(box):
    x0, y0, x1, y1 = box
    return (x0 + x1 - 1) // 2, (y0 + y1 - 1) // 2


def check_geometry(mask, box):
    x0, y0, x1, y1 = box
    px, py = box_center(box)
    if not mask[py, px]:
        raise ValueError('分割未包含目标牙前景点')
    area = int(mask.sum())
    area_ratio = area / ((x1 - x0) * (y1 - y0))
    inside = int(mask[y0:y1, x0:x1].sum()) / area
    # The source project's per-tooth area and box-overlap checks.
    if not 0.12 < area_ratio < 1.35 or inside < 0.75:
        raise ValueError(f'候选牙体与定位框不符（面积比 {area_ratio:.3f}，框内比例 {inside:.3f}）')
    return dict(mask_pixels=area, mask_to_box_area=area_ratio, fraction_inside_box=inside)


def read_sam_mask(shot, shape):
    mask = read_mask(shot.masks.get('sam_tooth_mask'), shape)
    check_geometry(mask, target_box(shot, shape))
    return mask


def manifest_method(shots):
    methods = {s.sam_method for s in shots if s.masks.get('sam_tooth_mask')}
    if '' in methods or len(methods) > 1:
        raise ValueError('SAM 牙面掩膜须记录一致的 sam_method')
    return next(iter(methods), '')


def tooth_context(bgr, box):
    """Keep neighbouring teeth for SAM while preserving the native pixel grid."""
    x0, y0, x1, y1 = box
    h, w = bgr.shape[:2]
    dx, dy = x1 - x0, y1 - y0
    left, top = max(0, x0 - dx), max(0, y0 - dy)
    context = bgr[top : min(h, y1 + dy), left : min(w, x1 + dx)]
    if context.dtype == np.uint16:
        context = np.rint(context / 257.0).astype(np.uint8)
    local_box = (x0 - left, y0 - top, x1 - left, y1 - top)
    return np.ascontiguousarray(context), local_box, (left, top)


def anchor_component(raw, anchor):
    """Keep the foreground component under the prompt and fill its external outline."""
    px, py = anchor
    if not raw[py, px]:
        raise ValueError('前景点未落入候选掩膜')
    _, components = cv2.connectedComponents(raw.astype(np.uint8))
    component = (components == components[py, px]).astype(np.uint8)
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(component)
    cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)
    return filled.astype(bool)


def predict_tooth(model, device, context, box, extra_background=()):
    x0, y0, x1, y1 = box
    px, py = box_center(box)
    h, w = context.shape[:2]
    dx, dy = max(2, (x1 - x0) // 6), max(2, (y1 - y0) // 6)
    outer = [(x0 - dx, py), (x1 + dx, py), (px, y0 - dy), (px, y1 + dy)]
    negatives = [(x, y) for x, y in outer if 0 <= x < w and 0 <= y < h]
    if any(not (0 <= x < w and 0 <= y < h) or (x, y) == (px, py) for x, y in extra_background):
        raise ValueError('补充背景点应在牙位局部范围内，并与前景点分开')
    reason = '模型没有输出单个牙体掩膜'
    for outer_points in ([negatives, []] if negatives else [[]]):
        background = [*extra_background, *outer_points]
        result = model.predict(
            context,
            bboxes=[list(box)],
            points=[[(px, py), *background]],
            labels=[[1] + [0] * len(background)],
            device=device,
            imgsz=1024,
            retina_masks=True,
            verbose=False,
            save=False,
        )[0]
        if result.masks is None or len(result.masks.data) != 1:
            continue
        raw = result.masks.data[0].cpu().numpy() > 0
        if raw.shape != (h, w):
            raise ValueError('模型返回的掩膜与输入区域尺寸不符')
        try:
            mask = anchor_component(raw, (px, py))
            stats = check_geometry(mask, box)
            if any(mask[y, x] for x, y in extra_background):
                raise ValueError('候选轮廓仍包含已标出的邻牙或背景点')
        except ValueError as exc:
            reason = str(exc)
            continue
        return mask, stats
    raise ValueError(reason)


def load_sam(weights, requested_device):
    if not weights.is_file():
        raise FileNotFoundError(f'找不到本地 SAM 权重 {weights}')
    try:
        from ultralytics import SAM
    except ImportError as exc:
        raise ImportError('牙齿分割需要安装 Stage 2 的 sam 可选依赖') from exc
    from .model import device_for

    return SAM(str(weights)), str(device_for(requested_device))


def save_preview(file, context, mask, box, orientation):
    """Pair the unmodified local view with the contour, upright for visual inspection."""
    rgb = cv2.cvtColor(context, cv2.COLOR_BGR2RGB)
    annotated = rgb.copy()
    if mask is not None:
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        width = max(2, round(max(rgb.shape[:2]) / 240))
        cv2.drawContours(annotated, contours, -1, (24, 57, 63), width + 2)
        cv2.drawContours(annotated, contours, -1, (79, 255, 218), width)
    else:
        x0, y0, x1, y1 = box
        cv2.rectangle(annotated, (x0, y0), (x1 - 1, y1 - 1), (255, 185, 62), 3)
    views = []
    for array in (rgb, annotated):
        image = Image.fromarray(array)
        image.getexif()[274] = orientation
        image = ImageOps.exif_transpose(image)
        image.thumbnail((410, 320), Image.Resampling.LANCZOS)
        views.append(image)
    w, h = views[0].size
    pair = Image.new('RGB', (w * 2 + 4, h), 'white')
    pair.paste(views[0], (0, 0))
    pair.paste(views[1], (w + 4, 0))
    pair.save(file, quality=91)


def write_gallery(path, records):
    cards = []
    for row in records:
        name = html.escape(row['image_id'])
        preview = html.escape(row['preview'], quote=True)
        picture = f'<a href="{preview}"><img loading="lazy" src="{preview}" alt="{name}"></a>' if preview else ''
        caption = html.escape(row['tooth_surface'] + '　' + (row['reason'] or '单牙候选轮廓'))
        cards.append(f'<figure>{picture}<figcaption>{name}<br>{caption}</figcaption></figure>')
    path.write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1"><title>Stage 2 单牙分割复核</title>'
        '<style>body{font:16px/1.6 system-ui,sans-serif;margin:24px;color:#183b40}main{display:grid;'
        'grid-template-columns:repeat(auto-fit,minmax(min(100%,410px),1fr));gap:18px}figure{margin:0}'
        'img{width:100%;display:block}figcaption{overflow-wrap:anywhere}</style>'
        '<h1>Stage 2 单牙分割复核</h1><p>每组左侧为原图局部，右侧青线为分割出的牙冠轮廓。'
        '橙框表示只定位到了目标范围。点击图片可放大。</p><main>'
        + ''.join(cards) + '</main></html>',
        encoding='utf-8',
    )


def segment_manifest(shots, manifest, weights, dest, device, *, background_points=None):
    dest = Path(dest).resolve()
    hints = load(background_points) if background_points else {}
    if not isinstance(hints, dict) or hints.keys() - {s.image_id for s in shots}:
        raise ValueError('背景提示文件应按本次清单的 image_id 建立映射')
    for image_id, points in hints.items():
        if not isinstance(points, list) or any(
            not isinstance(pt, list) or len(pt) != 2 or not all(type(v) is int for v in pt) for pt in points
        ):
            raise ValueError(f'{image_id} 的背景点应使用原图整数坐标 [[x,y], ...]')
    with new_output(dest, directory=True) as root:
        model, device = load_sam(weights, device)
        fingerprint = sha(weights)
        release = version('ultralytics')
        method = f'sam2-single-tooth-v1:{release}:{fingerprint}'
        (root / 'masks').mkdir()
        (root / 'previews').mkdir()
        if hints:
            dump(root / 'background_points.json', hints)
        inputs = {r['image_id'].strip(): r for r in read_csv(manifest)}
        records = []
        for shot in shots:
            row = inputs[shot.image_id]
            row['path'] = relative_path(shot.path, dest)
            for key, source in shot.masks.items():
                row[key] = relative_path(source, dest) if source else ''
            row['sam_tooth_mask'] = row['sam_method'] = ''
            rec = dict(
                image_id=shot.image_id, tooth_surface=shot.tooth_surface, status='failed',
                mask='', preview='', mask_pixels='', mask_to_box_area='', fraction_inside_box='',
                extra_background_points=len(hints.get(shot.image_id, [])), reason='',
            )
            records.append(rec)
            if shot.qc == 'exclude':
                rec.update(status='excluded', reason=shot.reason or '清单已排除')
                continue
            try:
                bgr = read_bgr(shot.path)
                box = target_box(shot, bgr.shape[:2])
                context, local_box, (left, top) = tooth_context(bgr, box)
                with Image.open(shot.path) as image:
                    orientation = image.getexif().get(274, 1)
            except (OSError, ValueError, cv2.error) as exc:
                rec['reason'] = str(exc)
                continue
            mask = None
            try:
                extra = [(x - left, y - top) for x, y in hints.get(shot.image_id, [])]
                mask, stats = predict_tooth(model, device, context, local_box, extra)
            except (ValueError, cv2.error) as exc:
                rec['reason'] = str(exc)
            if mask is not None:
                full = np.zeros(bgr.shape[:2], dtype=bool)
                h, w = mask.shape
                full[top : top + h, left : left + w] = mask
                name = f'masks/i_{shot.image_id}.png'
                write_mask(root / name, full)
                row.update(sam_tooth_mask=name, sam_method=method)
                rec.update(status='candidate', mask=name, **stats)
            preview = f'previews/i_{shot.image_id}.jpg'
            save_preview(root / preview, context, mask, local_box, orientation)
            rec['preview'] = preview
        write_csv(root / 'manifest.csv', inputs.values())
        write_csv(root / 'segmentation.csv', records)
        write_gallery(root / 'review.html', records)
        counts = dict(Counter(r['status'] for r in records))
        dump(root / 'method.json', dict(
            sam_method=method, weights=weights.name, weight_sha256=fingerprint, ultralytics=release,
            device=device, frames=len(records), counts=counts, frames_with_extra_points=len(hints),
        ))
    return dict(manifest=str(dest / 'manifest.csv'), frames=len(records), counts=counts)
