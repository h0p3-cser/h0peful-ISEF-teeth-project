"""Acquisition index, image coordinates and versioned measurement settings."""

import csv
import math
import os
import re
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .files import load, write_csv


PATH_FIELDS = (
    'tooth_mask', 'exclude_mask', 'clean_mask', 'red_label', 'stain_mask', 'roi_mask', 'sam_tooth_mask'
)
COLUMNS = (
    'image_id',
    'path',
    'subject',
    'visit',
    'tooth_surface',
    'brush',
    'disclosure',
    'mode',
    'position',
    'frame',
    'modality',
    'capture_order',
    'split',
    'qc',
    'reason',
    'calibration_id',
    'target_box',
    'view',
    *PATH_FIELDS,
    'sam_method',
)
VIEWS = {'上': 'upper', '中': 'middle', '下': 'lower'}
NAME = re.compile(
    r'(?P<subject>[^_]+)_(?P<visit>D[12])_(?P<brush>刷前|刷后)(?P<dye>未显色|已显色)_'
    r'(?:(?P<view>[上中下])位?_)?'
    r'(?P<surface>[^_]+)_(?P<mode>固定|手持)_定位(?P<pos>\d+)_'
    r'(?P<modality>RGB|白光|QLF|显色图|显色荧光)_帧(?P<frame>\d+)(?:_补拍\d+)?'
)
FORMATS = {'.jpg', '.jpeg', '.png', '.tif', '.tiff'}


def relative_path(path, folder):
    try:
        return Path(os.path.relpath(path, folder)).as_posix()
    except ValueError:  # Across Windows drives.
        return str(path)


@contextmanager
def new_output(dest, *, directory=False):
    """Publish an entire completed result, including on retries after a failure."""
    dest = Path(dest).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(f'输出已存在，请指定新路径：{dest}')
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix='.stage2-') as temp:
        pending = Path(temp) / 'result'
        if directory:
            pending.mkdir()
        yield pending
        if directory:
            if dest.exists():
                raise FileExistsError(dest)
            pending.rename(dest)
        elif os.name == 'nt':
            pending.rename(dest)
        else:
            os.link(pending, dest)


def index_images(folder, dest):
    folder, dest = Path(folder).resolve(), Path(dest).resolve()
    rows = []
    for path in sorted(folder.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in FORMATS:
            continue
        match = NAME.fullmatch(path.stem)
        if not match:
            raise ValueError(f'照片名无法解析：{path.name}。可按采集命名规则改名或手工填写清单。')
        m = match.groupdict()
        surface, view = m['surface'], m['view']
        if not view and surface.removesuffix('位') in VIEWS:
            view, surface = surface.removesuffix('位'), ''
        try:
            location = os.path.relpath(path, dest.parent)
        except ValueError:  # Different Windows drives.
            location = str(path)
        rows.append(
            dict(
                image_id=path.stem,
                path=location,
                subject=m['subject'],
                visit=m['visit'],
                tooth_surface=surface,
                view=VIEWS.get(view, ''),
                brush={'刷前': 'pre', '刷后': 'post'}[m['brush']],
                disclosure={'未显色': 'plain', '已显色': 'disclosed'}[m['dye']],
                mode={'固定': 'fixed', '手持': 'handheld'}[m['mode']],
                position=int(m['pos']),
                frame=int(m['frame']),
                modality={'白光': 'RGB', '显色图': 'RGB', '显色荧光': 'DYE'}.get(
                    m['modality'], m['modality']
                ),
                qc='pending',
            )
        )
    if not rows or len({r['image_id'].casefold() for r in rows}) != len(rows):
        raise ValueError('需要名称唯一的原图，请检查空目录或重名照片')
    groups = defaultdict(list)
    for row in rows:
        stream = 'disclosure' if row['disclosure'] == 'disclosed' else row['modality']
        group_key = (
            row['subject'],
            row['visit'],
            row['tooth_surface'] or row['view'],
            row['brush'],
            row['disclosure'],
            row['mode'],
        )
        groups[(*group_key, stream)].append(row)
    for group in groups.values():
        for order, row in enumerate(
            sorted(group, key=lambda r: (r['position'], r['frame'], r['image_id'])), 1
        ):
            row['capture_order'] = order
    with new_output(dest) as output:
        write_csv(output, rows, COLUMNS)
    return dict(images=len(rows), manifest=str(dest))


@dataclass(frozen=True)
class Shot:
    image_id: str
    path: Path
    subject: str
    visit: str
    tooth_surface: str
    brush: str
    disclosure: str
    mode: str
    position: int
    frame: int
    modality: str
    capture_order: int
    split: str
    qc: str
    reason: str
    calibration_id: str
    target_box: str
    masks: dict
    view: str = ''
    sam_method: str = ''

    @property
    def surface(self):
        return self.subject, self.tooth_surface

    @property
    def ref_group(self):
        return self.subject, self.tooth_surface, self.visit

    @property
    def untreated_qlf(self):
        return self.modality == 'QLF' and self.disclosure == 'plain'

    def metadata(self):
        return {
            key: str(getattr(self, key)) if key == 'path' else getattr(self, key)
            for key in COLUMNS
            if key not in PATH_FIELDS
        }


def read_index(path, *, require_split=True):
    path = Path(path).resolve()
    required = set(COLUMNS[:14])
    choices = dict(
        visit=('D1', 'D2'),
        brush=('pre', 'post'),
        disclosure=('plain', 'disclosed'),
        mode=('fixed', 'handheld'),
        modality=('QLF', 'RGB', 'DYE'),
        split=('dev', 'validation', 'study'),
        qc=('pass', 'exclude', 'pending'),
    )
    shots, ids, files, orders, splits = [], set(), set(), set(), {}
    views = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError('清单缺列：' + ', '.join(sorted(required - set(reader.fieldnames or []))))
        for line, raw in enumerate(reader, 2):
            r = {k: (raw.get(k) or '').strip() for k in COLUMNS}
            if not r['tooth_surface']:
                raise ValueError(f'清单第 {line} 行请按白光图补登记目标牙号与牙面（tooth_surface）')
            r['view'] = VIEWS.get(r['view'].removesuffix('位'), r['view'])
            if r['view'] and r['view'] not in VIEWS.values():
                raise ValueError(f'清单第 {line} 行 view 可填 upper、middle、lower')
            for k in required:
                if k == 'split' and not require_split and not r[k]:
                    continue
                if not r[k] or (k in choices and r[k] not in choices[k]):
                    raise ValueError(f'清单第 {line} 行 {k} 值无效：{r[k]}')
            for k in ('position', 'frame', 'capture_order'):
                r[k] = int(r[k])
                if r[k] < 1:
                    raise ValueError(f'清单第 {line} 行 {k} 应为正整数')
            r['path'] = (path.parent / r['path']).resolve()
            masks = {}
            for k in PATH_FIELDS:
                value = r.pop(k)
                masks[k] = (path.parent / value).resolve() if value else None
            s = Shot(**r, masks=masks)
            if not re.fullmatch(r'[\w-]+', s.image_id) or s.image_id.casefold() in ids or s.path in files:
                raise ValueError(
                    f'图号应唯一且只用文字、数字、下划线或短横线，原图路径也应唯一：{s.image_id}'
                )
            if s.split and splits.setdefault(s.subject, s.split) != s.split:
                raise ValueError(f'同一受试者跨数据划分：{s.subject}')
            if s.view and views.setdefault(s.surface, s.view) != s.view:
                raise ValueError(f'同一目标牙面登记了不同的拍摄部位：{s.surface}')
            stream = 'disclosure' if s.disclosure == 'disclosed' else s.modality
            order = (*s.ref_group, s.brush, s.disclosure, s.mode, stream, s.capture_order)
            if order in orders:
                raise ValueError(f'同一拍摄条件下 capture_order 重复：{s.image_id}')
            orders.add(order)
            ids.add(s.image_id.casefold())
            files.add(s.path)
            shots.append(s)
    if not shots:
        raise ValueError('清单为空')
    return shots


def read_bgr(path):
    """Decode native 8/16-bit pixels without applying EXIF orientation."""
    raw = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 3 or raw.shape[2] != 3 or raw.dtype not in (np.uint8, np.uint16):
        raise ValueError(f'需要可读的 8/16 位三通道彩色原图：{path}')
    return raw


def read_rgb(path):
    """Original pixel coordinates, no EXIF autorotation. Preserve 16-bit channel ratios."""
    rgb = cv2.cvtColor(read_bgr(path), cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32) * (255.0 / np.iinfo(rgb.dtype).max)


def read_mask(path, shape):
    if path is None:
        raise ValueError('缺少所需掩膜')
    with Image.open(path) as image:
        array = np.asarray(image)
    if array.shape != shape or not np.isin(array, (0, 1, 255)).all():
        raise ValueError(f'需要与原图同尺寸的单通道二值掩膜：{path}')
    return array != 0


def write_mask(path, mask):
    Image.fromarray(mask.astype(np.uint8) * 255).save(path)


def box_slice(shot, shape):
    h, w = shape
    if not shot.target_box:
        return np.s_[:h, :w]
    x0, y0, x1, y1 = map(int, shot.target_box.split(','))
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError(f'目标牙框超出原图：{shot.image_id}')
    return np.s_[y0:y1, x0:x1]


def settings(path):
    p = load(path)
    if p.get('reference_mode', 'clean_roi') not in ('clean_roi', 'post_brush_fixed'):
        raise ValueError('reference_mode 可填 clean_roi 或 post_brush_fixed')
    numeric = (
        'min_green',
        'clip_at',
        'min_position_frames',
        'min_outline_dice',
        'min_common_fraction',
        'max_rotation_deg',
    )
    if not p['version'] or not all(math.isfinite(p[k]) for k in numeric):
        raise ValueError('需填写版本和有限的质控参数')
    if not (
        0 <= p['min_green'] < p['clip_at'] <= 255
        and 0 < p['min_outline_dice'] <= 1
        and 0 < p['min_common_fraction'] <= 1
        and 0 <= p['max_rotation_deg'] < 90
    ):
        raise ValueError('信号或配准质控参数超出范围')
    for k in ('min_position_frames', 'min_reference_pixels', 'min_valid_pixels'):
        if type(p[k]) is not int or p[k] < 1:
            raise ValueError(f'{k} 必须为正整数')
    if not p['threshold_candidates_pct'] or not all(
        math.isfinite(t) for t in p['threshold_candidates_pct']
    ):
        raise ValueError('请填写有限的开发阈值序列')
    if not p['profiles']:
        raise ValueError('请登记相机标定')
    for cal in p['profiles'].values():
        if (
            not cal['scale']
            or cal['transfer'] not in ('as_recorded', 'srgb_linear')
            or not all(math.isfinite(cal[k]) for k in ('r_gain', 'g_gain', 'r_offset', 'g_offset'))
            or min(cal['r_gain'], cal['g_gain']) <= 0
        ):
            raise ValueError('通道校准参数无效')
    return p
