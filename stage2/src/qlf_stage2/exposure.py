"""Exposure-normalized copies of the original section 7.1 photographs."""

import io
import math
import zlib
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageCms, PngImagePlugin

from .data import COLUMNS, new_output, read_bgr, read_mask, relative_path
from .files import dump, read_csv, sha, write_csv
from .full_tooth_repeats import repeatability_shots


@dataclass(frozen=True)
class Capture:
    shutter_s: float
    iso: float
    aperture: float | None
    orientation: int
    color: str
    icc: bytes | None

    @property
    def iso100_s(self):
        return self.shutter_s * self.iso / 100


def read_capture(path):
    with Image.open(path) as image:
        if image.format not in ('JPEG', 'MPO') or image.mode != 'RGB':
            raise ValueError(f'曝光换算需要原始 RGB JPEG 主图：{path}')
        main = image.getexif()
        tags = main.get_ifd(34665)
        try:
            shutter = float(tags.get(33434, main.get(33434)))
            iso = float(tags.get(34855, main.get(34855)))
        except (ValueError, TypeError, ZeroDivisionError) as exc:
            raise ValueError(f'原片缺少有效的快门或 ISO：{path}') from exc
        if not all(math.isfinite(x) and x > 0 for x in (shutter, iso)):
            raise ValueError(f'原片快门及 ISO 必须是有限正数：{path}')
        icc = image.info.get('icc_profile')
        color = 'sRGB (assumed for untagged JPEG)'
        if icc:
            color = ImageCms.getProfileDescription(ImageCms.getOpenProfile(io.BytesIO(icc))).strip()
            if not any(name in color.casefold() for name in ('srgb', 'display p3')):
                raise ValueError(f'该 ICC 配置的通道曲线尚未适配：{color}，{path}')
        aperture = tags.get(33437, main.get(33437))
        return Capture(shutter, iso, float(aperture) if aperture else None,
                       int(main.get(274, 1)), color, icc)


def exposure_lut(factor):
    """Map native 8-bit sRGB / Display P3 channel codes into 16-bit codes."""
    v = np.arange(256, dtype=np.float64) / 255
    linear = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    scaled = linear * factor
    encoded = np.where(scaled <= 0.0031308, scaled * 12.92, 1.055 * scaled ** (1 / 2.4) - 0.055)
    return np.rint(65535 * np.clip(encoded, 0, 1)).astype(np.uint16)


def write_png(path, bgr16, capture):
    ok, encoded = cv2.imencode('.png', bgr16, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise OSError(f'16 位 PNG 写入失败：{path}')
    # Insert color and display orientation after the PNG signature and first (IHDR) chunk.
    data = memoryview(encoded).cast('B')
    end_ihdr = 8 + 12 + int.from_bytes(data[8:12], 'big')
    exif = Image.Exif()
    exif[274] = capture.orientation
    with path.open('xb') as stream:
        stream.write(data[:end_ihdr])
        if capture.icc:
            PngImagePlugin.putchunk(stream, b'iCCP', b'Original ICC\x00\x00', zlib.compress(capture.icc))
        else:
            PngImagePlugin.putchunk(stream, b'sRGB', b'\x00')
        PngImagePlugin.putchunk(stream, b'eXIf', exif.tobytes()[6:])
        stream.write(data[end_ihdr:])


def normalize_exposure(shots, manifest, out, position):
    selected = repeatability_shots(shots, position)
    captures = {s.image_id: read_capture(s.path) for s in selected}
    refs = {}
    for s in selected:
        exposure = captures[s.image_id].iso100_s
        refs[s.modality] = min(refs.get(s.modality, exposure), exposure)
    source_rows = {r['image_id']: r for r in read_csv(manifest)}
    dest = out.resolve()
    manifest_rows, log = [], []
    with new_output(dest, directory=True) as root:
        (root / 'images').mkdir()
        for s in selected:
            cap = captures[s.image_id]
            source = sha(s.path)
            if source_rows[s.image_id].get('sha256') not in (None, '', source):
                raise ValueError(f'原片与清单登记的哈希不符：{s.path}')
            bgr = read_bgr(s.path)
            if bgr.dtype != np.uint8:
                raise ValueError(f'需要 8 位 JPEG 原片：{s.path}')
            factor = refs[s.modality] / cap.iso100_s
            path = f'images/{s.image_id}.png'
            write_png(root / path, exposure_lut(factor)[bgr], cap)
            mask = read_mask(s.masks.get('sam_tooth_mask') or s.masks.get('tooth_mask'), bgr.shape[:2])
            rg = bgr[mask, 1:] == 255  # BGR order: green and red.
            row = s.metadata()
            row.update({k: relative_path(p, dest) if p else '' for k, p in s.masks.items()})
            row.update(path=path, original_path=relative_path(s.path, dest), original_sha256=source,
                       sha256=sha(root / path))
            manifest_rows.append(row)
            log.append(dict(image_id=s.image_id, subject=s.subject, tooth_surface=s.tooth_surface,
                            mode=s.mode, modality=s.modality, frame=s.frame, shutter_s=cap.shutter_s,
                            iso=cap.iso, aperture=cap.aperture, iso100_ms=1000 * cap.iso100_s,
                            reference_iso100_ms=1000 * refs[s.modality], linear_scale=factor,
                            color_profile=cap.color, orientation=cap.orientation, tooth_pixels=len(rg),
                            original_r_255=int(rg[:, 1].sum()), original_g_255=int(rg[:, 0].sum()),
                            original_rg_both_255=int(rg.all(axis=1).sum())))
        write_csv(root / 'manifest.csv', manifest_rows, (*COLUMNS, 'original_path', 'original_sha256', 'sha256'))
        write_csv(root / 'exposure.csv', log)
        dump(root / 'exposure_method.json', dict(
            source_manifest=relative_path(manifest.resolve(), dest), source_manifest_sha256=sha(manifest),
            position=position, reference_iso100_ms={k: v * 1000 for k, v in refs.items()},
            reference_rule='min(shutter_seconds * ISO / 100) per modality across both modes',
            transform='inverse sRGB transfer, multiply all linear channels by reference / (shutter * ISO / 100), '
                      'apply sRGB transfer; round to 16-bit; retain native grid, primaries and display orientation',
            interpretation='relative exposure normalization of rendered JPEGs assuming gain proportional to ISO '
                           'and constant aperture within camera; untagged JPEGs treated as sRGB',
            saturation='source pixels at code 255 stay in the measurement; clipped signals remain unresolved',
        ))
    return dict(images=len(selected), reference_iso100_ms={k: 1000 * v for k, v in refs.items()}, output=str(dest))
