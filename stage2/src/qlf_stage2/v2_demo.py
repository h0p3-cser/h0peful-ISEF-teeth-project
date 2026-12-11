"""Generate a small, entirely synthetic V2 study with the production input schema."""

from pathlib import Path

import numpy as np
from PIL import Image

from .data import new_output, write_mask
from .files import dump, sha
from .v2_study import run_study


CONDITIONS = (
    ("device", "pre", "QLF"), ("device", "post", "QLF"),
    ("handheld", "pre", "fluorescence_reference"),
    ("device", "pre", "RGB"), ("device", "pre", "disclosing_RGB"),
)


def generate_participant(root, subject, *, frames=3, variant=0):
    folder = Path(root) / subject
    bundle = folder / "bundle"
    (bundle / "raw").mkdir(parents=True)
    (bundle / "masks").mkdir()
    extra = folder / "arch_masks"
    extra.mkdir()
    images, masks, alignments, groups, rois = [], [], {}, [], []
    y, x = np.indices((72, 104))
    for view_index, view in enumerate(("upper", "middle", "lower")):
        group_id = f"{subject}_{view}"
        anchor = f"{subject}_device_pre_QLF_{view}_1"
        group = dict(id=group_id, view=view, anchor=anchor, frames=[])
        groups.append(group)
        roi = dict(id=f"ROI_{view_index+1:02}", group=group_id, frames={})
        if view != "middle":
            rois.append(roi)
        for camera, phase, modality in CONDITIONS:
            for frame in range(1, frames + 1):
                image_id = f"{subject}_{camera}_{phase}_{modality}_{view}_{frame}"
                shifted = x - (frame - 1)
                tooth = (shifted - 50)**2 / 32**2 + (y - (35+view_index))**2 / 19**2 < 1
                radius = (9 + view_index + variant % 3 + frame) if phase == "pre" else 3 + view_index
                core = (shifted-49)**2 + (y-33)**2 < radius**2
                observation = (shifted-49)**2 + (y-33)**2 < 12**2
                rgb = np.full((*tooth.shape, 3), 12, np.uint8)
                if modality in ("RGB", "disclosing_RGB"):
                    rgb[tooth] = (121, 148, 126)
                    if modality == "disclosing_RGB":
                        rgb[tooth & observation] = (202, 86, 172)
                else:
                    rgb[tooth] = (78+frame, 111+view_index, 48)
                    rgb[tooth & core] = (130+frame, 103+view_index, 65)
                image_rel = f"raw/{image_id}.png"
                Image.fromarray(rgb).save(bundle / image_rel)
                images.append(dict(
                    image_id=image_id, subject=subject, session=f"{subject}_synthetic",
                    camera=camera, brush=phase, modality=modality, view=view, frame=frame,
                    path=image_rel, sha256=sha(bundle / image_rel),
                ))
                if camera == "device" and modality == "QLF":
                    mask_rel = f"masks/{image_id}.png"
                    write_mask(bundle / mask_rel, tooth)
                    masks.append(dict(image_id=image_id, mask_path=mask_rel))
                    group["frames"].append(image_id)
                    if image_id != anchor:
                        alignments[image_id] = dict(
                            source=anchor, target=image_id,
                            matrix_source_to_target=[[1, 0, frame-1], [0, 1, 0], [0, 0, 1]],
                        )
                    if view != "middle":
                        folder_mask = bundle / "annotations/roi_masks" / image_id
                        folder_mask.mkdir(parents=True)
                        write_mask(folder_mask / f'{roi["id"]}.png', observation)
                        roi["frames"][image_id] = dict(
                            method="source_freehand" if image_id == anchor else "green_structure_affine_candidate",
                            confirmed=False,
                        )
                else:
                    write_mask(extra / f"{image_id}.png", tooth)
    dump(bundle / "metadata/images.json", images)
    dump(bundle / "metadata/mask_records.json", masks)
    dump(bundle / "metadata/registration_candidates.json", alignments)
    dump(bundle / "annotations/project.json", dict(groups=groups, rois=rois))
    return dict(id=subject, bundle=f"{subject}/bundle", arch_masks=f"{subject}/arch_masks")


def demo_v2(out, subjects):
    if subjects < 1:
        raise ValueError("合成演示至少需要一位受试者")
    out = Path(out).resolve()
    with new_output(out, directory=True) as pending:
        entries = [generate_participant(pending / "data", f"SYN{i:03}", variant=i)
                   for i in range(1, subjects+1)]
        dump(pending / "study.json", dict(schema=1, threshold_pct=20., participants=entries))
    return run_study(out / "study.json", out / "data", out / "results")
