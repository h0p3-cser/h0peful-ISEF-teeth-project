import json
import os
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

if find_spec('qlf_stage2') is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import qlf_stage2
from qlf_stage2.files import dump, load, read_csv, write_csv
from qlf_stage2.analysis import METRICS, participants_and_cohort
from qlf_stage2.data import COLUMNS, index_images, read_index, write_mask
from qlf_stage2.measurement import Measurement, calibrate
from qlf_stage2.sam_teeth import predict_tooth, read_sam_mask, segment_manifest
from qlf_stage2.spatial import align, warp
from qlf_stage2.workflow import analyze, score_label

PACKAGE = Path(qlf_stage2.__file__).resolve().parent


def mock_sam_result(pixels):
    tensor = SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: pixels))
    return [SimpleNamespace(masks=SimpleNamespace(data=[tensor]))]


class Stage2Test(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.images = self.root / '原图'
        self.labels = self.root / '标注'
        self.images.mkdir()
        self.labels.mkdir()
        self.manifest = self.root / 'index.csv'
        self.policy = load(PACKAGE / 'config' / 'stage2.example.json')
        self.policy.pop('reference_mode')  # Existing settings and locks use a clean ROI.
        self.policy['threshold_candidates_pct'] = [0, 25, 50]
        self.config = self.root / 'settings.json'
        dump(self.config, self.policy)
        self.info = {}

    def photo(
        self,
        subject,
        n,
        *,
        day='D1',
        brush='pre',
        mode='fixed',
        pos=1,
        frame=1,
        dye=False,
        shift=(0, 0),
        anchor=False,
        annotate=False,
        weak=False,
        roi=False,
        qc='pass',
        suffix='',
        surface='11唇面',
        white=False,
        view='',
    ):
        state = ('刷前' if brush == 'pre' else '刷后') + ('已显色' if dye else '未显色')
        method = '固定' if mode == 'fixed' else '手持'
        modality = 'RGB' if dye or white else 'QLF'
        target = f'{view}_{surface}' if view else surface
        name = f'{subject}_{day}_{state}_{target}_{method}_定位{pos:02d}_{modality}_帧{frame:02d}{suffix}'
        x, y = 8 + shift[0], 7 + shift[1]
        tooth = np.zeros((28, 36), dtype=bool)
        tooth[y : y + 10, x : x + 10] = True
        indices = np.flatnonzero(tooth)
        rgb = np.zeros((*tooth.shape, 3), dtype=np.uint8) + 10
        rgb[tooth] = [80, 100, 60]
        signal = np.zeros_like(tooth)
        if dye:
            signal.flat[indices[10 : 10 + n]] = True
            rgb[signal] = [80, 20, 140]
        else:
            signal.flat[indices[:n]] = True
            rgb[signal] = [120, 100, 60]
        if weak:
            rgb.reshape(-1, 3)[indices[60:70]] = [100, 100, 60]  # E == 25 exactly.
            rgb.reshape(-1, 3)[indices[70:80]] = [40, 100, 60]  # E == -50.
        Image.fromarray(rgb).save(self.images / (name + '.png'))
        data = dict(
            split={'DEV': 'dev', 'VAL': 'validation'}.get(subject, 'study'),
            qc=qc,
            reason='运动模糊' if qc == 'exclude' else '',
            calibration_id='camera1',
        )

        def add(key, mask):
            path = self.labels / (name + '_' + key + '.png')
            write_mask(path, mask)
            data[key] = str(path)

        add('tooth_mask', tooth)
        if dye:
            add('stain_mask', signal)
        if annotate:
            add('red_label', signal)
        if anchor:
            clean = np.zeros_like(tooth)
            clean.flat[indices[90:]] = True
            add('clean_mask', clean)
        if roi:
            region = np.zeros_like(tooth)
            region.flat[indices[:10]] = True
            add('roi_mask', region)
        self.info[name] = data
        return name

    def make_manifest(self):
        index_images(self.images, self.manifest)
        entries = read_csv(self.manifest)
        for r in entries:
            r.update(self.info[r['image_id']])
        write_csv(self.manifest, entries, COLUMNS)
        return read_index(self.manifest)

    def manual_run(self, shots):
        lock = self.root / 'lock.json'
        calibrate(shots, self.config, None, lock, 'cpu')
        out = self.root / 'result'
        summary = analyze(shots, self.manifest, lock, None, out, 'cpu')
        return out, load(lock), summary

    def test_repeatability_default_counts_all_files_and_the_whole_tooth(self):
        import argparse
        from qlf_stage2.cli import add_arguments, run

        for frame, status in [(1, 'exclude'), (2, 'pending')]:
            self.photo('A', 0, white=True, frame=frame)
            name = self.photo('A', 0, frame=frame, qc=status)
            path = self.images / (name + '.png')
            with Image.open(path) as im:
                rgb = np.array(im)
            with Image.open(self.info[name]['tooth_mask']) as im:
                indices = np.flatnonzero(np.asarray(im))
            rgb.reshape(-1, 3)[indices[:10]] = [255, 100, 60]
            rgb.reshape(-1, 3)[indices[10:15]] = [0, 0, 0]
            Image.fromarray(rgb).save(path)
        self.make_manifest()
        out = self.root / 'all'
        parser = argparse.ArgumentParser()
        add_arguments(parser)
        args = parser.parse_args(['repeatability', '--manifest', str(self.manifest),
                                  '--threshold', '20', '--out', str(out)])
        self.assertEqual(run(args)['images'], 4)
        qlf = [r for r in read_csv(out / 'frames.csv') if r['modality'] == 'QLF']
        self.assertEqual(len(qlf), 2)
        self.assertEqual(qlf[0]['sha256'], qlf[1]['sha256'])
        for r in qlf:
            self.assertEqual((int(r['tooth_pixels']), int(r['red_pixels']), float(r['rfp_pct'])), (100, 10, 10.))
            self.assertEqual(float(r['mean_r_dn']), 93.5)
        pair = read_csv(out / 'pairs.csv')[0]
        self.assertEqual((pair['rgb_images'], pair['qlf_images'], float(pair['rfp_cv_pct'])), ('2', '2', 0.))
        curve = {int(r['threshold']): r for r in read_csv(out / 'r_threshold_pairs.csv')}
        self.assertEqual(float(curve[254]['area_1_pct']), 10.)
        self.assertEqual((float(curve[255]['abs_diff_pp']), curve[255]['cv_pct']), (0., ''))

    def test_exposure_derivatives_retain_tooth_and_use_exif_before_repeatability(self):
        import argparse
        from PIL import ImageCms, TiffImagePlugin
        from qlf_stage2.cli import add_arguments, run
        from qlf_stage2.data import read_bgr
        from qlf_stage2.exposure import read_capture
        from qlf_stage2.files import sha

        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
        for white in (True, False):
            for frame in (1, 2):
                name = self.photo('A', 24, frame=frame, white=white)
                png = self.images / (name + '.png')
                jpeg = png.with_suffix('.jpg')
                exif = Image.Exif()
                exif[274] = 8
                exif[34665] = {33434: TiffImagePlugin.IFDRational(frame, 50 if white else 100), 34855: 100}
                with Image.open(png) as img:
                    img.save(jpeg, exif=exif, icc_profile=icc, quality=100, subsampling=0)
                png.unlink()
        self.make_manifest()
        parser = argparse.ArgumentParser()
        add_arguments(parser)
        dest = self.root / 'exposure'
        result = run(parser.parse_args(['normalize-exposure', '--manifest', str(self.manifest), '--out', str(dest)]))
        self.assertEqual(result['reference_iso100_ms'], {'RGB': 20., 'QLF': 10.})
        derived = read_index(dest / 'manifest.csv', require_split=False)
        originals = {r['image_id']: r for r in read_csv(dest / 'manifest.csv')}
        for shot in derived:
            raw_path = dest / originals[shot.image_id]['original_path']
            self.assertEqual(sha(raw_path), originals[shot.image_id]['original_sha256'])
            src = read_bgr(raw_path)
            val = read_bgr(shot.path)
            self.assertEqual(val.dtype, np.uint16)
            self.assertEqual(src.shape, val.shape)
            if shot.frame == 1:
                np.testing.assert_array_equal(val, src.astype(np.uint16) * 257)
            else:
                value = src.astype(float) / 255
                linear = np.where(value <= .04045, value / 12.92, ((value + .055) / 1.055) ** 2.4) / 2
                expected = np.where(linear <= .0031308, 12.92 * linear, 1.055 * linear ** (1/2.4) - .055)
                np.testing.assert_array_equal(val, np.rint(expected * 65535).astype(np.uint16))
            with Image.open(shot.path) as img:
                self.assertEqual(img.info['icc_profile'], icc)
                self.assertEqual(img.getexif()[274], 8)
        analysis = dest / 'analysis'
        count = run(parser.parse_args(['repeatability', '--manifest', str(dest / 'manifest.csv'),
                                      '--threshold', '20', '--out', str(analysis)]))
        self.assertEqual((count['images'], count['groups']), (4, 1))
        self.assertEqual({r['tooth_pixels'] for r in read_csv(analysis / 'frames.csv')}, {'100'})
        bare = self.root / 'no-metadata.jpg'
        Image.new('RGB', (10, 10)).save(bare)
        with self.assertRaisesRegex(ValueError, '快门或 ISO'):
            read_capture(bare)

    def test_paired_area_sweep_and_fallback(self):
        from qlf_stage2.area_sweep import area_sweep

        for subject in ('A', 'B'):
            for brush, counts in [('pre', (30, 31)), ('post', (10, 11))]:
                for frame, count in enumerate(counts, 1):
                    name = self.photo(subject, count, brush=brush, frame=frame, shift=(frame, 0))
                    self.info[name]['split'] = 'dev'
        self.policy.update(reference_mode='post_brush_fixed', threshold_candidates_pct=[5, 10, 15, 20])
        dump(self.config, self.policy)
        shots = self.make_manifest()
        out = self.root / 'curve'
        sel = area_sweep(shots, self.config, out)
        self.assertEqual(sel['candidate_band_pct'], [5, 10, 15, 20])
        self.assertEqual(sel['candidate_pct'], 10)
        row = read_csv(out / 'cohort_curve.csv')[0]
        self.assertEqual((float(row['pre_pct']), float(row['post_pct']), float(row['drop_pp'])), (30.5, 10.5, 20))
        self.assertEqual(float(row['noise_pp']), 1.)
        self.assertEqual(len(read_csv(out / 'registration.csv')), 2)
        with np.load(out / read_csv(out / 'registration.csv')[0]['registered_maps']) as maps:
            self.assertEqual(int(maps['common'].sum()), 100)
        # With only one independent participant the example must never become a selected threshold.
        example = area_sweep([s for s in shots if s.subject == 'A'], self.config, self.root / 'one')
        self.assertIsNone(example['candidate_pct'])
        self.assertEqual(example['threshold_role'], 'descriptive_example_only')

    def test_sam_output_native_grid_labels_paths_and_post_brush_reference(self):
        import cv2

        a = self.photo('VAL', 0, brush='post', shift=(15, 2))
        b = self.photo('VAL', 100, brush='post', frame=2, shift=(15, 2))
        missed = self.photo('VAL', 30, qc='pending')
        excluded = self.photo('VAL', 20, frame=2, qc='exclude')
        for k in (a, b, excluded):
            self.info[k]['target_box'] = '21,7,35,21'
        truth = np.array(Image.open(self.info[a]['tooth_mask'])) != 0
        self.info[a]['tooth_mask'] = ''
        self.info[b]['tooth_mask'] = ''
        p = self.images / (a + '.png')
        with Image.open(p) as im:
            image = im.copy()
        exif = Image.Exif()
        exif[274] = 8
        image.save(p, exif=exif)
        p16 = self.images / (b + '.png')
        bgr = cv2.imdecode(np.fromfile(p16, np.uint8), cv2.IMREAD_UNCHANGED)
        cv2.imencode('.png', bgr.astype(np.uint16) * 257)[1].tofile(p16)
        self.make_manifest()
        entries = read_csv(self.manifest)
        for row in entries:
            row.update(split='', source_note='原始索引字段')
        write_csv(self.manifest, entries)
        original_csv = self.manifest.read_bytes()
        shots = read_index(self.manifest, require_split=False)
        weights = self.root / 'sam2.1_t.pt'
        weights.write_bytes(b'test model identity')
        calls = []

        def predict(context, **args):
            self.assertEqual(context.dtype, np.uint8)
            calls.append(args)
            raw = context[:, :, 1] == 100
            raw[0, 0] = True  # An unrelated component must not survive.
            return mock_sam_result(raw)

        model = SimpleNamespace(predict=predict)
        out = self.root / 'derived' / '分割'
        with patch('qlf_stage2.sam_teeth.load_sam', return_value=(model, 'cpu')), patch(
            'qlf_stage2.sam_teeth.version', return_value='test'
        ):
            summary = segment_manifest(shots, self.manifest, weights, out, 'cpu')
            with self.assertRaises(FileExistsError):
                segment_manifest(shots, self.manifest, weights, out, 'cpu')
        self.assertEqual(summary['counts'], {'candidate': 2, 'failed': 1, 'excluded': 1})
        self.assertEqual(len(calls), 2)
        self.assertEqual(self.manifest.read_bytes(), original_csv)
        self.assertTrue((out / 'review.html').is_file())
        saved = {r.image_id: r for r in read_index(out / 'manifest.csv', require_split=False)}
        for key in (a, b):
            self.assertEqual(saved[key].path, self.images / (key + '.png'))
            np.testing.assert_array_equal(read_sam_mask(saved[key], truth.shape), truth)
            self.assertIsNone(saved[key].masks['tooth_mask'])
            self.assertTrue(saved[key].sam_method)
        self.assertEqual(saved[missed].qc, 'pending')
        self.assertEqual(saved[missed].masks['tooth_mask'], Path(self.info[missed]['tooth_mask']))
        self.assertIsNone(saved[missed].masks['sam_tooth_mask'])
        self.assertIsNone(saved[excluded].masks['sam_tooth_mask'])
        self.assertTrue(all(r['source_note'] == '原始索引字段' for r in read_csv(out / 'manifest.csv')))
        self.policy['reference_mode'] = 'post_brush_fixed'
        ref = Measurement(self.policy).references(saved.values())['VAL', '11唇面', 'D1']
        self.assertEqual((ref.image_id, ref.second_image_id, ref.q0), (a, b, 1.0))

    def test_sam_measurement_lock_preserves_independent_labels_and_method(self):
        dev = self.photo('DEV', 20, anchor=True, annotate=True)
        val = self.photo('VAL', 15, anchor=True)
        for image_id in (dev, val):
            self.info[image_id].update(
                sam_tooth_mask=self.info[image_id]['tooth_mask'], target_box='6,5,20,19', sam_method='test-v1'
            )
        self.info[val]['tooth_mask'] = ''
        shots = self.make_manifest()
        lock = self.root / 'sam-lock.json'
        calibrate(shots, self.config, None, lock, 'cpu', sam_teeth=True)
        self.assertEqual((load(lock)['tooth_source'], load(lock)['sam_method']), ('sam2', 'test-v1'))
        out = self.root / 'sam-analysis'
        analyze(shots, self.manifest, lock, None, out, 'cpu')
        frames = {r['image_id']: r for r in read_csv(out / 'frames.csv')}
        self.assertEqual(frames[val]['status'], 'ok')
        entries = read_csv(self.manifest)
        for row in entries:
            row['sam_method'] = 'different-v2'
        write_csv(self.manifest, entries)
        with self.assertRaisesRegex(ValueError, 'SAM 分割方法'):
            analyze(read_index(self.manifest), self.manifest, lock, None, self.root / 'wrong', 'cpu')
        # A SAM prediction cannot substitute for an independent tooth outline in red-label scoring.
        next(r for r in entries if r['image_id'] == dev)['tooth_mask'] = ''
        write_csv(self.manifest, entries)
        with self.assertRaisesRegex(ValueError, '人工红光阳性像素'):
            calibrate(read_index(self.manifest), self.config, None, self.root / 'no-truth.json', 'cpu', sam_teeth=True)

    def test_sam_preserves_explicit_background_points_on_retries(self):
        raw = np.zeros((24, 32), dtype=bool)
        raw[6:17, 8:19] = True
        attempts = []

        def ignoring_background(image, **kwargs):
            attempts.append(kwargs['points'][0])
            return mock_sam_result(raw)

        model = SimpleNamespace(predict=ignoring_background)
        context = np.zeros((24, 32, 3), np.uint8)
        box = (6, 4, 21, 19)
        with self.assertRaisesRegex(ValueError, '仍包含'):
            predict_tooth(model, 'cpu', context, box, [(17, 15)])
        self.assertEqual(len(attempts), 2)
        self.assertTrue(all((17, 15) in points for points in attempts))
        with self.assertRaisesRegex(ValueError, '局部范围'):
            predict_tooth(model, 'cpu', context, box, [(60, 60)])

    def test_post_brush_reference_two_frames_shared_without_clean_mask(self):
        self.policy['reference_mode'] = 'post_brush_fixed'
        dump(self.config, self.policy)
        self.photo('DEV', 20, annotate=True)
        self.photo('DEV', 0, brush='post')
        self.photo('DEV', 1, brush='post', frame=2)
        before = self.photo('VAL', 60)
        handheld = self.photo('VAL', 40, mode='handheld')
        first = self.photo('VAL', 0, brush='post')  # median 0.8 over 100 pixels
        second = self.photo('VAL', 100, brush='post', frame=2)  # median 1.2 over only 50 pixels
        mask = np.zeros((28, 36), bool)
        mask[7:12, 8:18] = True
        write_mask(self.info[second]['tooth_mask'], mask)
        later = self.photo('VAL', 10, day='D2', anchor=True)
        out, lock, _ = self.manual_run(self.make_manifest())
        self.assertEqual(lock['settings']['reference_mode'], 'post_brush_fixed')
        refs = {(r['subject'], r['visit']): r for r in read_csv(out / 'references.csv')}
        ref = refs['VAL', 'D1']
        self.assertEqual((ref['image_id'], ref['second_image_id']), (first, second))
        self.assertEqual((ref['mask_path'], ref['pixels'], ref['method']), ('', '150', 'post_brush_fixed'))
        self.assertEqual([float(ref[k]) for k in ('first_median', 'second_median', 'q0')], [0.8, 1.2, 1.0])
        frames = {r['image_id']: r for r in read_csv(out / 'frames.csv')}
        for image_id in (before, handheld, first, second):
            self.assertEqual(frames[image_id]['status'], 'ok')
            self.assertEqual(frames[image_id]['q0'], ref['q0'])
            self.assertEqual(frames[image_id]['reference_id_2'], second)
        self.assertAlmostEqual(float(frames[second]['mean_e']), 20)
        self.assertEqual(frames[later]['q0'], '')
        self.assertIn('本访次', refs['VAL', 'D2']['reason'])

    def test_post_brush_rejects_copies_wrong_position_scale_and_ineligible_photos(self):
        self.policy['reference_mode'] = 'post_brush_fixed'
        self.policy['profiles']['other'] = dict(self.policy['profiles']['camera1'], scale='incompatible')
        self.photo('COPY', 0, brush='post')
        self.photo('COPY', 0, brush='post', frame=2)
        self.photo('SCALE', 0, brush='post')
        other = self.photo('SCALE', 5, brush='post', frame=2)
        self.info[other]['calibration_id'] = 'other'
        self.photo('GROUP', 10, brush='post')
        self.photo('GROUP', 20, brush='post', pos=2)
        self.photo('GROUP', 30, brush='post', frame=2, qc='exclude')
        self.photo('GROUP', 40, brush='post', mode='handheld')
        self.photo('GROUP', 50, brush='post', white=True)
        self.photo('GROUP', 60, brush='post', dye=True)
        self.photo('GROUP', 70, anchor=True)
        refs = Measurement(self.policy).references(self.make_manifest())
        self.assertEqual(len(refs), 3)
        self.assertTrue(all(ref.q0 is None for ref in refs.values()))
        self.assertIn('重复文件', refs['COPY', '11唇面', 'D1'].reason)
        self.assertIn('运动模糊', refs['GROUP', '11唇面', 'D1'].reason)

    def test_counts_pairing_threshold_and_subject_outputs(self):
        self.photo('DEV', 20, anchor=True, annotate=True, weak=True)
        for pos, values in enumerate([[10, 20, 30], [40, 40], [80]], 1):
            for frame, n in enumerate(values, 1):
                self.photo(
                    'VAL',
                    n,
                    pos=pos,
                    frame=frame,
                    annotate=True,
                    anchor=(pos, frame) == (1, 1),
                    roi=(pos, frame) == (1, 1),
                )
        for mode, brush, groups in [
            ('handheld', 'pre', [[10, 10], [50, 50]]),
            ('fixed', 'post', [[0, 0], [20, 20]]),
        ]:
            for pos, values in enumerate(groups, 1):
                for frame, n in enumerate(values, 1):
                    self.photo('VAL', n, pos=pos, frame=frame, mode=mode, brush=brush)
        self.photo('VAL', 80, day='D2', frame=1, qc='exclude')
        q = self.photo('VAL', 20, day='D2', frame=2, anchor=True)
        d = self.photo('VAL', 30, day='D2', dye=True, shift=(4, 2))
        self.photo('VAL', 5, day='D2', dye=True, frame=2)
        self.photo('NEG', 0, day='D2', anchor=True)
        self.photo('NEG', 0, day='D2', dye=True)
        missing = self.photo('NEG', 10, day='D1')  # No shared reference for this visit.
        out, lock, summary = self.manual_run(self.make_manifest())
        self.assertEqual(lock['development_subjects'], ['DEV'])
        self.assertEqual(lock['threshold_pct'], 25)
        self.assertEqual(summary['valid_disclosure_pairs'], 2)
        self.assertEqual(summary['scored_validation_frames'], 6)
        result = {r['subject']: r for r in read_csv(out / 'surfaces.csv')}
        val = result['VAL']
        self.assertEqual(
            (val['pre_fixed_positions'], val['pre_handheld_positions'], val['post_fixed_positions']),
            ('2', '2', '2'),
        )
        self.assertAlmostEqual(float(val['sd_difference_pp']), 200**0.5)
        self.assertEqual(
            (float(val['pre_rfp_pct']), float(val['post_rfp_pct']), float(val['drop_rfp_pp'])), (30, 10, 20)
        )
        self.assertEqual(float(val['roi_drop_e']), 50)
        self.assertEqual(float(val['roi_drop_r']), 40)
        self.assertAlmostEqual(float(val['supported_pct']), 50)
        self.assertAlmostEqual(float(val['detected_pct']), 100 / 3)
        self.assertAlmostEqual(float(val['dice']), 0.4)
        self.assertEqual(float(val['red_dice']), 1)
        self.assertEqual(float(val['rfp_abs_error_pp']), 0)
        self.assertEqual((result['NEG']['dice'], result['NEG']['detected_pct']), ('', ''))
        pair = next(
            r
            for r in read_csv(out / 'spatial_pairs.csv')
            if r['subject'] == 'VAL' and r['analysis'] == 'disclosure'
        )
        self.assertEqual((pair['target_id'], pair['source_id'], pair['common_pixels']), (q, d, '100'))
        self.assertTrue((out / pair['overlay_path']).is_file())
        rows = read_csv(out / 'frames.csv')
        row = next(r for r in rows if r['image_id'] == missing)
        self.assertEqual((row['status'], row['rfp_pct']), ('excluded', ''))
        self.assertIn('参考', row['qc_reason'])
        dev = next(r for r in rows if r['subject'] == 'DEV')
        self.assertEqual(float(dev['mean_e']), 7.5)
        with np.load(out / dev['maps_path']) as maps:
            self.assertEqual(np.isfinite(maps['enhancement']).sum(), 100)
            self.assertEqual(np.nanmin(maps['enhancement']), -50)
        self.assertEqual(float(dev['rfp_pct']), 20)
        cohort = next(
            r
            for r in read_csv(out / 'cohort.csv')
            if r['split'] == 'validation' and r['metric'] == 'drop_rfp_pp'
        )
        self.assertEqual((cohort['subjects'], cohort['surfaces'], cohort['ci95_low']), ('1', '1', ''))

    def test_invalid_pixels_and_independent_manual_denominator(self):
        n = self.photo('DEV', 20, anchor=True, annotate=True)
        p = self.images / (n + '.png')
        rgb = np.array(Image.open(p))
        rgb[7, 8], rgb[7, 9], rgb[7, 10] = [255, 100, 60], [80, 0, 60], [0, 100, 60]
        Image.fromarray(rgb).save(p)
        ex = np.zeros((28, 36), bool)
        ex[7, 11] = True
        excluded = self.labels / 'occluded.png'
        write_mask(excluded, ex)
        self.info[n]['exclude_mask'] = str(excluded)
        shots = self.make_manifest()
        m = Measurement(self.policy)
        ref = m.references(shots)[shots[0].ref_group]
        f, e = m.measure(shots[0], ref)
        self.assertAlmostEqual(ref.q0, 0.8)
        self.assertEqual(f.valid.sum(), 97)
        self.assertEqual(e[7, 10], -100)
        self.assertTrue(np.isnan(e[7, 8]))
        red = f.valid & (e > 25)
        f.valid[8] = False  # Mimic a model that omitted human-labelled tooth pixels.
        pred = red & f.valid
        score = score_label(shots[0], f, pred, 100 * pred.sum() / f.valid.sum())
        self.assertEqual(score['manual_valid_pixels'], 97)
        self.assertLess(score['red_dice'], 1)
        self.assertGreater(score['rfp_abs_error_pp'], 0)

    def test_single_placement_two_frames_all_three_views(self):
        self.photo('DEV', 20, anchor=True, annotate=True, weak=True)
        rounds = [('pre', 'fixed', (12, 20)), ('pre', 'handheld', (19, 25)), ('post', 'fixed', (4, 8))]
        for view, surface in [('上位', '14颊面'), ('中位', '11唇面'), ('下位', '34颊面')]:
            for brush, mode, values in rounds:
                for frame, rfp in enumerate(values, 1):
                    options = dict(brush=brush, mode=mode, frame=frame, surface=surface, view=view)
                    self.photo('STUDY', rfp, white=True, **options)
                    self.photo('STUDY', rfp, anchor=(brush, mode, frame) == ('pre', 'fixed', 1), **options)
            for frame in (1, 2):
                options = dict(day='D2', frame=frame, surface=surface, view=view)
                self.photo('STUDY', 10, anchor=frame == 1, **options)
                self.photo('STUDY', 15, dye=True, **options)
        out, _, summary = self.manual_run(self.make_manifest())
        frames = [r for r in read_csv(out / 'frames.csv') if r['subject'] == 'STUDY']
        self.assertEqual(len(frames), 48)
        self.assertEqual(sum(r['visit'] == 'D1' for r in frames), 36)
        self.assertEqual(sum(r['mode'] == 'handheld' and r['modality'] == 'QLF' for r in frames), 6)
        positions = [r for r in read_csv(out / 'positions.csv') if r['subject'] == 'STUDY']
        self.assertEqual(len(positions), 9)
        for p in positions:
            self.assertEqual(
                (p['position'], p['rgb_frames'], p['frames'], p['valid_frames']), ('1', '2', '2', '2')
            )
            if p['mode'] == 'fixed' and p['brush'] == 'pre':
                self.assertEqual((float(p['rfp_pct']), float(p['frame_pair_abs_diff_pp'])), (16, 8))
        teeth = [r for r in read_csv(out / 'surfaces.csv') if r['subject'] == 'STUDY']
        self.assertEqual({t['view'] for t in teeth}, {'upper', 'middle', 'lower'})
        for t in teeth:
            self.assertEqual(t['repeatability_status'], 'insufficient_positions')
            self.assertEqual((t['fixed_sd_pp'], t['handheld_sd_pp'], t['sd_difference_pp']), ('', '', ''))
            self.assertEqual(
                (
                    float(t['pre_handheld_rfp_pct']),
                    float(t['handheld_minus_fixed_rfp_pp']),
                    float(t['drop_rfp_pp']),
                ),
                (22, 6, 10),
            )
        self.assertEqual(summary['surfaces_with_paired_capture_readings'], 3)
        self.assertEqual(summary['surfaces_with_reposition_sd_comparison'], 0)
        self.assertEqual(summary['valid_disclosure_pairs'], 3)
        metrics = {r['metric']: r for r in read_csv(out / 'cohort.csv') if r['split'] == 'study'}
        self.assertEqual(metrics['sd_difference_pp']['subjects'], '0')
        self.assertEqual(
            (
                metrics['handheld_minus_fixed_rfp_pp']['subjects'],
                metrics['handheld_minus_fixed_rfp_pp']['surfaces'],
            ),
            ('1', '3'),
        )

    def test_one_bad_technical_frame_and_older_index_without_view(self):
        self.photo('DEV', 20, anchor=True, annotate=True, weak=True)
        self.photo('VAL', 10, anchor=True, frame=1)
        self.photo('VAL', 20, frame=2, qc='exclude')
        self.make_manifest()
        rows = read_csv(self.manifest)
        for row in rows:
            row.pop('view')
        write_csv(self.manifest, rows, [k for k in COLUMNS if k != 'view'])
        out, _, _ = self.manual_run(read_index(self.manifest))
        pos = next(r for r in read_csv(out / 'positions.csv') if r['subject'] == 'VAL')
        self.assertEqual(
            (pos['frames'], pos['valid_frames'], pos['status']), ('2', '1', 'insufficient_frames')
        )
        self.assertEqual((pos['rfp_pct'], pos['frame_pair_abs_diff_pp']), ('', ''))

    def test_one_12_photo_round_needs_no_other_conditions(self):
        self.photo('DEV', 20, anchor=True, annotate=True, weak=True)
        for view, surface in [('上', '14颊面'), ('中', '11唇面'), ('下', '34颊面')]:
            for frame in (1, 2):
                options = dict(surface=surface, view=view, frame=frame)
                self.photo('STUDY', 10 * frame, white=True, **options)
                self.photo('STUDY', 10 * frame, anchor=frame == 1, **options)
        out, _, _ = self.manual_run(self.make_manifest())
        self.assertEqual(sum(r['subject'] == 'STUDY' for r in read_csv(out / 'frames.csv')), 12)
        teeth = [t for t in read_csv(out / 'surfaces.csv') if t['subject'] == 'STUDY']
        self.assertEqual(len(teeth), 3)
        for tooth in teeth:
            self.assertEqual(float(tooth['pre_rfp_pct']), 15)
            self.assertEqual(tooth['repeatability_status'], 'missing_mode')
            self.assertEqual((tooth['drop_rfp_pp'], tooth['handheld_minus_fixed_rfp_pp']), ('', ''))

    def test_view_only_filename_needs_target_tooth(self):
        self.photo('VAL', 10, surface='中位')
        index_images(self.images, self.manifest)
        row = read_csv(self.manifest)[0]
        self.assertEqual((row['view'], row['tooth_surface']), ('middle', ''))
        with self.assertRaisesRegex(ValueError, '目标牙号'):
            read_index(self.manifest)

    def test_legacy_288_photo_schedule(self):
        self.photo('DEV', 20, anchor=True, annotate=True, weak=True)
        for surface in ('11唇面', '14颊面', '34颊面'):
            for brush, mode in [('pre', 'fixed'), ('pre', 'handheld'), ('post', 'fixed')]:
                for position in range(1, 6):
                    for frame in range(1, 4):
                        common = dict(brush=brush, mode=mode, pos=position, frame=frame, surface=surface)
                        self.photo('STUDY', 10, white=True, **common)
                        anchor = brush == 'pre' and mode == 'fixed' and (position, frame) == (1, 1)
                        self.photo('STUDY', 10, anchor=anchor, **common)
            for frame in range(1, 4):
                self.photo('STUDY', 10, day='D2', frame=frame, surface=surface, anchor=frame == 1)
                self.photo('STUDY', 10, day='D2', frame=frame, surface=surface, dye=True)
        out, _, summary = self.manual_run(self.make_manifest())
        frames = [r for r in read_csv(out / 'frames.csv') if r['subject'] == 'STUDY']
        self.assertEqual(len(frames), 288)
        self.assertEqual(sum(r['status'] == 'ok' and r['mode'] == 'handheld' for r in frames), 45)
        self.assertEqual(sum(r['status'] == 'ok' and r['visit'] == 'D1' for r in frames), 135)
        self.assertEqual(summary['usable_positions'], 45)
        self.assertEqual(summary['valid_disclosure_pairs'], 3)
        teeth = [r for r in read_csv(out / 'surfaces.csv') if r['subject'] == 'STUDY']
        self.assertEqual(len(teeth), 3)
        for tooth in teeth:
            self.assertEqual(
                tuple(
                    tooth[k]
                    for k in ('pre_fixed_positions', 'pre_handheld_positions', 'post_fixed_positions')
                ),
                ('5', '5', '5'),
            )

    def test_subject_weight_and_alignment_on_rotated_different_size_images(self):
        import cv2

        rows = []
        for subject, values in [('A', [0, 10, 20]), ('B', [70])]:
            for value in values:
                row = dict.fromkeys(METRICS)
                row.update(subject=subject, split='study', drop_rfp_pp=value)
                rows.append(row)
        _, cohort = participants_and_cohort(rows)
        drop = next(c for c in cohort if c['metric'] == 'drop_rfp_pp')
        self.assertEqual((drop['subjects'], drop['surfaces'], drop['mean']), (2, 4, 40))
        self.assertEqual((drop['ci95_low'], drop['ci95_high']), (10, 70))
        outline = np.zeros((180, 220), np.uint8)
        cv2.fillPoly(
            outline, [np.array([[70, 40], [136, 49], [131, 110], [116, 135], [90, 129], [74, 112]])], 1
        )
        transform = cv2.getRotationMatrix2D((101, 89), 13, 1.12)
        transform[:, 2] += [11, -4]
        target = warp(outline, transform, (205, 240)) != 0
        matrix, _, info = align(outline != 0, target, outline != 0, target, self.policy)
        self.assertGreater(info['outline_dice'], 0.98)
        residual = (matrix[:2] - transform) @ np.array([82, 60, 1.0])
        self.assertLess(np.linalg.norm(residual), 1)

    def test_split_integrity_missing_first_stain_annotation_and_registration_failure(self):
        self.photo('DEV', 20, anchor=True, annotate=True, weak=True)
        self.photo('VAL', 20, day='D2', anchor=True)
        d = self.photo('VAL', 30, day='D2', dye=True)
        self.info[d]['stain_mask'] = ''
        self.photo('VAL', 20, day='D2', dye=True, frame=2)
        shots = self.make_manifest()
        out, _, _ = self.manual_run(shots)
        failed = next(r for r in read_csv(out / 'spatial_pairs.csv') if r['subject'] == 'VAL')
        self.assertEqual((failed['status'], failed['source_id'], failed['dice']), ('failed', d, ''))
        rows = read_csv(self.manifest)
        next(r for r in rows if r['subject'] == 'DEV')['split'] = 'validation'
        write_csv(self.manifest, rows, COLUMNS)
        with self.assertRaisesRegex(ValueError, '已用于开发'):
            analyze(
                read_index(self.manifest),
                self.manifest,
                self.root / 'lock.json',
                None,
                self.root / 'other',
                'cpu',
            )
        next(r for r in rows if r['subject'] == 'VAL')['split'] = 'dev'
        write_csv(self.manifest, rows, COLUMNS)
        with self.assertRaisesRegex(ValueError, '跨数据划分'):
            read_index(self.manifest)
        strip = np.zeros((36, 36), bool)
        strip[4:8, 4:30] = True
        with self.assertRaisesRegex(ValueError, '配准未通过'):
            align(strip, strip.T.copy(), strip, strip.T.copy(), self.policy)

    def test_shared_reference_calibrated_16bit_and_mismatched_scale(self):
        import cv2

        self.photo('DEV', 20, anchor=True, annotate=True, weak=True)
        baseline = self.photo('VAL', 20, anchor=True)
        handheld = self.photo('VAL', 20, mode='handheld')
        other = self.photo('VAL', 20, brush='post')
        path = self.images / (handheld + '.png')
        rgb = np.asarray(Image.open(path)).astype(np.uint16) * 257
        rgb[:, :, 0] //= 2
        ok, encoded = cv2.imencode('.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        self.assertTrue(ok)
        encoded.tofile(path)
        self.policy['profiles']['low_red'] = dict(self.policy['profiles']['camera1'], r_gain=2.0)
        self.policy['profiles']['unknown_scale'] = dict(
            self.policy['profiles']['camera1'], scale='unmatched'
        )
        self.info[handheld]['calibration_id'] = 'low_red'
        self.info[other]['calibration_id'] = 'unknown_scale'
        dump(self.config, self.policy)
        out, _, _ = self.manual_run(self.make_manifest())
        frames = {r['image_id']: r for r in read_csv(out / 'frames.csv')}
        for key in ('rfp_pct', 'reference_id', 'q0'):
            self.assertEqual(frames[baseline][key], frames[handheld][key])
        self.assertAlmostEqual(
            float(frames[baseline]['mean_e']), float(frames[handheld]['mean_e']), places=4
        )
        self.assertEqual(frames[other]['rfp_pct'], '')
        self.assertIn('尺度', frames[other]['qc_reason'])

    def test_first_usable_disclosure_and_one_empty_denominator(self):
        self.photo('DEV', 20, anchor=True, annotate=True, weak=True)
        self.photo('VAL', 0, day='D2', anchor=True)
        broken = self.photo('VAL', 30, day='D2', dye=True)
        (self.images / (broken + '.png')).write_bytes(b'broken image')
        dye = self.photo('VAL', 20, day='D2', dye=True, frame=2)
        out, _, _ = self.manual_run(self.make_manifest())
        row = next(r for r in read_csv(out / 'spatial_pairs.csv') if r['subject'] == 'VAL')
        self.assertEqual((row['source_id'], row['status'], row['supported_pct']), (dye, 'ok', ''))
        self.assertEqual((float(row['detected_pct']), float(row['dice'])), (0, 0))
        frame = next(r for r in read_csv(out / 'frames.csv') if r['image_id'] == broken)
        self.assertEqual(frame['status'], 'disclosure_excluded')

    @unittest.skipUnless(find_spec("torch") is not None, "安装 unet 可选依赖后运行实际训练测试")
    def test_actual_unet_cli_route_on_unlabelled_target(self):
        import subprocess

        for i in range(1, 6):
            self.photo(
                'DEV', 10 + 2 * i, frame=i, anchor=i == 1, annotate=True, weak=True, shift=(i % 3, i % 2)
            )
        q = self.photo('VAL', 15, anchor=True)
        self.info[q]['tooth_mask'] = ''  # No manual segmentation available for inference.
        self.make_manifest()
        model, lock, out = self.root / 'unet.pt', self.root / 'lock.json', self.root / 'ai'
        env = dict(os.environ, PYTHONUTF8='1', PYTHONPATH=str(PACKAGE.parent))

        def cli(action, *options):
            args = [
                sys.executable,
                '-m',
                'qlf_stage2',
                action,
                '--manifest',
                str(self.manifest),
                '--device',
                'cpu',
                *map(str, options),
            ]
            result = subprocess.run(
                args, capture_output=True, encoding='utf8', env=env, cwd=self.root, timeout=180
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            return json.loads(result.stdout)

        cli('train', '--epochs', 10, '--size', 32, '--out', model)
        cli('calibrate', '--settings', self.config, '--model', model, '--out', lock)
        result = cli('analyze', '--lock', lock, '--model', model, '--out', out)
        self.assertEqual(result['tooth_source'], 'unet')
        row = next(r for r in read_csv(out / 'frames.csv') if r['image_id'] == q)
        self.assertEqual(row['status'], 'ok', row['qc_reason'])
        self.assertGreater(int(row['valid_pixels']), 0)
        self.assertTrue((out / row['red_path']).is_file())
