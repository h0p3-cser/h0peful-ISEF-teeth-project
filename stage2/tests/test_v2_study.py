import shutil
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

if find_spec("qlf_stage2") is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qlf_stage2.files import dump, load, read_csv, sha
from qlf_stage2.v2_demo import generate_participant
from qlf_stage2.v2_study import PARTICIPANT_TABLES, run_study


class StudyTest(unittest.TestCase):
    def setUp(self):
        self.workspace = tempfile.TemporaryDirectory()
        self.addCleanup(self.workspace.cleanup)
        self.root = Path(self.workspace.name)
        self.data = self.root / "local data"
        self.study = self.root / "study.json"

    def test_add_fifth_participant_with_four_frames(self):
        entries = [generate_participant(self.data, f"SYN{i:03}", variant=i) for i in range(1, 5)]
        spec = dict(schema=1, threshold_pct=20., participants=entries)
        dump(self.study, spec)
        initial, expanded = self.root / "initial", self.root / "expanded"
        self.assertEqual(run_study(self.study, self.data, initial)["views"], 12)
        entries.append(generate_participant(self.data, "SYN005", frames=4))
        dump(self.study, spec)
        report = run_study(self.study, self.data, expanded)
        self.assertEqual((report["subjects"], report["views"]), (5, 15))
        self.assertEqual(read_csv(initial / "research_results.csv"), read_csv(expanded / "research_results.csv")[:12])
        original = expanded / "subjects/SYN005"
        self.assertEqual(len(read_csv(original / "experiment_1_frames.csv")), 24)
        self.assertEqual(len(read_csv(original / "experiment_2_frames.csv")), 24)
        self.assertEqual(len(read_csv(original / "experiment_2_roi_frames.csv")), 16)
        self.assertEqual(len(read_csv(original / "experiment_3_pairs.csv")), 12)
        for row in read_csv(original / "inputs.csv"):
            self.assertEqual(sha(original / row["path"]), row["sha256"])
            self.assertTrue((original / row["arch_mask"]).is_file())
        self.assertEqual(load(expanded / "study_run.json")["cohort"]["fixed_icc_occasions"], 3)

    def test_verified_replay_and_input_change_abort(self):
        spec = dict(schema=1, threshold_pct=20., participants=[generate_participant(self.data, "SYN001")])
        dump(self.study, spec)
        first = self.root / "first"
        run_study(self.study, self.data, first)
        expected = self.data / "expected"
        dest = expected / "subjects/SYN001"
        dest.mkdir(parents=True)
        shutil.copyfile(first / "research_results.csv", expected / "research_results.csv")
        for filename in PARTICIPANT_TABLES:
            shutil.copyfile(first / "subjects/SYN001" / filename, dest / filename)
        manifest = self.data / "SHA256SUMS.txt"
        files = sorted(path for path in self.data.rglob("*") if path.is_file())
        manifest.write_text("".join(f"{sha(path)}  {path.relative_to(self.data).as_posix()}\n" for path in files), encoding="utf-8")
        spec.update(expected="expected", integrity={"file": manifest.name, "sha256": sha(manifest)})
        dump(self.study, spec)
        checked = run_study(self.study, self.data, self.root / "verified", verify=True)
        self.assertEqual(checked["verified_tables"], len(PARTICIPANT_TABLES)+1)
        self.assertEqual(checked["identical_tables"], checked["verified_tables"])
        manifest_input = self.data / "SYN001/bundle/metadata/images.json"
        manifest_input.write_bytes(manifest_input.read_bytes() + b"\n")
        rejected = self.root / "rejected"
        with self.assertRaisesRegex(ValueError, "输入快照校验失败"):
            run_study(self.study, self.data, rejected, verify=True)
        self.assertFalse(rejected.exists())
