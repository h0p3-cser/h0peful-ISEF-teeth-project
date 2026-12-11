"""Run one or more V2 participants from a portable, versioned study manifest."""

from importlib.metadata import version
import hashlib
import math
from pathlib import Path
import platform
import re

from . import __version__
from .data import new_output, relative_path
from .files import dump, load, read_csv, sha
from .v2 import run_v2
from .v2_cohort import summarize_study


PARTICIPANT_TABLES = (
    "research_results.csv",
    "experiment_1_frames.csv", "experiment_1_by_view.csv",
    "experiment_2_frames.csv", "experiment_2_by_view.csv",
    "experiment_2_roi_frames.csv", "experiment_2_roi.csv",
    "experiment_3_pairs.csv", "experiment_3_by_view.csv",
)
SAFE_ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")
SHA256 = re.compile(r"[0-9a-f]{64}")
INTEGER = re.compile(r"[+-]?\d+")


def inside(root, name):
    """Resolve a portable study path supplied relative to the data root."""
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError("清单中的输入路径须使用相对路径和正斜杠")
    candidate = Path(name)
    path = (root / candidate).resolve()
    if candidate.is_absolute() or candidate.drive or ".." in candidate.parts or not path.is_relative_to(root):
        raise ValueError(f"输入路径超出数据目录：{name}")
    return path


def check_integrity(root, spec):
    manifest = inside(root, spec["file"])
    expected = spec["sha256"]
    if not isinstance(expected, str) or not SHA256.fullmatch(expected) or sha(manifest) != expected:
        raise ValueError("输入快照的 SHA-256 清单与研究清单不一致")
    seen = set()
    for raw in manifest.read_text(encoding="utf-8-sig").splitlines():
        row = raw.strip().split(None, 1)
        if not row:
            continue
        if len(row) != 2 or not SHA256.fullmatch(row[0]):
            raise ValueError(f"无效的 SHA-256 记录：{raw}")
        fingerprint, name = row
        path = inside(root, name)
        if path in seen or sha(path) != fingerprint:
            raise ValueError(f"输入快照校验失败：{name}")
        seen.add(path)
    if not seen:
        raise ValueError("SHA-256 清单为空")
    return {"manifest_sha256": expected, "verified_files": len(seen)}


def same_value(actual, expected):
    if actual == expected:
        return True
    # Exact text and integer counts remain exact. Float fields may differ at roundoff scale.
    if not actual or not expected or (INTEGER.fullmatch(actual) and INTEGER.fullmatch(expected)):
        return False
    try:
        return math.isclose(float(actual), float(expected), rel_tol=1e-10, abs_tol=1e-10)
    except (ValueError, TypeError):
        return False


def compare_table(actual, expected):
    if sha(actual) == sha(expected):
        return {"rows": len(read_csv(actual)), "byte_identical": True}
    a, b = read_csv(actual), read_csv(expected)
    if len(a) != len(b):
        raise ValueError(f"复现行数不一致：{expected.name}，得到 {len(a)}，参考 {len(b)}")
    for i, (new, reference) in enumerate(zip(a, b), 2):
        if tuple(new) != tuple(reference):
            raise ValueError(f"复现列名不一致：{expected.name}")
        for key in reference:
            if not same_value(new[key], reference[key]):
                raise ValueError(f"复现读数不同：{expected} 第 {i} 行 {key}，得到 {new[key]!r}，参考 {reference[key]!r}")
    return {"rows": len(a), "byte_identical": False}


def compare_results(output, reference, subjects):
    tables = ["research_results.csv", *(
        f"subjects/{subject}/{name}" for subject in subjects for name in PARTICIPANT_TABLES
    )]
    return {name: compare_table(output / name, reference / name) for name in tables}


def runtime():
    source = Path(__file__).parent
    digest = hashlib.sha256()
    for file in sorted(path for path in source.rglob("*") if path.suffix in (".py", ".json") and path.is_file()):
        digest.update(file.relative_to(source).as_posix().encode() + b"\0")
        digest.update(file.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return dict(
        stage2=__version__, python=platform.python_version(), system=platform.system(),
        architecture=platform.machine(), source_sha256=digest.hexdigest(),
        dependencies={name: version(name) for name in ("numpy", "opencv-python", "Pillow")},
    )


def study_entries(root, spec):
    if not isinstance(spec, dict):
        raise ValueError("研究清单须为 JSON 对象")
    entries = spec.get("participants")
    if spec.get("schema") != 1 or not isinstance(entries, list) or not entries:
        raise ValueError("研究清单需要 schema=1 和至少一个 participants 条目")
    seen = set()
    for row in entries:
        if not isinstance(row, dict):
            raise ValueError("participants 中每项须为 JSON 对象")
        subject = row["id"]
        if not isinstance(subject, str) or not SAFE_ID.fullmatch(subject) or subject.casefold() in seen:
            raise ValueError(f"受试者编号须安全且唯一：{subject}")
        seen.add(subject.casefold())
        bundle = inside(root, row["bundle"])
        if not bundle.is_dir():
            raise ValueError(f"找不到 {subject} 的数据包：{bundle}")
        options = {}
        for key in ("arch_masks", "prompts", "pairings"):
            if row.get(key):
                options[key] = inside(root, row[key])
        if not ("arch_masks" in options or "prompts" in options):
            raise ValueError(f"{subject} 需要已有牙弓掩膜目录或提示文件")
        exposure = row.get("match_exposure", False)
        if type(exposure) is not bool:
            raise ValueError(f"{subject} 的 match_exposure 必须是布尔值")
        yield subject, bundle, options, exposure


def run_study(study, data_root, out, *, weights=None, verify=False, published_path=None):
    study, root, out = Path(study).resolve(), Path(data_root).resolve(), Path(out).resolve()
    published_path = Path(published_path).resolve() if published_path else out
    spec = load(study)
    entries = list(study_entries(root, spec))
    threshold = spec.get("threshold_pct")
    if type(threshold) not in (int, float) or not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("研究清单需要正的 threshold_pct")
    if verify and (not spec.get("expected") or not spec.get("integrity")):
        raise ValueError("带 --verify 复跑需要清单中的 expected 和 integrity")
    integrity = check_integrity(root, spec["integrity"]) if spec.get("integrity") else None
    environment = runtime()
    subjects = [subject for subject, *_ in entries]
    with new_output(out, directory=True) as pending:
        summaries = []
        for subject, bundle, options, exposure in entries:
            folder = pending / "subjects" / subject
            try:
                summary = run_v2(
                    bundle, folder, threshold,
                    arch_masks=options.get("arch_masks"), prompts_path=options.get("prompts"),
                    pairings_path=options.get("pairings"), weights=weights, match_exposure=exposure,
                    published_path=published_path / "subjects" / subject,
                )
                if load(folder / "method.json")["subject"] != subject:
                    raise ValueError("研究清单编号与图像索引不符")
            except (OSError, ValueError, KeyError, ImportError, RuntimeError) as error:
                raise ValueError(f"{subject}：{error}") from error
            summaries.append({**summary, "output": f"subjects/{subject}"})
        cohort = summarize_study(pending, subjects, threshold)
        verified = compare_results(pending, inside(root, spec["expected"]), subjects) if verify else None
        dump(pending / "study_run.json", dict(
            schema=1, study_file=relative_path(study, published_path), study_sha256=sha(study),
            data_root=relative_path(root, published_path), runtime=environment, integrity=integrity,
            participants=summaries, verification=verified, cohort=cohort,
        ))
    return dict(output=str(out), subjects=len(subjects), views=cohort["views"],
                checked_input_files=integrity["verified_files"] if integrity else 0,
                verified_tables=len(verified) if verified else 0,
                identical_tables=sum(row["byte_identical"] for row in verified.values()) if verified else 0)
