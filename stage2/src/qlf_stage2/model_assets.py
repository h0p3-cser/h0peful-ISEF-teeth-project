"""Fetch the recorded upstream SAM 2.1 tiny checkpoint on request."""

from pathlib import Path
from shutil import copyfileobj
from urllib.request import Request, urlopen

from .data import new_output
from .files import sha


SAM_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/sam2.1_t.pt"
SAM_SHA256 = "3c1e81ca9b037dd39d70a014ddb9a813d6c4c4e12555420db7eaff31689bd4e3"
SAM_BYTES = 78105722


def fetch_sam(dest):
    dest = Path(dest).resolve()
    if dest.exists():
        if not dest.is_file() or sha(dest) != SAM_SHA256:
            raise ValueError(f"已存在其他内容，请选择新的权重路径：{dest}")
        return dict(weight=str(dest), sha256=SAM_SHA256, status="verified")
    with new_output(dest) as pending:
        request = Request(SAM_URL, headers={"User-Agent": "QLF-Stage2-checkpoint-download"})
        with urlopen(request, timeout=45) as source, pending.open("wb") as output:
            copyfileobj(source, output, length=1024*1024)
        if pending.stat().st_size != SAM_BYTES or sha(pending) != SAM_SHA256:
            raise ValueError("上游 SAM 检查点的大小或 SHA-256 不符")
    return dict(weight=str(dest), sha256=SAM_SHA256, status="downloaded")
