"""실행 기록: 판단 1건 = JSONL 한 줄.
입력(판단 시점 상태), 도구 호출과 결과, 판단(근거 포함), 승인 응답, 최종 효과를 남긴다.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "runs"


def log_path(name: str) -> Path:
    RUNS_DIR.mkdir(exist_ok=True)
    return RUNS_DIR / f"{time.strftime('%Y%m%d')}_{name}.jsonl"


def write(record: dict[str, Any], name: str) -> Path:
    return write_to(log_path(name), record)


def write_to(path: Path, record: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = {"logged_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
    return path
