"""가상 학생의 지난 연습 요약을 파일에 저장·조회한다 (실제 학생 데이터 아님).

data/student_history.json = {profile_id: [{"date", "asked", "approved", "rejected", "timeout", "self_resolved", ...}]}
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

PATH = Path(__file__).resolve().parent.parent / "data" / "student_history.json"


def load(profile_id: str, path: Path = PATH) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get(profile_id, [])


def append(profile_id: str, facts: dict[str, Any], path: Path = PATH) -> dict[str, Any]:
    """보고서 사실(facts)에서 한 줄 요약을 만들어 덧붙인다."""
    a = facts["help"]["answers"]  # 한국어 키. '혼자 할게'도 도움을 사양한 것이므로 거절로 센다
    entry = {"date": time.strftime("%Y-%m-%d %H:%M"), "completed": facts["completed"],
             "seconds": facts["total_seconds"], "asked": facts["help"]["asked_student"],
             "approved": a.get("승인", 0), "rejected": a.get("거절", 0) + a.get("혼자 할게", 0), "timeout": a.get("응답 없음", 0),
             "self_resolved": a.get("스스로 해결", 0), "away_episodes": facts["attention"]["away_episodes"]}
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data.setdefault(profile_id, []).append(entry)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return entry
