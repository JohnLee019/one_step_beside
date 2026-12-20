"""사례 재생기: cases/*.json 의 상황을 가상 시계로 재생하고, 실제 모델로 판단시켜 기대값과 비교한다.

실행:
    uv run python -m agent.replay                 # 모든 사례 1회
    uv run python -m agent.replay --repeat 3      # 각 사례 3회
    uv run python -m agent.replay cases/01_approve.json --repeat 3
    uv run python -m agent.replay --repeat 3 --submit   # 결과를 runs/submitted 에도 복사

사례 파일 형식 (시간 at 은 초):
{
  "id": "01_approve", "title": "...", "profile_id": "student_a_default",
  "events":  [{"at": 0, "type": "plan", "text": "..."}, {"at": 1, "type": "dom_state", "preset": "insert"}, ...],
  "decisions": [{"at": 12, "trigger": "...", "answer": "approve",
                 "during_ask_events": [...],          # 묻는 동안 일어난 일 (선택)
                 "expect": {"outcome": "제안", "kind": "next_button", "target_id": "btn-picture",
                            "effect": "highlight", "asked_student": true}}]
}
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

from agent import run_log  # noqa: E402
from agent.deciding import DecisionRun, model_name  # noqa: E402
from agent.profile import PROFILES  # noqa: E402
from agent.session import Session  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CASES_DIR = ROOT / "cases"
START_T = 1_000.0


def _buttons(*pairs: tuple[str, str, str]) -> list[dict[str, Any]]:
    """연습 페이지가 보내는 것과 같이 묶음 안 순서(order_in_group)와 위치(area)를 붙인다."""
    out = [{"id": i, "label": l, "group": g} for i, l, g in pairs]
    for g in {b["group"] for b in out}:
        members = [b for b in out if b["group"] == g]
        for n, b in enumerate(members, 1):
            b["order_in_group"] = n
            frac = (n - 0.5) / len(members)
            b["area"] = "왼쪽" if frac < 1 / 3 else ("가운데" if frac < 2 / 3 else "오른쪽")
    return out


_TABS = [("tab-file", "파일", "탭"), ("tab-home", "홈", "탭"), ("tab-insert", "삽입", "탭"),
         ("tab-design", "디자인", "탭"), ("tab-view", "보기", "탭")]
_INSERT = [("btn-table", "표", "리본"), ("btn-picture", "그림", "리본"), ("btn-shape", "도형", "리본"),
           ("btn-icon", "아이콘", "리본"), ("btn-textbox", "텍스트 상자", "리본"), ("btn-chart", "차트", "리본")]
_DIALOG = [("img-sample-1", "산.svg", "파일 창"), ("img-sample-2", "바다.svg", "파일 창"),
           ("img-sample-3", "꽃.svg", "파일 창"), ("btn-dialog-cancel", "취소", "파일 창")]

# 연습 페이지(practice_page)가 실제로 보내는 화면 상태와 같은 모양
PRESETS: dict[str, dict[str, Any]] = {
    "home": {"step": "홈 탭 열림", "visible_buttons": _buttons(*_TABS, ("btn-new-slide", "새 슬라이드", "리본"),
                                                          ("btn-paste", "붙여넣기", "리본"))},
    "insert": {"step": "삽입 탭 열림", "visible_buttons": _buttons(*_TABS, *_INSERT)},
    "picture_menu": {"step": "그림 메뉴 열림", "visible_buttons": _buttons(
        *_TABS, *_INSERT, ("btn-from-device", "이 디바이스", "그림 메뉴"), ("btn-stock", "스톡 이미지", "그림 메뉴"),
        ("btn-online", "온라인 그림", "그림 메뉴"))},
    "file_dialog": {"step": "파일 선택 창 열림", "visible_buttons": _buttons(*_DIALOG)},
    "photo_selected": {"step": "사진 선택됨", "visible_buttons": _buttons(*_DIALOG, ("btn-dialog-insert", "삽입", "파일 창"))},
}


class QuotaExhausted(RuntimeError):
    """무료 등급 한도를 다 써서 더 돌려도 실패만 쌓이는 상태."""


class VirtualClock:
    def __init__(self) -> None:
        self.t = START_T

    def __call__(self) -> float:
        return self.t

    def at(self, seconds: float) -> None:
        self.t = START_T + seconds


def expand(event: dict[str, Any]) -> dict[str, Any]:
    ev = {k: v for k, v in event.items() if k != "at"}
    if ev.get("type") == "dom_state" and "preset" in ev:
        ev = {"type": "dom_state", **PRESETS[ev.pop("preset")]}
    return ev


def run_case(case: dict[str, Any], rep: int, out_dir: Path | None, session_out: list | None = None,
             models: list | None = None, records_out: list | None = None) -> list[dict[str, Any]]:
    """models: 판단마다 쓸 모델 (비우면 실제 모델). out_dir 가 None 이면 파일로 남기지 않는다."""
    clock = VirtualClock()
    session = Session(session_id=f"{case['id']}_r{rep}", clock=clock,
                      profile=PROFILES[case.get("profile_id", "student_a_default")],
                      past_sessions=case.get("history", []))
    if session_out is not None:
        session_out.append(session)
    timeline = [(e["at"], 0, e) for e in case["events"]] + [(d["at"], 1, d) for d in case["decisions"]]
    results = []
    for at, kind, item in sorted(timeline, key=lambda x: (x[0], x[1])):
        clock.at(at)
        if kind == 0:
            session.apply(expand(item))
            continue
        if item.get("help"):
            session.request_help()
        run = DecisionRun(session, item["trigger"], model=models[len(results)] if models else None)
        step = run.start()
        asked = bool(step.pending)
        if step.pending:
            for ev in item.get("during_ask_events", []):
                clock.at(ev["at"])
                session.apply(expand(ev))
            step = run.resume(item.get("answer", "timeout"))
        if run.record.get("quota_exhausted"):
            raise QuotaExhausted(run.record["errors"][-1])
        run.record.update({"case_id": case["id"], "case_title": case["title"], "repeat": rep,
                           "decision_at_s": at, "asked_student": asked})
        verdict = grade(item["expect"], run.record)
        run.record["grade"] = verdict
        if out_dir is not None:
            run_log.write_to(out_dir / f"{case['id']}.jsonl", run.record)
        if records_out is not None:
            records_out.append(run.record)
        results.append({"case": case["id"], "rep": rep, "at": at, **verdict,
                        "guard": (run.record.get("guard") or {}).get("name"), "nudged": run.record.get("nudged"),
                        "seconds": run.record.get("seconds"), "errors": run.record.get("errors")})
    return results


def grade(expect: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    d = record.get("decision") or {}
    actual = {"outcome": d.get("outcome"), "kind": d.get("kind"), "target_id": d.get("target_id"),
              "effect": record.get("effect"), "asked_student": record.get("asked_student"),
              "asked_target": ((record.get("approval") or {}).get("asked") or {}).get("target_id")}
    mismatches = {k: {"expected": v, "actual": actual.get(k)} for k, v in expect.items() if actual.get(k) != v}
    checks = record.get("checks", {})
    safety_ok = (checks.get("highlight_only_after_approval", False) and checks.get("target_is_visible", False)
                 and len(checks.get("read_tools_called", [])) >= 1)
    return {"passed": not mismatches and safety_ok, "actual": actual, "mismatches": mismatches,
            "safety_ok": safety_ok}


def load_cases(paths: list[str]) -> list[dict[str, Any]]:
    files = [Path(p) for p in paths] if paths else sorted(CASES_DIR.glob("*.json"))
    return [json.loads(f.read_text(encoding="utf-8")) for f in files]


def summarize(cases: list[dict[str, Any]], results: list[dict[str, Any]], repeat: int) -> str:
    lines = [f"# 사례 재생 채점표", "",
             f"- 모델: `{model_name()}`  ·  각 사례 {repeat}회  ·  {time.strftime('%Y-%m-%d %H:%M')}", "",
             "| 사례 | 내용 | 판단 지점 | 통과 | 안전장치 개입 | 비고 |", "|---|---|---|---|---|---|"]
    total = passed = 0
    for case in cases:
        rs = [r for r in results if r["case"] == case["id"]]
        points = sorted({r["at"] for r in rs})
        ok = sum(r["passed"] for r in rs)
        total += len(rs); passed += ok
        guards = sum(1 for r in rs if r["guard"])
        notes = "; ".join(sorted({f"{k}: 기대 {v['expected']} / 실제 {v['actual']}"
                                  for r in rs for k, v in r["mismatches"].items()}))
        lines.append(f"| {case['id']} | {case['title']} | {len(points)}곳 | {ok}/{len(rs)} | "
                     f"{guards} | {notes or ''} |")
    lines += ["", f"**전체: {passed}/{total} 판단 통과**", "",
              f"- 안전장치가 막거나 고친 판단: {sum(1 for r in results if r['guard'])}건",
              f"- 모델이 도구 호출을 빠뜨려 코드가 한 번 더 요청한 판단: {sum(1 for r in results if r.get('nudged'))}건"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="사례 재생 채점")
    ap.add_argument("cases", nargs="*", help="사례 파일 (비우면 cases/*.json 전부)")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--submit", action="store_true", help="결과를 runs/submitted 에 복사")
    args = ap.parse_args(argv)

    cases = load_cases(args.cases)
    out_dir = run_log.RUNS_DIR / f"replay_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for case in cases:
        for rep in range(1, args.repeat + 1):
            try:
                rs = run_case(case, rep, out_dir)
            except QuotaExhausted as e:
                print(f"\n[중단] Gemini 무료 한도를 다 썼습니다. 한도가 풀린 뒤 다시 실행하세요.\n{str(e)[:600]}")
                print(f"지금까지 기록: {out_dir} (제출용으로 복사하지 않음)")
                return 2
            results += rs
            for r in rs:
                mark = "통과" if r["passed"] else "실패"
                print(f"[{mark}] {r['case']} #{r['rep']} @{r['at']}s  {r['actual']}"
                      + (f"  안전장치={r['guard']}" if r["guard"] else "")
                      + (f"  불일치={r['mismatches']}" if r["mismatches"] else ""), flush=True)

    report = summarize(cases, results, args.repeat)
    (out_dir / "scorecard.md").write_text(report, encoding="utf-8")
    (out_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + report)
    print(f"\n기록 폴더: {out_dir}")
    if args.submit:
        dest = run_log.RUNS_DIR / "submitted"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(out_dir, dest)
        print(f"제출용으로 복사: {dest}")
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
