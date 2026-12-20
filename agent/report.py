"""연습이 끝나면 교사용 요약 보고서를 만든다.

- 숫자(걸린 시간, 제안·승인 횟수, 집중 이탈 등)는 코드가 세션 기록에서 정확히 센다: session_facts()
- 해석과 다음 수업 제안은 Deep Agents가 읽기 도구로 사실을 읽고 쓴다: write_report()
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from deepagents import create_deep_agent
from pydantic import BaseModel, Field

from agent.deciding import build_model, model_name
from agent.session import Session

ANSWER_KO = {"approve": "승인", "reject": "거절", "timeout": "응답 없음", "self_resolved": "스스로 해결",
             "hint": "힌트 받기", "alone": "혼자 할게"}


def session_facts(s: Session) -> dict[str, Any]:
    now = s.clock()
    start = s.started_at or now
    # 단계별 머문 시간
    steps = []
    for i, st in enumerate(s.steps_log):
        end = s.steps_log[i + 1]["_t"] if i + 1 < len(s.steps_log) else now
        steps.append({"step": st["step"], "seconds": round(end - st["_t"], 1)})
    asked = [d for d in s.decisions if d["answer"]]
    answers = Counter(ANSWER_KO.get(d["answer"], d["answer"]) for d in asked)
    stuck_points = Counter(f"{d['step']} · {d['target_id']}" for d in asked if d["target_id"])
    reengages = [d for d in s.decisions if d["kind"] == "re_engage" and d["effect"] == "speak"]
    clues = sum(1 for d in s.decisions if d["effect"] == "clue")
    highlights = sum(1 for d in s.decisions if d["effect"] == "highlight")
    currently_away = s.attention["away_since"] is not None
    return {
        "student": s.profile.name,
        "plan": s.plan_text,
        "plan_source": "말" if s.plan_source == "voice" else "글",
        "total_seconds": round(now - start, 1),
        "completed": s.screen.get("step") == "사진 삽입 완료",
        "final_step": s.screen.get("step"),
        "time_by_step": steps,
        "help": {
            "asked_student": len(asked),
            "student_requested_help": s.help_request_count,
            "answers": dict(answers),
            "location_clues_given": clues,
            "buttons_highlighted": highlights,
            "finished_without_help": not (clues or highlights),
            "stuck_points": dict(stuck_points),
            "holds": sum(1 for d in s.decisions if d["outcome"] == "보류" and d["kind"] != "teacher_alert"),
            "silences": sum(1 for d in s.decisions if d["outcome"] == "침묵"),
            "guard_blocked_repeat_asks": sum(1 for d in s.decisions if d["guard"]),
        },
        "attention": {
            "camera_used": bool(s.away_episodes or reengages or s.attention["camera_on"]),
            "away_episodes": len(s.away_episodes) + (1 if currently_away else 0),
            "longest_away_seconds": max([e["seconds"] for e in s.away_episodes]
                                        + ([round(now - s.attention["away_since"], 1)] if currently_away else []),
                                        default=0),
            "reengage_spoken": len(reengages),
            "teacher_notes": [n["reason"] for n in s.teacher_notes],
        },
        "total_decisions": len(s.decisions),
    }


class TeacherReport(BaseModel):
    headline: str = Field(description="한 줄 요약 (예: '사진 넣기를 4분 만에 완료, 그림 버튼에서 1번 막힘')")
    went_well: list[str] = Field(description="잘한 점 1~3개. 사실에 근거")
    stuck_points: list[str] = Field(description="막힌 곳과 그때 어떻게 됐는지. 없으면 빈 목록")
    attention: str = Field(description="집중 상태 한두 문장. 카메라를 안 썼으면 그렇게 적기")
    next_class: list[str] = Field(description="다음 수업에서 교사가 해 볼 구체적 조정 2~3개")
    praise_for_student: str = Field(description="학생에게 그대로 읽어 줄 짧고 직설적인 칭찬 한 문장")


REPORT_PROMPT = """너는 특수교육 교사를 돕는 보조 에이전트다. 학생의 연습이 끝났다.
get_session_facts 와 get_profile 을 호출해 사실을 읽고, 교사가 바로 읽을 수 있는 짧은 보고서를 쓴다.

규칙
- 숫자는 get_session_facts 에 있는 것만 쓴다. 지어내지 않는다.
- help.finished_without_help 가 false 면 학생은 위치 단서나 버튼 강조를 받았다. 이때는 모든 항목에서
  '혼자', '스스로', '도움 없이'라고 쓰지 않는다. 받은 도움(단서 몇 번, 강조 몇 번)을 stuck_points 에 사실대로 적는다.
  클릭은 언제나 학생이 직접 했으므로 '직접 클릭했다'고는 쓸 수 있다.
- 학생을 진단하거나 평가하지 않는다. 관찰한 사실과 다음 수업의 조정만 쓴다.
- next_class 는 교사가 실제로 바꿀 수 있는 것: 버튼 크기·배치, 기다리는 시간(프로필 기준), 휴식 간격, 연습 순서 등.
  학생이 거절하거나 스스로 해결한 일이 많으면 '더 기다려 주기'를, 집중 이탈이 많으면 '짧게 나눠 연습'을 고려한다.
- praise_for_student 는 프로필의 말투(짧고 직설적, 비유 없음)로 쓴다.
- 모두 한국어로 쓴다.
"""


_ALONE = re.compile(r"혼자|스스로|독립적|혼잣힘|(?:자기|자신의|네|본인)\s*힘|도움[^.,]{0,8}(?:없이|받지 않)")
# '스스로'라고 써도 사실인 말: 도움을 청함, '혼자 할게'를 고름, 화면으로 돌아옴
_TRUE = re.compile(r"스스로[^.,]{0,12}(?:도와줘|도움[^.,]{0,4}(?:요청|청|불러|부름)(?![^.,]{0,3}없이))|['\"‘“]?혼자 할게['\"’”]?"
                   r"|혼자[^.,]{0,12}(?:고름|골라|선택)|스스로[^.,]{0,12}(?:화면|돌아)")
_SOLVED = re.compile(r"스스로[^.,]{0,6}해결")


def fix_claims(report: TeacherReport, facts: dict[str, Any]) -> list[str]:
    """도움을 받았는데 '혼자 했다'고 쓴 문장을 사실에 맞는 문장으로 바꾼다 (안전장치). 바꾼 원문을 돌려준다."""
    h = facts["help"]
    if h["finished_without_help"]:
        return []
    solved_alone = h["answers"].get("스스로 해결", 0) > 0

    def false_claim(text: str) -> bool:
        text = _TRUE.sub("", text)
        return bool(_ALONE.search(_SOLVED.sub("", text) if solved_alone else text))

    fixed = []
    if false_claim(report.headline):
        fixed.append(report.headline)
        m, s = divmod(int(facts["total_seconds"]), 60)
        report.headline = (f"{facts['plan']}: {'완료' if facts['completed'] else '진행 중'}, {m}분 {s}초. "
                           f"위치 단서 {h['location_clues_given']}번, 버튼 강조 {h['buttons_highlighted']}번")
    bad = [x for x in report.went_well if false_claim(x)]
    if bad:
        fixed += bad
        report.went_well = [x for x in report.went_well if x not in bad] or ["버튼을 모두 직접 클릭함"]
    bad = [x for x in report.stuck_points if false_claim(x)]
    if bad:
        fixed += bad
        report.stuck_points = [x for x in report.stuck_points if x not in bad] + [
            f"막힌 곳에서 위치 단서 {h['location_clues_given']}번, 버튼 강조 {h['buttons_highlighted']}번을 받음"]
    if false_claim(report.attention):
        fixed.append(report.attention)
        a = facts["attention"]
        report.attention = (f"화면을 보지 않은 일 {a['away_episodes']}번, 다시 부르기 {a['reengage_spoken']}번"
                            if a["camera_used"] else "카메라를 쓰지 않아 집중은 확인하지 않음")
    if false_claim(report.praise_for_student):
        fixed.append(report.praise_for_student)
        report.praise_for_student = "사진을 넣었어. 클릭도 직접 했어." if facts["completed"] else "오늘 연습 잘했어."
    return fixed


def write_report(session: Session, model: Any = None) -> dict[str, Any]:
    facts = session_facts(session)

    def get_session_facts() -> str:
        """이번 연습의 사실(걸린 시간, 단계별 시간, 도움 제안과 학생 응답, 집중 이탈, 교사 알림)을 돌려준다."""
        return json.dumps(facts, ensure_ascii=False)

    def get_profile() -> str:
        """학생 프로필(말투, 막힘·집중 기준)을 돌려준다."""
        return json.dumps(session.profile.model_dump(), ensure_ascii=False)

    agent = create_deep_agent(model=model or build_model(), tools=[get_session_facts, get_profile],
                              system_prompt=REPORT_PROMPT, response_format=TeacherReport)
    t0 = time.time()
    result = agent.invoke({"messages": [{"role": "user", "content": "이번 연습의 교사용 보고서를 써줘."}]})
    report = result.get("structured_response")
    fixed = fix_claims(report, facts) if report else []
    return {"facts": facts, "report": report.model_dump() if report else None,
            "guard": {"name": "alone_claim_corrected", "original": fixed} if fixed else None,
            "model": model_name(), "seconds": round(time.time() - t0, 2),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S")}


def _answers(answers: dict[str, int]) -> str:
    return " (" + ", ".join(f"{k} {v}" for k, v in answers.items()) + ")" if answers else ""


def to_markdown(out: dict[str, Any]) -> str:
    f, r = out["facts"], out["report"] or {}
    m, s = divmod(int(f["total_seconds"]), 60)
    lines = [f"# 교사용 연습 보고서 — {f['student']}", "",
             f"**{r.get('headline', '')}**", "",
             f"- 계획({f['plan_source']}): {f['plan']}",
             f"- 걸린 시간: {m}분 {s}초 · 완료: {'예' if f['completed'] else '아니오 (마지막 단계: ' + f['final_step'] + ')'}",
             f"- 도움 제안: {f['help']['asked_student']}번{_answers(f['help']['answers'])}"
             f" · 학생이 '도와줘'를 부름 {f['help']['student_requested_help']}번"
             f" · 보류 {f['help']['holds']} · 침묵 {f['help']['silences']}",
             f"- 받은 도움: 위치 단서 {f['help']['location_clues_given']}번 · 버튼 강조 {f['help']['buttons_highlighted']}번",
             f"- 집중 이탈: {f['attention']['away_episodes']}번 (최장 {f['attention']['longest_away_seconds']}초)"
             f" · 다시 부르기 {f['attention']['reengage_spoken']}번", ""]
    for title, key in (("잘한 점", "went_well"), ("막힌 곳", "stuck_points"), ("다음 수업 제안", "next_class")):
        lines.append(f"## {title}")
        lines += [f"- {x}" for x in r.get(key) or ["(없음)"]]
        lines.append("")
    lines += ["## 집중", r.get("attention", ""), "", "## 학생에게", f"> {r.get('praise_for_student', '')}"]
    if out.get("guard"):
        lines += ["", "도움을 받은 연습이라 '혼자 했다'는 문장은 사실에 맞게 고쳤습니다."]
    return "\n".join(lines)


def save(out: dict[str, Any], session_id: str, runs_dir: Path) -> Path:
    runs_dir.mkdir(exist_ok=True)
    base = runs_dir / f"report_{session_id}"
    base.with_suffix(".json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    md = base.with_suffix(".md")
    md.write_text(to_markdown(out), encoding="utf-8")
    return md
