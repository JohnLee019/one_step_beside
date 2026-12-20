"""교사 패널과 설명서에서 판단 근거를 쉬운 우리말로 보여 준다.

모델은 도구에서 읽은 이름(btn-picture, dwell_meets_profile=true 등)을 근거에 그대로 쓰기도 한다.
실행 기록(JSONL)에는 원문을 그대로 남기고, 사람에게 보여 줄 때만 이 파일로 바꾼다.
"""

from __future__ import annotations

import re
from typing import Any

KIND = {"next_button": "버튼 강조 제안", "re_engage": "다시 부르기", "teacher_alert": "교사에게 알림",
        "check_in": "확인 질문", "clue": "위치 단서"}

# 이름 → 값 → (문장 끝, '-지만', '-고')
_FLAGS: dict[str, dict[str, tuple[str, str, str]]] = {
    "dwell_meets_profile": {
        "true": ("머문 시간이 기준을 넘음", "머문 시간이 기준을 넘었지만", "머문 시간이 기준을 넘었고"),
        "false": ("머문 시간이 기준에 못 미침", "머문 시간이 기준에 못 미치지만", "머문 시간이 기준에 못 미치고")},
    "near_miss_meets_profile": {
        "true": ("빗나간 횟수가 기준을 넘음", "빗나간 횟수가 기준을 넘었지만", "빗나간 횟수가 기준을 넘었고"),
        "false": ("빗나간 횟수가 기준에 못 미침", "빗나간 횟수가 기준에 못 미치지만", "빗나간 횟수가 기준에 못 미치고")},
    "looking_at_screen": {
        "true": ("화면을 보고 있음", "화면을 보고 있지만", "화면을 보고 있고"),
        "false": ("화면을 보지 않음", "화면을 보지 않지만", "화면을 보지 않고"),
        "null": ("카메라를 쓰지 않음", "카메라를 쓰지 않지만", "카메라를 쓰지 않고")},
    "away_long_enough": {
        "true": ("화면을 보지 않은 시간이 기준을 넘음", "화면을 보지 않은 시간이 기준을 넘었지만", "화면을 보지 않은 시간이 기준을 넘었고"),
        "false": ("화면을 보지 않은 시간이 기준에 못 미침", "화면을 보지 않은 시간이 기준에 못 미치지만",
                  "화면을 보지 않은 시간이 기준에 못 미치고")},
    "reengage_limit_reached": {
        "true": ("다시 부르기를 정해진 횟수만큼 함", "다시 부르기를 정해진 횟수만큼 했지만", "다시 부르기를 정해진 횟수만큼 했고"),
        "false": ("다시 부를 횟수가 남음", "다시 부를 횟수가 남았지만", "다시 부를 횟수가 남았고")},
    "teacher_already_notified_for_this_away": {
        "true": ("교사에게 이미 알림", "교사에게 이미 알렸지만", "교사에게 이미 알렸고"),
        "false": ("교사에게 아직 알리지 않음", "교사에게 아직 알리지 않았지만", "교사에게 아직 알리지 않았고")},
    "check_in_due": {
        "true": ("확인 질문을 할 차례임", "확인 질문을 할 차례지만", "확인 질문을 할 차례이고"),
        "false": ("확인 질문을 할 차례가 아님", "확인 질문을 할 차례가 아니지만", "확인 질문을 할 차례가 아니고")},
    "clue_given_in_current_step": {
        "true": ("이번 단계에서 위치 단서를 이미 줌", "위치 단서를 이미 줬지만", "위치 단서를 이미 줬고"),
        "false": ("이번 단계에서 위치 단서를 아직 주지 않음", "위치 단서를 아직 주지 않았지만", "위치 단서를 아직 주지 않았고")},
    "student_requested_help_now": {
        "true": ("학생이 직접 도움을 부름", "학생이 직접 도움을 불렀지만", "학생이 직접 도움을 불렀고"),
        "false": ("학생이 도움을 부르지 않음", "학생이 도움을 부르지 않았지만", "학생이 도움을 부르지 않았고")},
    "prefers_trying_alone": {
        "true": ("혼자 해 보기를 좋아함", "혼자 해 보기를 좋아하지만", "혼자 해 보기를 좋아하고"),
        "false": ("혼자 해 보기를 특별히 좋아하지는 않음", "혼자 해 보기를 특별히 좋아하지는 않지만",
                  "혼자 해 보기를 특별히 좋아하지는 않고")},
    "camera_on": {
        "true": ("카메라가 켜져 있음", "카메라가 켜져 있지만", "카메라가 켜져 있고"),
        "false": ("카메라가 꺼져 있음", "카메라가 꺼져 있지만", "카메라가 꺼져 있고")},
}
_NAMES = {
    "declined_or_unanswered_in_current_step": "이번 단계에서 거절했거나 답하지 않은 버튼 목록",
    "current_step_signals_by_button": "버튼별 막힘 신호", "help_stage_in_current_step": "이번 단계의 도움 상태",
    "effective_thresholds": "지금 적용되는 기준", "reengage_count_since_away": "다시 부른 횟수",
    "reengage_max": "다시 부르는 최대 횟수", "attention_away_s": "집중 이탈 기준(초)", "away_seconds": "화면을 보지 않은 시간(초)",
    "stuck_dwell_s": "머묾 기준(초)", "stuck_near_miss": "빗나감 기준(회)", "near_miss_click": "빗나간 클릭",
    "near_miss_count": "빗나간 횟수", "max_dwell_s": "가장 오래 머문 시간(초)", "hover_dwell": "머묾", "idle_s": "진행 없는 시간(초)",
    "idle": "진행 없음", "highlight_button": "버튼 강조", "ask_check_in": "확인 질문", "notify_teacher": "교사 알림",
    "get_proposal_history": "지난 제안 기록", "get_attention_state": "집중 상태", "get_recent_interactions": "최근 움직임",
    "get_screen_state": "화면 상태", "get_student_plan": "학생의 계획", "get_profile": "학생 프로필",
    "get_learning_history": "지난 연습 기록", "looking_at_screen": "화면 보는지", "camera_on": "카메라 상태",
    "dwell_meets_profile": "머묾 기준", "near_miss_meets_profile": "빗나감 기준", "away_long_enough": "집중 이탈 기준",
    "reengage_limit_reached": "다시 부르기 횟수", "check_in_due": "확인 질문 차례", **KIND}
_FLAG = re.compile(r"(?<![A-Za-z_])(" + "|".join(_FLAGS) + r")(?:\s*(?:은|는|이|가|:|=|==))?\s*(true|false|null)(?![A-Za-z_])"
                   r"\s*((?:이지만|지만|이나|이며|이고|이므로|이다|임)(?![가-힣]))?", re.I)
_NAME = re.compile(r"(?<![A-Za-z_])(" + "|".join(sorted(_NAMES, key=len, reverse=True)) + r")(?![A-Za-z_])")


def _flag(m: re.Match) -> str:
    forms = _FLAGS[m[1].lower()].get(m[2].lower())
    if not forms:
        return m[0]
    end = m[3] or ""
    return forms[1] if end in ("이지만", "지만", "이나") else forms[2] if end in ("이며", "이고") else \
        forms[0] + (", 그래서" if end == "이므로" else "")


_NOT = re.compile(r"(true|false)\s*(?:가|이)?\s*(?:아님|아니다|아닙니다|아니(?=고|며|지만))", re.I)
_TRUTH = [  # 이름 없이 남은 true·false 표현
    (re.compile(r"(?:true|false)(?:가|이)?\s*아닌\s*(?=true|false)", re.I), ""),
    (re.compile(r"(기준[^.]*?)\s*모두\s*true(?:임|이다|입니다)?(?![가-힣])"), r"\1 모두 충족함"),
    (re.compile(r"(기준[^.]*?)\s*모두\s*false(?:임|이다|입니다)?(?![가-힣])"), r"\1 모두 못 미침"),
    (re.compile(r"충족 여부(?:는|가|은)?\s*:?\s*true(?:임|이다|입니다)?(?![가-힣])"), "기준을 충족함"),
    (re.compile(r"충족 여부(?:는|가|은)?\s*:?\s*false(?:임|이다|입니다)?(?![가-힣])"), "기준에 못 미침"),
    (re.compile(r"\s*\((?:true|false|null)\)"), ""),
    (re.compile(r"outcome\s*=\s*"), "결론 "), (re.compile(r"kind\s*=\s*"), "종류 "),
]


def plain(text: str, labels: dict[str, str] | None = None) -> str:
    """근거 한 줄을 우리말로. labels: 버튼 id → 화면에 보이는 이름."""
    for i, label in (labels or {}).items():
        shown, i, name = f"{label} 버튼", re.escape(i), re.escape(label)
        text = re.sub(rf"{name}(?:\s*버튼)?\s*\({i}\)(?:\s*버튼)?|(?<![A-Za-z0-9_-]){i}\s*\({name}\)(?:\s*버튼)?|"
                      rf"(?<![A-Za-z0-9_-]){i}(?![A-Za-z0-9_-])(?:\s*버튼)?", shown, text)
    text = _TRUTH[0][0].sub("", text)
    if _FLAG.search(text):  # 'true가 아님' → 'false임'
        text = _NOT.sub(lambda m: ("false" if m[1].lower() == "true" else "true")
                        + ("임" if m[0].endswith(("님", "다")) else "이"), text)
    text = _NAME.sub(lambda m: _NAMES[m[1]], _FLAG.sub(_flag, text))
    for pattern, shown in _TRUTH[1:]:
        text = pattern.sub(shown, text)
    return text.strip().rstrip(".")


def labels_of(record: dict[str, Any]) -> dict[str, str]:
    buttons = ((record.get("input") or {}).get("screen") or {}).get("visible_buttons", [])
    return {b["id"]: b["label"] for b in buttons if b.get("id") and b.get("label")}


def plain_evidence(record: dict[str, Any]) -> list[str]:
    labels = labels_of(record)
    return [plain(x, labels) for x in (record.get("decision") or {}).get("evidence", [])]
