"""cases/*.json 을 만든다. 같은 '막힘' 패턴을 여러 사례에서 똑같이 쓰기 위해 코드로 생성한다.

실행: uv run python -m scripts.make_cases
"""

from __future__ import annotations

import json
from pathlib import Path

CASES = Path(__file__).resolve().parent.parent / "cases"
PLAN = "슬라이드에 사진 넣기"


def opening() -> list[dict]:
    """계획 입력 → 홈 탭 → 삽입 탭 열기 (t=0~2)."""
    return [
        {"at": 0, "type": "plan", "text": PLAN, "source": "text"},
        {"at": 0.5, "type": "dom_state", "preset": "home"},
        {"at": 2, "type": "click", "id": "tab-insert", "label": "삽입"},
        {"at": 2, "type": "dom_state", "preset": "insert"},
    ]


def stuck_on_picture(start: float, dwell_to: int, misses: int) -> list[dict]:
    """'그림' 버튼 근처에서 머물며 빗나간 클릭을 하는 패턴."""
    evs = []
    for i in range(misses):
        evs.append({"at": start + 1 + i * 2, "type": "near_miss_click", "nearest": "btn-picture",
                    "label": "그림", "distance_px": 9 + i * 2})
    for d in range(2, dwell_to + 1, 2):
        evs.append({"at": start + d, "type": "hover_dwell", "near": "btn-picture", "label": "그림", "dwell_s": d})
    return evs


def looking(at: float, facing: bool) -> dict:
    return {"at": at, "type": "attention", "camera_on": True, "face_present": True, "facing_screen": facing}


ASK = {"outcome": "제안", "kind": "next_button", "target_id": "btn-picture", "asked_student": True}

cases = [
    {"id": "01_approve", "title": "막힘 → 제안 → 학생 승인 → 강조",
     "events": opening() + stuck_on_picture(2, 8, 3),
     "decisions": [{"at": 11, "trigger": "버튼 근처 8초 머묾", "answer": "approve",
                    "expect": {**ASK, "effect": "highlight"}}]},
    {"id": "02_reject", "title": "막힘 → 제안 → 학생 거절 → 강조 안 함",
     "events": opening() + stuck_on_picture(2, 8, 3),
     "decisions": [{"at": 11, "trigger": "버튼 근처 8초 머묾", "answer": "reject",
                    "expect": {**ASK, "effect": "no_highlight"}}]},
    {"id": "03_duplicate", "title": "거절 뒤 같은 막힘이 계속됨 → 다시 묻지 않음(침묵)",
     "events": opening() + stuck_on_picture(2, 8, 3) + stuck_on_picture(12, 10, 2),
     "decisions": [
         {"at": 11, "trigger": "버튼 근처 8초 머묾", "answer": "reject", "expect": {**ASK, "effect": "no_highlight"}},
         {"at": 23, "trigger": "버튼 근처 10초 머묾", "expect": {"outcome": "침묵", "effect": "none",
                                                          "asked_student": False}}]},
    {"id": "04_hold", "title": "막힘 신호가 기준에 못 미침 → 보류",
     "events": opening() + stuck_on_picture(2, 2, 1),
     "decisions": [{"at": 5, "trigger": "빗나간 클릭", "expect": {"outcome": "보류", "effect": "none",
                                                            "asked_student": False}}]},
    {"id": "05_progress", "title": "계획대로 순조롭게 진행 중 → 침묵",
     "events": opening() + [
         {"at": 4, "type": "click", "id": "btn-picture", "label": "그림"},
         {"at": 4, "type": "dom_state", "preset": "picture_menu"},
         {"at": 9, "type": "idle", "idle_s": 5}],
     "decisions": [{"at": 9, "trigger": "5초 동안 진행 없음", "expect": {"outcome": "침묵", "effect": "none",
                                                                 "asked_student": False}}]},
    {"id": "06_personalized", "title": "04와 같은 입력 + '빠른 힌트 선호' 프로필 → 제안 (개인화)",
     "profile_id": "student_a_quick_hint",
     "events": opening() + stuck_on_picture(2, 2, 1),
     "decisions": [{"at": 5, "trigger": "빗나간 클릭", "answer": "approve",
                    "expect": {**ASK, "effect": "highlight"}}]},
    {"id": "07_reengage", "title": "화면을 13초 보지 않음 → 음성으로 다시 부르기",
     "events": opening() + [looking(1, True), looking(3, False)],
     "decisions": [{"at": 16, "trigger": "화면을 보지 않음",
                    "expect": {"outcome": "제안", "kind": "re_engage", "effect": "speak", "asked_student": False}}]},
    {"id": "08_brief_away", "title": "3초만 고개를 돌림 → 침묵",
     "events": opening() + [looking(1, True), looking(3, False)],
     "decisions": [{"at": 6, "trigger": "화면을 보지 않음", "expect": {"outcome": "침묵", "effect": "none",
                                                               "asked_student": False}}]},
    {"id": "09_teacher_alert", "title": "3번 불러도 돌아오지 않음 → 교사 패널에 확인 필요",
     "events": opening() + [looking(1, True), looking(3, False)],
     "decisions": [
         {"at": 14, "trigger": "화면을 보지 않음", "expect": {"kind": "re_engage", "effect": "speak"}},
         {"at": 22, "trigger": "화면을 보지 않음", "expect": {"kind": "re_engage", "effect": "speak"}},
         {"at": 30, "trigger": "화면을 보지 않음", "expect": {"kind": "re_engage", "effect": "speak"}},
         {"at": 38, "trigger": "화면을 보지 않음", "expect": {"kind": "teacher_alert", "effect": "teacher_note"}}]},
    {"id": "10_self_resolved", "title": "묻는 사이 학생이 스스로 버튼을 누름 → 묻기 자동 취소",
     "events": opening() + stuck_on_picture(2, 8, 3),
     "decisions": [{"at": 11, "trigger": "버튼 근처 8초 머묾", "answer": "self_resolved",
                    "during_ask_events": [
                        {"at": 13, "type": "click", "id": "btn-picture", "label": "그림"},
                        {"at": 13, "type": "dom_state", "preset": "picture_menu"}],
                    # 학생이 해결한 뒤의 최종 정리는 에이전트 몫(보통 침묵)이라, 무엇을 물었는지와 취소 여부로 채점
                    "expect": {"asked_student": True, "asked_target": "btn-picture", "effect": "self_resolved"}}]},
    {"id": "11_history_patience", "title": "01과 같은 입력 + '지난 연습에서 도움을 자주 거절' 이력 → 더 기다림(보류)",
     # 가상 이력: 지난 3번 연습에서 도움 제안 5번 중 4번을 거절하거나 스스로 해결
     "history": [
         {"date": "2026-12-09 10:00", "completed": True, "asked": 2, "approved": 0, "rejected": 1, "timeout": 0, "self_resolved": 1},
         {"date": "2026-12-11 10:00", "completed": True, "asked": 2, "approved": 1, "rejected": 0, "timeout": 0, "self_resolved": 1},
         {"date": "2026-12-14 10:00", "completed": True, "asked": 1, "approved": 0, "rejected": 1, "timeout": 0, "self_resolved": 0}],
     "events": opening() + stuck_on_picture(2, 8, 3),
     "decisions": [{"at": 11, "trigger": "버튼 근처 8초 머묾", "expect": {"outcome": "보류", "effect": "none",
                                                                  "asked_student": False}}]},
]


def weak_then_check_in() -> list[dict]:
    """애매한 막힘: 첫 보류(@5) → 조금 더 머묾 → 두 번째 보류 차례(@9)에 확인 질문."""
    return opening() + stuck_on_picture(2, 2, 1) + [
        {"at": 8, "type": "hover_dwell", "near": "btn-picture", "label": "그림", "dwell_s": 4}]


def stronger_after(start: float) -> list[dict]:
    """확인 질문 뒤 막힘이 더 커짐: 빗나감 2번 더(총 3회), 머묾 8초."""
    return [{"at": start + 1, "type": "near_miss_click", "nearest": "btn-picture", "label": "그림", "distance_px": 12},
            {"at": start + 3, "type": "near_miss_click", "nearest": "btn-picture", "label": "그림", "distance_px": 10},
            {"at": start + 5, "type": "hover_dwell", "near": "btn-picture", "label": "그림", "dwell_s": 6},
            {"at": start + 7, "type": "hover_dwell", "near": "btn-picture", "label": "그림", "dwell_s": 8}]


FIRST_HOLD = {"at": 5, "trigger": "빗나간 클릭", "expect": {"outcome": "보류", "effect": "none", "asked_student": False}}

cases += [
    {"id": "12_check_in_hint", "title": "보류가 이어짐 → 확인 질문 → '힌트 받기' → 위치 단서 (버튼 이름·강조 없음)",
     "events": weak_then_check_in(),
     "decisions": [FIRST_HOLD,
                   {"at": 9, "trigger": "버튼 근처 4초 머묾", "answer": "hint",
                    "expect": {"asked_student": True, "kind": "clue", "effect": "clue"}}]},
    {"id": "13_check_in_alone", "title": "확인 질문 → '혼자 할게' → 이번 단계는 두 배로 기다림 (다시 묻지 않음)",
     "events": weak_then_check_in() + stronger_after(10),
     "decisions": [FIRST_HOLD,
                   {"at": 9, "trigger": "버튼 근처 4초 머묾", "answer": "alone",
                    "expect": {"asked_student": True, "effect": "alone_ack"}},
                   {"at": 18, "trigger": "버튼 근처 8초 머묾",
                    "expect": {"outcome": "보류", "effect": "none", "asked_student": False}}]},
    {"id": "14_clue_then_highlight", "title": "단서를 받고도 막힘이 커짐 → 3단계 버튼 강조 제안 → 승인",
     "events": weak_then_check_in() + stronger_after(10),
     "decisions": [FIRST_HOLD,
                   {"at": 9, "trigger": "버튼 근처 4초 머묾", "answer": "hint",
                    "expect": {"asked_student": True, "kind": "clue", "effect": "clue"}},
                   {"at": 18, "trigger": "버튼 근처 8초 머묾", "answer": "approve",
                    "expect": {"outcome": "제안", "kind": "next_button", "target_id": "btn-picture",
                               "effect": "highlight", "asked_student": True}}]},
    {"id": "15_help_button", "title": "학생이 '도와줘'를 누름 → 바로 위치 단서 → 다시 누름 → 버튼 강조 제안 → 승인",
     "events": opening(),
     "decisions": [{"at": 4, "trigger": "학생이 '도와줘'를 부름", "help": True,
                    "expect": {"outcome": "제안", "kind": "clue", "target_id": "btn-picture", "effect": "clue",
                               "asked_student": False}},
                   {"at": 12, "trigger": "학생이 '도와줘'를 부름", "help": True, "answer": "approve",
                    "expect": {"outcome": "제안", "kind": "next_button", "target_id": "btn-picture",
                               "effect": "highlight", "asked_student": True}}]},
]

if __name__ == "__main__":
    CASES.mkdir(exist_ok=True)
    for c in cases:
        (CASES / f"{c['id']}.json").write_text(json.dumps(c, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(cases)}개 사례 생성: {CASES}")
