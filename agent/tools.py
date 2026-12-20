"""에이전트 도구. 읽기 도구는 세션 상태를 조회만 한다.

- highlight_button: 학생 화면을 바꾸는 행동이므로 승인(interrupt) 후에만 실행된다.
- notify_teacher: 교사 패널에 기록만 남긴다 (학생 화면은 바꾸지 않음).
"""

from __future__ import annotations

import json
from typing import Callable

from agent.session import Session


def _j(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)


def build_tools(session: Session) -> list[Callable]:
    def get_student_plan() -> str:
        """학생이 직접 말하거나 적은 오늘의 계획을 돌려준다.
        source=voice 면 음성 인식 결과라 받아쓰기 오타가 있을 수 있다 (예: '사진 너기')."""
        return _j({"plan_text": session.plan_text or "(아직 계획을 말하지 않음)",
                   "source": session.plan_source})

    def get_screen_state() -> str:
        """연습 페이지의 현재 단계와 지금 보이는 버튼 목록을 돌려준다.
        각 버튼: id, label, group(탭/리본/그림 메뉴/파일 창), order_in_group(그 묶음에서 앞에서 몇 번째), area(왼쪽/가운데/오른쪽)."""
        return _j(session.screen)

    def get_recent_interactions() -> str:
        """현재 단계의 버튼별 막힘 신호 요약과 최근 30초 이벤트를 돌려준다.
        current_step_signals_by_button: {버튼id: {max_dwell_s(가장 오래 머문 초), near_miss_count(빗나간 클릭 수),
            dwell_meets_profile, near_miss_meets_profile (프로필 기준과 비교한 결과)}}
        events: hover_dwell, near_miss_click, click(실제로 누른 버튼), idle(진행 없이 지난 초),
        step_change, attention_lost/attention_back. seconds_ago는 몇 초 전인지."""
        return _j(session.recent_interactions_view())

    def get_attention_state() -> str:
        """카메라로 본 얼굴 방향 상태를 돌려준다 (영상은 저장하지 않음).
        away_seconds: 화면을 보지 않은 지 몇 초, reengage_count_since_away: 그동안 다시 부른 횟수."""
        return _j(session.attention_state())

    def get_profile() -> str:
        """학생 프로필(말하는 방식, 고정 문구, 막힘/집중 이탈 기준, 다시 부르기 간격과 최대 횟수)과
        effective_thresholds(지난 연습 이력까지 반영해 지금 실제로 적용되는 막힘 기준)를 돌려준다."""
        return _j({**session.profile.model_dump(), "effective_thresholds": session.effective_thresholds()})

    def get_proposal_history() -> str:
        """이전 제안과 학생 응답(approve/reject/timeout/spoken/hint/alone)을 돌려준다.
        declined_or_unanswered_in_current_step: 지금 단계에서 이미 거절되거나 응답이 없었던 버튼 id 목록.
        help_stage_in_current_step: 보류 단계 (check_in_due=true 면 확인 질문을 할 차례).
        items의 resolved=True면 그 단계는 이미 넘어갔다는 뜻이다."""
        return _j(session.proposal_history_view())

    def get_learning_history() -> str:
        """지난 연습들에서 도움 제안에 학생이 어떻게 응답했는지 요약을 돌려준다.
        prefers_trying_alone=true 면 이 학생은 혼자 해 보기를 선호한다 (지난 제안의 절반 이상을 거절·스스로 해결).
        이 경우 막힘 기준이 두 배로 늘어나 있다 (effective_thresholds)."""
        return _j({**session.learning_history_view(), "effective_thresholds": session.effective_thresholds()})

    def highlight_button(target_id: str, message: str) -> str:
        """학생 화면에서 target_id 버튼에 외곽선을 그린다. 실행 전에 학생에게 message로 묻고 승인을 받는다.
        클릭은 학생이 직접 한다.
        주의: get_proposal_history 의 declined_or_unanswered_in_current_step 에 있는 버튼에는 호출하지 않는다."""
        return _j({"highlighted": target_id})

    def ask_check_in(message: str) -> str:
        """막힘 신호가 애매한 보류가 이어질 때, 정답은 말하지 않고 학생에게 도움이 필요한지 묻는다.
        학생은 [힌트 받기] 또는 [혼자 할게]로 대답한다. 실행 전에 학생의 대답을 기다린다."""
        return _j({"answer": "hint", "info": "학생이 힌트를 원함. 버튼 이름 없이 위치만 알려 주는 단서(kind=clue)를 내세요."})

    def notify_teacher(reason: str) -> str:
        """교사 패널에 '확인 필요'를 남긴다. 학생에게는 아무것도 보이지 않는다.
        같은 집중 이탈에 대해서는 한 번만 남는다."""
        att = session.attention_state()
        if att["teacher_already_notified_for_this_away"]:
            return _j({"noted": None, "info": "이번 집중 이탈은 이미 교사에게 알렸습니다. 침묵으로 끝내세요."})
        if not att["away_long_enough"]:
            return _j({"noted": None, "info": "잠깐 고개를 돌린 것입니다. 부르거나 알리지 말고 침묵으로 끝내세요."})
        if not att["reengage_limit_reached"]:
            return _j({"noted": None, "info": "아직 다시 부르기 횟수가 남았습니다. 교사 알림 대신 "
                                              "outcome=제안, kind=re_engage 로 다시 불러 주세요."})
        note = session.add_teacher_note(reason)
        return _j({"noted": note["reason"]})

    return [get_student_plan, get_screen_state, get_recent_interactions, get_attention_state,
            get_profile, get_proposal_history, get_learning_history, highlight_button, ask_check_in, notify_teacher]
