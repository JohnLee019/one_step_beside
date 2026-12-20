"""API 키 없이 도는 테스트. 가짜 모델로 '코드가 보장해야 하는 것'을 확인한다.

- 승인 없이는 강조되지 않는다
- 거절·무응답·스스로 해결이 기록되고, 같은 단계에서 이미 거절된 버튼은 학생에게 다시 묻지 않는다 (안전장치)
- 교사 알림은 같은 집중 이탈에 한 번만 남는다
- 실행 기록에 입력·도구 호출·판단·결과가 모두 남는다
"""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agent.deciding import DecisionRun
from agent.profile import DEFAULT_PROFILE
from agent.replay import PRESETS, VirtualClock, expand
from agent.session import Session
from agent.tools import build_tools

READ_TOOLS = ["get_student_plan", "get_screen_state", "get_recent_interactions", "get_attention_state",
              "get_profile", "get_proposal_history", "get_learning_history"]


class ScriptedModel(BaseChatModel):
    """미리 정한 순서대로 도구 호출/답을 내는 가짜 모델."""

    script: list[list[tuple[str, dict]]]

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):  # noqa: ANN001
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:  # noqa: ANN001
        calls = self.script.pop(0)
        msg = AIMessage(content="", tool_calls=[
            {"name": n, "args": a, "id": f"call_{uuid.uuid4().hex[:8]}", "type": "tool_call"} for n, a in calls])
        return ChatResult(generations=[ChatGeneration(message=msg)])


def reads() -> list[tuple[str, dict]]:
    return [(n, {}) for n in READ_TOOLS]


def final(**decision: Any) -> list[tuple[str, dict]]:
    return [("Decision", {"evidence": ["테스트"], **decision})]


def stuck_session() -> tuple[Session, VirtualClock]:
    clock = VirtualClock()
    s = Session(session_id="test", clock=clock)
    s.apply({"type": "plan", "text": "슬라이드에 사진 넣기"})
    s.apply(expand({"type": "dom_state", "preset": "insert"}))
    for i in range(3):
        clock.at(i + 1)
        s.apply({"type": "near_miss_click", "nearest": "btn-picture", "label": "그림", "distance_px": 10})
    clock.at(8)
    s.apply({"type": "hover_dwell", "near": "btn-picture", "label": "그림", "dwell_s": 8})
    return s, clock


def ask_then(decision: dict) -> list[list[tuple[str, dict]]]:
    return [reads(), [("highlight_button", {"target_id": "btn-picture", "message": "그림 버튼을 같이 볼까?"})],
            final(**decision)]


PROPOSE = {"outcome": "제안", "kind": "next_button", "target_id": "btn-picture", "message": "그림 버튼을 같이 볼까?"}


# ---------------- 세션 요약 ----------------
def test_signals_compare_with_profile():
    s, _ = stuck_session()
    sig = s.signals_by_button()["btn-picture"]
    assert sig["max_dwell_s"] == 8 and sig["near_miss_count"] == 3
    assert sig["dwell_meets_profile"] and sig["near_miss_meets_profile"]


def test_step_change_resolves_old_proposal():
    s, _ = stuck_session()
    s.add_proposal("next_button", "btn-picture", "reject")
    assert s.proposal_history_view()["declined_or_unanswered_in_current_step"] == ["btn-picture"]
    s.apply(expand({"type": "dom_state", "preset": "picture_menu"}))
    assert s.proposal_history_view()["declined_or_unanswered_in_current_step"] == []
    assert s.history[0]["resolved"] is True


def test_camera_off_never_counts_as_away():
    s, clock = stuck_session()
    s.apply({"type": "attention", "camera_on": True, "face_present": True, "facing_screen": False})
    clock.at(30)
    assert s.attention_state()["away_seconds"] == 22
    s.apply({"type": "attention", "camera_on": False})
    assert s.attention_state()["away_seconds"] == 0


def test_teacher_note_only_once_per_away():
    s, clock = stuck_session()
    s.apply({"type": "attention", "camera_on": True, "face_present": False, "facing_screen": False})
    notify = {t.__name__: t for t in build_tools(s)}["notify_teacher"]
    notify("너무 이름")  # 아직 다시 부르기 횟수가 남음 → 알림 안 남김
    clock.at(8 + DEFAULT_PROFILE.attention_away_s + 1)
    notify("횟수가 남음")
    assert len(s.teacher_notes) == 0
    for _ in range(DEFAULT_PROFILE.reengage_max):
        s.add_proposal("re_engage", None, "spoken")
    notify("3번 불러도 돌아오지 않음")
    notify("또")
    assert len(s.teacher_notes) == 1


def test_attention_flags():
    s, clock = stuck_session()
    s.apply({"type": "attention", "camera_on": True, "face_present": True, "facing_screen": False})
    clock.at(8 + DEFAULT_PROFILE.attention_away_s - 1)
    assert s.attention_state()["looking_at_screen"] is False and not s.attention_state()["away_long_enough"]
    clock.at(8 + DEFAULT_PROFILE.attention_away_s + 1)
    assert s.attention_state()["away_long_enough"]


def test_guard_blocks_button_ask_while_looking_away():
    s, _ = stuck_session()
    s.apply({"type": "attention", "camera_on": True, "face_present": True, "facing_screen": False})
    run = DecisionRun(s, "test", model=ScriptedModel(script=ask_then(PROPOSE)))
    step = run.start()
    assert step.pending is None and run.record["guard"]["name"] == "away_ask_blocked"


def test_repeat_highlight_after_approval_is_not_reasked():
    s, _ = stuck_session()
    again = [("highlight_button", {"target_id": "btn-picture", "message": "그림 버튼을 같이 볼까?"})]
    run = DecisionRun(s, "test", model=ScriptedModel(script=[reads(), again, again, final(**PROPOSE)]))
    assert run.start().pending
    step = run.resume("approve")
    assert step.pending is None and step.effect == "highlight" and run.record["repeat_ask_rejected"] == 1


def test_learning_history_flag():
    s, _ = stuck_session()
    assert s.learning_history_view()["prefers_trying_alone"] is False
    s.past_sessions = [{"asked": 2, "rejected": 1, "self_resolved": 1}, {"asked": 2, "approved": 1, "self_resolved": 1}]
    v = s.learning_history_view()
    assert v["declined_or_solved_alone_ratio"] == 0.75 and v["prefers_trying_alone"] is True
    th = s.effective_thresholds()
    assert th["stuck_dwell_s"] == 2 * DEFAULT_PROFILE.stuck_dwell_s and th["adjusted_by_history"]
    sig = s.signals_by_button()["btn-picture"]  # 머묾 8초·빗나감 3회 vs 이력 반영 기준 12초·4회
    assert sig["dwell_meets_profile"] is False and sig["near_miss_meets_profile"] is False


def test_history_roundtrip(tmp_path):
    from agent import history
    p = tmp_path / "h.json"
    facts = {"completed": True, "total_seconds": 40, "help": {"asked_student": 2, "answers": {"거절": 1, "스스로 해결": 1}},
             "attention": {"away_episodes": 0}}
    history.append("x", facts, p)
    assert history.load("x", p)[0]["rejected"] == 1 and history.load("x", p)[0]["self_resolved"] == 1


def test_report_facts_count_answers():
    from agent.report import session_facts
    s, _ = stuck_session()
    run = DecisionRun(s, "test", model=ScriptedModel(script=ask_then(PROPOSE)))
    run.start(); run.resume("reject")
    f = session_facts(s)
    assert f["help"]["asked_student"] == 1 and f["help"]["answers"] == {"거절": 1}


# ---------------- 승인 흐름 ----------------
def test_highlight_only_after_approval():
    s, _ = stuck_session()
    run = DecisionRun(s, "test", model=ScriptedModel(script=ask_then(PROPOSE)))
    step = run.start()
    assert step.pending and step.pending["target_id"] == "btn-picture"
    assert step.effect is None  # 승인 전에는 아무 효과도 없다
    step = run.resume("approve")
    assert step.effect == "highlight"
    assert run.record["checks"]["highlight_only_after_approval"]


@pytest.mark.parametrize("answer,effect", [("reject", "no_highlight"), ("timeout", "no_highlight"),
                                           ("self_resolved", "self_resolved")])
def test_non_approval_never_highlights(answer, effect):
    s, _ = stuck_session()
    run = DecisionRun(s, "test", model=ScriptedModel(script=ask_then(PROPOSE)))
    run.start()
    step = run.resume(answer)
    assert step.effect == effect
    assert s.history[-1]["answer"] == answer
    assert s.history[-1]["resolved"] is (answer == "self_resolved")


def test_guard_blocks_asking_declined_button_again():
    s, _ = stuck_session()
    s.add_proposal("next_button", "btn-picture", "reject")
    # 모델이 규칙을 어기고 같은 버튼을 다시 물으려 한다
    run = DecisionRun(s, "test", model=ScriptedModel(script=ask_then(PROPOSE)))
    step = run.start()
    assert step.pending is None, "학생에게 다시 묻는 창이 뜨면 안 된다"
    assert step.decision.outcome == "침묵" and step.effect == "none"
    assert run.record["guard"]["name"] == "duplicate_ask_blocked"
    assert run.record["checks"]["guard_used"]


def test_guard_blocks_asking_below_threshold():
    clock = VirtualClock()
    s = Session(session_id="t", clock=clock)
    s.apply({"type": "plan", "text": "사진 넣기"})
    s.apply(expand({"type": "dom_state", "preset": "insert"}))
    s.apply({"type": "near_miss_click", "nearest": "btn-picture", "label": "그림", "distance_px": 10})
    run = DecisionRun(s, "test", model=ScriptedModel(script=ask_then(PROPOSE)))
    step = run.start()
    assert step.pending is None and step.decision.outcome == "보류"
    assert run.record["guard"]["name"] == "below_threshold_ask_blocked"


def test_silence_has_no_effect_and_full_record():
    s, _ = stuck_session()
    run = DecisionRun(s, "test", model=ScriptedModel(script=[reads(), final(outcome="침묵")]))
    step = run.start()
    assert step.decision.outcome == "침묵" and step.effect == "none"
    rec = run.record
    for key in ("input", "tool_calls", "decision", "effect", "model", "checks"):
        assert key in rec, key
    assert [t["name"] for t in rec["tool_calls"]][:len(READ_TOOLS)] == READ_TOOLS
    assert all(t["result"] is not None for t in rec["tool_calls"] if t["name"] in READ_TOOLS)


def test_reengage_records_spoken_proposal():
    s, clock = stuck_session()
    s.apply({"type": "attention", "camera_on": True, "face_present": True, "facing_screen": False})
    clock.at(25)
    run = DecisionRun(s, "test", model=ScriptedModel(script=[
        reads(), final(outcome="제안", kind="re_engage", message="우리 다시 해볼까?")]))
    step = run.start()
    assert step.effect == "speak"
    assert s.attention_state()["reengage_count_since_away"] == 1


def test_guard_blocks_reengage_for_a_brief_glance_away():
    s, clock = stuck_session()
    s.apply({"type": "attention", "camera_on": True, "face_present": True, "facing_screen": False})
    clock.at(13)  # 5초만 안 봄 (기준 10초)
    run = DecisionRun(s, "test", model=ScriptedModel(script=[
        reads(), final(outcome="제안", kind="re_engage", message="우리 다시 해볼까?")]))
    step = run.start()
    assert step.effect == "none" and step.decision.outcome == "침묵"
    assert run.record["guard"]["name"] == "early_reengage_blocked"
    assert s.attention_state()["reengage_count_since_away"] == 0


def test_preview_decides_early_but_speaks_at_threshold():
    """미리 판단해 두고, 실제로 부르는 것은 기준 시각(10초)이 된 뒤다."""
    import time as _t
    t0 = _t.time()
    s = Session(session_id="rt", clock=lambda: 1000 + (_t.time() - t0) * 20)  # 20배 빠른 시계
    s.apply({"type": "plan", "text": "사진"})
    s.apply({"type": "attention", "camera_on": True, "face_present": False, "facing_screen": False})
    while s.attention_state()["away_seconds"] < 4:
        _t.sleep(0.01)
    run = DecisionRun(s, "test", preview_s=6, model=ScriptedModel(script=[
        reads(), final(outcome="제안", kind="re_engage", message="우리 다시 해볼까?")]))
    assert run.record["input"]["attention"]["away_long_enough"] and "preview" in run.record["input"]["attention"]
    assert run.start().effect == "speak"
    assert run.record["spoken_at_away_s"] >= DEFAULT_PROFILE.attention_away_s
    assert "preview" not in s.attention_state()


def test_button_ask_while_away_becomes_reengage():
    s, clock = stuck_session()
    s.apply({"type": "attention", "camera_on": True, "face_present": False, "facing_screen": False})
    clock.at(20)
    run = DecisionRun(s, "test", model=ScriptedModel(script=ask_then(PROPOSE)))
    step = run.start()
    assert step.pending is None and step.effect == "speak" and step.decision.kind == "re_engage"


def test_early_teacher_alert_becomes_reengage():
    s, clock = stuck_session()
    s.apply({"type": "attention", "camera_on": True, "face_present": False, "facing_screen": False})
    clock.at(22)
    run = DecisionRun(s, "test", model=ScriptedModel(script=[reads(), final(outcome="보류", kind="teacher_alert")]))
    step = run.start()
    assert step.effect == "speak" and step.decision.message == "우리 다시 해볼까?"
    assert run.record["guard"]["name"] == "early_teacher_alert_corrected" and not s.teacher_notes


def test_reengage_is_dropped_if_student_already_came_back():
    """에이전트가 생각하는 사이에 돌아온 학생은 부르지 않고, 다음 이탈의 횟수에도 세지 않는다."""
    s, clock = stuck_session()
    away = {"type": "attention", "camera_on": True, "face_present": True, "facing_screen": False}
    s.apply(away)
    clock.at(25)

    class ComesBack(ScriptedModel):
        def _generate(self, *a, **k):
            if len(self.script) == 1:  # 마지막 답을 내기 직전에 학생이 화면을 다시 본다
                s.apply({**away, "facing_screen": True})
            return super()._generate(*a, **k)

    run = DecisionRun(s, "test", model=ComesBack(script=[
        reads(), final(outcome="제안", kind="re_engage", message="우리 다시 해볼까?")]))
    assert run.start().effect == "returned_before_speaking"
    s.apply(away)
    assert s.attention_state()["reengage_count_since_away"] == 0


# ---------------- 보류 3단계: 확인 질문 → 위치 단서 → 버튼 강조 ----------------
def weak_session() -> tuple[Session, VirtualClock]:
    """막힘 신호는 있지만 기준(6초·2회)에 못 미치는 상황 + 이미 보류 한 번."""
    clock = VirtualClock()
    s = Session(session_id="weak", clock=clock)
    s.apply({"type": "plan", "text": "슬라이드에 사진 넣기"})
    s.apply(expand({"type": "dom_state", "preset": "insert"}))
    clock.at(3)
    s.apply({"type": "near_miss_click", "nearest": "btn-picture", "label": "그림", "distance_px": 10})
    s.apply({"type": "hover_dwell", "near": "btn-picture", "label": "그림", "dwell_s": 2})
    DecisionRun(s, "t", model=ScriptedModel(script=[reads(), final(outcome="보류", next_check_s=5)])).start()
    clock.at(8)
    return s, clock


CHECK_IN = [("ask_check_in", {"message": "천천히 해도 돼. 도움이 필요해?"})]


def test_buttons_have_position_for_clues():
    btn = {b["id"]: b for b in expand({"type": "dom_state", "preset": "insert"})["visible_buttons"]}["btn-picture"]
    assert btn["order_in_group"] == 2 and btn["area"] == "왼쪽"


def test_check_in_hint_gives_location_clue_without_button_name():
    s, _ = weak_session()
    assert s.help_stage()["check_in_due"]
    clue = final(outcome="제안", kind="clue", target_id="btn-picture",
                 message="사진 넣는 버튼은 지금 열린 메뉴의 왼쪽에서 두 번째에 있어.")
    run = DecisionRun(s, "t", model=ScriptedModel(script=[reads(), CHECK_IN, clue]))
    step = run.start()
    assert step.pending and step.pending["kind"] == "check_in"
    step = run.resume("hint")
    assert step.effect == "clue" and "그림" not in step.decision.message
    assert s.help_stage()["clue_given_in_current_step"] and s.help_stage()["check_in_answer"] == "hint"


def test_clue_that_names_the_button_is_rewritten():
    s, _ = weak_session()
    leaky = final(outcome="제안", kind="clue", target_id="btn-picture", message="그림 버튼을 눌러 봐")
    run = DecisionRun(s, "t", model=ScriptedModel(script=[reads(), CHECK_IN, leaky]))
    run.start()
    step = run.resume("hint")
    assert "그림" not in step.decision.message and "두 번째" in step.decision.message
    assert run.record["guard"]["name"] == "clue_names_button_blocked"


def test_check_in_alone_doubles_wait_for_this_step():
    s, _ = weak_session()
    run = DecisionRun(s, "t", model=ScriptedModel(script=[reads(), CHECK_IN, final(outcome="보류")]))
    run.start()
    step = run.resume("alone")
    assert step.effect == "alone_ack" and step.decision.message
    th = s.effective_thresholds()
    assert th["stuck_dwell_s"] == 2 * DEFAULT_PROFILE.stuck_dwell_s and th["adjusted_by_student_choice"]


def test_check_in_only_after_a_hold_and_only_once():
    clock = VirtualClock()
    s = Session(session_id="early", clock=clock)
    s.apply({"type": "plan", "text": "사진"})
    s.apply(expand({"type": "dom_state", "preset": "insert"}))
    s.apply({"type": "near_miss_click", "nearest": "btn-picture", "label": "그림", "distance_px": 10})
    run = DecisionRun(s, "t", model=ScriptedModel(script=[reads(), CHECK_IN, final(outcome="보류")]))
    step = run.start()
    assert step.pending is None and run.record["guard"]["name"] == "early_check_in_blocked"

    s2, _ = weak_session()
    first = DecisionRun(s2, "t", model=ScriptedModel(script=[reads(), CHECK_IN, final(outcome="보류")]))
    first.start(); first.resume("timeout")
    again = DecisionRun(s2, "t", model=ScriptedModel(script=[reads(), CHECK_IN, final(outcome="보류")]))
    step = again.start()
    assert step.pending is None and again.record["guard"]["name"] == "repeat_check_in_blocked"


# ---------------- 학생이 직접 부르는 '도와줘' ----------------
def calm_session() -> tuple[Session, VirtualClock]:
    clock = VirtualClock()
    s = Session(session_id="help", clock=clock)
    s.apply({"type": "plan", "text": "슬라이드에 사진 넣기"})
    s.apply(expand({"type": "dom_state", "preset": "insert"}))
    return s, clock


CLUE = final(outcome="제안", kind="clue", target_id="btn-picture",
             message="사진 넣는 버튼은 지금 열린 메뉴의 왼쪽에서 두 번째에 있어.")


def test_help_gives_clue_first_then_asks_to_highlight():
    s, _ = calm_session()
    s.request_help()  # 막힘 신호가 전혀 없어도 돕는다
    step = DecisionRun(s, "help", model=ScriptedModel(script=[reads(), CLUE])).start()
    assert step.effect == "clue" and step.pending is None and s.help_requested is False
    s.request_help()
    run = DecisionRun(s, "help", model=ScriptedModel(script=ask_then(PROPOSE)))
    assert run.start().pending["kind"] == "next_button"  # 기준 미달이어도 막지 않는다
    assert run.resume("approve").effect == "highlight"
    assert run.record["checks"]["highlight_only_after_approval"]


@pytest.mark.parametrize("bad", [final(outcome="침묵"), final(outcome="보류", target_id="btn-picture"),
                                 final(outcome="제안", kind="clue", target_id="btn-picture", message="그림을 눌러")])
def test_help_never_ends_in_silence_or_names_the_button(bad):
    s, _ = calm_session()
    s.request_help()
    step = DecisionRun(s, "help", model=ScriptedModel(script=[reads(), bad])).start()
    assert step.effect == "clue" and step.decision.message and "그림" not in step.decision.message


def test_help_overrides_earlier_reject_and_alone_choice():
    s, _ = calm_session()
    s.add_proposal("next_button", "btn-picture", "reject")
    s.add_proposal("check_in", None, "alone")
    assert s.help_stage()["student_chose_alone"]
    s.request_help()
    DecisionRun(s, "help", model=ScriptedModel(script=[reads(), CLUE])).start()
    assert not s.help_stage()["student_chose_alone"]
    s.request_help()
    assert DecisionRun(s, "help", model=ScriptedModel(script=ask_then(PROPOSE))).start().pending


def test_help_works_even_if_model_fails():
    s, _ = calm_session()
    s.request_help()
    step = DecisionRun(s, "help", model=ScriptedModel(script=[])).start()  # 모델 호출이 실패하는 상황
    assert step.effect == "clue" and step.decision.message


# ---------------- 사례 파일 / 비밀 정보 ----------------
ROOT = Path(__file__).resolve().parent.parent


def test_recorded_replies_reproduce_the_same_decisions(tmp_path):
    """기록한 모델 응답만으로 키 없이 같은 판단이 나오는지 (도구·안전장치·승인은 실제 코드)."""
    from agent.recorded import replay_records
    from agent.replay import load_cases, run_case
    case = next(c for c in load_cases([]) if c["id"] == "03_duplicate")
    # 첫 판단: 제안 → 거절, 두 번째: 모델이 규칙을 어기고 또 물어서 안전장치가 막는다
    models = [ScriptedModel(script=ask_then(PROPOSE)),
              ScriptedModel(script=ask_then({"outcome": "침묵"}))]
    run_case(case, 1, tmp_path, models=models)
    old = [json.loads(x) for x in (tmp_path / "03_duplicate.jsonl").read_text(encoding="utf-8").splitlines()]
    assert old[1]["guard"]["name"] == "duplicate_ask_blocked" and len(old[0]["model_replies"]) == 3
    results, diffs = replay_records(case, old)
    assert diffs == [{}, {}] and all(r["passed"] for r in results)
    # 기록과 다르게 움직이면 반드시 드러난다
    old[0]["decision"]["outcome"] = "침묵"
    assert "outcome" in replay_records(case, old)[1][0]


def test_recorded_model_turns_json_text_into_a_decision():
    from agent.recorded import RecordedModel
    s, _ = calm_session()
    text = json.dumps({"outcome": "침묵", "evidence": ["신호 없음"]}, ensure_ascii=False)
    run = DecisionRun(s, "test", model=RecordedModel(replies=[
        {"tool_calls": [{"name": n, "args": {}} for n in READ_TOOLS]}, {"text": text}]))
    assert run.start().decision.outcome == "침묵" and not run.record.get("errors")


def _report(**kw):
    from agent.report import TeacherReport
    return TeacherReport(**{"headline": "사진 넣기를 60초 만에 완료", "went_well": ["스스로 끝까지 수행함", "버튼을 직접 클릭함"],
                            "stuck_points": [], "attention": "", "next_class": ["스스로 해 볼 시간 늘리기"],
                            "praise_for_student": "혼자 힘으로 사진을 넣었어.", **kw})


def test_report_never_claims_alone_after_help():
    from agent.report import fix_claims, session_facts
    s, _ = stuck_session()
    run = DecisionRun(s, "test", model=ScriptedModel(script=ask_then(PROPOSE)))
    run.start(); run.resume("approve")
    f = session_facts(s)
    assert f["help"]["buttons_highlighted"] == 1 and f["help"]["finished_without_help"] is False
    r = _report()
    assert len(fix_claims(r, f)) == 2
    assert r.went_well == ["버튼을 직접 클릭함"] and "혼자" not in r.praise_for_student
    assert r.next_class == ["스스로 해 볼 시간 늘리기"]  # 다음 수업 제안은 건드리지 않는다


def test_report_keeps_alone_claim_when_true():
    from agent.report import fix_claims, session_facts
    s, _ = calm_session()
    r = _report()
    assert fix_claims(r, session_facts(s)) == [] and "혼자" in r.praise_for_student


@pytest.mark.parametrize("raw,shown", [
    ("btn-picture의 dwell_meets_profile은 true이나 near_miss_meets_profile은 false이다.",
     "그림 버튼의 머문 시간이 기준을 넘었지만 빗나간 횟수가 기준에 못 미침"),
    ("다음에 눌러야 할 버튼은 그림(btn-picture)이다", "다음에 눌러야 할 버튼은 그림 버튼이다"),
    ("btn-picture near_miss_meets_profile: true", "그림 버튼 빗나간 횟수가 기준을 넘음"),
    ("looking_at_screen=false 이며 away_long_enough=true 이다", "화면을 보지 않고 화면을 보지 않은 시간이 기준을 넘음"),
    ("btn-picture 버튼은 declined_or_unanswered_in_current_step에 포함됨",
     "그림 버튼은 이번 단계에서 거절했거나 답하지 않은 버튼 목록에 포함됨"),
    ("Dwell_meets_profile=true", "머문 시간이 기준을 넘음"),
    ("btn-picture의 dwell_meets_profile이 true가 아님", "그림 버튼의 머문 시간이 기준에 못 미침"),
    ("near_miss_meets_profile은 false가 아닌 true임", "빗나간 횟수가 기준을 넘음"),
    ("dwell_meets_profile과 near_miss_meets_profile이 모두 false임", "머묾 기준과 빗나감 기준이 모두 못 미침"),
    ("카메라가 꺼져 있음", "카메라가 꺼져 있음")])
def test_evidence_is_shown_in_plain_korean(raw, shown):
    from agent.plain import plain
    assert plain(raw, {"btn-picture": "그림"}) == shown


@pytest.mark.parametrize("script", [
    [reads(), [("ask_check_in", {"message": "도움이 필요해?"})], final(outcome="침묵")],  # 모델이 직접 물음
    [reads(), final(outcome="보류")]])  # 보류로 끝냄 → 코드가 확인 질문을 재촉하지도 않는다
def test_no_check_in_after_a_declined_highlight(script):
    s, clock = stuck_session()
    s.log_decision({"decision": {"outcome": "보류"}, "input": {"screen": s.screen}})
    run = DecisionRun(s, "test", model=ScriptedModel(script=ask_then(PROPOSE)))
    run.start(); run.resume("reject")
    clock.at(12)
    run = DecisionRun(s, "test", model=ScriptedModel(script=script))
    assert run.start().pending is None and not run.record.get("nudged")


@pytest.mark.parametrize("target", [None, "btn-chart", "btn-picture"])
def test_clue_never_names_any_button(target):
    s, _ = stuck_session()
    s.request_help()
    run = DecisionRun(s, "test", model=ScriptedModel(script=[
        reads(), final(outcome="제안", kind="clue", target_id=target, message="그림 버튼을 눌러 봐")]))
    step = run.start()
    assert "그림" not in step.decision.message and run.record["guard"]["name"] == "clue_names_button_blocked"


def test_clue_may_mention_the_open_tab():
    s, _ = stuck_session()
    s.request_help()
    text = "삽입 탭의 왼쪽에서 두 번째에 있어."
    run = DecisionRun(s, "test", model=ScriptedModel(script=[
        reads(), final(outcome="제안", kind="clue", target_id="btn-picture", message=text)]))
    assert run.start().decision.message == text and "guard" not in run.record


def test_reengage_and_check_in_only_use_fixed_phrases():
    s, clock = stuck_session()
    s.apply({"type": "attention", "camera_on": True, "face_present": False, "facing_screen": False})
    clock.at(20)
    run = DecisionRun(s, "test", model=ScriptedModel(script=[
        reads(), final(outcome="제안", kind="re_engage", message="그림 버튼을 눌러야지")]))
    step = run.start()
    assert step.effect == "speak" and step.decision.message == "우리 다시 해볼까?"
    assert run.record["guard"]["name"] == "fixed_phrase_restored"


def test_late_ask_is_blocked_when_the_step_already_changed():
    s, _ = stuck_session()

    class Moves(ScriptedModel):
        def _generate(self, *a, **k):  # noqa: ANN002, ANN003
            if len(self.script) == 2:  # 생각하는 사이 학생이 그림 버튼을 눌렀다
                s.apply(expand({"type": "dom_state", "preset": "picture_menu"}))
            return super()._generate(*a, **k)
    run = DecisionRun(s, "test", model=Moves(script=ask_then({"outcome": "침묵"})))
    step = run.start()
    assert step.pending is None and run.record["guard"]["name"] == "stale_ask_blocked"
    assert step.decision.outcome == "침묵"


def test_report_checks_every_field_and_keeps_true_sentences():
    from agent.report import fix_claims, session_facts
    s, _ = stuck_session()
    run = DecisionRun(s, "test", model=ScriptedModel(script=ask_then(PROPOSE)))
    run.start(); run.resume("approve")
    keep = ["필요할 때 스스로 '도와줘'를 눌러 도움을 요청함", "'혼자 할게'를 골라 먼저 시도함"]
    r = _report(headline="도움을 받지 않고 완료", went_well=[*keep, "독립적으로 완료함"], praise_for_student="네 힘으로 넣었어.",
                stuck_points=["막혔으나 스스로 해결함"], attention="혼자 힘으로 집중을 유지함")
    assert len(fix_claims(r, session_facts(s))) == 5
    assert r.went_well == keep and r.stuck_points == ["막힌 곳에서 위치 단서 0번, 버튼 강조 1번을 받음"]
    assert "카메라를 쓰지 않아" in r.attention and "힘으로" not in r.praise_for_student


def test_choosing_alone_counts_as_declining_help(tmp_path):
    from agent import history
    facts = {"completed": True, "total_seconds": 40, "help": {"asked_student": 2, "answers": {"혼자 할게": 2}},
             "attention": {"away_episodes": 0}}
    p = tmp_path / "h.json"
    for _ in range(2):
        history.append("x", facts, p)
    s = Session(session_id="t", clock=VirtualClock(), past_sessions=history.load("x", p))
    assert s.learning_history_view()["prefers_trying_alone"]


def test_case_files_are_valid():
    files = sorted((ROOT / "cases").glob("*.json"))
    assert len(files) >= 9
    for f in files:
        case = json.loads(f.read_text(encoding="utf-8"))
        assert case["decisions"], f.name
        for ev in case["events"]:
            if ev["type"] == "dom_state":
                assert ev["preset"] in PRESETS, f.name


def test_no_api_key_in_source():
    pattern = re.compile(r"(AIza[0-9A-Za-z_\-]{20,}|AQ\.[0-9A-Za-z_\-]{20,})")
    for f in ROOT.rglob("*"):
        if f.is_file() and f.suffix in {".py", ".js", ".html", ".json", ".md", ".toml"} \
                and ".venv" not in f.parts and "runs" not in f.parts:
            assert not pattern.search(f.read_text(encoding="utf-8", errors="ignore")), f
