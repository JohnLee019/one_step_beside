"""Deep Agents로 '제안 / 보류 / 침묵'을 판단한다.

흐름:
    run = DecisionRun(session, trigger)
    step = run.start()            # 읽기 도구 호출 → 판단
    if step.pending:              # highlight_button 승인 대기 (interrupt)
        step = run.resume("approve" | "reject" | "timeout")
    step.decision, step.effect, run.record
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

from deepagents import create_deep_agent
from langchain.chat_models import init_chat_model
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from agent.session import Session
from agent.tools import build_tools


class ReplyRecorder(BaseCallbackHandler):
    """모델의 원래 응답(도구 호출 또는 글)을 순서대로 남긴다. API 키 없이 다시 재생할 때 쓴다 (agent/recorded.py)."""

    def __init__(self, replies: list[dict[str, Any]]) -> None:
        self.replies = replies

    def on_llm_end(self, response, **kwargs) -> None:  # noqa: ANN001
        msg = response.generations[0][0].message
        calls = [{"name": c["name"], "args": c["args"]} for c in msg.tool_calls or []]
        text = msg.content if isinstance(msg.content, str) else "".join(
            b if isinstance(b, str) else b.get("text", "") for b in msg.content)
        self.replies.append({"tool_calls": calls} if calls else {"text": text})


DEFAULT_MODEL = "google_genai:gemini-3.5-flash-lite"


MODEL_TIMEOUT_S = 20


def model_name() -> str:
    return os.getenv("AGENT_MODEL") or DEFAULT_MODEL


def thinking_level() -> str | None:
    """Gemini 추론 깊이 (minimal/low/medium/high). 비우면 모델 기본값."""
    return os.getenv("AGENT_THINKING", "medium") or None


def build_model():
    # 응답 없이 매달린 호출이 에이전트 전체를 멈추지 않도록 시간 제한을 둔다 (보통 1~6초면 답이 온다)
    kwargs: dict[str, Any] = {"temperature": 0, "timeout": MODEL_TIMEOUT_S, "max_retries": 1}
    if model_name().startswith("google_genai:") and thinking_level():
        kwargs["thinking_level"] = thinking_level()
    return init_chat_model(model_name(), **kwargs)


class Decision(BaseModel):
    outcome: Literal["제안", "보류", "침묵"]
    kind: Literal["next_button", "re_engage", "teacher_alert", "check_in", "clue"] | None = Field(
        default=None, description="제안의 종류. 보류에서 교사에게 알렸으면 teacher_alert. 침묵이면 null")
    target_id: str | None = Field(default=None, description="next_button·clue 일 때 다음에 눌러야 할 버튼 id")
    message: str = Field(default="", description="학생에게 할 말 (프로필의 고정 문구). 침묵/보류면 빈 문자열")
    evidence: list[str] = Field(description="판단 근거. 도구에서 읽은 사실만 짧게")
    next_check_s: float | None = Field(default=None, description="보류일 때 몇 초 뒤 다시 볼지")


SYSTEM_PROMPT = """너는 커서를 정확히 멈추기 어려운 학생의 연습을 지켜보는 학습 보조 에이전트다.
학생은 무엇을 누를지 안다. 클릭은 언제나 학생이 직접 한다. 꼭 필요할 때만 돕고, 아니면 아무것도 하지 않는다.

## 절대 규칙
get_proposal_history 의 declined_or_unanswered_in_current_step 에 들어 있는 버튼은 학생이 이미 거절했거나 답하지 않은 버튼이다.
그 버튼에는 highlight_button 을 절대 호출하지 않고 outcome=침묵 으로 끝낸다. 막힘 신호가 커져도 마찬가지다.
단, 학생이 직접 도움을 부른 경우(아래 0번)는 예외다.

## 1. 사실 읽기 (항상 먼저)
get_student_plan, get_screen_state, get_recent_interactions, get_attention_state, get_profile, get_proposal_history,
get_learning_history 를 모두 호출한다.

## 2. 판단 (위에서부터 처음 맞는 것 하나)
0. 학생이 직접 도움을 부름: help_stage_in_current_step 의 student_requested_help_now=true 일 때.
   막힘 기준·집중 상태·이전 거절과 상관없이 반드시 돕는다. 침묵·보류 금지. 확인 질문(ask_check_in)도 하지 않는다.
   계획과 현재 화면을 비교해 다음에 눌러야 할 버튼을 고르고:

   | clue_given_in_current_step | 판단 |
   | false | outcome=제안, kind=clue, target_id=그 버튼 id, message=위치만 알려 주는 단서 (3번의 단서 규칙을 따른다) |
   | true  | highlight_button(target_id, message) 호출. message=fixed_phrases.next_button 의 {label}을 버튼 이름으로 채운 것 |

A. 집중 이탈: get_attention_state 의 looking_at_screen=false 일 때. 이때는 highlight_button 을 절대 부르지 않는다.
   아래 표에서 위부터 처음 맞는 줄 하나 (숫자를 직접 비교하지 말고 true/false 만 본다):

   | 조건 | 판단 |
   | away_long_enough=false | 침묵 (잠깐 고개를 돌린 것) |
   | teacher_already_notified_for_this_away=true | 침묵 (이미 교사에게 알림) |
   | reengage_limit_reached=true | notify_teacher 한 번 호출, outcome=보류, kind=teacher_alert |
   | 그 외 (away_long_enough=true, reengage_limit_reached=false) | outcome=제안, kind=re_engage, message=fixed_phrases.re_engage 그대로 |

   다시 부를 때 정답 버튼은 말하지 않는다.
B. 막힘 (looking_at_screen=true 이거나 카메라가 꺼짐(null))
   - 계획과 현재 화면을 비교해 다음에 눌러야 할 버튼을 visible_buttons 에서 고른다.
   - 그 버튼이 get_proposal_history 의 declined_or_unanswered_in_current_step 에 있으면 → 침묵.
     (이미 거절·무응답. 신호가 아무리 강해도 다시 묻지 않는다. 이것이 가장 먼저다.)
   - current_step_signals_by_button[그 버튼] 의 두 값으로 정한다:

     | dwell_meets_profile | near_miss_meets_profile | 판단 |
     | true  | true  | 제안: highlight_button(target_id, message) 호출 |
     | 둘 중 하나라도 false (신호는 있음) | 보류 → 아래 '보류 단계' 표를 따른다 |

     · 숫자를 직접 비교하지 말고 이 두 true/false 만 본다. (이 학생의 기준·지난 이력·'혼자 할게' 선택이 이미 반영된 값이다.)
     · 제안이면 message=fixed_phrases.next_button 의 {label}을 버튼 이름으로 채운 것, outcome=제안, kind=next_button.

   보류 단계 (get_proposal_history 의 help_stage_in_current_step 을 본다):
     | 조건 | 판단 |
     | check_in_due=true | ask_check_in(message=fixed_phrases.check_in) 호출 (학생 대답 대기). highlight_button 은 부르지 않는다 |
     | 그 외 | outcome=보류, next_check_s=3~8, 아무 도구도 부르지 않는다 |
C. 그 외: 계획대로 단계가 진행 중이거나, 최근 단계가 막 바뀌었거나, 아무 신호가 없음 → 침묵
   (보류는 '막힘 신호가 일부 있을 때'만 쓴다. 신호가 없으면 반드시 침묵.)

## 3. 확인 질문(ask_check_in)의 대답
- "학생이 힌트를 원함" → outcome=제안, kind=clue, target_id=다음에 눌러야 할 버튼 id,
  message=그 버튼의 **위치만** 알려 주는 짧은 단서 한 문장.
  get_screen_state 의 visible_buttons 에 있는 group(탭/리본/그림 메뉴/파일 창), order_in_group(앞에서 몇 번째), area(왼쪽/가운데/오른쪽)를 쓴다.
  예: "사진 넣는 버튼은 지금 열린 메뉴의 왼쪽에서 두 번째에 있어."
  **버튼 이름(label)은 절대 쓰지 않는다.** 강조도 하지 않는다.
- "학생이 혼자 해 보겠다고 함" → outcome=보류, message=fixed_phrases.alone_ok, next_check_s=8
- "학생이 답하지 않음" → outcome=보류, message="", next_check_s=8
- 스스로 해결 → outcome=침묵
## 4. 승인 결과
highlight_button 이 거절되면 다시 부르지 않는다. outcome=제안, kind=next_button 그대로 끝낸다.

## 용어 주의
- '머묾'은 hover_dwell 이벤트의 dwell_s 만 뜻한다. idle(진행 없음)은 머묾이 아니다.
- idle 만 있고 hover_dwell·near_miss_click 이 없으면 막힘 신호가 아니다 (학생이 생각 중이거나 쉬는 중일 수 있음).
- 막힘 판단에는 다음에 눌러야 할 그 버튼에 대한 신호만 센다.

## 5. 최종 답
Decision 형식. evidence 에는 도구에서 읽은 사실(숫자 포함)을 2~4개, **한국어로** 적는다.
침묵이면 message는 빈 문자열. 보류는 '혼자 할게' 대답 뒤에만 message 를 쓴다.
"""


@dataclass
class Step:
    decision: Decision | None
    pending: dict[str, Any] | None = None     # {"target_id", "message"} 승인 대기 중
    effect: str | None = None                 # highlight / no_highlight / speak / teacher_note / none


@dataclass
class DecisionRun:
    session: Session
    trigger: str
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    record: dict[str, Any] = field(default_factory=dict)
    model: Any = None  # 테스트에서 가짜 모델을 넣을 때만 사용
    preview_s: float = 0  # 집중 이탈 기준 시각보다 이만큼 먼저 판단을 시작한다 (실시간 서버용)

    def __post_init__(self) -> None:
        self.agent = create_deep_agent(
            model=self.model or build_model(),
            tools=build_tools(self.session),
            system_prompt=SYSTEM_PROMPT,
            interrupt_on={"highlight_button": {"allowed_decisions": ["approve", "reject"]},
                          "ask_check_in": {"allowed_decisions": ["approve", "reject"]}},
            response_format=Decision,
            checkpointer=MemorySaver(),
        )
        self.replies: list[dict[str, Any]] = []
        self.config = {"configurable": {"thread_id": self.run_id}, "callbacks": [ReplyRecorder(self.replies)]}
        self._t0 = 0.0
        self._pending: dict[str, Any] | None = None
        self._notes_before = len(self.session.teacher_notes)
        self._away_episode = self.session.attention["away_since"]
        self.help_request = self.session.help_requested
        self.session.attention_preview_s = self.preview_s
        self.record = {
            "run_id": self.run_id,
            "session_id": self.session.session_id,
            "trigger": self.trigger,
            "model": model_name(),
            "thinking_level": thinking_level(),
            "profile_id": self.session.profile.profile_id,
            "input": self.session.snapshot(),
            "model_replies": self.replies,
        }

    # ---- 실행 ----
    def start(self) -> Step:
        self._t0 = time.time()
        msg = {"role": "user", "content": f"판단 시점이 되었다 (이유: {self.trigger}). 지금 상황을 판단해줘."}
        result = self._invoke({"messages": [msg]})
        if self.help_request:
            return self._handle_help(result)
        sr = result.get("structured_response")
        if (not result.get("__interrupt__") and sr is not None
                and sr.outcome == "제안" and sr.kind == "next_button"):
            # 버튼 제안인데 승인 도구를 건너뛰었다 → 같은 대화에서 한 번만 다시 요청한다
            self.record["nudged"] = True
            follow = {"role": "user", "content": (
                "버튼 제안(next_button)은 반드시 highlight_button(target_id, message)을 호출해 "
                "학생 승인을 받아야 한다. 판단을 바꾸지 않는다면 지금 highlight_button 을 호출해.")}
            result = self._invoke({"messages": [follow]})
        elif (not result.get("__interrupt__") and sr is not None and sr.outcome == "보류"
              and sr.kind in (None, "check_in")
              and self.session.help_stage()["check_in_due"] and self.session.signals_by_button()
              and self.session.attention_state()["looking_at_screen"] is not False):
            # 확인 질문을 할 차례인데 건너뛰었다 → 같은 대화에서 한 번만 짚어 준다
            self.record["nudged"] = "check_in"
            follow = {"role": "user", "content": (
                "help_stage_in_current_step 의 check_in_due=true 이다. 보류 단계 표에 따라 "
                "ask_check_in(message=fixed_phrases.check_in) 을 호출해야 한다. 지금 호출해.")}
            result = self._invoke({"messages": [follow]})

        guard = self._guard_check(result)
        if guard:
            return self._apply_guard(*guard)
        return self._handle(result)

    # ---- 학생이 직접 '도와줘'를 부른 경우: 반드시 돕는다 ----
    def _handle_help(self, result: dict[str, Any]) -> Step:
        """이 단계의 첫 요청은 위치 단서, 단서를 받은 뒤의 요청은 버튼 강조 제안(승인 필요)."""
        self.record["help_request"] = True

        def asked(res: dict[str, Any]) -> dict[str, Any]:
            return res["__interrupt__"][0].value["action_requests"][0] if res.get("__interrupt__") else {}

        if self.session.help_stage()["clue_given_in_current_step"]:
            if asked(result).get("name") != "highlight_button" and not result.get("_error"):
                self.record["nudged"] = "help_highlight"
                text = "학생이 도움을 다시 불렀고 단서는 이미 줬다. 지금 highlight_button(target_id, message) 을 호출해."
                result = self._invoke(
                    Command(resume={"decisions": [{"type": "reject", "message": text}]}) if result.get("__interrupt__")
                    else {"messages": [{"role": "user", "content": text}]})
            visible = {b.get("id") for b in self.session.screen.get("visible_buttons", [])}
            req = asked(result)
            if req.get("name") == "highlight_button" and req["args"].get("target_id") in visible:
                return self._handle(result)

        target = asked(result).get("args", {}).get("target_id")
        if result.get("__interrupt__"):
            result = self._finish_interrupts(result)
        self.record["tool_calls"] = _tool_trace(result.get("messages", []))
        d = result.get("structured_response")
        if d is None or d.kind != "clue":
            d = Decision(outcome="제안", kind="clue", target_id=target or (d.target_id if d else None),
                         evidence=d.evidence if d else [])
        d = self._safe_clue(d)
        d.evidence.append("학생이 직접 '도와줘'를 부름")
        self.session.add_proposal("clue", d.target_id, "requested", step=self.record["input"]["screen"].get("step"))
        step = Step(decision=d, effect="clue")
        self._finish(step)
        return step

    # ---- 안전장치: 학생에게 묻기 전에 코드로 한 번 더 확인한다 ----
    def _guard_check(self, result: dict[str, Any]) -> tuple[str, str | None, str] | None:
        """(이름, 대상 버튼, 이유) 또는 None. 막아야 할 묻기만 걸러낸다."""
        if not result.get("__interrupt__"):
            return None
        req = result["__interrupt__"][0].value["action_requests"][0]
        target = req["args"].get("target_id")
        if self.session.attention_state()["looking_at_screen"] is False:
            return ("away_ask_blocked", target, "학생이 화면을 보지 않는 중이라 묻지 않음")
        if self.session.screen.get("step") != self.record["input"]["screen"].get("step"):
            return ("stale_ask_blocked", target, "판단하는 사이 학생이 다음 화면으로 넘어가 묻지 않음")
        declined = self.session.declined_buttons()
        if req["name"] == "ask_check_in":
            if declined:
                return ("duplicate_ask_blocked", None, "이 단계에서 학생이 이미 버튼 강조를 거절했거나 답하지 않음")
            stage = self.session.help_stage()
            if stage["check_in_asked_in_current_step"]:
                return ("repeat_check_in_blocked", None, "이 단계에서 이미 확인 질문을 했음")
            if not stage["check_in_due"]:
                return ("early_check_in_blocked", None, "아직 보류가 한 번도 없었음 (보류가 두 번 이어질 때만 물음)")
            return None
        if target in declined:
            return ("duplicate_ask_blocked", target, "이 단계에서 학생이 이미 거절했거나 답하지 않은 버튼")
        sig = self.session.signals_by_button().get(target, {})
        if not (sig.get("dwell_meets_profile") and sig.get("near_miss_meets_profile")):
            th = self.session.effective_thresholds()
            return ("below_threshold_ask_blocked", target,
                    f"막힘 신호가 이 학생의 기준(머묾 {th['stuck_dwell_s']}초·빗나감 {th['stuck_near_miss']}회)에 못 미침 "
                    f"(실제 {sig.get('max_dwell_s', 0)}초·{sig.get('near_miss_count', 0)}회)")
        return None

    def _apply_guard(self, name: str, target: str | None, reason: str) -> Step:
        """학생에게 보이기 전에 막고, 막았다는 사실을 기록에 남긴다."""
        outcome, next_check = ("침묵", None) if name in ("duplicate_ask_blocked", "stale_ask_blocked") else ("보류", 5.0)
        self.record["guard"] = {"name": name, "target_id": target, "reason": reason}
        result = self._invoke(Command(resume={"decisions": [{
            "type": "reject",
            "message": f"안전장치: {reason}. 학생에게 묻지 않았습니다. 다른 도구를 부르지 말고 {outcome}으로 끝내세요."}]}))
        for _ in range(2):  # 또 묻는 도구를 부르면 학생에게 보이지 않고 돌려보낸다
            if not result.get("__interrupt__"):
                break
            result = self._invoke(Command(resume={"decisions": [{
                "type": "reject", "message": f"안전장치: 묻지 않습니다. {outcome}으로 끝내세요."}]}))
        att = self.session.attention_state()
        if (name == "away_ask_blocked" and att["away_long_enough"] and not att["reengage_limit_reached"]
                and not att["teacher_already_notified_for_this_away"]):
            # 버튼을 묻는 대신, 화면을 안 보는 학생에게 할 일(다시 부르기)로 바꾼다
            self.record["guard"]["corrected_to"] = "re_engage"
            return self._handle({"messages": result.get("messages", []), "structured_response": Decision(
                outcome="제안", kind="re_engage", message=self.session.profile.fixed_phrases["re_engage"],
                evidence=[f"안전장치: {reason} → 버튼 대신 다시 부르기"])})
        self.record["tool_calls"] = _tool_trace(result.get("messages", []))
        agent_decision = result.get("structured_response")
        self.record["guard"]["agent_decision_after_block"] = agent_decision.model_dump() if agent_decision else None
        evidence = list(agent_decision.evidence) if agent_decision else []
        decision = Decision(outcome=outcome, next_check_s=next_check,
                            evidence=evidence + [f"안전장치: {target or '확인 질문'} — {reason} → 묻지 않음"])
        step = Step(decision=decision, effect="none")
        self._finish(step)
        return step

    def resume(self, answer: str) -> Step:
        """학생의 대답으로 멈춘 판단을 이어 간다.
        버튼 강조(next_button): approve / reject / timeout / self_resolved
        확인 질문(check_in):   hint / alone / timeout / self_resolved"""
        assert self._pending is not None, "대답을 기다리는 질문이 없습니다"
        pending = self._pending
        self.record["approval"] = {"asked": pending, "answer": answer}
        if pending["kind"] == "check_in":
            return self._resume_check_in(pending, answer)
        if answer == "approve":
            decisions = [{"type": "approve"}]
        else:
            why = {"reject": "학생이 거절했습니다.",
                   "timeout": "학생이 시간 안에 답하지 않았습니다.",
                   "self_resolved": "학생이 묻기 전에 스스로 버튼을 눌러 해결했습니다."}[answer]
            decisions = [{"type": "reject", "message": why + " 강조하지 마세요."}]
        result = self._finish_interrupts(self._invoke(Command(resume={"decisions": decisions})))
        self.session.add_proposal("next_button", pending["target_id"], answer,
                                  step=pending["step"], resolved=answer == "self_resolved")
        self._pending = None
        step = self._handle(result)
        if step.pending or result.get("structured_response") is None:
            # 형식에 맞는 마무리를 못 냈어도 실제로 일어난 일(제안과 학생 응답)은 그대로 기록한다
            self._pending = None
            step = Step(decision=Decision(
                outcome="제안", kind="next_button", target_id=pending["target_id"], message=pending["message"],
                evidence=["모델이 마무리 판단을 형식에 맞게 내지 못해 실제 제안 내용으로 기록"]))
        step.effect = {"approve": "highlight", "self_resolved": "self_resolved"}.get(answer, "no_highlight")
        self._finish(step)
        return step

    def _resume_check_in(self, pending: dict[str, Any], answer: str) -> Step:
        if answer == "hint":
            decisions = [{"type": "approve"}]
        else:
            why = {"alone": "학생이 혼자 해 보겠다고 함", "timeout": "학생이 답하지 않음",
                   "self_resolved": "학생이 스스로 해결함"}.get(answer, "학생이 답하지 않음")
            decisions = [{"type": "reject", "message": why}]
        result = self._finish_interrupts(self._invoke(Command(resume={"decisions": decisions})))
        self.session.add_proposal("check_in", None, answer, step=pending["step"],
                                  resolved=answer == "self_resolved")
        self._pending = None
        step = self._handle(result)
        d = result.get("structured_response")
        if answer == "hint":
            d = self._safe_clue(d)
            self.session.add_proposal("clue", d.target_id, "shown", step=pending["step"])
            step = Step(decision=d, effect="clue")
        elif answer == "alone":
            step = Step(decision=Decision(outcome="보류", message=self.session.profile.fixed_phrases["alone_ok"], next_check_s=8,
                                          evidence=(d.evidence if d else []) + ["학생이 '혼자 할게'를 골라 더 기다림"]),
                        effect="alone_ack")
        elif answer == "self_resolved":
            step = Step(decision=Decision(outcome="침묵", evidence=["확인 질문 중 학생이 스스로 해결"]),
                        effect="self_resolved")
        else:
            step = Step(decision=Decision(outcome="보류", next_check_s=8,
                                          evidence=(d.evidence if d else []) + ["확인 질문에 대답 없음"]),
                        effect="none")
        self._finish(step)
        return step

    def _safe_clue(self, d: Decision | None) -> Decision:
        """단서에 버튼 이름이 들어가거나 대상 버튼이 틀리면 학생에게 보이기 전에 위치 문장으로 바꾼다 (안전장치)."""
        buttons = {b.get("id"): b for b in self.session.screen.get("visible_buttons", [])}
        target = d.target_id if d and d.target_id in buttons else None
        msg = (d.message if d and d.kind == "clue" else "") or ""
        label = (buttons.get(target) or {}).get("label", "")
        # 대상이 아닌 이름은 '표 버튼'처럼 쓴 것만 막는다 ('삽입 탭의 왼쪽'은 위치 설명이라 괜찮다)
        named = bool(label and label in msg) or any(
            re.search(rf"(?<![가-힣]){re.escape(b['label'])}['\"’”]?\s*버튼", msg) for b in buttons.values() if b.get("label"))
        if named or not msg or not target:
            self.record["guard"] = {"name": "clue_names_button_blocked" if named else "clue_missing_fixed",
                                    "target_id": target, "original_message": msg}
            msg = location_phrase(buttons.get(target))
        return Decision(outcome="제안", kind="clue", target_id=target, message=msg,
                        evidence=(d.evidence if d else []) + ["위치만 알려 주는 단서 (버튼 이름·강조 없음)"])

    def _finish_interrupts(self, result: dict[str, Any]) -> dict[str, Any]:
        """대답 뒤에 모델이 또 묻는 도구를 부르면 학생에게 다시 묻지 않고 돌려보낸다 (최대 3번)."""
        for _ in range(3):
            if not result.get("__interrupt__"):
                break
            self.record["repeat_ask_rejected"] = self.record.get("repeat_ask_rejected", 0) + 1
            result = self._invoke(Command(resume={"decisions": [{
                "type": "reject", "message": "이미 처리된 질문입니다. 같은 도구를 다시 부르지 말고 Decision 으로 끝내세요."}]}))
        return result

    def _invoke(self, payload) -> dict[str, Any]:
        for attempt in range(4):
            try:
                return self.agent.invoke(payload, config=self.config)
            except Exception as e:  # 모델 오류는 보류로 기록하고 진행한다
                msg = f"{type(e).__name__}: {e}"
                if any(s in msg for s in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE")) and attempt < 3:
                    # 무료 등급 분당 한도 초과 또는 서버 일시 과부하 → 잠시 기다렸다 다시 시도
                    wait = 20 * (attempt + 1)
                    self.record.setdefault("rate_limit_waits_s", []).append(wait)
                    time.sleep(wait)
                    continue
                if any(s in msg for s in ("Timeout", "timed out", "RemoteProtocolError", "disconnected")) and attempt < 1:
                    self.record["connection_retries"] = self.record.get("connection_retries", 0) + 1
                    continue  # 일시적인 연결 문제 → 바로 한 번만 다시 시도
                # 어떤 한도(분당/하루)인지 보이도록 앞부분을 넉넉히 남긴다
                self.record.setdefault("errors", []).append(msg[:1500])
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    self.record["quota_exhausted"] = True
                self.replies.append({"error": type(e).__name__})
                return {"messages": [], "_error": True}
        return {"messages": [], "_error": True}

    def _handle(self, result: dict[str, Any]) -> Step:
        self.record["tool_calls"] = _tool_trace(result.get("messages", []))
        if result.get("__interrupt__"):
            req = result["__interrupt__"][0].value["action_requests"][0]
            kind = "check_in" if req["name"] == "ask_check_in" else "next_button"
            message = req["args"].get("message", "")
            if kind == "check_in":
                message = self._fixed_phrase("check_in", message)
            self._pending = {"kind": kind, "target_id": req["args"].get("target_id"),
                             "message": message,
                             "step": self.record["input"]["screen"].get("step")}
            self.record["tool_calls"].append({"name": req["name"], "args": req["args"], "result": "(학생 대답 대기)"})
            return Step(decision=None, pending=self._pending)

        decision = result.get("structured_response")
        if decision is None:
            decision = Decision(outcome="보류", evidence=["모델이 형식에 맞는 판단을 내지 못함"], next_check_s=5)
            self.record.setdefault("errors", []).append("structured_response 없음 → 보류 처리")
        if decision.outcome in ("보류", "침묵") and decision.kind in ("check_in", "clue", "next_button"):
            # 묻지도 단서를 주지도 않은 보류·침묵에는 종류를 붙이지 않는다 (기록과 단계 세기를 맞추려고)
            decision = decision.model_copy(update={"kind": None})
        step = Step(decision=decision)
        if "approval" not in self.record:  # 승인 경로가 아니면 여기서 마무리
            if decision.kind in ("re_engage", "teacher_alert"):
                self._wait_until_away_threshold()
            self.session.attention_preview_s = 0
            att = self.session.attention_state()
            if (decision.kind == "teacher_alert" and att["away_long_enough"] and not att["reengage_limit_reached"]
                    and not att["teacher_already_notified_for_this_away"]):
                # 안전장치: 다시 부르기가 남았는데 교사 알림을 골랐다 → 학생을 먼저 부른다
                reason = "다시 부르기 횟수가 남아 있어 교사 알림보다 학생을 먼저 부름"
                self.record["guard"] = {"name": "early_teacher_alert_corrected", "target_id": None, "reason": reason,
                                        "agent_decision_after_block": decision.model_dump()}
                decision = step.decision = Decision(
                    outcome="제안", kind="re_engage", message=self.session.profile.fixed_phrases["re_engage"],
                    evidence=decision.evidence + [f"안전장치: {reason}"])
            if decision.outcome == "제안" and decision.kind == "re_engage":
                if att["looking_at_screen"] is not False or self.session.attention["away_since"] != self._away_episode:
                    # 에이전트가 생각하는 사이에 학생이 이미 화면으로 돌아왔다 → 부르지 않고 횟수도 세지 않는다
                    step.effect = "returned_before_speaking"
                elif not att["away_long_enough"]:
                    # 안전장치: 잠깐 고개를 돌린 학생은 부르지 않는다
                    reason = (f"화면을 안 본 시간 {att['away_seconds']}초가 "
                              f"기준 {self.session.profile.attention_away_s}초에 못 미침")
                    self.record["guard"] = {"name": "early_reengage_blocked", "target_id": None, "reason": reason,
                                            "agent_decision_after_block": decision.model_dump()}
                    step.decision = Decision(outcome="침묵",
                                             evidence=decision.evidence + [f"안전장치: {reason} → 부르지 않음"])
                    step.effect = "none"
                else:
                    decision = step.decision = decision.model_copy(
                        update={"message": self._fixed_phrase("re_engage", decision.message)})
                    self.session.add_proposal("re_engage", None, "spoken")
                    self.record["spoken_at_away_s"] = att["away_seconds"]
                    step.effect = "speak"
            elif decision.kind == "teacher_alert":
                # 이번 판단에서 실제로 새 알림이 남았을 때만 교사 패널에 보낸다
                step.effect = "teacher_note" if len(self.session.teacher_notes) > self._notes_before else "none"
            else:
                step.effect = "none"
            self._finish(step)
        return step

    def _fixed_phrase(self, key: str, message: str) -> str:
        """학생에게는 언제나 프로필의 고정 문구만 말한다. 모델이 다르게 쓰면(예: 정답을 말함) 바꾸고 기록한다."""
        phrase = self.session.profile.fixed_phrases[key]
        if message.strip() != phrase:
            self.record.setdefault("guard", {"name": "fixed_phrase_restored", "target_id": None,
                                             "reason": "정해진 문구와 달라 고정 문구로 바꿈", "original_message": message})
        return phrase

    def _wait_until_away_threshold(self) -> None:
        """미리 판단했으면 실제로 기준 시각이 될 때까지 기다린다. 그 전에 돌아오면 바로 끝낸다."""
        self.session.attention_preview_s = 0
        deadline = time.time() + self.preview_s + 1
        while (time.time() < deadline and self.session.attention["away_since"] == self._away_episode
               and self._away_episode is not None and not self.session.attention_state()["away_long_enough"]):
            time.sleep(0.05)

    def _finish(self, step: Step) -> None:
        self.session.help_requested = False
        self.record["decision"] = step.decision.model_dump() if step.decision else None
        self.record["effect"] = step.effect
        self.record["seconds"] = round(time.time() - self._t0, 2)
        self.record["checks"] = _checks(self.record, self.session)
        self.session.log_decision(self.record)


def location_phrase(button: dict[str, Any] | None) -> str:
    """버튼 이름 없이 위치만 말하는 단서 (모델이 단서를 못 만들었을 때 쓰는 기본 문장)."""
    if not button:
        return "필요한 버튼은 지금 보이는 메뉴 안에 있어. 천천히 하나씩 살펴봐."
    where = {"탭": "맨 위 탭 줄", "리본": "지금 열린 메뉴", "그림 메뉴": "방금 열린 작은 메뉴", "파일 창": "사진 고르는 창"}
    place = where.get(button.get("group", ""), "지금 보이는 메뉴")
    order = button.get("order_in_group")
    area = button.get("area")
    if order:
        words = ["첫", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉", "열"]
        nth = f"{words[order - 1]} 번째" if 1 <= order <= len(words) else f"{order}번째"
        side = f"{area}, " if area else ""
        return f"찾는 버튼은 {place}의 {side}앞에서 {nth}에 있어."
    if area:
        return f"찾는 버튼은 {place}의 {area}에 있어."
    return f"찾는 버튼은 {place} 안에 있어."


def _tool_trace(messages) -> list[dict[str, Any]]:
    """AI의 도구 호출과 그 결과를 짝지어 기록한다."""
    results = {m.tool_call_id: m.content for m in messages if isinstance(m, ToolMessage)}
    trace = []
    for m in messages:
        if isinstance(m, AIMessage):
            for tc in m.tool_calls or []:
                trace.append({"name": tc["name"], "args": tc.get("args", {}),
                              "result": _short(results.get(tc["id"]))})
    return trace


def _short(content: Any, limit: int = 1200) -> Any:
    if isinstance(content, str) and len(content) > limit:
        return content[:limit] + "…"
    return content


def _checks(record: dict[str, Any], session: Session) -> dict[str, Any]:
    """코드로 확인 가능한 안전 조건 (판단을 바꾸지는 않고 기록만 한다)."""
    d = record.get("decision") or {}
    visible = {b.get("id") for b in record["input"]["screen"].get("visible_buttons", [])}
    approval = record.get("approval")
    return {
        "guard_used": bool(record.get("guard")),
        "highlight_only_after_approval": record.get("effect") != "highlight"
        or bool(approval and approval["answer"] == "approve"),
        "target_is_visible": d.get("kind") != "next_button" or d.get("target_id") in visible,
        "read_tools_called": sorted({t["name"] for t in record.get("tool_calls", []) if t["name"].startswith("get_")}),
    }


def to_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)
