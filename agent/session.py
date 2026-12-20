"""한 학생의 연습 세션 상태. 페이지(또는 재생 파일)에서 온 이벤트를 쌓고,
에이전트의 읽기 도구가 이 상태를 조회한다.

시간은 `clock`(초 단위 함수)으로 읽는다. 실시간이면 time.time, 재생이면 가상 시계.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

from agent.profile import DEFAULT_PROFILE, Profile

# 에이전트가 볼 최근 상호작용 창 (초)
RECENT_WINDOW_S = 30


@dataclass
class Session:
    session_id: str
    profile: Profile = field(default_factory=lambda: DEFAULT_PROFILE)
    clock: Callable[[], float] = time.time
    plan_text: str = ""
    plan_source: str = "text"  # text(글) / voice(말, 음성 인식 결과라 오타가 있을 수 있음)
    screen: dict[str, Any] = field(default_factory=lambda: {"step": "시작", "visible_buttons": []})
    interactions: deque = field(default_factory=lambda: deque(maxlen=200))
    attention: dict[str, Any] = field(default_factory=lambda: {
        "camera_on": False, "face_present": None, "facing_screen": None, "away_since": None})
    history: list[dict[str, Any]] = field(default_factory=list)
    reengage_count: int = 0
    # 미리 판단: 이탈 기준 시각까지 이만큼(초) 남았어도 '기준 도달'로 보여 준다 (실행은 실제 기준 시각까지 기다림)
    attention_preview_s: float = 0
    help_request_count: int = 0
    help_requested: bool = False  # 학생이 방금 '도와줘'를 눌렀거나 말함 (판단 1건이 끝나면 지움)
    teacher_notes: list[dict[str, Any]] = field(default_factory=list)
    # 교사 보고서용 기록 (판단에는 쓰지 않음)
    started_at: float | None = None
    steps_log: list[dict[str, Any]] = field(default_factory=list)
    away_episodes: list[dict[str, Any]] = field(default_factory=list)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    # 지난 연습 요약 (data/student_history.json 또는 사례 파일에서 옴)
    past_sessions: list[dict[str, Any]] = field(default_factory=list)

    # ---- 이벤트 반영 ----
    def apply(self, event: dict[str, Any]) -> None:
        """이벤트 하나를 상태에 반영한다. event['type']으로 구분."""
        now = self.clock()
        etype = event.get("type")
        if etype == "plan":
            self.plan_text = event.get("text", "").strip()
            self.plan_source = event.get("source", "text")
            if self.started_at is None:
                self.started_at = now
                self.steps_log.append({"step": self.screen.get("step"), "_t": now})
        elif etype == "dom_state":
            prev_step = self.screen.get("step")
            self.screen = {"step": event.get("step", ""),
                           "visible_buttons": event.get("visible_buttons", [])}
            if prev_step != self.screen["step"]:
                self._record({"type": "step_change", "from": prev_step, "to": self.screen["step"]}, now)
                self.steps_log.append({"step": self.screen["step"], "_t": now})
                # 단계가 넘어가면 이전 단계의 미해결 제안은 해결된 것으로 본다
                for h in self.history:
                    if h.get("kind") == "next_button" and h.get("step") == prev_step and not h.get("resolved"):
                        h["resolved"] = True
        elif etype == "attention":
            self._apply_attention(event, now)
        elif etype in ("hover_dwell", "near_miss_click", "click", "idle"):
            self._record({k: v for k, v in event.items() if k != "t"}, now)

    def _apply_attention(self, event: dict[str, Any], now: float) -> None:
        a = self.attention
        was_away = a["away_since"] is not None
        a["camera_on"] = event.get("camera_on", True)
        if not a["camera_on"]:  # 카메라를 끄면 집중 이탈 판단을 하지 않는다
            a.update({"face_present": None, "facing_screen": None, "away_since": None})
            self.reengage_count = 0
            return
        a["face_present"] = event.get("face_present")
        a["facing_screen"] = event.get("facing_screen")
        looking = bool(a["face_present"] and a["facing_screen"])
        if not looking and not was_away:
            a["away_since"] = now
            self._record({"type": "attention_lost"}, now)
        elif looking and was_away:
            away_s = round(now - a["away_since"], 1)
            a["away_since"] = None
            self.reengage_count = 0
            self._record({"type": "attention_back", "away_s": away_s}, now)
            self.away_episodes.append({"seconds": away_s, "reengaged": self.history_reengage_since(now - away_s)})

    def _record(self, item: dict[str, Any], now: float) -> None:
        self.interactions.append({**item, "_t": now})

    # ---- 에이전트 결과 반영 ----
    def add_proposal(self, kind: str, target_id: str | None, answer: str,
                     step: str | None = None, resolved: bool = False) -> None:
        self.history.append({"kind": kind, "target_id": target_id, "step": step or self.screen.get("step"),
                             "answer": answer, "resolved": resolved, "_t": self.clock()})
        if kind == "re_engage":
            self.reengage_count += 1

    def history_reengage_since(self, t: float) -> int:
        return sum(1 for h in self.history if h["kind"] == "re_engage" and h["_t"] >= t)

    def log_decision(self, record: dict[str, Any]) -> None:
        """판단 1건의 요약을 보고서용으로 남긴다."""
        d = record.get("decision") or {}
        self.decisions.append({
            "_t": self.clock(), "trigger": record.get("trigger"), "outcome": d.get("outcome"),
            "kind": d.get("kind"), "target_id": d.get("target_id"), "effect": record.get("effect"),
            "answer": (record.get("approval") or {}).get("answer"),
            "guard": (record.get("guard") or {}).get("name"), "step": record["input"]["screen"].get("step")})

    def request_help(self) -> None:
        """학생이 '도와줘'를 누르거나 말했다."""
        self.help_requested = True
        self.help_request_count += 1

    def add_teacher_note(self, reason: str) -> dict[str, Any]:
        note = {"reason": reason, "step": self.screen.get("step"), "_t": self.clock()}
        self.teacher_notes.append(note)
        return note

    # ---- 읽기 도구가 쓰는 조회 (상대 시간으로 변환) ----
    def _ago(self, t: float) -> float:
        return round(self.clock() - t, 1)

    def recent_interactions(self) -> list[dict[str, Any]]:
        now = self.clock()
        out = []
        for it in self.interactions:
            if now - it["_t"] <= RECENT_WINDOW_S:
                out.append({**{k: v for k, v in it.items() if k != "_t"}, "seconds_ago": self._ago(it["_t"])})
        return out

    def attention_state(self) -> dict[str, Any]:
        a = self.attention
        away = a["camera_on"] and a["away_since"] is not None
        away_s = self._ago(a["away_since"]) if away else 0
        p = self.profile
        preview = {}
        if away and away_s < p.attention_away_s <= away_s + self.attention_preview_s:
            preview = {"preview": f"지금까지 {away_s}초. {p.attention_away_s:g}초가 되는 순간에 할 일을 미리 판단하는 중이다. "
                                  "그 전에 돌아오면 자동으로 취소된다."}
            away_s = p.attention_away_s
        return {
            **preview,
            "camera_on": a["camera_on"],
            "looking_at_screen": None if not a["camera_on"] else not away,
            "face_present": a["face_present"],
            "facing_screen": a["facing_screen"],
            "away_seconds": away_s,
            "reengage_count_since_away": self.reengage_count,
            # 프로필 기준과 비교한 결과 (숫자를 직접 비교하지 않아도 되게)
            "away_long_enough": bool(away and away_s >= p.attention_away_s),
            "reengage_limit_reached": bool(away and self.reengage_count >= p.reengage_max),
            "teacher_already_notified_for_this_away": any(
                a["away_since"] is not None and n["_t"] >= a["away_since"] for n in self.teacher_notes),
        }

    def signals_by_button(self) -> dict[str, dict[str, Any]]:
        """현재 단계에서 버튼별 막힘 신호 요약 (판단은 하지 않고 세기만 한다)."""
        step_start = 0.0
        for it in self.interactions:
            if it["type"] == "step_change":
                step_start = it["_t"]
        out: dict[str, dict[str, Any]] = {}
        for it in self.interactions:
            if it["_t"] < step_start:
                continue
            if it["type"] == "hover_dwell":
                s = out.setdefault(it["near"], {"label": it.get("label"), "max_dwell_s": 0, "near_miss_count": 0})
                s["max_dwell_s"] = max(s["max_dwell_s"], it.get("dwell_s", 0))
            elif it["type"] == "near_miss_click":
                s = out.setdefault(it["nearest"], {"label": it.get("label"), "max_dwell_s": 0, "near_miss_count": 0})
                s["near_miss_count"] += 1
        th = self.effective_thresholds()
        for s in out.values():
            s["dwell_meets_profile"] = s["max_dwell_s"] >= th["stuck_dwell_s"]
            s["near_miss_meets_profile"] = s["near_miss_count"] >= th["stuck_near_miss"]
        return out

    def effective_thresholds(self) -> dict[str, Any]:
        """이 학생에게 지금 적용되는 막힘 기준.
        프로필 기준에서 출발하고, 지난 연습에서 혼자 해 보기를 선호했으면 두 배로 기다려 준다 (이력 개인화)."""
        p = self.profile
        alone = self.learning_history_view()["prefers_trying_alone"]
        alone_now = self.help_stage()["student_chose_alone"]
        factor = (2 if alone else 1) * (2 if alone_now else 1)
        why = []
        if alone:
            why.append("지난 연습에서 도움 제안의 절반 이상을 거절하거나 스스로 해결해서 두 배로 기다림")
        if alone_now:
            why.append("이번 단계에서 학생이 '혼자 할게'를 골라서 두 배로 기다림")
        return {"stuck_dwell_s": p.stuck_dwell_s * factor, "stuck_near_miss": p.stuck_near_miss * factor,
                "adjusted_by_history": alone, "adjusted_by_student_choice": alone_now,
                "why": " / ".join(why) or "프로필 기본 기준"}

    def help_stage(self) -> dict[str, Any]:
        """현재 단계에서 보류 3단계 대응이 어디까지 왔는지 (판단은 하지 않고 정리만 한다).
        1단계 확인 질문 → 2단계 위치 단서 → 3단계 버튼 강조 제안."""
        step = self.screen.get("step")
        holds = sum(1 for d in self.decisions
                    if d["step"] == step and d["outcome"] == "보류" and d["kind"] is None)
        check_in = next((h for h in reversed(self.history) if h["kind"] == "check_in" and h["step"] == step), None)
        clue = any(h["kind"] == "clue" and h["step"] == step for h in self.history)
        requested = any(h["answer"] == "requested" and h["step"] == step for h in self.history)
        answer = check_in["answer"] if check_in else None
        return {
            "holds_so_far_in_current_step": holds,
            "check_in_asked_in_current_step": check_in is not None,
            "check_in_answer": answer,  # hint / alone / timeout / self_resolved / None
            "clue_given_in_current_step": clue,
            "student_requested_help_now": self.help_requested,
            # '혼자 할게' 뒤에 스스로 도움을 부르면 더는 두 배로 기다리지 않는다
            "student_chose_alone": answer == "alone" and not requested,
            # 보류가 이미 한 번 있었고 아직 확인 질문을 안 했으면, 이번에 또 보류일 때 확인 질문을 한다
            # 이 단계에서 버튼 강조를 거절했거나 답하지 않았으면 확인 질문도 하지 않는다
            "check_in_due": holds >= 1 and check_in is None and not clue and not self.declined_buttons(),
        }

    def learning_history_view(self) -> dict[str, Any]:
        """지난 연습들의 도움 응답 요약."""
        asked = sum(x.get("asked", 0) for x in self.past_sessions)
        alone = sum(x.get("rejected", 0) + x.get("timeout", 0) + x.get("self_resolved", 0)
                    for x in self.past_sessions)
        ratio = round(alone / asked, 2) if asked else None
        return {
            "past_sessions": len(self.past_sessions),
            "help_asked_total": asked,
            "declined_or_solved_alone_total": alone,
            "declined_or_solved_alone_ratio": ratio,
            # 지난 2번 이상의 연습에서 도움 제안의 절반 이상을 거절하거나 스스로 해결했는지
            "prefers_trying_alone": bool(len(self.past_sessions) >= 2 and asked >= 3 and ratio is not None
                                         and ratio >= 0.5),
            "recent": self.past_sessions[-3:],
        }

    def recent_interactions_view(self) -> dict[str, Any]:
        return {"current_step_signals_by_button": self.signals_by_button(),
                "events": self.recent_interactions()}

    def proposal_history(self) -> list[dict[str, Any]]:
        return [{**{k: v for k, v in h.items() if k != "_t"}, "seconds_ago": self._ago(h["_t"])}
                for h in self.history[-10:]]

    def declined_buttons(self) -> list[str]:
        """현재 단계에서 학생이 거절했거나 답하지 않은 버튼."""
        return sorted({h["target_id"] for h in self.history
                       if h["kind"] == "next_button" and h["step"] == self.screen.get("step")
                       and h["answer"] in ("reject", "timeout") and not h["resolved"]})

    def proposal_history_view(self) -> dict[str, Any]:
        return {"current_step": self.screen.get("step"),
                "declined_or_unanswered_in_current_step": self.declined_buttons(),
                "help_stage_in_current_step": self.help_stage(),
                "items": self.proposal_history()}

    def snapshot(self) -> dict[str, Any]:
        """실행 기록용: 판단 시점에 에이전트가 볼 수 있던 입력 전체."""
        return {
            "plan_text": self.plan_text,
            "plan_source": self.plan_source,
            "screen": self.screen,
            "recent_interactions": self.recent_interactions_view(),
            "attention": self.attention_state(),
            "proposal_history": self.proposal_history_view(),
            "learning_history": self.learning_history_view(),
            "effective_thresholds": self.effective_thresholds(),
            "profile_id": self.profile.profile_id,
        }
