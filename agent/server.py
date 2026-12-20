"""연습 페이지와 에이전트를 잇는 로컬 서버.

실행: uv run python -m uvicorn agent.server:app --port 8000   →  http://localhost:8000

서버는 '언제 볼지'(판단 시점)만 정한다. '무엇을 할지'는 모두 에이전트가 판단한다.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

load_dotenv()

from agent import history, report, run_log  # noqa: E402
from agent.plain import labels_of, plain_evidence  # noqa: E402
from agent.deciding import DecisionRun, Step  # noqa: E402
from agent.profile import DEFAULT_PROFILE, PROFILES  # noqa: E402
from agent.session import Session  # noqa: E402

PAGE_DIR = Path(__file__).resolve().parent.parent / "practice_page"
MIN_GAP_S = 3.0          # 판단 사이 최소 간격 (무료 등급 호출량 보호)
# AI 응답에 보통 2~6초가 걸리므로, 이탈 기준(프로필 attention_away_s, 기본 10초)보다 이만큼 먼저 판단을 시작해
# 기준 시각이 되는 순간 바로 부른다. 그 전에 돌아오면 취소된다.
ATTENTION_LEAD_S = 7.0
DONE_STEP = "사진 삽입 완료"

app = FastAPI(title="학습 보조 에이전트")


@app.middleware("http")
async def always_fresh(request, call_next):
    """브라우저가 예전 페이지와 새 코드를 섞어 쓰지 않도록, 매번 바뀌었는지 확인하게 한다."""
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-cache"
    return response


app.mount("/static", StaticFiles(directory=PAGE_DIR), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(PAGE_DIR / "index.html")


class Connection:
    def __init__(self, ws: WebSocket) -> None:
        self.ws = ws
        self.session = Session(session_id=time.strftime("%H%M%S") + "_" + uuid.uuid4().hex[:4])
        self.session.past_sessions = history.load(self.session.profile.profile_id)
        self.trigger: str | None = None
        self.next_check_at: float | None = None
        self.last_decision_at = 0.0
        self.busy = False
        self.approval: asyncio.Future | None = None
        self.next_attention_look_at: float | None = None
        self.report_saved = False
        self.help_pending = False

    async def send(self, msg: dict[str, Any]) -> None:
        await self.ws.send_json(msg)

    # ---- 들어온 이벤트 ----
    async def on_message(self, msg: dict[str, Any]) -> None:
        mtype = msg.get("type")
        if mtype in ("approval", "check_in_answer"):
            if self.approval and not self.approval.done():
                self.approval.set_result(msg.get("answer", "timeout"))
            return
        if mtype == "help_request":
            self.help_pending = True  # 루프가 가장 먼저 처리한다
            return
        if mtype == "make_report":
            asyncio.create_task(self.make_report())
            return
        if mtype == "set_profile":
            self.session.profile = PROFILES.get(msg.get("profile_id"), DEFAULT_PROFILE)
            self.session.past_sessions = history.load(self.session.profile.profile_id)
            await self.send({"type": "profile", "profile": self.session.profile.model_dump()})
            return

        was_away = self.session.attention["away_since"] is not None
        prev_step = self.session.screen.get("step")
        self.session.apply(msg)
        if (mtype == "dom_state" and self.session.screen.get("step") != prev_step
                and self.approval and not self.approval.done()):
            # 묻는 사이에 학생이 스스로 다음 단계로 갔다 → 묻기를 바로 닫는다
            self.approval.set_result("self_resolved")
            await self.send({"type": "cancel_ask", "reason": "self_resolved"})
        now = time.time()

        # 판단 시점 후보 (무엇을 할지는 에이전트가 정함)
        if mtype == "near_miss_click":
            self.trigger = "빗나간 클릭"
        elif mtype == "hover_dwell" and msg.get("dwell_s", 0) >= 2:
            self.trigger = f"버튼 근처 {msg.get('dwell_s')}초 머묾"
        elif mtype == "idle":
            self.trigger = f"{msg.get('idle_s')}초 동안 진행 없음"
        elif mtype == "attention":
            away = self.session.attention["away_since"] is not None
            if away and not was_away:
                self.next_attention_look_at = now + max(0.0, self.session.profile.attention_away_s - ATTENTION_LEAD_S)
            elif not away and was_away:
                self.next_attention_look_at = None
                await self.send({"type": "stop_speaking"})
        elif mtype == "dom_state":
            # 단계가 바뀌면 강조를 지우고 보류 재확인을 취소
            self.next_check_at = None
            await self.send({"type": "clear_highlight"})
            if self.session.screen.get("step") == DONE_STEP and prev_step != DONE_STEP:
                self.trigger = None
                asyncio.create_task(self.make_report())

    # ---- 판단 루프 ----
    async def loop(self) -> None:
        while True:
            await asyncio.sleep(0.5)
            if self.busy:
                continue
            now = time.time()
            reason = None
            preview_s = 0.0
            away_since = self.session.attention["away_since"]
            # 집중 확인은 연습 중(계획을 시작한 뒤, 끝나기 전)에만 한다
            practicing = bool(self.session.plan_text) and self.session.screen.get("step") != DONE_STEP
            if self.help_pending:
                self.help_pending = False
                if practicing:
                    self.session.request_help()
                    reason = "학생이 '도와줘'를 부름"
            elif practicing and self.next_attention_look_at and now >= self.next_attention_look_at:
                reason = "화면을 보지 않음"
                p = self.session.profile
                # 다음 확인: 이번에 부르는 시각(기준 시각 또는 지금)에서 간격만큼 뒤, AI 응답 시간(약 3초)만큼 먼저
                speak_at = max(now, (away_since or now) + p.attention_away_s)
                self.next_attention_look_at = speak_at + p.reengage_interval_s - 3
                preview_s = ATTENTION_LEAD_S
            elif (practicing and away_since is not None) or now - self.last_decision_at < MIN_GAP_S:
                continue  # 화면을 안 보는 동안에는 집중 확인만 한다 (다른 판단이 끼어들어 늦어지지 않게)
            elif self.trigger:
                reason = self.trigger
            elif self.next_check_at and now >= self.next_check_at:
                reason = "보류 후 다시 보기"
            if reason:
                self.trigger = None
                self.next_check_at = None
                self.busy = True
                asyncio.create_task(self.decide(reason, preview_s))

    async def make_report(self) -> None:
        """교사용 보고서를 만든다 (진행 중인 판단이 끝난 뒤)."""
        while self.busy:
            await asyncio.sleep(0.5)
        self.busy = True
        try:
            await self.send({"type": "report_thinking"})
            out = await asyncio.to_thread(report.write_report, self.session)
            path = report.save(out, self.session.session_id, run_log.RUNS_DIR)
            if not self.report_saved:  # 같은 연습을 이력에 두 번 넣지 않는다
                history.append(self.session.profile.profile_id, out["facts"])
                self.report_saved = True
            await self.send({"type": "report", "markdown": report.to_markdown(out), "path": str(path.name)})
        except Exception as e:  # 보고서 실패가 연습을 멈추게 하지 않는다
            await self.send({"type": "report", "markdown": f"보고서를 만들지 못했어요: {type(e).__name__}"})
        finally:
            self.busy = False

    async def decide(self, reason: str, preview_s: float = 0.0) -> None:
        try:
            await self.send({"type": "thinking", "reason": reason})
            run = await asyncio.to_thread(DecisionRun, self.session, reason, preview_s=preview_s)
            step: Step = await asyncio.to_thread(run.start)
            if step.pending:
                if self.session.screen.get("step") != step.pending["step"]:
                    # 에이전트가 생각하는 사이에 학생이 이미 해결했다 → 묻지 않는다
                    answer = "self_resolved"
                elif self.help_pending:
                    # 에이전트가 물으려던 참에 학생이 먼저 도움을 불렀다 → 다시 묻지 않고 바로 돕는다
                    self.help_pending = False
                    self.session.help_request_count += 1
                    answer = "hint" if step.pending["kind"] == "check_in" else "approve"
                else:
                    self.approval = asyncio.get_running_loop().create_future()
                    ask_type = "ask_check_in" if step.pending["kind"] == "check_in" else "ask_approval"
                    await self.send({"type": ask_type, **step.pending,
                                     "timeout_s": self.session.profile.approval_timeout_s})
                    try:
                        answer = await asyncio.wait_for(self.approval, self.session.profile.approval_timeout_s + 3)
                    except asyncio.TimeoutError:
                        answer = "timeout"
                if answer == "self_resolved":
                    await self.send({"type": "self_resolved", "text": self.session.profile.fixed_phrases.get("self_solved", "")})
                step = await asyncio.to_thread(run.resume, answer)
                if answer == "approve":
                    await self.send({"type": "highlight", "target_id": step.decision.target_id if step.decision and step.decision.target_id else run.record["approval"]["asked"]["target_id"],
                                     "blink": self.session.profile.highlight_blink})
            d = step.decision
            p = self.session.profile
            if step.effect == "speak" and d:
                # 집중 이탈 다시 부르기: 음성 + 학생 화면의 부드러운 알림 띠
                await self.send({"type": "speak", "text": d.message, "volume": p.voice_volume, "rate": p.voice_rate,
                                 "banner": True})
                if self.next_attention_look_at:  # AI 응답이 늦었어도 다음 부르기와 간격을 지킨다
                    self.next_attention_look_at = max(self.next_attention_look_at,
                                                      time.time() + p.reengage_interval_s - 2)
            if step.effect == "clue" and d and self.session.screen.get("step") == run.record["input"]["screen"].get("step"):
                await self.send({"type": "clue", "text": d.message, "volume": p.voice_volume, "rate": p.voice_rate})
            if step.effect == "alone_ack" and d and d.message:
                await self.send({"type": "toast_speak", "text": d.message, "volume": p.voice_volume,
                                 "rate": p.voice_rate})
            if step.effect == "teacher_note" and self.session.teacher_notes:
                await self.send({"type": "teacher_note", "note": _public(self.session.teacher_notes[-1])})
            if d and d.outcome == "보류" and d.next_check_s:
                self.next_check_at = time.time() + d.next_check_s
            run_log.write(run.record, f"live_{self.session.session_id}")
            await self.send({"type": "decision", "record": _summary(run.record)})
        except WebSocketDisconnect:
            pass
        finally:
            self.session.attention_preview_s = 0
            self.session.help_requested = False
            self.last_decision_at = time.time()
            self.busy = False


def _public(note: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in note.items() if not k.startswith("_")}


def _summary(record: dict[str, Any]) -> dict[str, Any]:
    return {k: record.get(k) for k in ("run_id", "trigger", "decision", "approval", "effect",
                                        "seconds", "checks", "errors")} | {
        "evidence_plain": plain_evidence(record),
        "target_label": labels_of(record).get((record.get("decision") or {}).get("target_id") or ""),
        "tools": [t["name"] for t in record.get("tool_calls", [])]}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    conn = Connection(ws)
    await conn.send({"type": "profile", "profile": conn.session.profile.model_dump(),
                     "profiles": list(PROFILES)})
    loop_task = asyncio.create_task(conn.loop())
    try:
        while True:
            await conn.on_message(await ws.receive_json())
    except WebSocketDisconnect:
        pass
    finally:
        loop_task.cancel()
