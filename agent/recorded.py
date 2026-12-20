"""API 키 없이 재현하기: 제출한 실행 기록의 모델 응답만 재생하고, 나머지는 실제 코드로 다시 실행한다.

실행:
    uv run python -m agent.recorded                  # runs/submitted 의 모든 기록
    uv run python -m agent.recorded 03_duplicate     # 한 사례만

다시 실행하는 것: 사례 사건 재생, 막힘 신호 계산, 읽기 도구, 승인 멈춤(interrupt)과 이어 가기, 안전장치, 채점
재생하는 것:     모델이 낸 응답(도구 호출과 판단) — 기록의 model_replies
확인하는 것:     에이전트가 본 입력과 최종 판단이 기록과 같은지, 판단이 사례의 기대값과 같은지
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agent import run_log
from agent.replay import load_cases, run_case


class RecordedModel(BaseChatModel):
    """기록된 응답을 순서대로 내는 모델. 네트워크를 쓰지 않는다."""

    replies: list[dict[str, Any]]

    @property
    def _llm_type(self) -> str:
        return "recorded"

    def bind_tools(self, tools, **kwargs):  # noqa: ANN001
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:  # noqa: ANN001
        if not self.replies:
            raise RuntimeError("기록된 응답보다 모델을 더 많이 불렀습니다 (코드가 기록 때와 다르게 움직임)")
        reply = self.replies.pop(0)
        if "error" in reply:
            raise RuntimeError("기록된 모델 오류")
        calls = reply.get("tool_calls", [])
        if not calls:  # 모델이 최종 판단을 도구가 아니라 JSON 글로 낸 경우
            try:
                calls = [{"name": "Decision", "args": json.loads(reply["text"])}]
            except ValueError:
                if self.replies and "error" in self.replies[0]:  # 기록 때도 이 글 때문에 오류로 끝났다
                    self.replies.pop(0)
                    raise RuntimeError("기록된 모델 오류") from None
                return _result(AIMessage(content=reply["text"]))
        return _result(AIMessage(content="", tool_calls=[
            {"name": c["name"], "args": c["args"], "id": uuid.uuid4().hex[:8], "type": "tool_call"} for c in calls]))


def _result(msg: AIMessage) -> ChatResult:
    return ChatResult(generations=[ChatGeneration(message=msg)])


def _outcome(r: dict[str, Any]) -> dict[str, Any]:
    d = r.get("decision") or {}
    return {**{k: d.get(k) for k in ("outcome", "kind", "target_id", "message")}, "effect": r.get("effect"),
            "answer": (r.get("approval") or {}).get("answer"), "guard": (r.get("guard") or {}).get("name")}


def replay_records(case: dict[str, Any], old: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """한 사례의 한 회차를 다시 실행한다. (채점 결과, 기록과 다른 점)을 돌려준다."""
    models = [RecordedModel(replies=list(r["model_replies"])) for r in old]
    new: list[dict[str, Any]] = []
    results = run_case(case, old[0]["repeat"], None, models=models, records_out=new)
    diffs = []
    for a, b, m in zip(old, new, models):
        same_input = json.loads(json.dumps(b["input"], ensure_ascii=False)) == a["input"]
        diff = {k: (v, _outcome(b)[k]) for k, v in _outcome(a).items() if _outcome(b)[k] != v}
        if not same_input:
            diff["input"] = ("기록", "다름")
        if m.replies:
            diff["model_replies"] = ("모두 사용", f"{len(m.replies)}개 남음")
        diffs.append(diff)
    return results, diffs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="API 키 없이 제출 기록 재현")
    ap.add_argument("cases", nargs="*", help="사례 이름 (비우면 전부)")
    ap.add_argument("--dir", default=str(run_log.RUNS_DIR / "submitted"), help="기록 폴더")
    args = ap.parse_args(argv)

    total = same = passed = 0
    skipped = []
    for case in load_cases([]):
        if args.cases and not any(case["id"].startswith(c) for c in args.cases):
            continue
        path = Path(args.dir) / f"{case['id']}.jsonl"
        records = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []
        if not records or any("model_replies" not in r for r in records):
            skipped.append(case["id"])
            continue
        for rep in sorted({r["repeat"] for r in records}):
            results, diffs = replay_records(case, [r for r in records if r["repeat"] == rep])
            for r, diff in zip(results, diffs):
                total += 1
                same += not diff
                passed += r["passed"]
                a = r["actual"]
                print(f"[{'기록과 같음' if not diff else '기록과 다름'}] {r['case']} #{rep} @{r['at']}s  {a['outcome']}"
                      f" / 효과 {a['effect']}" + (f" / 안전장치 {r['guard']}" if r["guard"] else "")
                      + ("" if r["passed"] else "  ← 기대와 불일치") + (f"  {diff}" if diff else ""), flush=True)
    if skipped:
        print(f"재생할 수 없는 사례 (기록이 없거나 모델 응답이 없음): {', '.join(skipped)}")
    print(f"\n모델 호출 0회. 판단 {total}건 중 {same}건이 기록과 같고, {passed}건이 기대한 판단과 일치")
    return 0 if total and same == total else 1


if __name__ == "__main__":
    sys.exit(main())
