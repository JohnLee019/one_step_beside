"""가상 학생 프로필. 실제 인물이나 실제 학생 데이터가 아니다.

이 프로필은 한 명의 가상 학생 특성이며, 자폐 아동 전체에 대한 일반화가 아니다.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class Profile(BaseModel):
    profile_id: str
    name: str
    description: str
    goal: str
    speech_style: str = Field(description="학생에게 말할 때의 방식")
    fixed_phrases: dict[str, str] = Field(description="상황별로 매번 같은 문구 (예측 가능성)")
    highlight_blink: bool = Field(description="강조 외곽선을 깜빡일지 (깜빡임에 민감하면 False)")
    voice_volume: float = Field(description="음성 볼륨 0.0~1.0")
    voice_rate: float = Field(description="음성 속도 (1.0 = 보통)")
    stuck_dwell_s: float = Field(description="버튼 근처에 이 시간 이상 머물면 막힘 신호")
    stuck_near_miss: int = Field(description="빗나간 클릭이 이 횟수 이상이면 막힘 신호")
    attention_away_s: float = Field(description="화면을 이 시간 이상 보지 않으면 집중 이탈 신호")
    reengage_interval_s: float = Field(description="다시 부르는 간격")
    reengage_max: int = Field(description="다시 부르는 최대 횟수. 넘으면 교사에게 알림")
    approval_timeout_s: float = Field(description="승인 대기 시간")


DEFAULT_PROFILE = Profile(
    profile_id="student_a_default",
    name="가상 학생 A",
    description="초등 5학년 자폐 아동. 소근육 조절이 어려워 커서를 정확히 멈추기 어렵다. 무엇을 누를지는 안다.",
    goal="슬라이드에 사진을 스스로 넣는다. 클릭은 직접 한다.",
    speech_style="짧고 직설적인 말. 비유 없이. 반말로 친근하게. 한 문장.",
    fixed_phrases={
        "next_button": "{label} 버튼을 같이 볼까?",
        "re_engage": "우리 다시 해볼까?",
        "self_solved": "혼자 해냈네!",
        "check_in": "천천히 해도 돼. 도움이 필요해?",
        "alone_ok": "좋아, 혼자 해 봐. 필요하면 '도와줘'를 눌러.",
    },
    highlight_blink=False,
    voice_volume=0.5,
    voice_rate=0.9,
    stuck_dwell_s=6,
    stuck_near_miss=2,
    attention_away_s=10,
    reengage_interval_s=8,
    reengage_max=3,
    approval_timeout_s=15,
)

# 사례 6(개인화): 같은 입력이라도 기다림을 짧게 원하는 프로필
QUICK_HINT_PROFILE = DEFAULT_PROFILE.model_copy(update={
    "profile_id": "student_a_quick_hint",
    "description": DEFAULT_PROFILE.description + " 오래 기다리면 쉽게 지쳐서 빨리 힌트를 받는 것을 선호한다.",
    "stuck_dwell_s": 2,
    "stuck_near_miss": 1,
})

PROFILES = {p.profile_id: p for p in (DEFAULT_PROFILE, QUICK_HINT_PROFILE)}
