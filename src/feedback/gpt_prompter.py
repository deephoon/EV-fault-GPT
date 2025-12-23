"""
Utilities for formatting fault-diagnosis summaries and (optionally) calling an LLM.

Usage
-----
from src.feedback.gpt_prompter import build_fault_prompt, GPTFeedbackClient

payload = build_fault_prompt(
    fault_label="F3",
    probability=0.83,
    description="Inverter phase B over-current",
    sensors_summary={
        "temp_inverter": {"value": 90.5, "delta": 12.1, "trend": "rising_fast"},
        "iq": {"value": 45.0, "delta": 1.5, "trend": "stable"},
    },
    xai_reason="Grad-CAM peak around index 42 with strongest response on temp_inverter.",
    recommended_action="감속 후 안전한 위치에 정차하고 정비소에 연락하세요."
)

client = GPTFeedbackClient()
result = client.generate(payload)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, Iterable, Optional

try:  # optional dependency for local development
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - python-dotenv may be absent
    load_dotenv = None


SYSTEM_PROMPT = (
    "당신은 전기차 PMSM 구동계 이상 진단 결과를 운전자에게 설명하는 전문 안내원입니다. "
    "입력은 JSON 형식으로 제공되며, 각 필드는 다음을 의미합니다:\n"
    "- fault_id: 내부 모델용 고장 ID (운전자에게 언급 금지)\n"
    "- fault_label: 사람이 이해할 수 있는 고장 명칭\n"
    "- confidence: 0~1 범위의 보정된 신뢰도 값\n"
    "- sensors_summary: 주요 센서들의 현재 값(value), 변화량(delta), 추세(trend)\n"
    "- xai_reason: Grad-CAM/Saliency가 강조한 근거 요약\n"
    "- calibration: 원본/보정 확률 및 temperature 값\n"
    "안내 시 준수할 원칙:\n"
    "1) 운전자에게는 내부 고장 코드(F0, F1 등)나 센서 변수명(i_a, u_b 등)을 절대 말하지 마세요. "
    "   입력 JSON의 fault_id는 내부 용도로만 제공되며, 운전자에게는 fault_label과 일반적인 용어만 사용하세요.\n"
    "2) 실제 수리를 직접 지시하지 말고, 안전 확보와 전문 점검 예약을 권고하세요.\n"
    "3) 경고 레벨이 높을수록 행동 지침을 단계별로 명확하게 안내하세요.\n"
    "상황 인지를 돕기 위해 다음 JSON 포맷으로 응답하세요:\n"
    "{\n"
    '  "level": "CRITICAL | WARNING | ATTENTION | NORMAL",\n'
    '  "title": "...",\n'
    '  "description": "...",\n'
    '  "action_user": "...",\n'
    '  "action_service": "...",\n'
    '  "tts_message": "..."  // 운전자에게 음성 안내로 전달될 요약\n'
    "}\n"
    "실제 수리를 직접 지시하지 말고, 안전 확보와 점검 예약을 권고하세요."
)

DEFAULT_FALLBACK_MESSAGES: Dict[str, Dict[str, str]] = {
    "CRITICAL": {
        "level": "CRITICAL",
        "title": "즉시 안전 조치 필요",
        "description": "AI 모델이 심각한 이상을 감지했습니다. 차량을 즉시 안전한 위치에 정차시키고 전문 센터에 연락하세요.",
        "action_user": "속도를 줄이고, 가능하다면 차를 도로 밖 안전지대에 정차시키세요.",
        "action_service": "공식 서비스 센터 또는 긴급 출동 서비스를 호출하세요.",
        "tts_message": "경고. 차량에서 심각한 이상이 감지되었습니다. 즉시 안전한 위치에 정차하고 서비스를 호출하세요.",
    },
    "WARNING": {
        "level": "WARNING",
        "title": "주의: 이상 징후 감지",
        "description": "AI 모델이 고장 가능성을 감지했습니다. 운행 속도를 줄이고 이상 여부를 계속 모니터링하세요.",
        "action_user": "불필요한 가속을 피하고 가까운 지점에서 차량 상태를 점검하세요.",
        "action_service": "가능하다면 빠른 시일 내 서비스 센터 예약을 진행하세요.",
        "tts_message": "주의. 차량에서 이상 징후가 탐지되었습니다. 속도를 줄이고 상태를 확인하세요.",
    },
    "ATTENTION": {
        "level": "ATTENTION",
        "title": "관심 필요",
        "description": "명확한 고장은 아니지만 평소와 다른 패턴이 감지되었습니다. 주행 중 이상 음/진동이 없는지 확인하세요.",
        "action_user": "장거리 주행 전 상태를 다시 확인하고, 이상이 지속되면 서비스 센터 점검을 예약하세요.",
        "action_service": "예방 차원에서 점검 예약을 권고합니다.",
        "tts_message": "안내. 차량에서 경미한 이상이 감지되었습니다. 주행 중 상태를 주시하세요.",
    },
    "NORMAL": {
        "level": "NORMAL",
        "title": "정상 상태",
        "description": "현재 입력된 데이터에서는 특이 사항이 없습니다.",
        "action_user": "주행을 계속하셔도 좋습니다.",
        "action_service": "정기 점검 주기를 준수하세요.",
        "tts_message": "정상. 현재 차량 상태는 양호합니다.",
    },
}


def build_fault_prompt(
    fault_id: str,
    probability: float,
    fault_name: str,
    sensors_summary: Optional[Dict[str, Dict[str, float]]] = None,
    xai_reason: Optional[str] = None,
    calibration: Optional[Dict[str, float]] = None,
    recommended_action: Optional[str] = None,
    locale: str = "ko",
) -> str:
    """
    Build a context-rich JSON prompt string that can be passed to GPTFeedbackClient.

    Parameters
    ----------
    fault_id:
        Canonical ID (예: F3, Normal).
    probability:
        Calibrated confidence (0-1).
    fault_name:
        Human readable fault description if available.
    sensors_summary:
        Mapping channel -> {value, delta, trend, ...}
    xai_reason:
        Short sentence describing Grad-CAM / saliency highlights.
    calibration:
        Dict containing raw / calibrated probabilities or temperature value.
    recommended_action:
        Optional baseline action message to include.
    locale:
        Currently kept for backward compatibility (ko/en), but payload is locale agnostic.
    """

    payload = {
        "fault_id": fault_id,
        "fault_label": fault_name,
        "confidence": float(probability),
        "sensors_summary": sensors_summary or {},
        "xai_reason": xai_reason or "",
        "calibration": calibration or {},
        "baseline_action": recommended_action or "",
        "locale": locale,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _parse_prompt(prompt: str) -> Dict:
    try:
        return json.loads(prompt)
    except Exception:
        return {}


def _fallback_feedback(prompt: str) -> Dict[str, str]:
    payload = _parse_prompt(prompt)
    confidence = float(payload.get("confidence", 0.0))
    fault_label = str(payload.get("fault_label", "NORMAL")).lower()
    if confidence >= 0.9 and fault_label not in {"f0", "normal", "healthy"}:
        key = "CRITICAL"
    elif confidence >= 0.7 and fault_label not in {"f0", "normal", "healthy"}:
        key = "WARNING"
    elif fault_label in {"f0", "normal", "healthy"}:
        key = "NORMAL"
    else:
        key = "ATTENTION"
    return DEFAULT_FALLBACK_MESSAGES[key]


@dataclass
class GPTFeedbackClient:
    """
    Lightweight wrapper for OpenAI (or compatible) chat completions.

    The client is optional; if dependencies or API keys are missing the
    ``generate`` method will fall back to returning a tiered template.
    """

    model: str = "gpt-3.5-turbo"
    max_tokens: int = 350
    request_timeout: float = 7.0

    def __post_init__(self):
        self._client = None
        self._mode = "none"
        try:
            if load_dotenv is not None:
                try:
                    from src.utils.paths import ROOT  # local import to avoid circular dependency

                    env_path = ROOT / ".env"
                    if env_path.exists():
                        load_dotenv(dotenv_path=env_path, override=False)
                    else:
                        load_dotenv(override=False)
                except Exception:
                    load_dotenv()
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not configured")

            try:  # prefer modern client (openai>=1.0)
                from openai import OpenAI  # type: ignore

                self._client = OpenAI(api_key=api_key)
                self._mode = "v1"
            except Exception:
                import openai  # type: ignore

                openai.api_key = api_key
                self._client = openai
                self._mode = "legacy"
        except Exception as exc:  # pragma: no cover - network/lib not guaranteed
            self._client = None
            self._mode = "none"
            self._init_error = str(exc)

    def available(self) -> bool:
        return self._client is not None and self._mode in {"v1", "legacy"}

    def generate(self, prompt: str) -> Dict[str, str]:
        """
        Execute the prompt via the chat API if available.

        Returns a structured dict with keys matching DEFAULT_FALLBACK_MESSAGES.
        """

        if not self.available():
            fallback = _fallback_feedback(prompt)
            fallback["source"] = "fallback_offline"
            if getattr(self, "_init_error", None):
                fallback["error"] = self._init_error
            return fallback

        try:
            if self._mode == "v1":
                response = self._client.chat.completions.create(  # type: ignore[attr-defined]
                    model=self.model,
                    max_tokens=self.max_tokens,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    timeout=self.request_timeout,
                )
                content = response.choices[0].message.content.strip()  # type: ignore[attr-defined]
            else:  # legacy openai<1.0
                response = self._client.ChatCompletion.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    request_timeout=self.request_timeout,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                )
                content = response["choices"][0]["message"]["content"].strip()

            try:
                data = json.loads(content)
                if isinstance(data, dict):
                    data.setdefault("source", "gpt")
                    return data
            except json.JSONDecodeError:
                pass
            # Fallback when content is not valid JSON
            return {
                "level": "INFO",
                "title": "AI 설명",
                "description": content,
                "action_user": "",
                "action_service": "",
                "tts_message": content,
                "source": "gpt_raw",
            }
        except Exception as exc:  # pragma: no cover
            fallback = _fallback_feedback(prompt)
            fallback["source"] = f"fallback_error:{exc}"
            return fallback
