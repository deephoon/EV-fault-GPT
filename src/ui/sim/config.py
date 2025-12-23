from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from src.utils.paths import ROOT


NORMAL_LABEL_TOKENS = {"f0", "normal", "healthy", "0"}

LEVEL_COLORS = {
    "CRITICAL": ("#ff4b4b", "rgba(255,75,75,0.5)"),
    "WARNING": ("#ffa500", "rgba(255,165,0,0.5)"),
    "ATTENTION": ("#fdbc40", "rgba(253,188,64,0.45)"),
    "NORMAL": ("#13c38b", "rgba(19,195,139,0.5)"),
    "INFO": ("#5c9ded", "rgba(92,157,237,0.4)"),
}

SEVERITY_ORDER = {
    "NORMAL": 0,
    "ATTENTION": 1,
    "WARNING": 2,
    "CRITICAL": 3,
}

SAMPLE_RATE_HZ = 10.0
WINDOW_DURATION_SEC = 10.0


SCENARIO_LIBRARY: Dict[str, List[Dict]] = {
    "1️⃣ 정상 주행 · 15초": [
        {"sample_index": 227, "duration": 5},
        {"sample_index": 507, "duration": 5},
        {"sample_index": 508, "duration": 5},
    ],
    "2️⃣ 냉각 이상 경고 · 16초": [
        {"sample_index": 227, "duration": 4},
        {"sample_index": 713, "duration": 6},
        {"sample_index": 1417, "duration": 6},
    ],
    "3️⃣ 모터 권선 긴급 정지 · 18초": [
        {"sample_index": 227, "duration": 4},
        {"sample_index": 780, "duration": 5},
        {"sample_index": 1300, "duration": 9},
    ],
    "4️⃣ 배터리 전원 이상 · 18초": [
        {"sample_index": 227, "duration": 4},
        {"sample_index": 1938, "duration": 6},
        {"sample_index": 2022, "duration": 8},
    ],
    "5️⃣ 센서 노이즈 주의 · 12초": [
        {"sample_index": 227, "duration": 4},
        {"sample_index": 742, "duration": 4},
        {"sample_index": 230, "duration": 4},
    ],
}


CHANNEL_LABELS = {
    "i_a": "모터 상전류 A",
    "i_b": "모터 상전류 B",
    "i_c": "모터 상전류 C",
    "u_a": "인버터 전압 A",
    "u_b": "인버터 전압 B",
    "u_c": "인버터 전압 C",
    "speed": "모터 속도",
    "torque": "모터 토크",
    "temp_inverter": "전력 변환 장치 온도",
    "temp_motor": "모터 온도",
    "t1": "냉각 온도",
    "T1": "냉각 온도",
    "vd": "인버터 출력 전압",
    "VD": "인버터 출력 전압",
}


FAULT_LABEL_INFO = {
    "F0": {
        "name": "정상 상태",
        "risk": "특별한 위험이 감지되지 않았습니다.",
        "service": "정기 점검 일정만 준수하면 됩니다.",
    },
    "F1": {
        "name": "인버터 상 불균형",
        "risk": "전력 변환 장치 과열 및 회생 제동 성능 저하 위험",
        "service": "인버터 게이트 드라이브 및 상전류 밸런스 검사 필요",
    },
    "F2": {
        "name": "베어링 진동 이상",
        "risk": "모터 회전부 손상과 주행 중 갑작스러운 소음/떨림 위험",
        "service": "베어링 교체 및 정밀 진동 진단 권장",
    },
    "F3": {
        "name": "모터 과전류",
        "risk": "권선 과열과 화재 위험",
        "service": "전류 센서 및 드라이브 단계 점검, 권선 절연 검사 필요",
    },
    "F4": {
        "name": "전력 변환 장치 과부하",
        "risk": "인버터 손상 및 주행 중 출력 저하",
        "service": "DC-LINK 커패시터와 스위칭 소자 점검 필요",
    },
    "F5": {
        "name": "냉각 계통 이상",
        "risk": "냉각 불량으로 인한 온도 급상승",
        "service": "냉각수 순환 및 펌프, 라디에이터 점검 필요",
    },
    "F6": {
        "name": "센서 신호 이상",
        "risk": "오작동으로 인한 제어 오류",
        "service": "센서 배선 및 접속부 점검, 보정 필요",
    },
    "F7": {
        "name": "토크 전달 불안정",
        "risk": "가속 응답 지연 및 진동",
        "service": "구동축/감속기 유격 점검 필요",
    },
    "F8": {
        "name": "배터리 전원 이상",
        "risk": "전원 공급 불안정 및 긴급정지 위험",
        "service": "배터리 팩, 릴레이, 접촉저항 검사 필요",
    },
}


LOG_DIR = ROOT / "reports" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

