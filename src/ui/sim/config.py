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


# 시험 구간의 창 번호. 이름은 그 창의 실제 라벨과 같아야 함
SCENARIO_LIBRARY: Dict[str, List[Dict]] = {
    "정상 · 15초": [
        {"sample_index": 227, "duration": 5},
        {"sample_index": 507, "duration": 5},
        {"sample_index": 508, "duration": 5},
    ],
    "과열 · 18초": [
        {"sample_index": 227, "duration": 4},
        {"sample_index": 1417, "duration": 6},
        {"sample_index": 1938, "duration": 8},
    ],
    "단선 · 12초": [
        {"sample_index": 227, "duration": 4},
        {"sample_index": 780, "duration": 4},
        {"sample_index": 1000, "duration": 4},
    ],
    "단락 · 13초": [
        {"sample_index": 227, "duration": 4},
        {"sample_index": 1300, "duration": 9},
    ],
}


# 원본 데이터 설명서의 센서 이름(HB = 모터에 전기를 보내는 스위치 한 쌍)
CHANNEL_LABELS = {
    "i_a": "모터 전류 A상",
    "i_b": "모터 전류 B상",
    "VDC": "입력 전압",
    "IDC": "입력 전류",
    "T1": "1번 스위치 온도",
    "T2": "2번 스위치 온도",
    "T3": "3번 스위치 온도",
    "VD": "구동 전압",
}

# 온도 센서는 뜨거울수록 숫자가 작아짐(thermistor_calib_data: 26도 509, 60도 211)
INVERTED_CHANNELS = {"T1", "T2", "T3"}


# 라벨과 고장의 짝은 원본 녹화 파일(raw_data/fault_scenarios/*.txt)과 값을 맞춰 확인함
FAULT_LABEL_INFO = {
    "F0": {
        "kind": "normal",
        "name": "정상",
        "risk": "이상 신호가 없습니다.",
        "service": "정기 점검 일정만 지키면 됩니다.",
    },
    "F1": {
        "kind": "open",
        "name": "2번 위쪽 스위치 단선",
        "risk": "모터 힘이 약해지거나 떨릴 위험",
        "service": "2번 위쪽 스위치와 게이트 구동 회로 점검 필요",
    },
    "F2": {
        "kind": "open",
        "name": "3번 아래쪽 스위치 단선",
        "risk": "모터 힘이 약해지거나 떨릴 위험",
        "service": "3번 아래쪽 스위치와 게이트 구동 회로 점검 필요",
    },
    "F3": {
        "kind": "short",
        "name": "1번 아래쪽 스위치 단락",
        "risk": "부품이 타거나 모터가 갑자기 힘을 잃을 위험",
        "service": "1번 아래쪽 스위치와 과전류 보호 회로 점검 필요",
    },
    "F4": {
        "kind": "short",
        "name": "2번 위쪽 스위치 단락",
        "risk": "부품이 타거나 모터가 갑자기 힘을 잃을 위험",
        "service": "2번 위쪽 스위치와 과전류 보호 회로 점검 필요",
    },
    "F5": {
        "kind": "short",
        "name": "3번 위쪽 스위치 단락",
        "risk": "부품이 타거나 모터가 갑자기 힘을 잃을 위험",
        "service": "3번 위쪽 스위치와 과전류 보호 회로 점검 필요",
    },
    "F6": {
        "kind": "over",
        "name": "1번 스위치 과열",
        "risk": "출력이 제한되고 부품이 상할 위험",
        "service": "1번 스위치의 방열판과 냉각 계통 점검 필요",
    },
    "F7": {
        "kind": "over",
        "name": "1·2번 스위치 과열",
        "risk": "출력이 제한되고 부품이 상할 위험",
        "service": "1번과 2번 스위치의 방열판과 냉각 계통 점검 필요",
    },
    "F8": {
        "kind": "over",
        "name": "3번 스위치 과열",
        "risk": "출력이 제한되고 부품이 상할 위험",
        "service": "3번 스위치의 방열판과 냉각 계통 점검 필요",
    },
}


LOG_DIR = ROOT / "reports" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

