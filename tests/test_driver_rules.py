"""운전자 안내 규칙 시험. 실행: python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.ui.sim.analysis import classify_level, summarize_channels, summarize_sensor_highlights
from src.ui.sim.config import FAULT_LABEL_INFO, SCENARIO_LIBRARY


def test_level_follows_fault_kind_not_confidence():
    # 확신이 아무리 높아도 과열과 단선은 대피 단계로 올리지 않음
    assert classify_level("F8", 0.99) == "WARNING"
    assert classify_level("F1", 0.99) == "WARNING"
    assert classify_level("F4", 0.99) == "CRITICAL"
    assert classify_level("F4", 0.60) == "WARNING"
    assert classify_level("F0", 0.51) == "NORMAL"


def test_fault_kinds_match_dataset_readme():
    kinds = [info["kind"] for info in FAULT_LABEL_INFO.values()]
    assert kinds == ["normal"] + ["open"] * 2 + ["short"] * 3 + ["over"] * 3


def test_falling_thermistor_reading_means_heating():
    window = np.stack([np.linspace(2, 0, 100), np.linspace(0, 2, 100)])
    summary = summarize_channels(["T1", "i_a"], window, ["T1", "i_a"])
    assert summary["T1"]["trend"] == "급상승"
    assert summary["i_a"]["trend"] == "급상승"
    assert summarize_sensor_highlights(summary) == "1번 스위치 온도(급상승), 모터 전류 A상(급상승)"


def test_scenarios_point_at_the_fault_they_name():
    npz = Path(__file__).resolve().parents[1] / "data/processed/pmsm_win100_step1.npz"
    labels = np.load(npz, allow_pickle=True)["y_te_idx"]
    kinds = [info["kind"] for info in FAULT_LABEL_INFO.values()]
    expected = {"정상": "normal", "과열": "over", "단선": "open", "단락": "short"}
    for name, steps in SCENARIO_LIBRARY.items():
        last = labels[steps[-1]["sample_index"]]
        assert kinds[last] == expected[name.split(" ")[0]]
