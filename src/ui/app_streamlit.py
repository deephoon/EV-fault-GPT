import io
import json
import time
from datetime import datetime
from pathlib import Path
import sys
from typing import Dict, Optional

import numpy as np
import pandas as pd
import streamlit as st
import torch

try:
    from gtts import gTTS  # type: ignore

    GTTS_AVAILABLE = True
except Exception:
    gTTS = None  # type: ignore
    GTTS_AVAILABLE = False

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.feedback.gpt_prompter import GPTFeedbackClient, build_fault_prompt
from src.utils.paths import ROOT
from src.eval.analysis import compute_gradcam

from src.ui.sim.config import (
    CHANNEL_LABELS,
    FAULT_LABEL_INFO,
    LEVEL_COLORS,
    NORMAL_LABEL_TOKENS,
    SCENARIO_LIBRARY,
    SEVERITY_ORDER,
    SAMPLE_RATE_HZ,
    WINDOW_DURATION_SEC,
)
from src.ui.sim.analysis import (
    apply_hysteresis,
    build_friendly_sensor_summary,
    clamp_level,
    classify_level,
    compute_calibrated_probs,
    compute_gradcam_from_context,
    compute_level_assignments,
    find_peak_index,
    friendly_fault_info,
    summarize_channels,
    summarize_sensor_highlights,
    smooth_probability,
    load_analysis_artifacts,
    prepare_dataset_context,
)
from src.ui.sim.logging_utils import (
    append_log_entry,
    finalize_simulation_log,
    start_simulation_log,
)
from src.ui.sim.views import (
    render_gradcam_overlay,
    render_probability_chart,
    render_researcher_view,
    render_status_indicator,
    render_scenario_timeline,
)


TTS_LAST_ERROR: Optional[str] = None
SIM_REFRESH_INTERVAL = 0.3


def synthesize_tts_bytes(text: str) -> Optional[bytes]:
    global TTS_LAST_ERROR
    TTS_LAST_ERROR = None
    if not text or not text.strip():
        return None
    if not GTTS_AVAILABLE:
        TTS_LAST_ERROR = "TTS 모듈(gTTS)이 설치되지 않았습니다. `pip install gTTS` 후 다시 실행하세요."
        return None
    try:
        buffer = io.BytesIO()
        gTTS(text=text, lang="ko").write_to_fp(buffer)  # type: ignore[attr-defined]
        buffer.seek(0)
        return buffer.read()
    except Exception as exc:  # pragma: no cover
        TTS_LAST_ERROR = f"TTS 생성 실패: {exc}"
        return None


def request_rerun() -> None:
    """Compat helper for Streamlit reruns across versions."""
    rerun_fn = getattr(st, "rerun", None)
    if callable(rerun_fn):
        rerun_fn()
        return
    legacy_fn = getattr(st, "experimental_rerun", None)
    if callable(legacy_fn):  # pragma: no cover - kept for backwards compatibility
        legacy_fn()
        return
    raise RuntimeError("현재 Streamlit 버전에서 rerun 기능을 사용할 수 없습니다.")


def build_rule_feedback(fault_label: str, sensors_summary: Dict[str, Dict[str, float]], peak_idx: int) -> Dict[str, object]:
    info = friendly_fault_info(fault_label)
    friendly_channels = summarize_sensor_highlights(sensors_summary)
    peak_phrase = "초반" if peak_idx == 0 else f"약 {min(peak_idx / SAMPLE_RATE_HZ, WINDOW_DURATION_SEC):.1f}초 지점"
    description = (
        f"AI가 '{info['name']}'에 해당하는 심각한 이상을 감지했습니다. "
        f"{friendly_channels}에서 위험 신호가 확인되었고, 지연 시 {info['risk']}이 있습니다."
    )
    action_user = [
        {"step": 1, "text": "비상등을 켜고 즉시 안전한 위치에 차량을 정차하십시오.", "done": False},
        {"step": 2, "text": "시동을 끄고 차량에서 10m 이상 떨어진 안전 지대로 이동하십시오.", "done": False},
        {"step": 3, "text": "119 또는 제조사 긴급 출동 서비스에 즉시 연락하십시오.", "done": False},
    ]
    action_service = (
        f"정비센터 참고: {info['name']} 의심. 주요 관측 센서: {friendly_channels}. "
        f"AI가 {peak_phrase}에서 이상 반응을 집중적으로 감지했습니다. {info['service']}"
    )
    tts_text = "긴급 상황입니다. 즉시 안전한 위치에 정차하고 차량에서 대피하십시오. 필요 시 119에 연락해 주세요."
    return {
        "level": "CRITICAL",
        "title": "🚨 긴급: 즉시 정차",
        "description": description,
        "action_user": action_user,
        "action_service": action_service,
        "tts_message": tts_text,
        "source": "rule_critical",
    }


def build_normal_feedback(sensors_summary: Dict[str, Dict[str, float]]) -> Dict[str, object]:
    friendly_channels = summarize_sensor_highlights(sensors_summary)
    friendly_summary = build_friendly_sensor_summary(sensors_summary)
    description = (
        "주요 센서들이 안정 범위 내에 있으며, 위험 신호가 감지되지 않았습니다. "
        f"({friendly_channels})"
    )
    return {
        "level": "NORMAL",
        "title": "✅ 시스템 정상",
        "description": description,
        "action_user": "주행을 유지하되 정기 점검 일정을 준수하세요.",
        "action_service": f"정비센터 참고: 주요 센서 상태는 안정적입니다 ({friendly_channels}). 정기 점검 일정만 관리하면 됩니다.",
        "tts_message": "현재 차량 상태는 정상입니다. 안전 운전하세요.",
        "source": "rule_normal",
        "sensors_summary": friendly_summary,
    }


def build_model_fallback_feedback(
    level_estimate: str,
    fault_label: str,
    fault_info: Dict[str, str],
    sensors_summary: Dict[str, Dict[str, float]],
    friendly_summary: Dict[str, Dict[str, float]],
    smoothed_prob: float,
) -> Dict[str, object]:
    highlight = summarize_sensor_highlights(sensors_summary)
    level_upper = level_estimate.upper()
    if level_upper == "WARNING":
        title = f"{fault_info['name']} 경고"
        description = (
            f"모델이 '{fault_info['name']}' 징후를 {smoothed_prob:.2%} 신뢰도로 감지했습니다. "
            f"{highlight}에서 비정상 패턴이 확인되었습니다. 안전 운전을 위해 속도를 줄이고 차량 상태를 면밀히 관찰하세요."
        )
        action_user = [
            {"step": 1, "text": "즉시 급가속/급제동을 피하고 속도를 낮추세요.", "done": False},
            {"step": 2, "text": "주변 교통 상황을 살피며 가까운 안전 지점으로 이동하세요.", "done": False},
            {"step": 3, "text": "가능한 빠른 시일 내 서비스 센터 점검을 예약하세요.", "done": False},
        ]
        tts_message = (
            f"경고입니다. {fault_info['name']} 징후가 감지되었습니다. 속도를 줄이고 차량 상태를 주시하세요."
        )
    else:  # ATTENTION 혹은 기타
        title = f"{fault_info['name']} 이상 징후 감지"
        description = (
            f"모델이 '{fault_info['name']}' 가능성을 {smoothed_prob:.2%} 신뢰도로 감지했습니다. "
            f"{highlight}에서 평소와 다른 변동이 관찰됩니다. 장거리 주행 전 점검을 권장합니다."
        )
        action_user = "주행을 지속하되 이상 음/진동, 계기판 경고등 여부를 계속 확인하세요."
        tts_message = (
            f"안내입니다. {fault_info['name']} 관련 이상 징후가 감지되었습니다. 주행 중 차량 상태를 주시하세요."
        )

    action_service = fault_info["service"]
    return {
        "level": level_upper,
        "title": title,
        "description": description,
        "action_user": action_user,
        "action_service": action_service,
        "tts_message": tts_message,
        "source": "fallback_model",
        "sensors_summary": friendly_summary,
    }


def render_driver_view(
    feedback: Dict[str, object],
    level: str,
    calibrated_prob: float,
    raw_prob: float,
    payload_preview: object,
    scenario_caption: Optional[str] = None,
    time_remaining: Optional[float] = None,
    event_meta: Optional[Dict[str, object]] = None,
):
    level_upper = (level or "INFO").upper()
    is_critical = level_upper == "CRITICAL"

    if scenario_caption:
        st.markdown(f"**{scenario_caption}**")
    if time_remaining is not None:
        st.caption(f"⏱ 남은 시간: {time_remaining:.1f}초")

    if is_critical:
        st.markdown(
            """
            <style>
            @keyframes flash-critical {
                0% { background-color: rgba(255, 75, 75, 0.85); }
                50% { background-color: rgba(255, 0, 0, 0.65); }
                100% { background-color: rgba(255, 75, 75, 0.85); }
            }
            .critical-banner {
                animation: flash-critical 1.2s infinite;
                padding: 22px;
                border-radius: 16px;
                color: #ffffff;
                text-align: center;
                margin-bottom: 18px;
                font-weight: 600;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="critical-banner">
                🚨 <strong>{feedback.get('title', '긴급 안내')}</strong><br/>
                {feedback.get('description', '')}
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_status_indicator(level_upper)

    base_color, rgba = LEVEL_COLORS.get(level_upper, LEVEL_COLORS["INFO"])
    metric_html = f"""
    <div style="
        display:flex;
        flex-wrap:wrap;
        gap:14px;
        justify-content:center;
        margin-bottom:22px;
    ">
        <div style="
            flex:1 1 170px;
            background:rgba(255,255,255,0.04);
            border-radius:18px;
            padding:16px 20px;
            border:1px solid rgba(255,255,255,0.08);
            backdrop-filter:blur(4px);
        ">
            <div style="font-size:0.82rem; opacity:0.68;">진단 레벨</div>
            <div style="font-size:1.7rem; font-weight:650; color:{base_color}; margin-top:4px;">{level_upper}</div>
        </div>
        <div style="
            flex:1 1 170px;
            background:rgba(255,255,255,0.04);
            border-radius:18px;
            padding:16px 20px;
            border:1px solid rgba(255,255,255,0.08);
            backdrop-filter:blur(4px);
        ">
            <div style="font-size:0.82rem; opacity:0.68;">보정 확률</div>
            <div style="font-size:1.7rem; font-weight:650; margin-top:4px;">{calibrated_prob:.2%}</div>
        </div>
        <div style="
            flex:1 1 170px;
            background:rgba(255,255,255,0.04);
            border-radius:18px;
            padding:16px 20px;
            border:1px solid rgba(255,255,255,0.08);
            backdrop-filter:blur(4px);
        ">
            <div style="font-size:0.82rem; opacity:0.68;">원본 확률</div>
            <div style="font-size:1.7rem; font-weight:650; margin-top:4px;">{raw_prob:.2%}</div>
        </div>
    </div>
    """
    st.markdown(metric_html, unsafe_allow_html=True)

    if event_meta:
        st.write("### 현재 단계 요약")
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("단계", f"{event_meta.get('stage_index', 0) + 1}/{event_meta.get('total_stages', '?')}")
        col_b.metric("예측", event_meta.get("pred_label"), delta=event_meta.get("level"))
        col_c.metric("신뢰도", f"{event_meta.get('confidence', 0.0):.3f}")

        st.caption(
            f"샘플 #{event_meta.get('sample_index')} · 실제 라벨: {event_meta.get('true_label')}"
        )

    if not is_critical:
        st.subheader(feedback.get("title", "AI 안내"))
        st.markdown(feedback.get("description", ""), unsafe_allow_html=False)

    def render_action_items(action_data):
        if isinstance(action_data, list):
            st.write("### 운전자 행동 지침")
            for item in action_data:
                text = item.get("text") if isinstance(item, dict) else str(item)
                step = item.get("step") if isinstance(item, dict) else None
                step_text = f"Step {step}" if step is not None else "지침"
                st.markdown(f"- ✅ **{step_text}**: {text}")
        elif isinstance(action_data, str):
            st.write("### 운전자 행동 지침")
            st.info(action_data)
        else:
            st.write("### 운전자 행동 지침")
            st.info("필요 시 속도를 줄이고 차량 상태를 주시하세요.")

    with st.container():
        render_action_items(feedback.get("action_user"))

        st.write("### 서비스/정비 메모")
        st.warning(feedback.get("action_service", "추가 정비 정보가 제공되지 않았습니다."), icon="🔧")

    tts_cache = st.session_state.setdefault("tts_cache", {})
    tts_message = feedback.get("tts_message", "")
    tts_key = f"{level_upper}:{tts_message}"
    if tts_key not in tts_cache:
        audio_bytes = synthesize_tts_bytes(tts_message)
        if audio_bytes:
            tts_cache[tts_key] = audio_bytes
    audio_bytes = tts_cache.get(tts_key)
    with st.expander("음성 안내 (TTS)"):
        if audio_bytes:
            st.audio(audio_bytes, format="audio/mp3")
        else:
            msg = TTS_LAST_ERROR or "TTS 오디오가 준비되지 않았습니다. 텍스트 안내를 참고하세요."
            st.info(msg)
            st.caption("필요 시 `pip install gTTS` 명령으로 음성 합성 모듈을 설치하세요.")
        if st.button("🔊 음성 안내 다시 듣기", key=f"replay_{tts_key}"):
            st.toast("음성 안내를 다시 재생하세요." if audio_bytes else "TTS 오디오가 준비되지 않았습니다.")

    if is_critical and st.button("📞 긴급 지원 요청", type="primary"):
        st.toast("긴급 지원 요청이 기록되었습니다. 실제 환경에서는 호출 서비스가 실행됩니다.", icon="☎️")

    with st.expander("상세 로그 / LLM 요청 확인"):
        st.code(json.dumps(payload_preview, ensure_ascii=False, indent=2) if isinstance(payload_preview, dict) else payload_preview, language="json")
        st.json(feedback)


def build_scenario_events(levels, pred_labels, y_true, label_names, confidence, definition):
    events = []
    for step in definition:
        idx = int(step.get("sample_index", -1))
        if idx < 0 or idx >= len(levels):
            continue
        events.append(
            {
                "index": idx,
                "duration": float(step.get("duration", 5)),
                "level": levels[idx],
                "pred_label": pred_labels[idx],
                "true_label": str(label_names[int(y_true[idx])]),
                "confidence": float(confidence[idx]),
            }
        )
    return events


def prepare_driver_context(
    checkpoint_path: str,
    sample_index: int,
    temperature_value: float,
    saliency_series,
    client: GPTFeedbackClient,
    prev_level: Optional[str],
    prev_prob: Optional[float],
    dataset_context: Dict,
):
    cam = compute_gradcam_from_context(dataset_context, sample_index)
    peak_idx = find_peak_index(cam["cam"])
    top_channels = list(saliency_series.index[:3])
    sensors_summary = summarize_channels(cam["channels"], cam["input"], top_channels)
    friendly_summary = build_friendly_sensor_summary(sensors_summary)

    calibrated = compute_calibrated_probs(cam["logits"], temperature_value)
    raw_probs = cam["probs"]
    pred_idx = int(np.argmax(calibrated))
    pred_label = str(cam["label_names"][pred_idx])
    prob = float(calibrated[pred_idx])

    if prob >= 0.9:
        smoothed_prob = prob
    else:
        smoothed_prob = smooth_probability(prev_prob, prob)
    level_estimate = classify_level(pred_label, smoothed_prob)
    fault_info = friendly_fault_info(pred_label)

    if level_estimate == "CRITICAL":
        feedback = build_rule_feedback(pred_label, sensors_summary, peak_idx)
        payload = {
            "rule": "critical",
            "fault_label": pred_label,
            "sensors_summary": sensors_summary,
        }
        final_level = "CRITICAL"
    elif level_estimate == "NORMAL":
        feedback = build_normal_feedback(sensors_summary)
        payload = {"rule": "normal", "fault_label": pred_label}
        final_level = "NORMAL"
    else:
        payload = build_fault_prompt(
            fault_id=pred_label,
            probability=smoothed_prob,
            fault_name=fault_info["name"],
            sensors_summary=friendly_summary,
            xai_reason=(
                f"Grad-CAM이 가장 크게 반응한 시점은 약 {min(peak_idx / SAMPLE_RATE_HZ, WINDOW_DURATION_SEC):.1f}초이며, "
                f"주요 센서는 {summarize_sensor_highlights(sensors_summary)} 입니다."
            ),
            calibration={"calibrated_probability": smoothed_prob, "temperature": float(temperature_value)},
            recommended_action="속도를 줄이고 차량 상태를 모니터링하세요.",
        )
        feedback = client.generate(payload)
        # LLM을 못 쓰면 확률만 보는 공용 문구 대신 고장 종류에 맞는 문구를 씀
        if str(feedback.get("source")).startswith(("gpt_raw", "fallback")) or not feedback.get("description"):
            feedback = build_model_fallback_feedback(
                level_estimate=level_estimate,
                fault_label=pred_label,
                fault_info=fault_info,
                sensors_summary=sensors_summary,
                friendly_summary=friendly_summary,
                smoothed_prob=smoothed_prob,
            )
        final_level = clamp_level(feedback.get("level", level_estimate), level_estimate)
        final_level = apply_hysteresis(prev_level, final_level, smoothed_prob)
        feedback["level"] = final_level
        if final_level == "CRITICAL":
            feedback = build_rule_feedback(pred_label, sensors_summary, peak_idx)
            payload = {"rule": "critical_override", "fault_label": pred_label}

    return {
        "cam": cam,
        "feedback": feedback,
        "payload": payload,
        "level": final_level,
        "calibrated_probs": calibrated,
        "raw_probs": raw_probs,
        "pred_idx": pred_idx,
        "peak_idx": peak_idx,
        "top_channels": top_channels,
        "smoothed_prob": smoothed_prob,
    }


def main():
    st.set_page_config(page_title="EV Fault GPT · PoC", layout="wide")
    st.title("EV Fault GPT · PMSM 10 Hz Pipeline PoC")

    checkpoints = list((ROOT / "experiments" / "results").glob("cnn_*[0-9].pt"))
    checkpoints.sort()
    if not checkpoints:
        st.error("체크포인트를 찾을 수 없습니다. 먼저 학습을 실행하세요.")
        st.stop()

    ckpt_path = st.selectbox("체크포인트 선택", checkpoints, format_func=lambda p: p.name)
    checkpoint_str = ckpt_path.as_posix()
    st.caption(f"선택된 모델: `{checkpoint_str}`")

    client = GPTFeedbackClient()

    analysis_cache = st.session_state.setdefault("analysis_cache", {})
    if analysis_cache.get("checkpoint") != checkpoint_str:
        with st.spinner("모델 분석 아티팩트 로딩 중..."):
            analysis_cache["checkpoint"] = checkpoint_str
            analysis_cache["artifacts"] = load_analysis_artifacts(checkpoint_str)
    analysis, temp_result, test_temp, saliency = analysis_cache["artifacts"]

    dataset_cache = st.session_state.setdefault("dataset_cache", {})
    if dataset_cache.get("checkpoint") != checkpoint_str:
        with st.spinner("데이터셋 컨텍스트 초기화 중..."):
            dataset_cache["checkpoint"] = checkpoint_str
            dataset_cache["context"] = prepare_dataset_context(checkpoint_str)
    dataset_ctx = dataset_cache["context"]

    logits = dataset_ctx["logits"]
    label_names = dataset_ctx["label_names"]
    y_true = dataset_ctx["y_true"]

    calibrated_tensor = torch.softmax(torch.from_numpy(logits) / temp_result.temperature, dim=1)
    calibrated_dataset = calibrated_tensor.numpy()
    levels, _, pred_labels = compute_level_assignments(label_names, calibrated_dataset)
    confidence = calibrated_tensor.max(dim=1).values.numpy()

    saliency_series = pd.Series(saliency["channel_importance"], index=saliency["channels"]).sort_values(ascending=False)

    if "sim_state" not in st.session_state:
        st.session_state["sim_state"] = {
            "running": False,
            "scenario": None,
            "events": [],
            "event_idx": 0,
            "event_start": None,
            "current_sample": 0,
            "prev_level": None,
            "prev_prob": None,
            "log_state": None,
        }
    if "manual_sample" not in st.session_state:
        st.session_state["manual_sample"] = 0

    sim_state = st.session_state["sim_state"]

    st.sidebar.title("🚦 운행 시나리오 시뮬레이터")
    scenario_name = st.sidebar.selectbox("시나리오 선택", list(SCENARIO_LIBRARY.keys()))
    if sim_state.get("running") and sim_state.get("log_state"):
        st.sidebar.caption(f"로그 기록 중: {Path(sim_state['log_state']['path']).name}")

    if st.sidebar.button("시뮬레이션 시작", key="sim_start"):
        definition = SCENARIO_LIBRARY[scenario_name]
        events = build_scenario_events(levels, pred_labels, y_true, label_names, confidence, definition)
        if events:
            sim_state.update(
                {
                    "running": True,
                    "scenario": scenario_name,
                    "events": events,
                    "event_idx": 0,
                    "event_start": time.time(),
                    "current_sample": events[0]["index"],
                    "prev_level": None,
                    "prev_prob": None,
                    "log_state": start_simulation_log(scenario_name),
                }
            )
        else:
            st.sidebar.warning("시나리오를 구성할 샘플을 찾지 못했습니다.")

    if st.sidebar.button("정지/초기화", key="sim_stop"):
        finalize_simulation_log(sim_state.get("log_state"))
        sim_state.update(
            {
                "running": False,
                "scenario": None,
                "events": [],
                "event_idx": 0,
                "event_start": None,
                "current_sample": 0,
                "prev_level": None,
                "prev_prob": None,
                "log_state": None,
            }
        )
        request_rerun()

    current_sample_index = sim_state.get("current_sample", 0)
    scenario_caption = None
    time_remaining = None
    progress_value = None
    current_event = None
    current_event_idx = None

    if sim_state.get("running"):
        events = sim_state.get("events", [])
        event_idx = sim_state.get("event_idx", 0)
        if event_idx >= len(events):
            finalize_simulation_log(sim_state.get("log_state"))
            sim_state.update({"running": False, "scenario": None, "event_start": None, "log_state": None})
        else:
            if sim_state.get("event_start") is None:
                sim_state["event_start"] = time.time()
            event = events[event_idx]
            elapsed = time.time() - sim_state["event_start"]
            duration = float(event["duration"])
            if elapsed >= duration:
                sim_state["event_idx"] += 1
                if sim_state["event_idx"] >= len(events):
                    finalize_simulation_log(sim_state.get("log_state"))
                    sim_state.update({"running": False, "scenario": None, "event_start": None, "log_state": None})
                else:
                    sim_state["event_start"] = time.time()
                    sim_state["current_sample"] = events[sim_state["event_idx"]]["index"]
                    if sim_state.get("log_state"):
                        sim_state["log_state"].pop("last_key", None)
            else:
                current_sample_index = event["index"]
                sim_state["current_sample"] = current_sample_index
                time_remaining = max(duration - elapsed, 0.0)
                scenario_caption = (
                    f"{sim_state['scenario']} · 단계 {event_idx + 1}/{len(events)} "
                    f"(예측:{event['pred_label']}, GT:{event['true_label']})"
                )
                progress_value = min(
                    (event_idx + (elapsed / max(duration, 1e-6))) / max(len(events), 1),
                    1.0,
                )
                current_event = event
                current_event_idx = event_idx
    else:
        if sim_state.get("last_event_meta"):
            current_sample_index = sim_state["last_event_meta"].get(
                "sample_index", st.session_state.get("manual_sample", 0)
            )
        else:
            current_sample_index = st.session_state.get("manual_sample", 0)

    tab_driver, tab_researcher = st.tabs(["🚘 운전자 뷰", "🧪 연구자 뷰"])

    driver_cache: Dict = st.session_state.setdefault("driver_cache", {})
    cache_key = (checkpoint_str, current_sample_index)
    prev_level = sim_state.get("prev_level")
    prev_prob = sim_state.get("prev_prob")
    if cache_key in driver_cache:
        driver_context = driver_cache[cache_key]
    else:
        driver_context = prepare_driver_context(
            checkpoint_str,
            current_sample_index,
            float(temp_result.temperature),
            saliency_series,
            client,
            prev_level,
            prev_prob,
            dataset_ctx,
        )
        driver_cache[cache_key] = driver_context

    sim_state["prev_level"] = driver_context["level"]
    sim_state["prev_prob"] = driver_context["smoothed_prob"]
    if current_event is not None:
        sim_state["last_event_meta"] = {
            "stage_index": current_event_idx or 0,
            "total_stages": len(sim_state.get("events", [])),
            "pred_label": current_event.get("pred_label"),
            "true_label": current_event.get("true_label"),
            "confidence": current_event.get("confidence", 0.0),
            "sample_index": current_event.get("index"),
            "level": current_event.get("level"),
        }
    elif "last_event_meta" not in sim_state and sim_state.get("events"):
        last = sim_state["events"][-1]
        sim_state["last_event_meta"] = {
            "stage_index": len(sim_state["events"]) - 1,
            "total_stages": len(sim_state["events"]),
            "pred_label": last.get("pred_label"),
            "true_label": last.get("true_label"),
            "confidence": last.get("confidence", 0.0),
            "sample_index": last.get("index"),
            "level": last.get("level"),
        }

    if sim_state.get("running") and current_event is not None:
        append_log_entry(sim_state.get("log_state"), current_event_idx or 0, current_event, driver_context)

    with tab_driver:
        if sim_state.get("running") and progress_value is not None:
            st.progress(progress_value, text="시나리오 진행 중")
        else:
            events_for_progress = sim_state.get("events", [])
            if events_for_progress and sim_state.get("last_event_meta"):
                final_idx = sim_state["last_event_meta"].get("stage_index", len(events_for_progress) - 1)
                completion = (final_idx + 1) / len(events_for_progress)
                st.progress(completion, text="시나리오 완료")
            elif not sim_state.get("running"):
                st.info("사이드바에서 시나리오를 선택해 실행하거나 연구자 뷰에서 샘플 인덱스를 조정할 수 있습니다.")

        events_for_display = sim_state.get("events", [])
        if sim_state.get("running"):
            current_idx_for_timeline = current_event_idx
        else:
            current_idx_for_timeline = None
            if sim_state.get("last_event_meta"):
                current_idx_for_timeline = sim_state["last_event_meta"].get("stage_index")
        render_scenario_timeline(events_for_display, current_idx_for_timeline)

        event_meta = None
        if current_event is not None:
            event_meta = {
                "stage_index": current_event_idx or 0,
                "total_stages": len(events_for_display),
                "pred_label": current_event.get("pred_label"),
                "true_label": current_event.get("true_label"),
                "confidence": current_event.get("confidence", 0.0),
                "sample_index": current_event.get("index"),
                "level": current_event.get("level"),
            }
        elif sim_state.get("last_event_meta"):
            event_meta = sim_state["last_event_meta"]

        render_driver_view(
            feedback=driver_context["feedback"],
            level=driver_context["level"],
            calibrated_prob=float(driver_context["calibrated_probs"][driver_context["pred_idx"]]),
            raw_prob=float(driver_context["raw_probs"][driver_context["pred_idx"]]),
            payload_preview=driver_context["payload"],
            scenario_caption=scenario_caption,
            time_remaining=time_remaining,
            event_meta=event_meta,
        )

        if sim_state.get("running"):
            time.sleep(SIM_REFRESH_INTERVAL)
            request_rerun()


    with tab_researcher:
        if not sim_state.get("running"):
            manual_idx = st.slider(
                "수동 샘플 인덱스",
                0,
                len(y_true) - 1,
                st.session_state.get("manual_sample", 0),
                key="manual_slider",
            )
            if manual_idx != st.session_state.get("manual_sample"):
                st.session_state["manual_sample"] = manual_idx
                request_rerun()

        render_researcher_view(
            analysis=analysis,
            temp_result=temp_result,
            test_temp=test_temp,
            cam=driver_context["cam"],
            saliency_series=saliency_series,
            calibrated_probs=driver_context["calibrated_probs"],
            level=driver_context["level"],
            sample_index=current_sample_index,
            label_names=label_names,
            y_true=y_true,
            top_channels=driver_context.get("top_channels", []),
        )


if __name__ == "__main__":
    main()
