from __future__ import annotations

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

from typing import Dict, Iterable, List, Optional

from .analysis import find_peak_index
from .config import LEVEL_COLORS, SAMPLE_RATE_HZ, WINDOW_DURATION_SEC


def render_status_indicator(level: str) -> None:
    color, rgba = LEVEL_COLORS.get(level, LEVEL_COLORS["INFO"])
    level_label = level.upper()
    card_style = (
        f"margin:18px auto 28px; max-width:360px; border-radius:26px; padding:28px 22px;"
        f"background: linear-gradient(145deg, {rgba} 0%, {color} 92%);"
        f"box-shadow: 0 22px 52px {rgba}; text-align:center; color:#fdfdfd;"
    )
    title_style = "font-size:2.4rem; font-weight:700; letter-spacing:0.08em; margin:0;"
    subtitle_style = "margin-top:6px; font-size:0.95rem; opacity:0.82;"
    st.markdown(
        f"""
        <div style="{card_style}">
            <div style="{title_style}">{level_label}</div>
            <div style="{subtitle_style}">AI 진단 레벨</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_gradcam_overlay(cam: Dict, top_channels: Iterable[str], max_channels: int = 2) -> None:
    channels = cam["channels"]
    channel_to_index = {name: idx for idx, name in enumerate(channels)}
    heat = cam["cam"]
    x = np.arange(len(heat))

    choices = [name for name in top_channels if name in channel_to_index]
    if not choices:
        choices = [channels[0]]
    choices = choices[:max_channels]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    fig, ax1 = plt.subplots(figsize=(10, 4))
    for idx, channel in enumerate(choices):
        sig = cam["input"][channel_to_index[channel]]
        ax1.plot(
            x,
            sig,
            color=colors[idx % len(colors)],
            label=f"{channel} (z-score)",
            alpha=0.85,
        )
    ax1.set_xlabel("Time index")
    ax1.set_ylabel("Sensor signal")
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ax2.fill_between(x, 0, heat, color="crimson", alpha=0.3, label="Grad-CAM")
    ax2.set_ylabel("Grad-CAM")
    ax2.set_ylim(0, 1.05)

    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="upper right")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_probability_chart(label_names: Iterable[str], raw_probs: np.ndarray, calibrated_probs: np.ndarray):
    import pandas as pd

    df = pd.DataFrame(
        {
            "label": list(label_names),
            "Raw": raw_probs,
            "Calibrated": calibrated_probs,
        }
    ).set_index("label")
    st.bar_chart(df, use_container_width=True)


def render_scenario_timeline(events: List[Dict], current_idx: Optional[int], container=None) -> None:
    target = container if container is not None else st
    if not events:
        target.info("시나리오 단계가 없습니다. 사이드바에서 시나리오를 선택하세요.")
        return

    import pandas as pd

    table_rows = []
    for idx, event in enumerate(events):
        table_rows.append(
            {
                "단계": idx + 1,
                "샘플": event.get("index"),
                "레벨": event.get("level"),
                "예측": event.get("pred_label"),
                "실제": event.get("true_label"),
                "신뢰도": round(float(event.get("confidence", 0.0)), 3),
                "현재": "⬅" if current_idx is not None and idx == current_idx else "",
            }
        )

    target.dataframe(
        pd.DataFrame(table_rows),
        hide_index=True,
        use_container_width=True,
    )


def render_researcher_view(
    analysis: Dict,
    temp_result,
    test_temp,
    cam: Dict,
    saliency_series,
    calibrated_probs: np.ndarray,
    level: str,
    sample_index: int,
    label_names: Iterable[str],
    y_true: np.ndarray,
    top_channels: List[str],
) -> None:
    import pandas as pd

    st.subheader("테스트 성능 요약")
    cm = analysis["confusion_matrix"]
    cm_df = pd.DataFrame(cm, index=analysis["label_names"], columns=analysis["label_names"])
    test_acc = cm.trace() / cm.sum()

    metrics_df = pd.DataFrame(
        {
            "accuracy": [test_acc],
            "macro_f1": [analysis["report"]["macro avg"]["f1-score"]],
            "precision_macro": [analysis["report"]["macro avg"]["precision"]],
            "recall_macro": [analysis["report"]["macro avg"]["recall"]],
        }
    )
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    st.write("혼동행렬")
    st.dataframe(cm_df, use_container_width=True)

    true_label = str(label_names[int(y_true[sample_index])])
    pred_label = str(cam["label_names"][int(cam["prediction"])])
    st.caption(
        f"샘플 #{sample_index} · GT: {true_label} · Pred: {pred_label} · Level: {level}"
    )

    st.write("Temperature Scaling (Val/Test)")
    val_msg = (
        f"NLL {temp_result.nll_before:.3f} → {temp_result.nll_after:.3f} | "
        f"ECE {temp_result.ece_before:.3f} → {temp_result.ece_after:.3f}"
    )
    test_msg = (
        f"NLL {test_temp.nll_before:.3f} → {test_temp.nll_after:.3f} | "
        f"ECE {test_temp.ece_before:.3f} → {test_temp.ece_after:.3f}"
    )
    st.caption(f"Val: {val_msg}")
    st.caption(f"Test: {test_msg}")

    st.write("확률 분포 (Temperature Scaling 적용 전/후)")
    render_probability_chart(analysis["label_names"], cam["probs"], calibrated_probs)

    st.write("채널 중요도 (평균 Saliency)")
    st.bar_chart(saliency_series)

    channels_for_plot = top_channels or [saliency_series.index[0]]
    st.write("Grad-CAM × 센서 오버레이")
    render_gradcam_overlay(cam, channels_for_plot)

    peak_idx = find_peak_index(cam["cam"])
    st.info(
        f"현재 레벨: {level}. Grad-CAM 최고 응답 시점은 약 {min(peak_idx / SAMPLE_RATE_HZ, WINDOW_DURATION_SEC):.1f}초입니다."
    )
