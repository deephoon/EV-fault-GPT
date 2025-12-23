from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

from .config import LOG_DIR


def slugify(text: str) -> str:
    slug = "".join(ch if ch.isalnum() else "_" for ch in text)
    return slug.strip("_") or "scenario"


def start_simulation_log(scenario_name: str) -> Dict[str, object]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{slugify(scenario_name)}_{timestamp}.json"
    return {
        "path": (LOG_DIR / filename).as_posix(),
        "meta": {
            "scenario": scenario_name,
            "started_at": datetime.now().isoformat(),
        },
        "entries": [],
        "last_key": None,
    }


def try_parse_json(payload: object) -> object:
    if isinstance(payload, str):
        try:
            return json.loads(payload)
        except Exception:
            return payload
    return payload


def append_log_entry(
    log_state: Optional[Dict[str, object]],
    event_idx: int,
    event: Dict,
    driver_context: Dict,
) -> None:
    if not log_state:
        return
    current_key = (event_idx, event.get("index"))
    if log_state.get("last_key") == current_key:
        return
    log_state["last_key"] = current_key
    entry = {
        "timestamp": datetime.now().isoformat(),
        "stage_index": event_idx,
        "duration_sec": event.get("duration"),
        "sample_index": event.get("index"),
        "pred_label": event.get("pred_label"),
        "true_label": event.get("true_label"),
        "level": driver_context.get("level"),
        "confidence": float(driver_context["calibrated_probs"][driver_context["pred_idx"]]),
        "feedback": driver_context.get("feedback"),
        "payload": try_parse_json(driver_context.get("payload")),
    }
    log_state.setdefault("entries", []).append(entry)


def finalize_simulation_log(log_state: Optional[Dict[str, object]]) -> None:
    if not log_state or not log_state.get("entries"):
        return
    meta = log_state.get("meta", {})
    meta["completed_at"] = datetime.now().isoformat()
    meta["events"] = log_state["entries"]
    path = Path(log_state["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    log_state["entries"] = []

