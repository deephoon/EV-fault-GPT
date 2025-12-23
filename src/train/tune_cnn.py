import argparse
import hashlib
import itertools
import json
from copy import deepcopy
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import yaml

from src.train.train_cnn import load_config, train_model_from_config
from src.utils.paths import ROOT


def load_sweep_config(path: Path) -> Tuple[Dict, Dict[str, List]]:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    base_config_path = Path(cfg["base_config"])
    base_config = load_config(base_config_path)
    params = cfg.get("parameters", {})
    return base_config, params


def generate_combinations(param_grid: Dict[str, List]) -> Iterator[Dict[str, object]]:
    keys = list(param_grid.keys())
    values = [param_grid[k] for k in keys]
    for combo in itertools.product(*values):
        yield dict(zip(keys, combo))


def apply_overrides(config: Dict, overrides: Dict[str, object]) -> Dict:
    config = deepcopy(config)
    for key, value in overrides.items():
        parts = key.split(".")
        target = config
        for p in parts[:-1]:
            if p not in target:
                target[p] = {}
            target = target[p]
        target[parts[-1]] = value
    return config


def summarize_results(results: List[Dict], out_path: Path):
    summary = sorted(
        results,
        key=lambda x: x["val_metrics"]["f1_macro"],
        reverse=True,
    )
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved sweep summary to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Grid search over CNN hyperparameters")
    parser.add_argument(
        "--sweep",
        type=Path,
        default=Path("experiments/cnn_sweep.yaml"),
        help="Sweep configuration file",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of combinations",
    )
    args = parser.parse_args()

    base_config, param_grid = load_sweep_config(args.sweep)
    results_dir = ROOT / "experiments" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / "cnn_sweep_summary.json"
    existing: Dict[str, Dict] = {}
    if summary_path.exists():
        with open(summary_path, "r") as f:
            loaded = json.load(f)
            for item in loaded:
                for key in ["model_path", "metrics_path"]:
                    path_str = item.get(key)
                    if path_str:
                        p = Path(path_str)
                        if p.is_absolute():
                            try:
                                item[key] = str(p.relative_to(ROOT))
                            except ValueError:
                                item[key] = str(p)
            existing = {item["run_name"]: item for item in loaded}

    results = []
    for idx, overrides in enumerate(generate_combinations(param_grid)):
        if args.limit is not None and idx >= args.limit:
            break
        run_config = apply_overrides(base_config, overrides)
        run_name_parts = []
        for k, v in overrides.items():
            if isinstance(v, list):
                v_repr = "-".join(str(item) for item in v)
            else:
                v_repr = str(v)
            run_name_parts.append(f"{k.replace('.', '_')}={v_repr}")
        run_descriptor = "_".join(run_name_parts)
        descriptor_bytes = json.dumps(overrides, sort_keys=True).encode()
        run_hash = hashlib.md5(descriptor_bytes).hexdigest()[:8]
        run_name = f"cnn_{idx:03d}_{run_hash}"
        metrics_path = results_dir / f"{run_name}_metrics.json"
        if metrics_path.exists():
            print(f"Skipping {run_name} (cached).")
            if run_name not in existing:
                with open(metrics_path, "r") as f:
                    cached = json.load(f)
                history = cached["history"]
                best_record = max(history, key=lambda h: h["val"]["f1_macro"])
                entry = {
                    "run_name": run_name,
                    "description": run_descriptor,
                    "overrides": overrides,
                    "val_metrics": best_record["val"],
                    "best_val_f1": cached["best_val_f1"],
                    "best_epoch": cached["best_epoch"],
                    "test_metrics": cached["test_metrics"],
                    "model_path": str((results_dir / f"{run_name}.pt").relative_to(ROOT)),
                    "metrics_path": str(metrics_path.relative_to(ROOT)),
                }
                existing[run_name] = entry
            continue

        print("\n===== Running", run_name, "=====")
        run_result = train_model_from_config(run_config, run_name=run_name, save_artifacts=True)
        history = run_result["history"]
        best_epoch = run_result["best_epoch"]
        best_record = max(history, key=lambda h: h["val"]["f1_macro"])
        result_entry = {
            "run_name": run_name,
            "description": run_descriptor,
            "overrides": overrides,
            "val_metrics": best_record["val"],
            "best_val_f1": run_result["best_val_f1"],
            "best_epoch": best_epoch,
            "test_metrics": run_result["test_metrics"],
            "model_path": run_result["model_path"],
            "metrics_path": run_result["metrics_path"],
        }
        existing[run_name] = result_entry
        results.append(result_entry)

    if existing:
        summary = sorted(existing.values(), key=lambda x: x["best_val_f1"], reverse=True)
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved sweep summary to {summary_path}")
    else:
        print("No runs executed; sweep summary not created.")


if __name__ == "__main__":
    main()
