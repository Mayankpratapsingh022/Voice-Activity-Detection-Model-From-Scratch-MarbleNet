from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = Path("/workspace/vad-data")
DEFAULT_RUNS_DIR = Path("/workspace/vad-runs")
DEFAULT_ARTIFACT_DIR = Path("/workspace/vad-artifacts")
DEFAULT_CONFIG = PROJECT_ROOT / "configs/train_runpod.yaml"
DEFAULT_EVAL_CONFIG = PROJECT_ROOT / "configs/eval.yaml"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--action", choices=["pipeline", "download-data", "check-data", "train", "eval-export"], default="pipeline")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--eval-config", default=str(DEFAULT_EVAL_CONFIG))
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    parser.add_argument("--artifact-dir", default=str(DEFAULT_ARTIFACT_DIR))
    parser.add_argument("--profile", choices=["starter", "full"], default="starter")
    parser.add_argument("--resume", default="")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("PYTHONPATH", str(PROJECT_ROOT / "src"))
    os.environ.setdefault("WANDB_DIR", str(Path(args.runs_dir) / "wandb"))
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    sys.path.insert(0, str(PROJECT_ROOT))

    if args.action == "download-data":
        print(json.dumps(download_data(args), indent=2, sort_keys=True))
        return
    if args.action == "check-data":
        print(json.dumps(check_data(args), indent=2, sort_keys=True))
        return
    if args.action == "train":
        print(json.dumps(train_local(args), indent=2, sort_keys=True))
        return
    if args.action == "eval-export":
        print(json.dumps(evaluate_and_export(args), indent=2, sort_keys=True))
        return
    run_pipeline(args)


def run_pipeline(args: argparse.Namespace) -> None:
    print("Step 1/5: downloading/preparing datasets...")
    print(json.dumps(download_data(args), indent=2, sort_keys=True))

    print("Step 2/5: checking manifests and sample audio paths...")
    data_report = check_data(args)
    _assert_data_ready(data_report)
    print(json.dumps(data_report, indent=2, sort_keys=True))

    if args.dry_run:
        print(json.dumps({"status": "dry_run_complete", "training_started": False}, indent=2, sort_keys=True))
        return

    print("Step 3/5: training...")
    train_result = train_local(args)
    print(json.dumps(train_result, indent=2, sort_keys=True))

    print("Step 4/5: evaluating best checkpoint and exporting ONNX...")
    eval_result = evaluate_and_export(args, checkpoint=train_result["best_checkpoint"])
    print(json.dumps(eval_result, indent=2, sort_keys=True))

    print("Step 5/5: collecting artifacts...")
    artifact_result = collect_artifacts(args, eval_result["run_dir"])
    print(json.dumps(artifact_result, indent=2, sort_keys=True))


def download_data(args: argparse.Namespace) -> dict[str, Any]:
    from scripts.bootstrap_openslr_vad_data import bootstrap_openslr_vad_data

    data_dir = Path(args.data_dir)
    report = bootstrap_openslr_vad_data(data_dir, profile=args.profile, skip_download=args.skip_download)
    return {"profile": args.profile, "data_dir": str(data_dir), "manifests": report}


def check_data(args: argparse.Namespace) -> dict[str, Any]:
    config = _load_runpod_config(args)
    manifests = config.get("manifests", {})
    report: dict[str, Any] = {"config": str(Path(args.config).resolve()), "manifests": {}}
    for split, paths in manifests.items():
        report["manifests"][split] = []
        for path_value in paths:
            path = Path(path_value)
            row: dict[str, Any] = {
                "path": str(path),
                "exists": path.exists(),
                "lines": 0,
                "checked_audio": 0,
                "missing_audio": [],
            }
            if path.exists() and path.is_file():
                with path.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        stripped = line.strip()
                        if not stripped:
                            continue
                        row["lines"] += 1
                        if row["checked_audio"] < 10:
                            audio = Path(json.loads(stripped)["audio"])
                            row["checked_audio"] += 1
                            if not audio.exists():
                                row["missing_audio"].append(str(audio))
            report["manifests"][split].append(row)
    return report


def train_local(args: argparse.Namespace) -> dict[str, Any]:
    _print_gpu_info()
    from tiny_vad.train import train

    config = _load_runpod_config(args)
    resume = args.resume or None
    train(config, resume=resume)
    run_dir = Path(config["output_dir"]) / config.get("run_name", "vad_lite")
    return {
        "run_dir": str(run_dir),
        "best_checkpoint": str(run_dir / "checkpoints/best.pt"),
        "last_checkpoint": str(run_dir / "checkpoints/last.pt"),
        "metrics": str(run_dir / "metrics.jsonl"),
        "config": str(run_dir / "config.resolved.yaml"),
    }


def evaluate_and_export(args: argparse.Namespace, checkpoint: str | None = None) -> dict[str, Any]:
    from tiny_vad.evaluate import evaluate
    from tiny_vad.export import export_onnx
    from tiny_vad.utils import load_yaml

    train_config = _load_runpod_config(args)
    eval_config = load_yaml(args.eval_config)
    eval_config["sample_rate"] = train_config.get("sample_rate", eval_config.get("sample_rate", 16000))
    eval_config["frame_ms"] = train_config.get("frame_ms", eval_config.get("frame_ms", 25))
    eval_config["hop_ms"] = train_config.get("hop_ms", eval_config.get("hop_ms", 10))
    eval_config["features"] = train_config.get("features", eval_config.get("features", {}))
    eval_config["postprocess"] = train_config.get("postprocess", eval_config.get("postprocess", {}))

    run_dir = Path(train_config["output_dir"]) / train_config.get("run_name", "vad_lite")
    checkpoint_path = Path(checkpoint) if checkpoint else run_dir / "checkpoints/best.pt"
    manifest = Path(train_config["manifests"]["validation"][0])
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    eval_result = evaluate(eval_config, checkpoint_path, manifest)
    eval_output = eval_dir / "product_gold_dev.json"
    eval_output.write_text(json.dumps(eval_result, indent=2, sort_keys=True), encoding="utf-8")

    onnx_output = run_dir / "model.onnx"
    export_onnx(str(checkpoint_path), str(onnx_output), frames=200)
    _log_eval_to_wandb(train_config, run_dir, checkpoint_path, onnx_output, eval_result)
    return {
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint_path),
        "eval_json": str(eval_output),
        "onnx": str(onnx_output),
        "frame_f1": eval_result.get("frame", {}).get("f1"),
        "roc_auc": eval_result.get("roc_auc"),
        "pr_auc": eval_result.get("pr_auc"),
        "product": eval_result.get("product", {}),
    }


def collect_artifacts(args: argparse.Namespace, run_dir_value: str) -> dict[str, Any]:
    run_dir = Path(run_dir_value)
    output_dir = Path(args.artifact_dir) / run_dir.name
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {
        run_dir / "checkpoints/best.pt": output_dir / "best.pt",
        run_dir / "checkpoints/best.json": output_dir / "best.json",
        run_dir / "checkpoints/last.pt": output_dir / "last.pt",
        run_dir / "model.onnx": output_dir / "model.onnx",
        run_dir / "eval/product_gold_dev.json": output_dir / "product_gold_dev_eval.json",
        run_dir / "metrics.jsonl": output_dir / "metrics.jsonl",
        run_dir / "config.resolved.yaml": output_dir / "config.resolved.yaml",
    }
    copied = []
    missing = []
    for source, target in files.items():
        if source.exists():
            shutil.copy2(source, target)
            copied.append(str(target))
        else:
            missing.append(str(source))
    return {"artifact_dir": str(output_dir), "copied": copied, "missing": missing}


def _load_runpod_config(args: argparse.Namespace) -> dict[str, Any]:
    from tiny_vad.utils import load_yaml

    config = load_yaml(args.config)
    config["output_dir"] = str(Path(args.runs_dir))
    data_dir = Path(args.data_dir)
    manifests = config.get("manifests", {})
    for key, paths in manifests.items():
        manifests[key] = [_rewrite_data_path(path, data_dir) for path in paths]
    return config


def _rewrite_data_path(path_value: str, data_dir: Path) -> str:
    path = Path(path_value)
    parts = path.parts
    if "/workspace/vad-data" in str(path) or str(path).startswith("/data/"):
        return str(data_dir / "manifests" / path.name) if path.name.endswith(".jsonl") else str(path)
    if parts and parts[0] == "data":
        return str(data_dir.joinpath(*parts[1:]))
    return str(path)


def _assert_data_ready(report: dict[str, Any]) -> None:
    required_groups = {"speech", "noise", "music", "validation"}
    manifests = report.get("manifests", {})
    missing = []
    empty = []
    for group in required_groups:
        rows = manifests.get(group, [])
        if not rows:
            missing.append(group)
            continue
        group_has_data = False
        for row in rows:
            if not row.get("exists"):
                missing.append(f"{group}:{row.get('path')}")
            elif int(row.get("lines", 0)) > 0:
                group_has_data = True
            if row.get("missing_audio"):
                missing.extend(f"{group}:audio:{path}" for path in row["missing_audio"])
        if not group_has_data:
            empty.append(group)
    if missing or empty:
        raise RuntimeError(
            "Dataset check failed. "
            f"Missing manifests: {missing or 'none'}. "
            f"Empty required groups: {empty or 'none'}."
        )


def _print_gpu_info() -> None:
    print("Python:", sys.version)
    subprocess.run(["nvidia-smi"], check=False)
    try:
        import torch

        print("Torch:", torch.__version__)
        print("CUDA available:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("CUDA device:", torch.cuda.get_device_name(0))
    except Exception as exc:
        print("Torch/GPU inspection failed:", repr(exc))


def _log_eval_to_wandb(
    config: dict[str, Any],
    run_dir: Path,
    checkpoint_path: Path,
    onnx_path: Path,
    eval_result: dict[str, Any],
) -> None:
    wandb_config = config.get("logging", {}).get("wandb", {})
    if _wandb_disabled_by_env() or not bool(wandb_config.get("enabled", False)):
        return
    try:
        import wandb
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "W&B logging is enabled, but wandb is not installed. "
            "Install with `pip install -e '.[runpod]'`."
        ) from exc

    run_name = config.get("run_name", "vad-run")
    init_kwargs = {
        "project": wandb_config.get("project", "vad-from-scratch"),
        "name": wandb_config.get("name") or run_name,
        "id": _wandb_run_id(wandb_config, config),
        "config": {**config, "runpod_eval_checkpoint": str(checkpoint_path)},
        "dir": str(run_dir),
        "mode": os.environ.get("WANDB_MODE") or wandb_config.get("mode", "online"),
        "tags": wandb_config.get("tags", []),
        "resume": "allow",
    }
    if wandb_config.get("entity"):
        init_kwargs["entity"] = wandb_config["entity"]

    run = wandb.init(**init_kwargs)
    try:
        run.log(_flatten_eval_metrics(eval_result), step=_checkpoint_step(checkpoint_path))
        if bool(wandb_config.get("log_model_artifacts", False)):
            artifact = wandb.Artifact(f"{run_name}-model", type="model")
            for path in (
                checkpoint_path,
                onnx_path,
                run_dir / "config.resolved.yaml",
                run_dir / "eval/product_gold_dev.json",
            ):
                if path.exists():
                    artifact.add_file(str(path))
            run.log_artifact(artifact)
    finally:
        run.finish()


def _flatten_eval_metrics(eval_result: dict[str, Any]) -> dict[str, float | int]:
    values: dict[str, float | int] = {}
    for key, value in eval_result.get("frame", {}).items():
        if isinstance(value, (int, float)):
            values[f"eval/frame_{key}"] = value
    for key in ("roc_auc", "pr_auc", "eer"):
        value = eval_result.get(key)
        if isinstance(value, (int, float)):
            values[f"eval/{key}"] = value
    for key, value in eval_result.get("tpr_at_fpr", {}).items():
        if isinstance(value, (int, float)):
            values[f"eval/tpr_at_fpr_{key}"] = value
    for key, value in eval_result.get("product", {}).items():
        if isinstance(value, (int, float)):
            values[f"product/{key}"] = value
    for key, value in eval_result.get("score_distribution", {}).items():
        if isinstance(value, (int, float)):
            values[f"score/{key}"] = value
    return values


def _wandb_disabled_by_env() -> bool:
    return os.environ.get("TINY_VAD_DISABLE_WANDB", "").lower() in {"1", "true", "yes", "on"}


def _wandb_run_id(wandb_config: dict[str, Any], config: dict[str, Any]) -> str:
    return str(
        wandb_config.get("id")
        or os.environ.get("WANDB_RUN_ID")
        or config.get("run_name", "vad-run")
    )


def _checkpoint_step(checkpoint_path: Path) -> int:
    metadata_path = checkpoint_path.with_suffix(".json")
    if not metadata_path.exists():
        return 0
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0
    return int(metadata.get("step", 0))


if __name__ == "__main__":
    main()
