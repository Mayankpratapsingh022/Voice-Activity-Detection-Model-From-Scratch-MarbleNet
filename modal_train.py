from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import modal


APP_NAME = "tiny-vad-training"
PROJECT_ROOT = Path("/root/project")
DEFAULT_CONFIG = PROJECT_ROOT / "configs/train_modal.yaml"
DATA_DIR = Path("/data")
RUNS_DIR = Path("/runs")

data_volume = modal.Volume.from_name("tiny-vad-data", create_if_missing=True)
runs_volume = modal.Volume.from_name("tiny-vad-runs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1")
    .uv_pip_install(
        "numpy>=1.24",
        "onnx>=1.16",
        "pyyaml>=6.0",
        "tqdm>=4.66",
        "torch==2.8.0",
        "torchaudio==2.8.0",
    )
    .env(
        {
            "PYTHONPATH": str(PROJECT_ROOT / "src"),
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONWARNINGS": "ignore:.*torchaudio.*:UserWarning,ignore:.*TorchAudio.*:UserWarning,ignore:.*torio.*:UserWarning",
        }
    )
    .add_local_dir("src", str(PROJECT_ROOT / "src"))
    .add_local_dir("configs", str(PROJECT_ROOT / "configs"))
    .add_local_dir("scripts", str(PROJECT_ROOT / "scripts"))
)

app = modal.App(APP_NAME)


@app.function(
    image=image,
    volumes={str(DATA_DIR): data_volume, str(RUNS_DIR): runs_volume},
    timeout=30 * 60,
    cpu=4,
    memory=8192,
)
def check_data(config_path: str = str(DEFAULT_CONFIG)) -> dict[str, Any]:
    config = _load_modal_config(config_path)
    manifests = config.get("manifests", {})
    report: dict[str, Any] = {"config": str(_resolve_project_path(config_path)), "manifests": {}}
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


@app.function(
    image=image,
    gpu="A100",
    volumes={str(DATA_DIR): data_volume, str(RUNS_DIR): runs_volume},
    timeout=24 * 60 * 60,
    cpu=16,
    memory=65536,
)
def train_remote(
    config_path: str = str(DEFAULT_CONFIG),
    resume: str | None = None,
) -> dict[str, Any]:
    os.chdir(PROJECT_ROOT)
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    _print_gpu_info()

    from tiny_vad.train import train

    config = _load_modal_config(config_path)
    resolved_resume = _rewrite_path_for_modal(resume) if resume else None
    try:
        train(
            config,
            resume=str(resolved_resume) if resolved_resume else None,
            checkpoint_callback=lambda path: runs_volume.commit(),
        )
    finally:
        runs_volume.commit()

    run_dir = RUNS_DIR / config.get("run_name", "vad_lite")
    return {
        "run_dir": str(run_dir),
        "best_checkpoint": str(run_dir / "checkpoints/best.pt"),
        "last_checkpoint": str(run_dir / "checkpoints/last.pt"),
        "metrics": str(run_dir / "metrics.jsonl"),
        "config": str(run_dir / "config.resolved.yaml"),
    }


@app.function(
    image=image,
    volumes={str(DATA_DIR): data_volume, str(RUNS_DIR): runs_volume},
    timeout=4 * 60 * 60,
    cpu=8,
    memory=32768,
)
def evaluate_and_export_remote(
    config_path: str = str(DEFAULT_CONFIG),
    eval_config_path: str = str(PROJECT_ROOT / "configs/eval.yaml"),
    checkpoint: str | None = None,
    manifest: str = str(DATA_DIR / "manifests/product_gold_dev.jsonl"),
) -> dict[str, Any]:
    os.chdir(PROJECT_ROOT)
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

    from tiny_vad.evaluate import evaluate
    from tiny_vad.export import export_onnx
    from tiny_vad.utils import load_yaml

    train_config = _load_modal_config(config_path)
    eval_config = load_yaml(_resolve_project_path(eval_config_path))
    eval_config["sample_rate"] = train_config.get("sample_rate", eval_config.get("sample_rate", 16000))
    eval_config["frame_ms"] = train_config.get("frame_ms", eval_config.get("frame_ms", 25))
    eval_config["hop_ms"] = train_config.get("hop_ms", eval_config.get("hop_ms", 10))
    eval_config["features"] = train_config.get("features", eval_config.get("features", {}))
    eval_config["postprocess"] = train_config.get("postprocess", eval_config.get("postprocess", {}))

    run_name = train_config.get("run_name", "vad_lite")
    run_dir = RUNS_DIR / run_name
    checkpoint_path = Path(checkpoint) if checkpoint else run_dir / "checkpoints/best.pt"
    manifest_path = Path(manifest)
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    eval_result = evaluate(eval_config, checkpoint_path, manifest_path)
    eval_output = eval_dir / "product_gold_dev.json"
    eval_output.write_text(json.dumps(eval_result, indent=2, sort_keys=True), encoding="utf-8")

    onnx_output = run_dir / "model.onnx"
    export_onnx(str(checkpoint_path), str(onnx_output), frames=200)
    runs_volume.commit()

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


@app.function(
    image=image,
    volumes={str(DATA_DIR): data_volume},
    timeout=12 * 60 * 60,
    cpu=8,
    memory=32768,
)
def download_data(profile: str = "starter", skip_download: bool = False) -> dict[str, Any]:
    os.chdir(PROJECT_ROOT)
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    sys.path.insert(0, str(PROJECT_ROOT))

    from scripts.bootstrap_openslr_vad_data import bootstrap_openslr_vad_data

    try:
        report = bootstrap_openslr_vad_data(DATA_DIR, profile=profile, skip_download=skip_download)
    finally:
        data_volume.commit()
    return {"profile": profile, "data_dir": str(DATA_DIR), "manifests": report}


@app.local_entrypoint()
def main(
    action: str = "train",
    config: str = str(DEFAULT_CONFIG),
    eval_config: str = str(PROJECT_ROOT / "configs/eval.yaml"),
    gpu: str = "A100",
    resume: str = "",
    profile: str = "starter",
    skip_download: bool = False,
    local_output: str = "artifacts",
    download_artifacts: bool = True,
    dry_run: bool = False,
) -> None:
    """Run Modal helpers.

    Actions:
      pipeline: download data, check manifests, train, eval/export, and download local artifacts.
      download-data: download OpenSLR datasets into the Modal data volume and build manifests.
      train: start/resume GPU training.
      eval-export: evaluate best checkpoint and export ONNX.
      check-data: verify Modal volume manifests before spending GPU time.
    """
    if action == "pipeline":
        print("Step 1/5: downloading/preparing datasets on Modal Volume...")
        download_report = download_data.remote(profile, skip_download)
        print(json.dumps(download_report, indent=2, sort_keys=True))

        print("Step 2/5: checking manifests...")
        data_report = check_data.remote(config)
        _assert_data_ready(data_report)
        print(json.dumps(data_report, indent=2, sort_keys=True))

        if dry_run:
            print(json.dumps({"status": "dry_run_complete", "gpu_training_started": False}, indent=2, sort_keys=True))
            return

        print("Step 3/5: training on Modal GPU...")
        _warn_if_unsupported_gpu_override(gpu)
        train_result = train_remote.remote(config, resume or None)
        print(json.dumps(train_result, indent=2, sort_keys=True))

        print("Step 4/5: evaluating best checkpoint and exporting ONNX...")
        eval_result = evaluate_and_export_remote.remote(config, eval_config, train_result["best_checkpoint"])
        print(json.dumps(eval_result, indent=2, sort_keys=True))

        if download_artifacts:
            print("Step 5/5: downloading key artifacts to local folder...")
            local_dir = _download_artifacts_to_local(eval_result["run_dir"], local_output)
            print(json.dumps({"local_artifacts": str(local_dir)}, indent=2, sort_keys=True))
        return
    if action == "download-data":
        print(json.dumps(download_data.remote(profile, skip_download), indent=2, sort_keys=True))
        return
    if action == "check-data":
        print(json.dumps(check_data.remote(config), indent=2, sort_keys=True))
        return
    if action == "eval-export":
        result = evaluate_and_export_remote.remote(config, eval_config)
        print(json.dumps(result, indent=2, sort_keys=True))
        if download_artifacts:
            local_dir = _download_artifacts_to_local(result["run_dir"], local_output)
            print(json.dumps({"local_artifacts": str(local_dir)}, indent=2, sort_keys=True))
        return
    if action != "train":
        raise ValueError("action must be 'pipeline', 'download-data', 'train', 'eval-export', or 'check-data'")
    _warn_if_unsupported_gpu_override(gpu)
    result = train_remote.remote(config, resume or None)
    print(json.dumps(result, indent=2, sort_keys=True))


def _load_modal_config(config_path: str) -> dict[str, Any]:
    from tiny_vad.utils import load_yaml

    config = load_yaml(_resolve_project_path(config_path))
    config["output_dir"] = str(_rewrite_path_for_modal(config.get("output_dir", RUNS_DIR)))
    manifests = config.get("manifests", {})
    for key, paths in manifests.items():
        manifests[key] = [str(_rewrite_path_for_modal(path)) for path in paths]
    return config


def _resolve_project_path(path_value: str | os.PathLike[str]) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def _rewrite_path_for_modal(path_value: str | os.PathLike[str]) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    parts = path.parts
    if parts and parts[0] == "data":
        return DATA_DIR.joinpath(*parts[1:])
    if parts and parts[0] == "runs":
        return RUNS_DIR.joinpath(*parts[1:])
    return PROJECT_ROOT / path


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


def _download_artifacts_to_local(remote_run_dir: str, local_output: str) -> Path:
    run_name = Path(remote_run_dir).name
    output_dir = Path(local_output) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    files = {
        f"/{run_name}/checkpoints/best.pt": output_dir / "best.pt",
        f"/{run_name}/checkpoints/best.json": output_dir / "best.json",
        f"/{run_name}/checkpoints/last.pt": output_dir / "last.pt",
        f"/{run_name}/model.onnx": output_dir / "model.onnx",
        f"/{run_name}/eval/product_gold_dev.json": output_dir / "product_gold_dev_eval.json",
        f"/{run_name}/metrics.jsonl": output_dir / "metrics.jsonl",
        f"/{run_name}/config.resolved.yaml": output_dir / "config.resolved.yaml",
    }
    for remote_path, local_path in files.items():
        local_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "modal",
                "volume",
                "get",
                "--force",
                "tiny-vad-runs",
                remote_path,
                str(local_path),
            ],
            check=True,
        )
    return output_dir


def _warn_if_unsupported_gpu_override(gpu: str) -> None:
    if gpu != "A100":
        print(
            json.dumps(
                {
                    "warning": "This Modal client path uses the statically configured train_remote GPU.",
                    "configured_gpu": "A100",
                    "requested_gpu": gpu,
                },
                indent=2,
                sort_keys=True,
            )
        )
