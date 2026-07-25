#!/usr/bin/env python3
from __future__ import annotations

import argparse
import getpass
import json
import os
import shutil
from pathlib import Path
from typing import Any


DEFAULT_RUN_NAME = "vad_marblenet_4x2x96_a100_10_20h"
DEFAULT_RUNS_DIR = Path("/workspace/vad-runs")
DEFAULT_ARTIFACT_DIR = Path("/workspace/vad-artifacts")


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload a trained Tiny VAD run to Hugging Face Hub.")
    parser.add_argument("--repo-id", required=True, help="Hugging Face repo id, for example username/vad-marblenet.")
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    parser.add_argument("--artifact-dir", default=str(DEFAULT_ARTIFACT_DIR))
    parser.add_argument("--private", action="store_true", help="Create the HF repo as private.")
    parser.add_argument("--allow-partial", action="store_true", help="Upload even if ONNX or eval output is missing.")
    parser.add_argument("--revision", default="main")
    parser.add_argument(
        "--commit-message",
        default="Upload trained VAD model artifacts",
        help="Commit message used for the HF upload.",
    )
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN") or getpass.getpass("Hugging Face token: ").strip()
    if not token:
        raise SystemExit("HF token is required. Create one at https://huggingface.co/settings/tokens")

    try:
        from huggingface_hub import HfApi, create_repo
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "huggingface_hub is not installed. Run: python3 -m pip install -U huggingface_hub"
        ) from exc

    run_dir = Path(args.runs_dir) / args.run_name
    upload_dir = Path(args.artifact_dir) / args.run_name
    stage_artifacts(run_dir, upload_dir, allow_partial=args.allow_partial)
    write_model_card(upload_dir, args.repo_id, args.run_name)

    print(f"Creating or reusing HF model repo: {args.repo_id}")
    create_repo(
        repo_id=args.repo_id,
        token=token,
        repo_type="model",
        private=args.private,
        exist_ok=True,
    )

    print(f"Uploading: {upload_dir}")
    api = HfApi(token=token)
    api.upload_folder(
        repo_id=args.repo_id,
        repo_type="model",
        folder_path=str(upload_dir),
        path_in_repo=".",
        revision=args.revision,
        commit_message=args.commit_message,
    )
    print(f"Uploaded model artifacts to: https://huggingface.co/{args.repo_id}")


def stage_artifacts(run_dir: Path, upload_dir: Path, *, allow_partial: bool) -> None:
    if not run_dir.exists():
        raise SystemExit(f"Run directory does not exist: {run_dir}")

    upload_dir.mkdir(parents=True, exist_ok=True)
    required = {
        run_dir / "checkpoints/best.pt": upload_dir / "best.pt",
        run_dir / "checkpoints/best.json": upload_dir / "best.json",
        run_dir / "checkpoints/last.pt": upload_dir / "last.pt",
        run_dir / "checkpoints/last.json": upload_dir / "last.json",
        run_dir / "metrics.jsonl": upload_dir / "metrics.jsonl",
        run_dir / "config.resolved.yaml": upload_dir / "config.resolved.yaml",
    }
    optional = {
        run_dir / "model.onnx": upload_dir / "model.onnx",
        run_dir / "eval/product_gold_dev.json": upload_dir / "product_gold_dev_eval.json",
    }

    missing_required = copy_files(required)
    missing_optional = copy_files(optional)
    if missing_required:
        raise SystemExit("Missing required artifacts:\n" + "\n".join(f"- {path}" for path in missing_required))
    if missing_optional and not allow_partial:
        raise SystemExit(
            "Missing export/eval artifacts:\n"
            + "\n".join(f"- {path}" for path in missing_optional)
            + "\nRun eval/export first, or pass --allow-partial."
        )

    eval_path = upload_dir / "product_gold_dev_eval.json"
    if eval_path.exists():
        write_eval_summary(eval_path, upload_dir / "eval_summary.json")


def copy_files(files: dict[Path, Path]) -> list[Path]:
    missing = []
    for source, target in files.items():
        if not source.exists():
            missing.append(source)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    return missing


def write_eval_summary(eval_path: Path, output_path: Path) -> None:
    with eval_path.open("r", encoding="utf-8") as handle:
        result = json.load(handle)
    summary = {key: value for key, value in result.items() if key != "items"}
    output_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_model_card(upload_dir: Path, repo_id: str, run_name: str) -> None:
    eval_summary = read_json(upload_dir / "eval_summary.json")
    best_metadata = read_json(upload_dir / "best.json")
    frame = eval_summary.get("frame", {}) if isinstance(eval_summary, dict) else {}
    product = eval_summary.get("product", {}) if isinstance(eval_summary, dict) else {}

    lines = [
        "---",
        "tags:",
        "- audio",
        "- voice-activity-detection",
        "- vad",
        "- marblenet",
        "- onnx",
        "pipeline_tag: audio-classification",
        "---",
        "",
        f"# {repo_id}",
        "",
        "Small streaming voice activity detection model trained from scratch.",
        "",
        "## Files",
        "",
        "- `best.pt`: best PyTorch checkpoint by validation F1.",
        "- `last.pt`: final PyTorch checkpoint.",
        "- `model.onnx`: exported ONNX model for deployment.",
        "- `config.resolved.yaml`: resolved training config.",
        "- `metrics.jsonl`: training and validation metrics.",
        "- `product_gold_dev_eval.json`: full eval output.",
        "- `eval_summary.json`: eval metrics without per-file predictions.",
        "",
        "## Training",
        "",
        f"- Run name: `{run_name}`",
    ]
    if isinstance(best_metadata, dict):
        lines.append(f"- Best checkpoint step: `{best_metadata.get('step', 'unknown')}`")
        lines.append(f"- Best validation F1: `{best_metadata.get('best_f1', 'unknown')}`")

    if frame:
        lines.extend(
            [
                "",
                "## Frame Metrics",
                "",
                f"- Precision: `{frame.get('precision', 'unknown')}`",
                f"- Recall: `{frame.get('recall', 'unknown')}`",
                f"- F1: `{frame.get('f1', 'unknown')}`",
            ]
        )
    if isinstance(eval_summary, dict):
        lines.extend(
            [
                f"- ROC-AUC: `{eval_summary.get('roc_auc', 'unknown')}`",
                f"- PR-AUC: `{eval_summary.get('pr_auc', 'unknown')}`",
                f"- EER: `{eval_summary.get('eer', 'unknown')}`",
            ]
        )
    if product:
        lines.extend(
            [
                "",
                "## Product Metrics",
                "",
                f"- Missed utterance rate: `{product.get('missed_utterance_rate', 'unknown')}`",
                f"- False segment rate: `{product.get('false_segment_rate', 'unknown')}`",
                f"- Front-end clipping p95 ms: `{product.get('front_end_clipping_ms_p95', 'unknown')}`",
                f"- Endpoint latency p95 ms: `{product.get('endpoint_latency_ms_p95', 'unknown')}`",
            ]
        )

    lines.extend(
        [
            "",
            "## Caveats",
            "",
            "The default validation manifest is based on LibriSpeech dev audio and is useful for early",
            "quality checks. For production release, evaluate on hand-labeled audio from the target",
            "microphones, rooms, devices, languages, and noise conditions.",
            "",
        ]
    )
    (upload_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


if __name__ == "__main__":
    main()
