from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Callable

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from tiny_vad.data import ManifestMixtureDataset, MixConfig
from tiny_vad.features import OnlineMfcc
from tiny_vad.manifest import read_many
from tiny_vad.metrics import frame_metrics
from tiny_vad.model import build_model, count_parameters
from tiny_vad.postprocess import Segment, segments_to_frame_labels
from tiny_vad.audio import load_audio
from tiny_vad.utils import append_jsonl, ensure_dir, load_yaml, resolve_device, save_yaml, set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()
    train(load_yaml(args.config), resume=args.resume)


def train(
    config: dict,
    resume: str | None = None,
    checkpoint_callback: Callable[[Path], None] | None = None,
) -> None:
    set_seed(int(config.get("seed", 1337)))
    device = resolve_device()

    run_dir = ensure_dir(Path(config.get("output_dir", "runs")) / config.get("run_name", "vad_lite"))
    ckpt_dir = ensure_dir(run_dir / "checkpoints")
    save_yaml(run_dir / "config.resolved.yaml", config)

    manifests = config["manifests"]
    speech = read_many(manifests.get("speech", []))
    noise = _read_existing_many(manifests.get("noise", []))
    music = _read_existing_many(manifests.get("music", []))
    rir = _read_existing_many(manifests.get("rir", []))
    validation = _read_existing_many(manifests.get("validation", []))

    dataset_config = MixConfig(
        sample_rate=int(config.get("sample_rate", 16000)),
        hop_ms=int(config.get("hop_ms", 10)),
        **config.get("dataset", {}),
    )
    dataset = ManifestMixtureDataset(speech=speech, noise=noise, music=music, rir=rir, config=dataset_config)
    num_workers = int(config["train"].get("num_workers", 4))
    loader_kwargs = {
        "batch_size": int(config["train"].get("batch_size", 256)),
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
        "shuffle": True,
        "drop_last": True,
        "persistent_workers": num_workers > 0,
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = int(config["train"].get("prefetch_factor", 4))
    loader = DataLoader(
        dataset,
        **loader_kwargs,
    )

    feature_extractor = OnlineMfcc(
        sample_rate=int(config.get("sample_rate", 16000)),
        n_mfcc=int(config["model"].get("n_mfcc", 64)),
        frame_ms=int(config.get("frame_ms", 25)),
        hop_ms=int(config.get("hop_ms", 10)),
        normalization=str(config.get("features", {}).get("normalization", "none")),
    ).to(device)
    model = build_model(config["model"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["optimizer"].get("lr", 1e-3)),
        weight_decay=float(config["optimizer"].get("weight_decay", 1e-4)),
    )
    max_steps = int(config["train"].get("max_steps", 0))
    total_steps = max_steps if max_steps > 0 else int(config["train"].get("epochs", 20)) * len(loader)
    scheduler = _build_scheduler(optimizer, config, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and config["train"].get("precision") == "amp")

    best_f1 = -1.0
    global_step = 0
    train_start_time = time.perf_counter()
    max_train_hours = float(config["train"].get("max_train_hours", 0.0))
    if resume:
        checkpoint = torch.load(resume, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        if "optimizer_state" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        if "scheduler_state" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state"])
        if "scaler_state" in checkpoint and scaler.is_enabled():
            scaler.load_state_dict(checkpoint["scaler_state"])
        best_f1 = float(checkpoint.get("best_f1", best_f1))
        global_step = int(checkpoint.get("step", 0))

    done = False
    for epoch in range(int(config["train"].get("epochs", 20))):
        progress = tqdm(loader, desc=f"epoch {epoch + 1}", dynamic_ncols=True)
        for batch in progress:
            model.train()
            wav = batch["audio"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                features = feature_extractor(wav)
                logits = model(features)
                labels = _match_time_dim(labels, logits.size(1))
                loss = F.binary_cross_entropy_with_logits(logits, labels)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if config["train"].get("grad_clip_norm"):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["train"]["grad_clip_norm"]))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            global_step += 1
            if global_step % int(config["train"].get("log_every", 50)) == 0:
                row = {
                    "step": global_step,
                    "epoch": epoch + 1,
                    "loss": float(loss.detach().cpu()),
                    "lr": float(scheduler.get_last_lr()[0]),
                    "elapsed_hours": (time.perf_counter() - train_start_time) / 3600.0,
                }
                append_jsonl(run_dir / "metrics.jsonl", row)
                progress.set_postfix(loss=row["loss"], params=count_parameters(model))

            if validation and global_step % int(config["train"].get("validate_every", 1000)) == 0:
                valid = _validate_manifest(model, feature_extractor, validation, config, device)
                append_jsonl(run_dir / "metrics.jsonl", {"step": global_step, "epoch": epoch + 1, **valid})
                if valid["valid_f1"] > best_f1:
                    best_f1 = valid["valid_f1"]
                    _save_checkpoint(
                        path := ckpt_dir / "best.pt",
                        model,
                        config,
                        global_step,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        best_f1=best_f1,
                    )
                    _after_checkpoint(path, checkpoint_callback)

            if global_step % int(config["train"].get("save_every", 5000)) == 0:
                _save_checkpoint(
                    path := ckpt_dir / f"step_{global_step}.pt",
                    model,
                    config,
                    global_step,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    best_f1=best_f1,
                )
                _after_checkpoint(path, checkpoint_callback)
                _save_checkpoint(
                    path := ckpt_dir / "last.pt",
                    model,
                    config,
                    global_step,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    best_f1=best_f1,
                )
                _after_checkpoint(path, checkpoint_callback)

            if max_steps > 0 and global_step >= max_steps:
                done = True
                break
            if max_train_hours > 0 and (time.perf_counter() - train_start_time) >= max_train_hours * 3600.0:
                append_jsonl(
                    run_dir / "metrics.jsonl",
                    {
                        "step": global_step,
                        "epoch": epoch + 1,
                        "event": "max_train_hours_reached",
                        "elapsed_hours": (time.perf_counter() - train_start_time) / 3600.0,
                    },
                )
                done = True
                break

        if validation:
            valid = _validate_manifest(model, feature_extractor, validation, config, device)
            append_jsonl(run_dir / "metrics.jsonl", {"step": global_step, "epoch": epoch + 1, **valid})
            if valid["valid_f1"] > best_f1:
                best_f1 = valid["valid_f1"]
                _save_checkpoint(
                    path := ckpt_dir / "best.pt",
                    model,
                    config,
                    global_step,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    best_f1=best_f1,
                )
                _after_checkpoint(path, checkpoint_callback)
        else:
            f1 = _quick_train_eval(model, feature_extractor, loader, device)
            append_jsonl(run_dir / "metrics.jsonl", {"step": global_step, "epoch": epoch + 1, "train_sample_f1": f1})
            if f1 > best_f1:
                best_f1 = f1
                _save_checkpoint(
                    path := ckpt_dir / "best.pt",
                    model,
                    config,
                    global_step,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    best_f1=best_f1,
                )
                _after_checkpoint(path, checkpoint_callback)

        if done:
            break

    _save_checkpoint(
        path := ckpt_dir / "last.pt",
        model,
        config,
        global_step,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        best_f1=best_f1,
    )
    _after_checkpoint(path, checkpoint_callback)


@torch.no_grad()
def _quick_train_eval(model, feature_extractor, loader, device) -> float:
    model.eval()
    scores = []
    labels_all = []
    for idx, batch in enumerate(loader):
        if idx >= 8:
            break
        wav = batch["audio"].to(device)
        labels = batch["labels"].to(device)
        logits = model(feature_extractor(wav))
        labels = _match_time_dim(labels, logits.size(1))
        scores.extend(torch.sigmoid(logits).flatten().detach().cpu().tolist())
        labels_all.extend(labels.flatten().detach().cpu().int().tolist())
    return frame_metrics(labels_all, scores, threshold=0.55).f1


def _match_time_dim(labels: torch.Tensor, target_frames: int) -> torch.Tensor:
    if labels.size(1) > target_frames:
        return labels[:, :target_frames]
    if labels.size(1) < target_frames:
        pad = target_frames - labels.size(1)
        return F.pad(labels, (0, pad), value=0.0)
    return labels


@torch.no_grad()
def _validate_manifest(model, feature_extractor, items, config: dict, device) -> dict[str, float]:
    model.eval()
    sample_rate = int(config.get("sample_rate", 16000))
    hop_ms = int(config.get("hop_ms", 10))
    threshold = float(config.get("metrics", {}).get("threshold", config.get("postprocess", {}).get("start_threshold", 0.55)))
    max_items = int(config["train"].get("validation_max_items", 256))
    scores: list[float] = []
    labels_all: list[int] = []
    for item in items[:max_items]:
        wav = load_audio(item.audio, target_sample_rate=sample_rate)
        if not isinstance(wav, torch.Tensor):
            wav = torch.from_numpy(wav)
        wav = wav.to(device)
        logits = model(feature_extractor(wav))
        item_scores = torch.sigmoid(logits).squeeze(0).detach().cpu().tolist()
        speech = [Segment(seg.start, seg.end) for seg in item.segments if seg.label == "speech"]
        item_labels = segments_to_frame_labels(speech, len(item_scores), hop_ms=hop_ms)
        scores.extend(item_scores)
        labels_all.extend(item_labels.tolist())
    metrics = frame_metrics(labels_all, scores, threshold=threshold)
    return {"valid_f1": metrics.f1, "valid_precision": metrics.precision, "valid_recall": metrics.recall}


def _build_scheduler(optimizer, config: dict, total_steps: int):
    warmup_steps = int(config["train"].get("warmup_steps", max(100, total_steps * 0.03)))
    min_lr_ratio = float(config["train"].get("min_lr_ratio", 0.05))

    def schedule(step: int) -> float:
        if step < warmup_steps:
            return max(1e-4, (step + 1) / max(1, warmup_steps))
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)


def _read_existing_many(paths) -> list:
    existing = [path for path in paths if Path(path).exists()]
    if not existing:
        return []
    return read_many(existing)


def _save_checkpoint(
    path: Path,
    model,
    config: dict,
    step: int,
    *,
    optimizer=None,
    scheduler=None,
    scaler=None,
    best_f1: float | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "model_config": model.export_config(),
        "train_config": config,
        "step": step,
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state"] = scheduler.state_dict()
    if scaler is not None and scaler.is_enabled():
        payload["scaler_state"] = scaler.state_dict()
    if best_f1 is not None:
        payload["best_f1"] = best_f1
    torch.save(payload, path)
    with path.with_suffix(".json").open("w", encoding="utf-8") as handle:
        json.dump(
            {"step": step, "best_f1": best_f1, "model_config": model.export_config()},
            handle,
            indent=2,
            sort_keys=True,
        )


def _after_checkpoint(path: Path, checkpoint_callback) -> None:
    if checkpoint_callback is not None:
        checkpoint_callback(path)


if __name__ == "__main__":
    main()
