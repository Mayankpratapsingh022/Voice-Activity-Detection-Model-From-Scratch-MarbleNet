from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from tiny_vad.postprocess import Segment, binary_frames_to_segments


@dataclass(frozen=True)
class FrameMetrics:
    threshold: float
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1: float
    fpr: float
    tpr: float

    def to_dict(self) -> dict[str, float | int]:
        return self.__dict__.copy()


def frame_metrics(
    y_true: Iterable[int],
    y_score: Iterable[float],
    threshold: float,
) -> FrameMetrics:
    true = np.asarray(list(y_true), dtype=np.int64)
    score = np.asarray(list(y_score), dtype=np.float64)
    pred = (score >= threshold).astype(np.int64)
    tp = int(np.sum((true == 1) & (pred == 1)))
    fp = int(np.sum((true == 0) & (pred == 1)))
    tn = int(np.sum((true == 0) & (pred == 0)))
    fn = int(np.sum((true == 1) & (pred == 0)))
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    fpr = _safe_div(fp, fp + tn)
    tpr = recall
    return FrameMetrics(threshold, tp, fp, tn, fn, precision, recall, f1, fpr, tpr)


def roc_auc(y_true: Iterable[int], y_score: Iterable[float]) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.trapezoid(tpr, fpr))


def pr_auc(y_true: Iterable[int], y_score: Iterable[float]) -> float:
    precision, recall, _ = pr_curve(y_true, y_score)
    order = np.argsort(recall)
    return float(np.trapezoid(precision[order], recall[order]))


def roc_curve(y_true: Iterable[int], y_score: Iterable[float]):
    true = np.asarray(list(y_true), dtype=np.int64)
    score = np.asarray(list(y_score), dtype=np.float64)
    thresholds = _threshold_grid(score)
    fprs = []
    tprs = []
    for threshold in thresholds:
        metrics = frame_metrics(true, score, float(threshold))
        fprs.append(metrics.fpr)
        tprs.append(metrics.tpr)
    return np.asarray(fprs), np.asarray(tprs), thresholds


def pr_curve(y_true: Iterable[int], y_score: Iterable[float]):
    true = np.asarray(list(y_true), dtype=np.int64)
    score = np.asarray(list(y_score), dtype=np.float64)
    thresholds = _threshold_grid(score)
    precisions = []
    recalls = []
    for threshold in thresholds:
        metrics = frame_metrics(true, score, float(threshold))
        precisions.append(metrics.precision)
        recalls.append(metrics.recall)
    return np.asarray(precisions), np.asarray(recalls), thresholds


def equal_error_rate(y_true: Iterable[int], y_score: Iterable[float]) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    idx = int(np.argmin(np.abs(fpr - fnr)))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def tpr_at_fpr(y_true: Iterable[int], y_score: Iterable[float], target_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    valid = np.where(fpr <= target_fpr)[0]
    if valid.size == 0:
        return 0.0
    return float(np.max(tpr[valid]))


def product_quality_metrics(
    y_true: Iterable[int],
    y_score: Iterable[float],
    threshold: float,
    hop_ms: int = 10,
) -> dict[str, float]:
    true = np.asarray(list(y_true), dtype=np.int64)
    score = np.asarray(list(y_score), dtype=np.float64)
    pred = (score >= threshold).astype(np.int64)

    true_segments = binary_frames_to_segments(true, hop_ms=hop_ms)
    pred_segments = binary_frames_to_segments(pred, hop_ms=hop_ms)

    missed = 0
    front_clip = []
    endpoint_latency = []
    early_cutoff = []
    fragmentation = []

    for true_seg in true_segments:
        overlaps = [pred_seg for pred_seg in pred_segments if _overlap(true_seg, pred_seg) > 0]
        if not overlaps:
            missed += 1
            continue
        overlaps.sort(key=lambda seg: seg.start)
        first = overlaps[0]
        last = overlaps[-1]
        front_clip.append(max(0.0, first.start - true_seg.start) * 1000.0)
        endpoint_latency.append(max(0.0, last.end - true_seg.end) * 1000.0)
        early_cutoff.append(max(0.0, true_seg.end - last.end) * 1000.0)
        fragmentation.append(max(0, len(overlaps) - 1))

    false_segments = sum(
        1 for pred_seg in pred_segments if not any(_overlap(pred_seg, true_seg) > 0 for true_seg in true_segments)
    )

    frame = frame_metrics(true, score, threshold)
    false_active_seconds = frame.fp * hop_ms / 1000.0
    true_speech_seconds = int(np.sum(true == 1)) * hop_ms / 1000.0

    return {
        "missed_utterance_rate": _safe_div(missed, len(true_segments)),
        "false_segment_rate": _safe_div(false_segments, len(pred_segments)),
        "front_end_clipping_ms_p95": _percentile(front_clip, 95),
        "endpoint_latency_ms_p95": _percentile(endpoint_latency, 95),
        "early_cutoff_ms_p95": _percentile(early_cutoff, 95),
        "fragmentation_per_utterance": float(np.mean(fragmentation)) if fragmentation else 0.0,
        "false_active_seconds": float(false_active_seconds),
        "true_speech_seconds": float(true_speech_seconds),
    }


def _threshold_grid(score: np.ndarray) -> np.ndarray:
    if score.size == 0:
        return np.asarray([np.inf, -np.inf])
    unique = np.unique(score)
    thresholds = np.concatenate(([np.inf], unique[::-1], [-np.inf]))
    return thresholds.astype(np.float64)


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _percentile(values: list[float], percentile: int) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile))


def _overlap(a: Segment, b: Segment) -> float:
    return max(0.0, min(a.end, b.end) - max(a.start, b.start))

