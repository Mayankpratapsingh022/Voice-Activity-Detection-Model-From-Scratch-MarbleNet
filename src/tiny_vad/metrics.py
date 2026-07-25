from __future__ import annotations

import warnings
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
    true, score = _as_arrays(y_true, y_score)
    if true.size == 0 or np.unique(true).size < 2:
        return 0.0
    fpr, tpr, _ = _roc_curve_arrays(true, score)
    return _trapz(tpr, fpr)


def pr_auc(y_true: Iterable[int], y_score: Iterable[float]) -> float:
    true, score = _as_arrays(y_true, y_score)
    if true.size == 0 or not np.any(true == 1):
        return 0.0
    precision, recall, _ = _pr_curve_arrays(true, score)
    order = np.argsort(recall)
    return _trapz(precision[order], recall[order])


def roc_curve(y_true: Iterable[int], y_score: Iterable[float]):
    true, score = _as_arrays(y_true, y_score)
    return _roc_curve_arrays(true, score)


def pr_curve(y_true: Iterable[int], y_score: Iterable[float]):
    true, score = _as_arrays(y_true, y_score)
    return _pr_curve_arrays(true, score)


def _roc_curve_arrays(true: np.ndarray, score: np.ndarray):
    if true.size == 0:
        return np.asarray([0.0]), np.asarray([0.0]), np.asarray([np.inf])
    fps, tps, thresholds = _binary_clf_curve(true, score)
    positives = int(np.sum(true == 1))
    negatives = int(np.sum(true == 0))
    fpr = _safe_divide_array(fps, negatives)
    tpr = _safe_divide_array(tps, positives)
    return np.r_[0.0, fpr], np.r_[0.0, tpr], np.r_[np.inf, thresholds]


def _pr_curve_arrays(true: np.ndarray, score: np.ndarray):
    if true.size == 0:
        return np.asarray([0.0]), np.asarray([0.0]), np.asarray([np.inf])
    fps, tps, thresholds = _binary_clf_curve(true, score)
    precision = _safe_divide_array(tps, tps + fps)
    recall = _safe_divide_array(tps, int(np.sum(true == 1)))
    return np.r_[0.0, precision], np.r_[0.0, recall], np.r_[np.inf, thresholds]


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


def _as_arrays(y_true: Iterable[int], y_score: Iterable[float]) -> tuple[np.ndarray, np.ndarray]:
    true = np.asarray(list(y_true), dtype=np.int64)
    score = np.asarray(list(y_score), dtype=np.float64)
    if true.shape[0] != score.shape[0]:
        raise ValueError(
            f"y_true and y_score must have the same length: {true.shape[0]} != {score.shape[0]}"
        )
    return true, score


def _binary_clf_curve(true: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if true.size == 0:
        empty = np.asarray([], dtype=np.float64)
        return empty, empty, empty

    order = np.argsort(score, kind="mergesort")[::-1]
    sorted_true = (true[order] == 1).astype(np.float64)
    sorted_score = score[order]
    distinct_score_indices = np.where(np.diff(sorted_score))[0]
    threshold_indices = np.r_[distinct_score_indices, sorted_true.size - 1]

    tps = np.cumsum(sorted_true)[threshold_indices]
    fps = 1 + threshold_indices - tps
    thresholds = sorted_score[threshold_indices]
    return fps.astype(np.float64), tps.astype(np.float64), thresholds.astype(np.float64)


def _safe_divide_array(numerator: np.ndarray, denominator: float | np.ndarray) -> np.ndarray:
    denominator_array = np.asarray(denominator, dtype=np.float64)
    return np.divide(
        numerator,
        denominator_array,
        out=np.zeros_like(numerator, dtype=np.float64),
        where=denominator_array != 0,
    )


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    trapezoid = getattr(np, "trapezoid", None)
    if trapezoid is not None:
        return float(trapezoid(y, x))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="`trapz` is deprecated", category=DeprecationWarning)
        return float(np.trapz(y, x))


def _percentile(values: list[float], percentile: int) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile))


def _overlap(a: Segment, b: Segment) -> float:
    return max(0.0, min(a.end, b.end) - max(a.start, b.start))
