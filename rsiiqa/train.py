"""Train a shared patch scoring head and an optional adaptive pooling gate."""

import time
from dataclasses import dataclass

import numpy as np

from .io import atomic_file


class Paused(Exception):
    """A run stopped after a durable checkpoint."""


class TrainingFailure(Exception):
    """A run reached a terminal training budget or numerical error."""


@dataclass
class Head:
    center: np.ndarray
    scale: np.ndarray
    output_mean: float
    output_scale: float
    weights: np.ndarray
    bias: float
    gate: np.ndarray
    adaptive: bool

    def predict(self, features):
        patches = (features - self.center) / self.scale
        scores, _, _ = _forward(patches, self.weights, self.bias, self.gate, self.adaptive)
        return scores * self.output_scale + self.output_mean


def _forward(patches, weights, bias, gate, adaptive):
    local = patches @ weights + bias
    if not adaptive:
        return local.mean(axis=1), local, None
    logits = patches @ gate
    logits -= logits.max(axis=1, keepdims=True)
    attention = np.exp(logits)
    attention /= attention.sum(axis=1, keepdims=True)
    return (attention * local).sum(axis=1), local, attention


def _gradient(patches, targets, weights, bias, gate, candidate):
    predicted, local, attention = _forward(patches, weights, bias, gate, candidate.pool == "attention")
    error = 2 * (predicted - targets) / len(targets)
    if attention is None:
        pooled = patches.mean(axis=1)
        gate_grad = np.zeros_like(gate)
    else:
        pooled = np.einsum("np,npd->nd", attention, patches)
        contribution = error[:, None] * attention * (local - predicted[:, None])
        gate_grad = np.einsum("np,npd->d", contribution, patches) + 2 * candidate.gate_l2 * gate
    return error @ pooled, error.sum(), gate_grad


def fit(features, labels, candidate, schedule, seed, checkpoint, *, pause_after=None):
    center = features.mean(axis=(0, 1), dtype=np.float64)
    scale = features.std(axis=(0, 1), dtype=np.float64)
    scale = np.where(scale < 1e-6, 1, scale)
    output_mean, output_scale = float(np.mean(labels)), float(np.std(labels))
    if output_scale == 0:
        raise TrainingFailure("Training labels are constant")
    targets = (labels - output_mean) / output_scale
    dimensions = features.shape[-1]
    rng = np.random.default_rng(seed)
    adaptive = candidate.pool == "attention"
    epoch, elapsed = 0, 0.0
    weights = rng.normal(0.0, 0.02 / np.sqrt(dimensions), dimensions)
    gate = np.zeros(dimensions)
    bias = 0.0
    weight_velocity = np.zeros(dimensions)
    gate_velocity = np.zeros(dimensions)
    bias_velocity = 0.0

    if checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as saved:
            epoch = int(saved["epoch"])
            elapsed = float(saved["elapsed"])
            weights, gate, bias = saved["weights"], saved["gate"], float(saved["bias"])
            weight_velocity, gate_velocity = saved["weight_velocity"], saved["gate_velocity"]
            bias_velocity = float(saved["bias_velocity"])
        if not 0 <= epoch <= schedule.epochs or not np.isfinite(elapsed) or elapsed < 0:
            raise TrainingFailure("Invalid training checkpoint")

    resumed_from = epoch
    started = time.monotonic()
    for current in range(epoch, schedule.epochs):
        ordering = np.random.default_rng(np.random.SeedSequence([seed, current])).permutation(len(labels))
        for offset in range(0, len(ordering), schedule.batch_size):
            if elapsed + time.monotonic() - started >= schedule.seconds_per_run:
                raise TrainingFailure("Training exceeded the per-run time budget")
            indices = ordering[offset:offset + schedule.batch_size]
            patches = (features[indices] - center) / scale
            dw, db, dg = _gradient(patches, targets[indices], weights, bias, gate, candidate)
            norm = np.sqrt((dw @ dw) + db * db + (dg @ dg))
            if not np.isfinite(norm):
                raise TrainingFailure("Non-finite training gradient")
            step = schedule.lr / max(1.0, norm / 5.0)
            weight_velocity = 0.8 * weight_velocity + dw * step
            gate_velocity = 0.8 * gate_velocity + dg * step
            bias_velocity = 0.8 * bias_velocity + db * step
            weights -= weight_velocity
            gate -= gate_velocity
            bias -= bias_velocity
        consumed = elapsed + time.monotonic() - started
        if consumed >= schedule.seconds_per_run:
            raise TrainingFailure("Training exceeded the per-run time budget")
        with atomic_file(checkpoint, binary=True) as stream:
            np.savez(
                stream, epoch=current + 1, elapsed=consumed,
                weights=weights, gate=gate, bias=bias,
                center=center, scale=scale, output_mean=output_mean, output_scale=output_scale,
                adaptive=adaptive,
                weight_velocity=weight_velocity, gate_velocity=gate_velocity,
                bias_velocity=bias_velocity,
            )
        if pause_after is not None and current + 1 - resumed_from >= pause_after:
            raise Paused(f"Checkpoint saved after epoch {current + 1}")

    return Head(center, scale, output_mean, output_scale, weights, bias, gate, adaptive)


def predict(head, features):
    """Time each head invocation on a single sample after warmup."""
    for sample in features[:5]:
        head.predict(sample[None])
    scores = []
    durations = []
    for sample in features:
        before = time.perf_counter_ns()
        score = head.predict(sample[None])[0]
        durations.append((time.perf_counter_ns() - before) / 1_000_000)
        scores.append(float(score))
    if not np.isfinite(scores).all():
        raise TrainingFailure("Non-finite prediction")
    return scores, np.asarray(durations)
