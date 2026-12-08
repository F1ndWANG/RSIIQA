"""Validated study configuration."""

import math
from dataclasses import asdict, dataclass
from pathlib import Path

from .io import read_json


@dataclass(frozen=True)
class Candidate:
    name: str
    pool: str
    gate_l2: float = 0.0


BASELINE = Candidate("mean", "mean")


def default_candidates():
    return [
        {"name": "attention", "pool": "attention", "gate_l2": 0.0},
        {"name": "attention_l2", "pool": "attention", "gate_l2": 0.02},
        {"name": "attention_l2_strong", "pool": "attention", "gate_l2": 0.1},
    ]


@dataclass(frozen=True)
class Schedule:
    epochs: int
    batch_size: int
    lr: float
    pilot_seed: int
    final_seeds: tuple
    max_trials: int
    min_delta: float
    seconds_per_run: float
    p95_budget_ms: float = 0.0


def _number(value, name, *, minimum=0, integer=False):
    expected = int if integer else (int, float)
    if isinstance(value, bool) or not isinstance(value, expected):
        raise ValueError(f"{name} has the wrong numeric type")
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be finite and >= {minimum}")
    return value


def _list(value, name, element):
    if not isinstance(value, list) or any(not isinstance(item, element) for item in value):
        raise ValueError(f"{name} must be a list of {element.__name__}")
    return value


@dataclass(frozen=True)
class Study:
    question: str
    modality: str
    manifest: Path
    encoder: dict
    research: dict
    schedule: Schedule
    candidates: tuple

    def snapshot(self):
        payload = asdict(self)
        payload["manifest"] = str(self.manifest)
        return payload


def load_study(path):
    path = Path(path).resolve()
    raw = read_json(path)
    question = raw["question"]
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question cannot be empty")
    modality = raw["modality"]
    if modality not in {"image", "video"}:
        raise ValueError("modality must be image or video")
    encoder = dict(raw.get("encoder", {"kind": "features"}))
    if encoder.get("kind") not in {"features", "handcrafted", "dinov2"}:
        raise ValueError("encoder kind must be features, handcrafted or dinov2")
    _number(encoder.get("patch_size", 224), "encoder.patch_size", minimum=32, integer=True)
    frames = _number(encoder.get("frames", 8), "encoder.frames", minimum=1, integer=True)
    if modality == "video" and encoder["kind"] != "features" and not 2 <= frames <= 64:
        raise ValueError("video encoder.frames must be between 2 and 64")
    if encoder["kind"] == "dinov2":
        if encoder.get("patch_size", 224) % 14:
            raise ValueError("DINOv2 patch size must be divisible by 14")
        for key in ("repo", "weights"):
            encoder[key] = str((path.parent / encoder[key]).resolve())

    spec = raw.get("training", {})
    seeds = _list(spec.get("final_seeds", [71, 137, 383]), "final_seeds", int)
    pilot = _number(spec.get("pilot_seed", 42), "pilot_seed", integer=True)
    for seed in seeds:
        _number(seed, "final seed", integer=True)
    if not seeds or pilot in seeds or len(seeds) != len(set(seeds)):
        raise ValueError("final_seeds must be unique and exclude the pilot seed")
    schedule = Schedule(
        epochs=_number(spec.get("epochs", 30), "epochs", minimum=1, integer=True),
        batch_size=_number(spec.get("batch_size", 32), "batch_size", minimum=1, integer=True),
        lr=_number(spec.get("lr", 0.025), "lr", minimum=1e-8),
        pilot_seed=pilot,
        final_seeds=tuple(seeds),
        max_trials=_number(spec.get("max_trials", 2), "max_trials", minimum=1, integer=True),
        min_delta=_number(spec.get("min_delta", 0.005), "min_delta"),
        seconds_per_run=_number(spec.get("seconds_per_run", 120), "seconds_per_run", minimum=1),
        p95_budget_ms=_number(spec.get("p95_budget_ms", 0.0), "p95_budget_ms"),
    )
    if schedule.min_delta > 2:
        raise ValueError("min_delta must be at most 2 SROCC units")
    candidates = []
    names = {BASELINE.name}
    for item in _list(raw.get("candidates", default_candidates()), "candidates", dict):
        name = item["name"]
        if not isinstance(name, str) or not name.isascii() or not name.replace("_", "").isalnum():
            raise ValueError("candidate names must contain ASCII letters, digits or underscores")
        if name in names or item.get("pool") != "attention":
            raise ValueError("candidate names must be unique and candidates must use attention pooling")
        l2 = _number(item.get("gate_l2", 0.0), "gate_l2")
        if any(other.gate_l2 == l2 for other in candidates):
            raise ValueError("each candidate must have a different gate_l2")
        candidates.append(Candidate(name, "attention", l2))
        names.add(name)
    if not candidates:
        raise ValueError("at least one attention candidate is required")

    research = dict(raw.get("research", {}))
    if research.get("planner", "rules") not in {"grid", "rules", "llm"}:
        raise ValueError("research.planner must be grid, rules or llm")
    providers = _list(research.get("providers", []), "providers", str)
    if set(providers) - {"arxiv", "semantic_scholar"} or len(set(providers)) != len(providers):
        raise ValueError("providers must be unique arxiv or semantic_scholar values")
    _list(research.get("queries", []), "queries", str)
    for key, default, limit in (("results_per_query", 6, 50), ("full_text_limit", 0, 8)):
        value = _number(research.get(key, default), key, integer=True)
        if value > limit or (key == "results_per_query" and value == 0):
            raise ValueError(f"{key} must be in range for the research adapters")
    return Study(
        question.strip(), modality, (path.parent / raw["manifest"]).resolve(),
        encoder, research, schedule, tuple(candidates),
    )
