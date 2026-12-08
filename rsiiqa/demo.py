"""Generate a deterministic, deliberately simple feature-learning fixture."""

from pathlib import Path

import numpy as np

from .data import COLUMNS
from .io import atomic_file, write_json, write_rows


def setup_demo(root, modality):
    config = root / "demo.json"
    if config.exists():
        return config
    generator = np.random.default_rng(20261208)
    public = []
    private = []
    patch_count = 4 if modality == "image" else 12
    features_dir = root / "data"
    features_dir.mkdir(parents=True, exist_ok=True)
    for split, count in (("train", 144), ("val", 48), ("test", 48)):
        for index in range(count):
            identifier = f"{split}-{index:03d}"
            relative = Path("data") / f"{identifier}.npy"
            quality = generator.uniform(-2, 2)
            matrix = generator.normal(0, 0.8, (patch_count, 8)).astype(np.float32)
            important = generator.integers(patch_count)
            matrix[:, 1] *= 0.2
            matrix[important, 0] = quality + generator.normal(0, 0.08)
            matrix[important, 1] = 3 + generator.normal(0, 0.08)
            with atomic_file(root / relative, binary=True) as stream:
                np.save(stream, matrix, allow_pickle=False)
            mos = 50 + 15 * quality
            public.append((identifier, str(relative), split, identifier, mos if split != "test" else ""))
            if split == "test":
                private.append((identifier, mos))
    write_rows(root / "manifest.csv", COLUMNS, public)
    write_rows(root / "test_labels.csv", ("id", "mos"), private)
    write_json(config, {
        "question": f"Can adaptive pooling recover a localized {modality} quality signal?",
        "modality": modality, "manifest": "manifest.csv", "encoder": {"kind": "features"},
        "training": {"epochs": 24, "max_trials": 2, "seconds_per_run": 60},
    })
    return config
