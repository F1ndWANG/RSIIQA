"""Data manifests, frozen encoders and reproducible feature materialization."""

import math
import subprocess
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .io import atomic_file, file_digest, fingerprint, read_json, read_rows, write_json, write_rows

SPLITS = ("train", "val", "test")
COLUMNS = ("id", "path", "split", "group_id", "mos")


@dataclass(frozen=True)
class Sample:
    id: str
    path: Path
    split: str
    group_id: str
    mos: float


def load_manifest(path):
    path = Path(path)
    groups = {}
    media = {}
    ids = set()
    samples = defaultdict(list)
    for row in read_rows(path, COLUMNS):
        identifier, group, split = (row[key].strip() for key in ("id", "group_id", "split"))
        if not identifier or identifier in ids or not group or split not in SPLITS:
            raise ValueError(f"Invalid or duplicate sample {identifier!r}")
        source = (path.parent / row["path"]).resolve()
        if not source.is_file():
            raise ValueError(f"Missing media for {identifier}: {source}")
        if groups.setdefault(group, split) != split or media.setdefault(source, split) != split:
            raise ValueError(f"Data leakage across splits for sample {identifier} or group {group}")
        mos_text = row["mos"].strip()
        if split == "test":
            if mos_text:
                raise ValueError("Test MOS must be blank in the training manifest")
            mos = None
        else:
            mos = float(mos_text)
            if not math.isfinite(mos):
                raise ValueError(f"Invalid MOS for {identifier}")
        samples[split].append(Sample(identifier, source, split, group, mos))
        ids.add(identifier)
    if any(len(samples[split]) < 2 for split in SPLITS):
        raise ValueError("Each split needs at least two samples")
    return dict(samples)


def snapshot_inputs(study, samples):
    encoder = dict(study.encoder)
    if encoder["kind"] == "dinov2":
        repo = encoder["repo"]
        try:
            revision = subprocess.check_output(
                ["git", "-C", repo, "rev-parse", "HEAD"], text=True, stderr=subprocess.PIPE
            ).strip()
            status = subprocess.check_output(
                ["git", "-C", repo, "status", "--porcelain"], text=True, stderr=subprocess.PIPE
            ).strip()
        except (OSError, subprocess.CalledProcessError) as error:
            raise ValueError("encoder.repo must point to a local DINOv2 Git checkout") from error
        if status:
            raise ValueError("DINOv2 checkout must be clean to record its revision")
        encoder["revision"] = revision
        encoder["weights_sha256"] = file_digest(encoder["weights"])

    files = {}
    by_hash = {}
    for split in SPLITS:
        for sample in samples[split]:
            path = str(sample.path)
            if path not in files:
                files[path] = file_digest(path)
            digest = files[path]
            if by_hash.setdefault(digest, split) != split:
                raise ValueError(f"Identical data occur in multiple splits at {sample.id}")
    return {"manifest_sha256": file_digest(study.manifest), "encoder": encoder, "files": files}


def _patches(frame, size):
    height, width = frame.shape[:2]
    patches = []
    for y in (0, max(0, height - size)):
        for x in (0, max(0, width - size)):
            patch = frame[y:y + size, x:x + size]
            missing_h, missing_w = size - patch.shape[0], size - patch.shape[1]
            if missing_h or missing_w:
                patch = np.pad(patch, ((0, missing_h), (0, missing_w), (0, 0)), mode="edge")
            patches.append(patch)
    return np.asarray(patches)


def _video_frames(path, count):
    try:
        import cv2
    except ImportError as error:
        raise ValueError("Install rsiiqa[media] for video decoding") from error
    capture = cv2.VideoCapture(str(path))
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not capture.isOpened() or frame_count < 1:
            raise ValueError(f"Video frame count is unavailable: {path}")
        previous_index = None
        frame = None
        for index in np.rint(np.linspace(0, frame_count - 1, count)).astype(int):
            if index != previous_index:
                if index and index != previous_index + 1 and not capture.set(cv2.CAP_PROP_POS_FRAMES, int(index)):
                    raise ValueError(f"Cannot seek to frame {index}: {path}")
                ok, bgr = capture.read()
                if not ok:
                    raise ValueError(f"Cannot decode frame {index}: {path}")
                frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                previous_index = index
            yield frame
    finally:
        capture.release()


def _image_frame(path):
    try:
        from PIL import Image, ImageOps
    except ImportError as error:
        raise ValueError("Install rsiiqa[media] or rsiiqa[dino] for image decoding") from error
    with Image.open(path) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))


def _handcrafted(patches):
    rgb = patches.astype(np.float32) / 255
    luma = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    dx = np.diff(luma, axis=2)
    dy = np.diff(luma, axis=1)
    laplace = (
        luma[:, 1:-1, :-2] + luma[:, 1:-1, 2:] + luma[:, :-2, 1:-1]
        + luma[:, 2:, 1:-1] - 4 * luma[:, 1:-1, 1:-1]
    )
    return np.column_stack([
        rgb.mean(axis=(1, 2)), rgb.std(axis=(1, 2)),
        np.abs(dx).mean(axis=(1, 2)), np.abs(dy).mean(axis=(1, 2)),
        laplace.std(axis=(1, 2)), (luma < 0.05).mean(axis=(1, 2)),
        (luma > 0.95).mean(axis=(1, 2)), luma.std(axis=(1, 2)),
    ])


def _dinov2(config):
    try:
        import torch
    except ImportError as error:
        raise ValueError("Install rsiiqa[dino] for DINOv2 feature extraction") from error
    device = config.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = torch.hub.load(config["repo"], "dinov2_vits14", source="local", pretrained=False)
    model.load_state_dict(torch.load(config["weights"], map_location="cpu", weights_only=True))
    model.eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def encode(patches):
        with torch.inference_mode():
            pixels = torch.from_numpy(patches).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255
            features = model((pixels - mean) / std)
            return features.float().cpu().numpy()

    return encode


def build_extractor(modality, config):
    if config["kind"] == "features":
        return lambda path: np.load(path, allow_pickle=False)
    encode = _dinov2(config) if config["kind"] == "dinov2" else _handcrafted
    size = config.get("patch_size", 224)

    def extract(path):
        if modality == "image":
            return encode(_patches(_image_frame(path), size))
        previous = None
        embeddings = []
        for frame in _video_frames(path, config.get("frames", 8)):
            patches = _patches(frame, size)
            features = encode(patches)
            current = patches.astype(np.float32) / 255
            motion = np.zeros(len(patches)) if previous is None else np.abs(current - previous).mean((1, 2, 3))
            embeddings.append(np.column_stack([features, motion]))
            previous = current
        return np.concatenate(embeddings, axis=0)

    return extract


def materialize(root, study, samples, inputs):
    key = fingerprint({"inputs": inputs, "modality": study.modality})
    folder = root / "features"
    extractor = None
    arrays = {}
    latencies = {}
    expected_shape = None
    seal_path = folder / "seal.json"
    sealed = read_json(seal_path) if seal_path.exists() else None
    digests = {}
    for split in SPLITS:
        path = folder / f"{split}-{key}.npz"
        records = samples[split]
        if sealed is not None and (not path.is_file() or file_digest(path) != sealed.get(path.name)):
            raise ValueError(f"Feature cache integrity check failed: {split}")
        if path.exists():
            with np.load(path, allow_pickle=False) as cache:
                features = cache["features"]
                times = cache["latency_ms"]
        else:
            if extractor is None:
                extractor = build_extractor(study.modality, inputs["encoder"])
            vectors, times = [], []
            for record in records:
                before = time.perf_counter()
                feature = np.asarray(extractor(record.path), dtype=np.float32)
                times.append((time.perf_counter() - before) * 1000)
                if feature.ndim != 2 or min(feature.shape) < 1 or not np.isfinite(feature).all():
                    raise ValueError(f"Expected finite [patches, dimensions] for {record.id}")
                vectors.append(feature)
            try:
                features = np.stack(vectors)
            except ValueError as error:
                raise ValueError(f"Inconsistent feature shapes within {split}") from error
            times = np.asarray(times)
            with atomic_file(path, binary=True) as stream:
                np.savez(stream, features=features, latency_ms=times)
        if (features.ndim != 3 or len(features) != len(records) or min(features.shape) < 1
                or not np.isfinite(features).all() or times.shape != (len(records),)
                or not np.isfinite(times).all() or (times < 0).any()):
            raise ValueError(f"Invalid feature cache for {split}")
        if expected_shape is None:
            expected_shape = features.shape[1:]
        if features.shape[1:] != expected_shape:
            raise ValueError("Feature dimensions or patch counts differ across splits")
        arrays[split] = features
        latencies[split] = times
        digests[path.name] = file_digest(path) if sealed is None else sealed[path.name]
    if sealed is None:
        write_json(seal_path, digests)
    return arrays, latencies


def prepare_koniq(metadata, images, destination):
    return _prepare(
        metadata, images, destination,
        source_columns=("image_name", "MOS", "set"),
        split_map={"training": "train", "validation": "val", "test": "test"},
    )


def prepare_vqa(metadata, videos, destination):
    return _prepare(
        metadata, videos, destination,
        source_columns=("video", "mos", "split", "group_id"),
        split_map={split: split for split in SPLITS},
    )


def _prepare(metadata, media, destination, *, source_columns, split_map):
    destination = Path(destination)
    manifest = destination / "manifest.csv"
    labels = destination / "test_labels.csv"
    if manifest.exists() or labels.exists():
        raise ValueError(f"Choose an empty output directory: {destination}")
    media_root = Path(media).resolve()
    public, private = [], []
    groups, paths, ids = {}, {}, set()
    filename_field, mos_field, split_field = source_columns[:3]
    for row in read_rows(metadata, source_columns):
        identifier = row[filename_field].strip()
        split = split_map.get(row[split_field].strip())
        score = float(row[mos_field])
        if not identifier or identifier in ids or split is None or not math.isfinite(score):
            raise ValueError(f"Invalid dataset row for {identifier!r}")
        path = (media_root / identifier).resolve()
        if not path.is_relative_to(media_root) or not path.is_file():
            raise ValueError(f"Missing or out-of-root media file: {identifier}")
        group = row.get("group_id", identifier).strip()
        if not group or groups.setdefault(group, split) != split or paths.setdefault(path, split) != split:
            raise ValueError(f"Source group or file spans multiple splits: {identifier}")
        ids.add(identifier)
        public.append((identifier, str(path), split, group, score if split != "test" else ""))
        if split == "test":
            private.append((identifier, score))
    if any(sum(row[2] == split for row in public) < 2 for split in SPLITS):
        raise ValueError("Each split needs at least two samples")
    write_rows(manifest, COLUMNS, public)
    write_rows(labels, ("id", "mos"), private)
    return manifest, labels
