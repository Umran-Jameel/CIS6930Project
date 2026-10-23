"""Compare generated circle images with five fixed captions using frozen CLIP.

CLIP turns an image and a sentence into vectors (lists of numbers). We compare
the direction of those vectors and choose the caption with the highest cosine
similarity. No part of CLIP is trained or adjusted for these circle images.
"""

import csv
from collections import Counter, defaultdict
import gc
import json
import math
import os
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path

from common import config_fingerprint, processor_name, sha256_file, write_json


CAPTIONS = ["one circle", "two circles", "three circles", "four circles", "five circles"]
COUNTS = [1, 2, 3, 4, 5]
CONDITION_SETTINGS = {
    "A": ("fixed", "constant"),
    "B": ("random", "constant"),
    "C": ("fixed", "variable"),
    "D": ("random", "variable"),
}
CSV_FIELDS = [
    "image_id", "pair_id", "image_path", "seed", "count", "condition",
    "layout", "size", "model", "predicted_count", "correct",
    *[f"score_{count}" for count in COUNTS],
]

# Filenames and checksums from the official OpenAI CLIP checkpoint registry.
# Keeping these in the metadata identifies the exact pretrained weights used.
CHECKPOINTS = {
    "ViT-B/32": (
        "ViT-B-32.pt",
        "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af",
    ),
    "ViT-L/14": (
        "ViT-L-14.pt",
        "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836",
    ),
    "ViT-B/16": (
        "ViT-B-16.pt",
        "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f",
    ),
}


def _model_slug(model_name: str) -> str:
    """Make a model name safe to use as a filename."""
    return model_name.lower().replace("-", "_").replace("/", "_")


def _validate_matched_groups(records: list[dict], config: dict) -> None:
    """Check the controlled comparisons before any large model is downloaded."""
    settings = config["dataset"]
    cells = Counter((row["seed"], row["condition"], row["count"]) for row in records)
    expected_cells = {(seed, condition, count) for seed in settings["seeds"]
                      for condition in CONDITION_SETTINGS for count in COUNTS}
    if set(cells) != expected_cells or any(
        size != settings["images_per_count"] for size in cells.values()
    ):
        raise ValueError("The manifest must have every balanced seed/condition/count cell.")

    groups = defaultdict(list)
    for row in records:
        groups[row["pair_id"]].append(row)
        if (row["layout"], row["size"]) != CONDITION_SETTINGS[row["condition"]]:
            raise ValueError(f"Wrong layout/size labels for image {row['image_id']}")
        circles = row["circles"]
        if not isinstance(circles, list) or len(circles) != row["count"]:
            raise ValueError(f"Circle records do not match the count for {row['image_id']}")
        for circle in circles:
            if any(
                not isinstance(circle.get(key), (int, float))
                or isinstance(circle[key], bool) or not math.isfinite(circle[key])
                for key in ("x", "y", "radius")
            ) or circle["radius"] <= 0:
                raise ValueError(f"Invalid circle geometry for {row['image_id']}")
        area = math.pi * math.fsum(circle["radius"] ** 2 for circle in circles)
        target = math.pi * row["count"] * settings["base_radius"] ** 2
        if (not math.isclose(area, target, rel_tol=1e-12)
                or not math.isclose(row["continuous_area"], area, rel_tol=1e-12)):
            raise ValueError(f"Total circle area is inconsistent for {row['image_id']}")

    for pair_id, quartet in groups.items():
        by_condition = {row["condition"]: row for row in quartet}
        if len(quartet) != 4 or set(by_condition) != set(CONDITION_SETTINGS):
            raise ValueError(f"Matched group {pair_id} must contain exactly one image from A-D.")
        reference = by_condition["A"]
        for row in quartet:
            if any(row[key] != reference[key] for key in ("seed", "count", "foreground", "background")):
                raise ValueError(f"Count, seed, or colors differ within matched group {pair_id}")
        # Layout changes preserve each circle's radius; size changes preserve
        # each circle's center. List order identifies the same circle in a pair.
        centers = {c: [(circle["x"], circle["y"]) for circle in row["circles"]]
                   for c, row in by_condition.items()}
        radii = {c: [circle["radius"] for circle in row["circles"]]
                 for c, row in by_condition.items()}
        if centers["A"] != centers["C"] or centers["B"] != centers["D"]:
            raise ValueError(f"Matched centers differ within group {pair_id}")
        if radii["A"] != radii["B"] or radii["C"] != radii["D"]:
            raise ValueError(f"Matched radii differ within group {pair_id}")
        if any(not math.isclose(radius, settings["base_radius"], rel_tol=1e-12)
               for radius in radii["A"]):
            raise ValueError(f"Constant radii do not match base_radius in group {pair_id}")


def _read_manifest(output_dir: Path, config: dict) -> list[dict]:
    """Check that evaluation uses the saved images, without regenerating them."""
    manifest_path = output_dir / "dataset" / "manifest.jsonl"
    records = []
    image_ids = set()
    required = {
        "image_id", "pair_id", "image_path", "seed", "count", "condition",
        "layout", "size", "image_sha256", "foreground", "background", "circles", "continuous_area",
    }
    allowed_seeds = set(config["dataset"]["seeds"])
    with manifest_path.open(encoding="utf-8") as manifest:
        for line_number, line in enumerate(manifest, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            missing = required - record.keys()
            if missing:
                raise ValueError(f"Manifest line {line_number} lacks fields: {sorted(missing)}")
            if record["image_id"] in image_ids:
                raise ValueError(f"Duplicate image_id: {record['image_id']}")
            image_ids.add(record["image_id"])
            if record["count"] not in COUNTS or record["seed"] not in allowed_seeds:
                raise ValueError(f"Unexpected count or seed on manifest line {line_number}")
            image_path = (output_dir / record["image_path"]).resolve()
            if not image_path.is_relative_to(output_dir.resolve()):
                raise ValueError(f"Image path escapes the run directory: {record['image_path']}")
            if not image_path.is_file():
                raise FileNotFoundError(f"Missing image: {image_path}")
            if sha256_file(image_path) != record["image_sha256"]:
                raise ValueError(f"Image checksum mismatch: {image_path}")
            records.append(record)
    if not records:
        raise ValueError(f"The manifest is empty: {manifest_path}")
    _validate_matched_groups(records, config)
    return records


def _choose_device(torch, requested: str) -> str:
    """CUDA is NVIDIA acceleration; MPS is Apple Silicon acceleration."""
    has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "mps" if has_mps else "cpu"
    if requested not in {"cpu", "cuda", "mps"}:
        raise ValueError("evaluation.device must be auto, cpu, cuda, or mps")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA GPU")
    if requested == "mps" and not has_mps:
        raise RuntimeError("MPS was requested, but PyTorch cannot access an MPS device")
    return requested


def _set_inference_seed(torch, numpy, seed: int) -> None:
    """Control randomness; the dataset's three seeds represent different images."""
    random.seed(seed)
    numpy.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministic operations help repeats agree on the same software/hardware.
    # Results can still differ slightly across devices or PyTorch versions.
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _evaluate_one_model(
    model_name: str, config: dict, output_dir: Path, records: list[dict]
) -> None:
    """Load, evaluate, and release one model before loading the next one."""
    settings = config["evaluation"]
    batch_size = settings["batch_size"]
    prediction_dir = output_dir / "predictions"
    slug = _model_slug(model_name)
    csv_path = prediction_dir / f"{slug}.csv"
    partial_path = prediction_dir / f"{slug}.partial.csv"
    metadata_path = prediction_dir / f"{slug}.metadata.json"
    cache_dir = Path(settings["model_cache"]).expanduser().resolve()
    filename, expected_hash = CHECKPOINTS[model_name]
    checkpoint_path = cache_dir / filename
    # This seed controls inference machinery. It never changes the frozen weights.
    inference_seed = config["dataset"]["seeds"][0]
    started = time.perf_counter()
    metadata = {
        "status": "running",
        "model": model_name,
        "captions": CAPTIONS,
        "caption_counts": COUNTS,
        "score_type": "cosine_similarity",
        "prediction_rule": "argmax; ties choose the lowest count",
        "frozen_weights": True,
        "config_fingerprint": config_fingerprint(config),
        "manifest_sha256": sha256_file(output_dir / "dataset" / "manifest.jsonl"),
        "requested_device": settings["device"],
        "device": None,
        "hardware": {"platform": platform.platform(), "machine": platform.machine()},
        "seed_control": {
            "inference_seed": inference_seed,
            "dataset_seeds": config["dataset"]["seeds"],
            "libraries": ["random", "numpy", "torch"],
            "deterministic_algorithms": True,
            "cudnn_benchmark": False,
            "cross_device_identical_results_guaranteed": False,
        },
        "checkpoint": {
            "path": str(checkpoint_path),
            "expected_sha256": expected_hash,
            "sha256": None,
        },
        "batch_size": batch_size,
        "expected_images": len(records),
        "completed_images": 0,
        "started_at": _utc_now(),
    }
    torch = model = text_features = image_features = image_batch = tokens = None
    write_json(metadata_path, metadata)
    try:
        # Heavy packages are imported only when evaluation is actually requested.
        # The first clip.load call may download weights into the configured cache.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import clip
        import numpy as np
        import torch
        from PIL import Image

        device = _choose_device(torch, settings["device"])
        metadata["device"] = device
        metadata["torch_version"] = torch.__version__
        metadata["hardware"]["processor"] = processor_name()
        if device == "cuda":
            metadata["hardware"]["gpu"] = torch.cuda.get_device_name(0)
            metadata["hardware"]["cuda_version"] = torch.version.cuda
        elif device == "mps":
            metadata["hardware"]["gpu"] = f"{processor_name()} integrated GPU (MPS)"
        _set_inference_seed(torch, np, inference_seed)
        loading_started = time.perf_counter()
        model, preprocess = clip.load(
            model_name, device=device, jit=False, download_root=str(cache_dir)
        )
        # Official CLIP upcasts on CPU itself. MPS also uses float32 here because
        # half precision is not consistently supported for all CLIP operations.
        if device == "mps":
            model.float()
        model.eval()
        model.requires_grad_(False)
        metadata["model_load_seconds"] = time.perf_counter() - loading_started
        metadata["checkpoint"]["sha256"] = sha256_file(checkpoint_path)
        if metadata["checkpoint"]["sha256"] != expected_hash:
            raise ValueError(f"Unexpected checkpoint checksum: {checkpoint_path}")
        metadata["parameter_dtype"] = str(next(model.parameters()).dtype)
        write_json(metadata_path, metadata)

        # A token is a numeric representation of text. The same five captions
        # are encoded once and reused for every image and every condition.
        tokens = clip.tokenize(CAPTIONS).to(device)
        inference_started = time.perf_counter()
        with torch.inference_mode(), partial_path.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            text_features = model.encode_text(tokens).float()
            text_features = torch.nn.functional.normalize(text_features, dim=-1, eps=1e-12)

            for start in range(0, len(records), batch_size):
                batch_records = records[start:start + batch_size]
                prepared_images = []
                for record in batch_records:
                    with Image.open(output_dir / record["image_path"]) as image:
                        # Use the preprocessing returned with this model: resizing,
                        # cropping, and normalization are part of its input format.
                        prepared_images.append(preprocess(image.convert("RGB")))
                image_batch = torch.stack(prepared_images).to(device)
                image_features = model.encode_image(image_batch).float()
                image_features = torch.nn.functional.normalize(image_features, dim=-1, eps=1e-12)
                # Normalized vectors have length 1, so their dot product is cosine
                # similarity. These five scores are not calibrated probabilities.
                similarities = (image_features @ text_features.T).cpu()
                if not torch.isfinite(similarities).all().item():
                    raise RuntimeError("CLIP produced a non-finite similarity score")
                predictions = similarities.argmax(dim=1).tolist()
                for record, predicted_index, scores in zip(
                    batch_records, predictions, similarities.tolist()
                ):
                    predicted_count = COUNTS[predicted_index]
                    row = {key: record[key] for key in CSV_FIELDS[:8]}
                    row.update({
                        "model": model_name,
                        "predicted_count": predicted_count,
                        "correct": int(predicted_count == record["count"]),
                        **{f"score_{count}": score for count, score in zip(COUNTS, scores)},
                    })
                    writer.writerow(row)
                handle.flush()
                metadata["completed_images"] += len(batch_records)
                write_json(metadata_path, metadata)
                print(f"{model_name}: {metadata['completed_images']}/{len(records)} images", flush=True)

        metadata["inference_seconds"] = time.perf_counter() - inference_started
        # An unfinished file retains .partial.csv, so analysis cannot mistake an
        # interrupted model evaluation for complete results.
        partial_path.rename(csv_path)
        metadata["status"] = "completed"
        metadata["predictions_file"] = str(csv_path.relative_to(output_dir))
    except BaseException as error:
        # Keyboard interrupts are also recorded; partial rows remain for diagnosis.
        metadata["status"] = "failed"
        metadata["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        metadata["finished_at"] = _utc_now()
        metadata["elapsed_seconds"] = time.perf_counter() - started
        write_json(metadata_path, metadata)
        model = text_features = image_features = image_batch = tokens = None
        gc.collect()
        if torch is not None and metadata["device"] == "cuda":
            torch.cuda.empty_cache()
        if torch is not None and metadata["device"] == "mps" and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()


def evaluate_models(config: dict, output_dir: Path) -> None:
    """Evaluate each requested model, saving one prediction row per image."""
    output_dir = Path(output_dir).resolve()
    settings = config["evaluation"]
    if config["dataset"]["counts"] != COUNTS:
        raise ValueError("This experiment requires counts [1, 2, 3, 4, 5]")
    models = settings["models"]
    if not models or len(models) != len(set(models)):
        raise ValueError("evaluation.models must contain unique model names")
    if any(model not in CHECKPOINTS for model in models):
        raise ValueError(f"Supported official models are {list(CHECKPOINTS)}")
    batch_size = settings["batch_size"]
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("evaluation.batch_size must be a positive integer")
    prediction_dir = output_dir / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    # Refuse both completed and partial outputs. A new run directory preserves
    # previous experiments and avoids mixing results from different settings.
    for model_name in models:
        slug = _model_slug(model_name)
        for suffix in (".csv", ".partial.csv", ".metadata.json"):
            path = prediction_dir / f"{slug}{suffix}"
            if path.exists():
                raise FileExistsError(f"Evaluation output already exists: {path}. Use a fresh run directory.")
    records = _read_manifest(output_dir, config)
    for model_name in models:
        _evaluate_one_model(model_name, config, output_dir, records)
