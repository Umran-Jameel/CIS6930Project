"""Small shared helpers for configuration and honest run records."""

import hashlib
import json
from pathlib import Path
import platform
import subprocess


ROOT = Path(__file__).resolve().parent
CONDITIONS = {"A": "Grid, constant", "B": "Random, constant",
              "C": "Grid, variable", "D": "Random, variable"}
CLIP_COMMIT = "a1d071733d7111c9c014f024669f959182114e33"


def processor_name() -> str:
    """Record the chip name; macOS otherwise reports only 'arm' or 'arm64'."""
    if platform.system() == "Darwin":
        try:
            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True,
                stderr=subprocess.DEVNULL, timeout=5,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor() or platform.machine()


def write_json(path: Path, data: dict) -> None:
    """Replace a JSON file atomically so an interruption does not truncate it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    """A checksum identifies the exact bytes of an image or model checkpoint."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def config_fingerprint(config: dict) -> str:
    encoded = json.dumps(config, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def load_config(path: Path) -> dict:
    config = json.loads(Path(path).read_text())
    validate_config(config)
    return config


def validate_config(config: dict) -> None:
    """Reject mistakes before generating data or downloading a large model."""
    import math

    data = config["dataset"]
    evaluation = config["evaluation"]
    if data["counts"] != [1, 2, 3, 4, 5]:
        raise ValueError("This protocol uses exactly the five counts [1, 2, 3, 4, 5].")
    seeds = data["seeds"]
    if (not isinstance(seeds, list) or not seeds
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Seeds must be distinct integers between 0 and 2**32 - 1.")
    for key in ("images_per_count", "image_size", "antialias"):
        if type(data[key]) is not int or data[key] <= 0:
            raise ValueError(f"dataset.{key} must be a positive integer.")
    if data["image_size"] != 224:
        raise ValueError("Use 224-pixel images for the proposed controlled probe.")
    for key in ("base_radius", "min_gap"):
        if not math.isfinite(data[key]) or data[key] <= 0:
            raise ValueError(f"dataset.{key} must be finite and positive.")
    low, high = data["variable_radius_range"]
    if not 0 < low < high or not all(map(math.isfinite, (low, high))):
        raise ValueError("variable_radius_range must contain two finite positive increasing values.")
    models = evaluation["models"]
    if (not models or len(set(models)) != len(models)
            or any(model not in ("ViT-B/32", "ViT-L/14", "ViT-B/16") for model in models)):
        raise ValueError("Choose distinct supported CLIP backbones: ViT-B/32, ViT-L/14, ViT-B/16.")
    if type(evaluation["batch_size"]) is not int or evaluation["batch_size"] <= 0:
        raise ValueError("batch_size must be a positive integer.")
    if evaluation["device"] not in ("auto", "cpu", "cuda", "mps"):
        raise ValueError("device must be auto, cpu, cuda, or mps.")
    examples = config["analysis"]["examples_per_group"]
    if type(examples) is not int or examples <= 0:
        raise ValueError("examples_per_group must be a positive integer.")


def model_slug(model: str) -> str:
    return model.lower().replace("-", "_").replace("/", "_")
