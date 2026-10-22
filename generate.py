"""Create the project's small, fully synthetic circle-counting dataset.

Each example is a *matched group* of four images. We change layout and circle
size independently, while keeping the count, colors, and total circle area the
same. This makes differences in CLIP's predictions easier to interpret.

This module only defines functions; importing it does not generate any images.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw


# Fractions of the image width/height. A fixed layout is reused for every image
# with that count, rather than being drawn randomly again for each example.
FIXED_CENTERS = {
    1: [(0.50, 0.50)],
    2: [(0.30, 0.50), (0.70, 0.50)],
    3: [(0.50, 0.29), (0.28, 0.70), (0.72, 0.70)],
    4: [(0.29, 0.29), (0.71, 0.29), (0.29, 0.71), (0.71, 0.71)],
    5: [(0.25, 0.25), (0.75, 0.25), (0.50, 0.50),
        (0.25, 0.75), (0.75, 0.75)],
}

CONDITIONS = {
    "A": ("fixed", "constant"),
    "B": ("random", "constant"),
    "C": ("fixed", "variable"),
    "D": ("random", "variable"),
}


def _random_stream(seed: int, index: int, purpose: str, count: int = 0) -> random.Random:
    """Give each example its own reproducible random stream.

    Python's built-in hash() can change between processes. SHA-256 gives us a
    stable seed instead. Separate streams mean sampling colors cannot disturb
    the positions or radii when we edit another part of the generator.
    """
    key = f"circles-v1:{seed}:{index}:{purpose}:{count}".encode("utf-8")
    return random.Random(int.from_bytes(hashlib.sha256(key).digest(), "big"))


def _settings(config: dict) -> dict:
    """Validate generator settings before creating files."""
    source = config.get("dataset", config)
    settings = {
        "counts": source.get("counts", [1, 2, 3, 4, 5]),
        "seeds": source.get("seeds", [0, 1, 2]),
        "images_per_count": source.get("images_per_count", 100),
        "image_size": source.get("image_size", 224),
        "base_radius": source.get("base_radius", 16.0),
        "variable_radius_range": source.get("variable_radius_range", [0.65, 1.35]),
        "min_gap": source.get("min_gap", 4.0),
        "antialias": source.get("antialias", 4),
    }
    counts, seeds = settings["counts"], settings["seeds"]
    if not isinstance(counts, list) or not counts or any(
        type(count) is not int or count not in FIXED_CENTERS for count in counts
    ):
        raise ValueError("dataset.counts must be a nonempty list of integers from 1 to 5.")
    if len(set(counts)) != len(counts):
        raise ValueError("dataset.counts must not contain duplicates.")
    if not isinstance(seeds, list) or not seeds or any(type(seed) is not int for seed in seeds):
        raise ValueError("dataset.seeds must be a nonempty list of integers.")
    if len(set(seeds)) != len(seeds):
        raise ValueError("dataset.seeds must not contain duplicates.")
    for name in ("images_per_count", "image_size", "antialias"):
        if type(settings[name]) is not int or settings[name] < 1:
            raise ValueError(f"dataset.{name} must be a positive integer.")
    for name in ("base_radius", "min_gap"):
        value = settings[name]
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            raise ValueError(f"dataset.{name} must be a finite number.")
        settings[name] = float(value)
    if settings["base_radius"] <= 0 or settings["min_gap"] < 0:
        raise ValueError("base_radius must be positive, and min_gap must be nonnegative.")
    radius_range = settings["variable_radius_range"]
    if not isinstance(radius_range, (list, tuple)) or len(radius_range) != 2 or any(
        not isinstance(value, (int, float)) or isinstance(value, bool)
        or not math.isfinite(value) for value in radius_range
    ):
        raise ValueError("variable_radius_range must contain two finite positive numbers.")
    low, high = map(float, radius_range)
    if not 0 < low < high:
        raise ValueError("variable_radius_range must satisfy 0 < low < high.")
    settings["variable_radius_range"] = [low, high]

    # Check the largest radius normalization can produce, so an invalid fixed
    # layout fails before we start writing a partially generated dataset.
    for count in counts:
        largest = settings["base_radius"] * math.sqrt(
            count * high * high / (high * high + (count - 1) * low * low)
        )
        centers = [(x * settings["image_size"], y * settings["image_size"])
                   for x, y in FIXED_CENTERS[count]]
        _check_geometry(centers, [largest] * count, settings["image_size"], settings["min_gap"])
    return settings


def _check_geometry(centers: list, radii: list, image_size: int, min_gap: float) -> None:
    """Require every circle to fit, with at least min_gap between circles."""
    tolerance = 1e-8  # Floating-point calculations can introduce tiny roundoff.
    if len(centers) != len(radii):
        raise ValueError("Each circle needs exactly one center and one radius.")
    for index, ((x, y), radius) in enumerate(zip(centers, radii)):
        if min(x - radius, y - radius) < -tolerance or max(x + radius, y + radius) > image_size + tolerance:
            raise ValueError("A circle would extend outside the image; reduce base_radius.")
        for other in range(index):
            distance = math.dist((x, y), centers[other])
            if distance + tolerance < radius + radii[other] + min_gap:
                raise ValueError("Circles would overlap or violate min_gap; reduce base_radius or min_gap.")


def _random_centers(rng: random.Random, envelopes: list, image_size: int, min_gap: float) -> list:
    """Place circles using the larger radius needed in either size condition.

    Both B and D reuse these centers. Checking the larger radius of each circle
    ensures neither image contains overlap, even though their radii differ.
    """
    # Place larger circles first: they have fewer positions in which they fit.
    order = sorted(range(len(envelopes)), key=lambda index: envelopes[index], reverse=True)
    for _restart in range(100):
        centers = [None] * len(envelopes)
        placed = []
        for index in order:
            radius = envelopes[index]
            for _attempt in range(1000):
                candidate = (rng.uniform(radius, image_size - radius),
                             rng.uniform(radius, image_size - radius))
                if all(math.dist(candidate, centers[other]) >= radius + envelopes[other] + min_gap
                       for other in placed):
                    centers[index] = candidate
                    placed.append(index)
                    break
            else:
                break  # Retry this layout with a new first circle.
        else:
            _check_geometry(centers, envelopes, image_size, min_gap)
            return centers
    raise ValueError("Could not fit random circles. Reduce base_radius or min_gap.")


def _radii(rng: random.Random, count: int, base_radius: float, radius_range: list) -> list:
    """Vary individual sizes while preserving the sum of circle areas.

    Circle area is pi * radius**2. Multiplying all sampled weights by one scale
    factor makes sum(radius**2) equal count * base_radius**2. The configured
    range applies to weights BEFORE this normalization, not final radii.
    """
    if count == 1:
        # One circle cannot change size while its total area stays unchanged.
        return [base_radius]
    weights = [rng.uniform(*radius_range) for _ in range(count)]
    scale = base_radius * math.sqrt(count / math.fsum(weight * weight for weight in weights))
    return [weight * scale for weight in weights]


def _render(centers: list, radii: list, foreground: list, background: list,
            image_size: int, antialias: int) -> tuple[Image.Image, int]:
    """Draw large, then shrink for smooth circle edges (antialiasing)."""
    mask = Image.new("L", (image_size * antialias, image_size * antialias), 0)
    draw = ImageDraw.Draw(mask)
    for (x, y), radius in zip(centers, radii):
        draw.ellipse(((x - radius) * antialias, (y - radius) * antialias,
                      (x + radius) * antialias, (y + radius) * antialias), fill=255)
    if antialias > 1:
        mask = mask.resize((image_size, image_size), Image.Resampling.LANCZOS)
    image = Image.composite(Image.new("RGB", mask.size, tuple(foreground)),
                            Image.new("RGB", mask.size, tuple(background)), mask)
    # A pixel counts as foreground when at least half of it is covered. Raster
    # area is approximate: smooth edges cannot preserve continuous area exactly.
    foreground_pixels = sum(mask.histogram()[128:])
    return image, foreground_pixels


def generate_dataset(config: dict, output_dir: Path) -> Path:
    """Generate all four conditions and return the JSONL manifest path.

    Pass either the full project config (with a ``dataset`` section) or that
    section itself. Files are written under ``output_dir/dataset``. An existing
    nonempty dataset is rejected so a command cannot silently mix two runs.
    """
    settings = _settings(config)
    output_dir = Path(output_dir)
    dataset_dir = output_dir / "dataset"
    if dataset_dir.exists() and (not dataset_dir.is_dir() or any(dataset_dir.iterdir())):
        raise FileExistsError(f"Dataset already exists at {dataset_dir}. Choose a fresh output directory.")
    images_dir = dataset_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = dataset_dir / "manifest.jsonl"
    image_size = settings["image_size"]
    written = 0

    with manifest_path.open("w", encoding="utf-8") as manifest:
        for seed in settings["seeds"]:
            for count in settings["counts"]:
                for index in range(settings["images_per_count"]):
                    pair_id = f"seed{seed}_count{count}_example{index:04d}"
                    # Omitting count from this stream gives every count the same
                    # color distribution, so color cannot act as a count label.
                    color_rng = _random_stream(seed, index, "colors")
                    foreground = [color_rng.randint(20, 160) for _ in range(3)]
                    background = [color_rng.randint(225, 255) for _ in range(3)]
                    constant = [settings["base_radius"]] * count
                    variable = _radii(_random_stream(seed, index, "radii", count), count,
                                      settings["base_radius"], settings["variable_radius_range"])
                    envelopes = [max(a, b) for a, b in zip(constant, variable)]
                    fixed = [(x * image_size, y * image_size) for x, y in FIXED_CENTERS[count]]
                    random_centers = _random_centers(_random_stream(seed, index, "centers", count),
                                                     envelopes, image_size, settings["min_gap"])
                    target_area = math.pi * count * settings["base_radius"] ** 2
                    for condition, (layout, size) in CONDITIONS.items():
                        centers = fixed if layout == "fixed" else random_centers
                        radii = constant if size == "constant" else variable
                        _check_geometry(centers, radii, image_size, settings["min_gap"])
                        area = math.pi * math.fsum(radius ** 2 for radius in radii)
                        if not math.isclose(area, target_area, rel_tol=1e-12):
                            raise ValueError("Total circle area was not preserved within a matched group.")
                        image_id = f"{pair_id}_{condition}"
                        relative_path = Path("dataset") / "images" / f"seed{seed}" / condition / f"{image_id}.png"
                        image_path = output_dir / relative_path
                        image_path.parent.mkdir(parents=True, exist_ok=True)
                        image, pixel_area = _render(centers, radii, foreground, background,
                                                    image_size, settings["antialias"])
                        image.save(image_path, format="PNG")
                        row = {
                            "image_id": image_id,
                            "pair_id": pair_id,
                            "image_path": relative_path.as_posix(),
                            "seed": seed,
                            "count": count,
                            "condition": condition,
                            "layout": layout,
                            "size": size,
                            "foreground": foreground,
                            "background": background,
                            "circles": [{"x": x, "y": y, "radius": radius}
                                        for (x, y), radius in zip(centers, radii)],
                            "continuous_area": area,
                            "raster_foreground_pixels": pixel_area,
                            "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
                        }
                        manifest.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                        written += 1

    metadata = {
        "schema_version": 1,
        "generator_version": "circles-v1",
        "settings": settings,
        "conditions": {key: {"layout": value[0], "size": value[1]}
                       for key, value in CONDITIONS.items()},
        "image_count": written,
        "matched_group_count": written // len(CONDITIONS),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "license": "CC0-1.0",
        "external_assets": [],
        "notes": [
            "All four conditions in a matched group share count, colors, and continuous circle area.",
            "A/C share fixed centers; B/D share random centers. A/B share radii; C/D share radii.",
            "Colors are sampled by seed and example index, independently of count.",
            "With one circle, constant and variable size must be identical to preserve total area.",
            "Raster foreground area uses a 50% coverage threshold and is only approximately matched.",
            "Reproduce PNG hashes with the same Python and Pillow versions recorded by the run.",
        ],
    }
    (dataset_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    (dataset_dir / "README.md").write_text(_DATASET_README, encoding="utf-8")
    (dataset_dir / "LICENSE-CC0.txt").write_text(_CC0_NOTICE, encoding="utf-8")
    return manifest_path


_DATASET_README = """# Synthetic circle-counting dataset

These images were created locally with Pillow; no external images were used.
`manifest.jsonl` contains one JSON record per image. Paths in its `image_path`
field are relative to the experiment output directory (the parent of `dataset`).
`metadata.json` records settings, condition definitions, and a manifest checksum.

Each `pair_id` identifies four matched images:

| Condition | Layout | Circle sizes |
| --- | --- | --- |
| A | Fixed | Constant |
| B | Random | Constant |
| C | Fixed | Variable |
| D | Random | Variable |

Count, foreground/background colors, and total continuous circle area are shared
within each group. A/C share centers, B/D share centers, A/B share radii, and C/D
share radii. Every circle is inside the image; circles do not overlap. Random
centers are sampled against the larger radius needed in either size condition.
Fixed layouts depend on count and are reused across examples and dataset seeds.

Variable radii are normalized so their squared sum equals `count * base_radius²`.
The configured radius range describes the random weights before normalization.
At count one, area preservation forces constant and variable sizes to be the
same. Thus A=C and B=D for count one; these are intentional matched controls.
Different counts have different total areas, so this experiment does not remove
total area as a possible counting cue across counts.

Color sampling uses seed and example index, without count; every count receives
the same color distribution. Seeded sampling and per-image SHA-256 checksums
support reproducibility. Exact PNG bytes may depend on Pillow/Python versions.
Continuous areas match up to floating-point roundoff. Pixel areas only match
approximately because rasterization rounds edges; `raster_foreground_pixels`
counts pixels with at least 50% circle coverage before coloring.

All generated images and geometry records are dedicated to the public domain
under CC0 1.0. See `LICENSE-CC0.txt` for the notice and legal-code link.
"""

_CC0_NOTICE = """CC0 1.0 Universal (CC0 1.0) Public Domain Dedication

The synthetic images and geometry records produced by this generator are made
available under CC0 1.0 Universal. To the extent possible under law, the creator
waives copyright and related rights in these generated dataset artifacts.
The artifacts are provided without warranty.

Legal code: https://creativecommons.org/publicdomain/zero/1.0/legalcode

This notice applies to generated dataset artifacts. It does not assign a license
to the project's source code, third-party libraries, or pretrained model weights.
"""
