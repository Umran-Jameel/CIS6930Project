"""Build report evidence from the saved run, without loading or running CLIP.

The main tables reproduce the existing analysis. The counts-2-to-5 slice is
explicitly post hoc: we noticed the single-circle pattern after seeing results.
It keeps the original five candidate captions and every saved prediction.

Run from the repository root: .venv/bin/python report/prepare_report.py
"""

from __future__ import annotations

import csv
from collections import defaultdict, deque
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from generate import _render  # Use the original renderer, then verify PNG hashes.

REPORT = ROOT / "report"
SNAPSHOT = ROOT / "results/2026-10-22"
MODELS = {"ViT-B/32": "vit_b_32", "ViT-L/14": "vit_l_14"}
SEEDS = (17, 29, 43)
CONDITIONS = "ABCD"


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def mean_sd(values):
    return {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}


def formatted(values, signed=False):
    """Values are already percentages or percentage points, never fractions."""
    result = mean_sd(values)
    value = format(result["mean"], "+.2f" if signed else ".2f")
    return f"${value} \\pm {result['sample_sd']:.2f}$"


def write_table(name, header, rows):
    lines = [r"\begin{tabular}{lrr}", r"\toprule", header + r" \\", r"\midrule"]
    lines += [" & ".join(row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (REPORT / "tables" / name).write_text("\n".join(lines) + "\n")


def save_figure(fig, name):
    # Vector PDF keeps axes/text sharp in the report. PNG is a convenient preview.
    for suffix in ("pdf", "png"):
        kwargs = {"metadata": {"CreationDate": None, "ModDate": None}} if suffix == "pdf" else {}
        fig.savefig(REPORT / "figures" / f"{name}.{suffix}", dpi=220,
                    bbox_inches="tight", pad_inches=0.03, **kwargs)
    plt.close(fig)


def main():
    for directory in ("figures", "tables"):
        (REPORT / directory).mkdir(exist_ok=True)
    # Verify the archived inputs before using them as report evidence.
    for line in (SNAPSHOT / "SHA256SUMS").read_text().splitlines():
        expected, relative = line.split(maxsplit=1)
        actual = hashlib.sha256((SNAPSHOT / relative.lstrip(" *")).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Snapshot checksum mismatch: {relative}")
    with gzip.open(SNAPSHOT / "dataset/manifest.jsonl.gz", "rt") as handle:
        manifest = {row["image_id"]: row for row in map(json.loads, handle)}
    predictions = {}
    for model, slug in MODELS.items():
        rows = read_csv(SNAPSHOT / "predictions" / f"{slug}.csv.gz")
        if len(rows) != 6000 or {r["image_id"] for r in rows} != set(manifest):
            raise ValueError(f"Incomplete saved predictions for {model}")
        for row in rows:
            scores = [float(row[f"score_{n}"]) for n in range(1, 6)]
            chosen = max(range(5), key=lambda i: scores[i]) + 1
            if chosen != int(row["predicted_count"]) or int(row["correct"]) != int(chosen == int(row["count"])):
                raise ValueError(f"Invalid saved score/label: {row['image_id']}")
        predictions[model] = rows

    def accuracy(model, condition, seed, counts=range(1, 6)):
        rows = [r for r in predictions[model] if r["condition"] == condition
                and int(r["seed"]) == seed and int(r["count"]) in counts]
        expected = 100 * len(counts)
        if len(rows) != expected:
            raise ValueError("Unexpected number of observations in report cell")
        return 100 * sum(int(r["correct"]) for r in rows) / len(rows)

    main_acc = {m: {c: [accuracy(m, c, s) for s in SEEDS] for c in CONDITIONS} for m in MODELS}
    secondary = {m: {c: [accuracy(m, c, s, range(2, 6)) for s in SEEDS] for c in CONDITIONS} for m in MODELS}
    # Independently reproduce the committed primary summary, rather than silently
    # changing the report if an input file unexpectedly differs.
    for row in read_csv(SNAPSHOT / "analysis/summary.csv"):
        result = mean_sd(main_acc[row["model"]][row["condition"]])
        assert abs(result["mean"] - 100 * float(row["mean_accuracy"])) < 1e-10
        assert abs(result["sample_sd"] - 100 * float(row["std_accuracy"])) < 1e-10

    effects = {}
    for model in MODELS:
        a = main_acc[model]
        effects[model] = {f"{c}-A": [x-y for x, y in zip(a[c], a["A"])] for c in "BCD"}
        effects[model]["D-B-C+A"] = [a["D"][i]-a["B"][i]-a["C"][i]+a["A"][i] for i in range(3)]
    write_table("accuracy.tex", r"Condition & ViT-B/32 & ViT-L/14",
                [[c, *(formatted(main_acc[m][c]) for m in MODELS)] for c in CONDITIONS]
                + [["Uniform random", "$20.00$", "$20.00$"]])
    write_table("effects.tex", r"Contrast (pp) & ViT-B/32 & ViT-L/14",
                [[f"${contrast}$", *(formatted(effects[m][contrast], True) for m in MODELS)]
                 for contrast in ("B-A", "C-A", "D-A", "D-B-C+A")])
    write_table("secondary.tex", r"Counts 2--5 & ViT-B/32 & ViT-L/14",
                [[c, *(formatted(secondary[m][c]) for m in MODELS)] for c in CONDITIONS]
                + [["$B-A$ (pp)", *(formatted([b-a for b, a in zip(secondary[m]["B"], secondary[m]["A"])], True) for m in MODELS)]])

    # Save every secondary seed value, so readers can check its sample SD.
    with (REPORT / "secondary_per_seed.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "seed", "true_counts", "candidate_counts", "A_percent", "B_percent", "C_percent", "D_percent", "B_minus_A_pp", "C_minus_A_pp"])
        for model in MODELS:
            for i, seed in enumerate(SEEDS):
                a = secondary[model]
                writer.writerow([model, seed, "2-5", "1-5", *(a[c][i] for c in CONDITIONS), a["B"][i]-a["A"][i], a["C"][i]-a["A"][i]])

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                         "pdf.fonttype": 42, "ps.fonttype": 42})

    def image_from_record(image_id):
        row = manifest[image_id]
        circles = row["circles"]
        image, _ = _render([(c["x"], c["y"]) for c in circles],
                           [c["radius"] for c in circles], row["foreground"],
                           row["background"], 224, 4)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        if hashlib.sha256(buffer.getvalue()).hexdigest() != row["image_sha256"]:
            raise ValueError("Example rendering differs from the evaluated PNG; use the recorded Pillow version")
        return image

    # Reproduce the area statistics quoted in the report from the manifest.
    # The image audit reconstructs a fixed sample and checks exact saved hashes
    # before counting connected foreground regions. It never asks CLIP to predict.
    groups = defaultdict(list)
    continuous_errors = []
    checked_images = 0
    for image_id, row in manifest.items():
        target_area = math.pi * int(row["count"]) * 16**2
        area = math.pi * math.fsum(c["radius"]**2 for c in row["circles"])
        continuous_errors.append(abs(area-target_area) / target_area)
        groups[row["pair_id"]].append(row["raster_foreground_pixels"] / target_area)
        if int(row["pair_id"].rsplit("example", 1)[1]) % 10:
            continue
        pixels = np.asarray(image_from_record(image_id), dtype=float)
        background = np.asarray(row["background"], dtype=float)
        direction = background - np.asarray(row["foreground"], dtype=float)
        coverage = ((background-pixels) * direction).sum(axis=2) / (direction**2).sum()
        foreground = coverage >= 0.5
        components = 0
        for y, x in zip(*np.nonzero(foreground)):
            if not foreground[y, x]:
                continue
            components += 1
            queue = deque([(y, x)])
            foreground[y, x] = False
            while queue:
                cy, cx = queue.popleft()
                for ny, nx in ((cy-1, cx), (cy+1, cx), (cy, cx-1), (cy, cx+1)):
                    if 0 <= ny < 224 and 0 <= nx < 224 and foreground[ny, nx]:
                        foreground[ny, nx] = False
                        queue.append((ny, nx))
        if components != int(row["count"]):
            raise ValueError(f"Rendered component count mismatch: {image_id}")
        checked_images += 1
    assert checked_images == 600
    spreads = [100*(max(values)-min(values)) for values in groups.values()]
    audit = {
        "checked_rendered_images": checked_images,
        "sample_rule": "example indices 0,10,...,90 in each seed/count/condition",
        "coverage_threshold": 0.5,
        "component_neighbors": 4,
        "max_relative_continuous_area_error": max(continuous_errors),
        "mean_within_quartet_raster_spread_percent": statistics.mean(spreads),
        "max_within_quartet_raster_spread_percent": max(spreads),
        "unique_png_hashes": len({r["image_sha256"] for r in manifest.values()}),
    }

    # Fixed seed/count/index, chosen without ranking model errors or score gaps.
    example_group = "seed17_count2_example0000"
    fig, axes = plt.subplots(1, 4, figsize=(7, 1.85))
    labels = ["A: grid / equal", "B: random / equal", "C: grid / variable", "D: random / variable"]
    for ax, c, label in zip(axes, CONDITIONS, labels):
        ax.imshow(image_from_record(f"{example_group}_{c}"))
        ax.set_title(label, fontsize=9); ax.axis("off")
    fig.tight_layout(pad=0.1)
    save_figure(fig, "conditions")

    fig, axes = plt.subplots(1, 2, figsize=(7, 2.55), sharey=True)
    colors = ["#1b6b9c", "#bc4b2e", "#279061", "#9255a2"]
    per_count = {}
    for ax, model in zip(axes, MODELS):
        per_count[model] = {}
        for c, color, marker in zip(CONDITIONS, colors, ["o", "s", "^", "D"]):
            values = np.array([[accuracy(model, c, s, [n]) for s in SEEDS] for n in range(1, 6)])
            per_count[model][c] = values.mean(axis=1).tolist()
            ax.errorbar(range(1, 6), values.mean(axis=1), yerr=values.std(axis=1, ddof=1),
                        label=c, color=color, marker=marker, linewidth=1.2, markersize=4, capsize=2)
        ax.axhline(20, color="0.65", linestyle=":", linewidth=1)
        ax.set(title=model, xlabel="True count", xticks=range(1, 6), ylim=(-4, 105))
        ax.grid(axis="y", alpha=.15); ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Accuracy (%)")
    axes[1].legend(ncol=4, loc="lower center", bbox_to_anchor=(-.08, 1.12), frameon=False)
    fig.tight_layout(pad=.4)
    save_figure(fig, "per_count")

    matrices = {}
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.65))
    for ax, model in zip(axes, MODELS):
        matrix = np.zeros((5, 5), dtype=int)
        for row in predictions[model]:
            if row["condition"] == "A":
                matrix[int(row["count"])-1, int(row["predicted_count"])-1] += 1
        matrices[model] = matrix.tolist()
        percentages = matrix / matrix.sum(axis=1, keepdims=True) * 100
        ax.imshow(percentages, cmap="Blues", vmin=0, vmax=100)
        for y in range(5):
            for x in range(5):
                value = percentages[y, x]
                ax.text(x, y, f"{value:.1f}", ha="center", va="center", fontsize=8,
                        color="white" if value > 55 else "#18232b")
        ax.set(title=f"{model} / A", xlabel="Predicted count", ylabel="True count",
               xticks=range(5), xticklabels=range(1,6), yticks=range(5), yticklabels=range(1,6))
    fig.tight_layout(pad=.35)
    save_figure(fig, "confusion_baseline")

    selected = []
    fig, axes = plt.subplots(1, 4, figsize=(7, 2.1))
    for col, (model, count, condition) in enumerate([
        ("ViT-B/32", 2, "A"), ("ViT-B/32", 2, "B"),
        ("ViT-L/14", 1, "A"), ("ViT-L/14", 1, "B")]):
        image_id = f"seed17_count{count}_example0000_{condition}"
        row = next(r for r in predictions[model] if r["image_id"] == image_id)
        selected.append(row)
        ax = axes[col]; ax.imshow(image_from_record(image_id)); ax.axis("off")
        ax.set_title(f"{model} / {condition}\nTrue {count}; predicted {row['predicted_count']}", fontsize=9)
    fig.tight_layout(pad=.15)
    save_figure(fig, "failures")

    evidence = {
        "primary_accuracy_percent_by_seed": main_acc,
        "primary_effects_pp_by_seed": effects,
        "post_hoc_counts_2_to_5_accuracy_percent_by_seed": secondary,
        "post_hoc_candidate_counts_unchanged": [1, 2, 3, 4, 5],
        "seed_order": SEEDS,
        "per_count_accuracy_percent": per_count,
        "baseline_confusion_counts": matrices,
        "selected_failure_examples": selected,
        "report_data_audit": audit,
        "selection_rule": "seed17, example0000 for count2 B/32 and count1 L/14; show A/B; illustrative, not random error sampling",
        "snapshot_sha256sums_sha256": hashlib.sha256((SNAPSHOT / "SHA256SUMS").read_bytes()).hexdigest(),
        "report_analysis_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (REPORT / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print("Verified snapshot checksums and 12,000 saved predictions; reproduced main tables.")
    print("Verified 600 rendered counts and hashes; reproduced the reported raster-area statistics.")
    print("Wrote four figure pairs, three LaTeX tables, and explicit post hoc evidence; no inference run.")


if __name__ == "__main__":
    main()
