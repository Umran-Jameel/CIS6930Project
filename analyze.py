"""Turn saved CLIP scores into tables, figures, and inspectable examples.

This stage never loads a model. Recreate analysis with:
    python analyze.py outputs/full
"""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

from common import CONDITIONS, config_fingerprint, load_config, model_slug
from common import sha256_file, write_json


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def average_and_sd(values: list[float]) -> tuple[float, float | None]:
    # Sample SD uses n-1 in the denominator. One seed cannot estimate variation;
    # reporting 0 in that case would suggest false certainty.
    return mean(values), stdev(values) if len(values) > 1 else None


def read_predictions(output_dir: Path, config: dict) -> list[dict]:
    """Reject partial/mismatched results before computing report numbers."""
    manifest_path = output_dir / "dataset/manifest.jsonl"
    records = [json.loads(line) for line in manifest_path.read_text().splitlines() if line.strip()]
    manifest = {row["image_id"]: row for row in records}
    settings = config["dataset"]
    expected = len(settings["seeds"]) * 5 * 4 * settings["images_per_count"]
    if len(manifest) != len(records) or len(manifest) != expected:
        raise ValueError("The manifest has duplicate IDs or an unexpected number of images.")
    cells = defaultdict(int)
    for row in records:
        cells[(row["seed"], row["condition"], row["count"])] += 1
    expected_cells = {(seed, condition, count) for seed in settings["seeds"]
                      for condition in CONDITIONS for count in settings["counts"]}
    if set(cells) != expected_cells or any(n != settings["images_per_count"] for n in cells.values()):
        raise ValueError("The manifest does not contain every balanced seed/condition/count cell.")
    rows = []
    for model in config["evaluation"]["models"]:
        stem = output_dir / "predictions" / model_slug(model)
        metadata = json.loads(stem.with_suffix(".metadata.json").read_text())
        if (metadata["status"] != "completed"
                or metadata["manifest_sha256"] != sha256_file(manifest_path)
                or metadata["config_fingerprint"] != config_fingerprint(config)):
            raise ValueError(f"Incomplete evaluation or mismatched provenance for {model}.")
        seen = set()
        with stem.with_suffix(".csv").open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                image_id = row["image_id"]
                if image_id in seen or image_id not in manifest or row["model"] != model:
                    raise ValueError(f"Duplicate/unknown image or wrong model in {stem.name}.")
                seen.add(image_id)
                truth = manifest[image_id]
                for field in ("pair_id", "image_path", "seed", "count", "condition", "layout", "size"):
                    if str(truth[field]) != row[field]:
                        raise ValueError(f"Prediction metadata differs from the manifest: {image_id}, {field}")
                for field in ("seed", "count", "predicted_count", "correct"):
                    row[field] = int(row[field])
                scores = [float(row[f"score_{count}"]) for count in range(1, 6)]
                if any(not math.isfinite(score) or abs(score) > 1.0001 for score in scores):
                    raise ValueError(f"Invalid cosine score for {image_id}.")
                predicted = max(range(1, 6), key=lambda count: scores[count - 1])
                if row["predicted_count"] != predicted or row["correct"] != int(predicted == row["count"]):
                    raise ValueError(f"Incorrect argmax or correctness flag for {image_id}.")
                rows.append(row)
        if seen != set(manifest):
            raise ValueError(f"{model} does not have exactly one prediction for every image.")
    return rows


def compute_tables(rows: list[dict]) -> dict[str, list[dict]]:
    """Metrics use equal-weight dataset seeds, never treat images as new seeds."""
    groups = defaultdict(list)
    count_groups = defaultdict(list)
    for row in rows:
        groups[(row["model"], row["seed"], row["condition"])].append(row["correct"])
        count_groups[(row["model"], row["seed"], row["condition"], row["count"])].append(row["correct"])
    per_seed = [{"model": model, "seed": seed, "condition": condition,
                 "n": len(values), "correct": sum(values), "accuracy": mean(values)}
                for (model, seed, condition), values in sorted(groups.items())]
    per_count = [{"model": model, "seed": seed, "condition": condition, "count": count,
                  "n": len(values), "correct": sum(values), "accuracy": mean(values)}
                 for (model, seed, condition, count), values in sorted(count_groups.items())]
    accuracy = {(r["model"], r["seed"], r["condition"]): r["accuracy"] for r in per_seed}
    summary = []
    effect_rows = []
    effect_summary = []
    for model in sorted({row["model"] for row in rows}):
        seeds = sorted({row["seed"] for row in rows if row["model"] == model})
        for condition in CONDITIONS:
            values = [accuracy[(model, seed, condition)] for seed in seeds]
            avg, sd = average_and_sd(values)
            summary.append({"model": model, "condition": condition, "n_seeds": len(seeds),
                            "mean_accuracy": avg, "std_accuracy": sd, "chance_accuracy": 0.2})
        for comparison, condition in [("layout_B_minus_A", "B"), ("size_C_minus_A", "C"),
                                      ("combined_D_minus_A", "D"), ("interaction_D_minus_B_minus_C_plus_A", None)]:
            values = []
            for seed in seeds:
                a = accuracy[(model, seed, "A")]
                if condition:
                    delta = accuracy[(model, seed, condition)] - a
                else:
                    delta = (accuracy[(model, seed, "D")] - accuracy[(model, seed, "B")]
                             - accuracy[(model, seed, "C")] + a)
                values.append(delta)
                effect_rows.append({"model": model, "seed": seed, "comparison": comparison, "delta": delta})
            avg, sd = average_and_sd(values)
            effect_summary.append({"model": model, "comparison": comparison, "n_seeds": len(seeds),
                                   "mean_delta": avg, "std_delta": sd,
                                   "negative_in_every_seed": all(delta < 0 for delta in values)})
    return {"per_seed": per_seed, "per_count": per_count, "summary": summary,
            "effects_per_seed": effect_rows, "effects_summary": effect_summary}


def make_figures(rows: list[dict], tables: dict, destination: Path, counts: list[int]) -> None:
    import matplotlib
    matplotlib.use("Agg")  # Save figures without opening a graphical window (works on Colab too).
    import matplotlib.pyplot as plt

    models = sorted({row["model"] for row in rows})
    figure, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 4), squeeze=False)
    for axis, model in zip(axes[0], models):
        selected = [row for row in tables["summary"] if row["model"] == model]
        axis.bar(range(4), [100 * r["mean_accuracy"] for r in selected], color="#4477AA")
        for x, row in enumerate(selected):
            if row["std_accuracy"] is not None:
                axis.errorbar(x, 100 * row["mean_accuracy"], yerr=100 * row["std_accuracy"],
                              color="black", capsize=4, fmt="none")
        axis.axhline(20, color="gray", linestyle="--", label="Uniform chance (20%)")
        axis.set(xticks=range(4), xticklabels=[f"{c}\n{CONDITIONS[c]}" for c in CONDITIONS],
                 ylabel="Counting accuracy (%)", ylim=(0, 105), title=model)
        axis.legend(fontsize=8)
    if len({row["seed"] for row in rows}) > 1:
        figure.suptitle("Mean accuracy; error bars = sample SD across dataset seeds")
    else:
        figure.suptitle("Counting accuracy (one dataset seed; SD unavailable)")
    figure.tight_layout()
    figure.savefig(destination / "accuracy.png", dpi=180)
    figure.savefig(destination / "accuracy.pdf")
    plt.close(figure)

    for model in models:
        slug = model_slug(model)
        figure, axes = plt.subplots(1, 4, figsize=(14, 3.8), squeeze=False)
        for axis, condition in zip(axes[0], CONDITIONS):
            matrix = [[0] * 5 for _ in counts]
            for row in rows:
                if row["model"] == model and row["condition"] == condition:
                    matrix[row["count"] - 1][row["predicted_count"] - 1] += 1
            matrix_rows = [{"true_count": count, **{f"predicted_{p}": matrix[count - 1][p - 1] for p in counts}}
                           for count in counts]
            write_csv(destination / f"confusion_{slug}_{condition}.csv", matrix_rows)
            normalized = [[value / sum(line) for value in line] for line in matrix]
            axis.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
            for y in range(5):
                for x in range(5):
                    value = normalized[y][x]
                    axis.text(x, y, f"{100 * value:.0f}", ha="center", va="center",
                              color="white" if value > 0.5 else "black", fontsize=8)
            axis.set(xticks=range(5), xticklabels=counts, yticks=range(5), yticklabels=counts,
                     xlabel="Predicted count", ylabel="True count", title=f"{condition}: {CONDITIONS[condition]}")
        figure.suptitle(f"{model}: confusion matrices (% within true count; seeds pooled)")
        figure.tight_layout()
        # Square heatmaps can push their labels below a short, wide figure.
        # Include all labels when determining the exported image's bounds.
        figure.savefig(destination / f"confusion_{slug}.png", dpi=180, bbox_inches="tight", pad_inches=0.15)
        figure.savefig(destination / f"confusion_{slug}.pdf", bbox_inches="tight", pad_inches=0.15)
        plt.close(figure)

        figure, axis = plt.subplots(figsize=(6, 4))
        for condition in CONDITIONS:
            values, spreads = [], []
            for count in counts:
                accuracies = [r["accuracy"] for r in tables["per_count"]
                              if r["model"] == model and r["condition"] == condition and r["count"] == count]
                avg, sd = average_and_sd(accuracies)
                values.append(100 * avg)
                spreads.append(100 * sd if sd is not None else 0)
            n_seeds = len({r["seed"] for r in rows if r["model"] == model})
            axis.errorbar(counts, values, yerr=spreads if n_seeds > 1 else None,
                          marker="o", capsize=3, label=condition)
        axis.axhline(20, color="gray", linestyle="--")
        axis.set(xticks=counts, xlabel="True count", ylabel="Accuracy (%)", ylim=(-5, 105),
                 title=f"{model}: per-count mean" + (" and dataset-seed SD" if n_seeds > 1 else " (one seed; SD unavailable)"))
        axis.legend(title="Condition")
        figure.tight_layout()
        figure.savefig(destination / f"per_count_{slug}.png", dpi=180)
        plt.close(figure)


def save_examples(rows: list[dict], output_dir: Path, destination: Path, limit: int) -> None:
    import matplotlib.pyplot as plt
    from PIL import Image

    selected = []
    for model in sorted({r["model"] for r in rows}):
        for condition in CONDITIONS:
            for count in range(1, 6):
                for correct in (0, 1):
                    candidates = sorted((r for r in rows if r["model"] == model
                                         and r["condition"] == condition and r["count"] == count
                                         and r["correct"] == correct), key=lambda r: r["image_id"])
                    selected.extend(candidates[:limit])
    # Examples are selected by ID, not by confidence or visual appeal. Keep both
    # correct and incorrect predictions so this gallery is not an accuracy claim.
    write_csv(destination / "examples.csv", selected, fields=list(rows[0]))
    for model in sorted({r["model"] for r in rows}):
        for correct, label in [(0, "failures"), (1, "correct")]:
            examples = [r for r in selected if r["model"] == model and r["correct"] == correct]
            if not examples:
                continue
            # Split galleries into readable pages instead of shrinking 40 images.
            for start in range(0, len(examples), 12):
                page = examples[start:start + 12]
                figure, axes = plt.subplots(math.ceil(len(page) / 4), 4,
                                            figsize=(10, 2.8 * math.ceil(len(page) / 4)), squeeze=False)
                for axis in axes.flat:
                    axis.axis("off")
                for axis, row in zip(axes.flat, page):
                    with Image.open(output_dir / row["image_path"]) as image:
                        axis.imshow(image)
                    axis.set_title(f"{row['condition']} | true {row['count']}, predicted {row['predicted_count']}\n"
                                   f"seed {row['seed']} | {row['pair_id']}", fontsize=7)
                figure.suptitle(f"{model}: {label} examples (deterministic selection)")
                figure.tight_layout()
                figure.savefig(destination / f"{label}_{model_slug(model)}_{start // 12 + 1}.png", dpi=150)
                plt.close(figure)


def format_percent(avg: float, sd: float | None) -> str:
    spread = f"{100 * sd:.2f}" if sd is not None else "N/A (one seed)"
    return f"{100 * avg:.2f} +/- {spread}"


def analyze_results(output_dir: Path) -> None:
    output_dir = Path(output_dir).resolve()
    config = load_config(output_dir / "config.json")
    rows = read_predictions(output_dir, config)
    tables = compute_tables(rows)
    destination = output_dir / "analysis"
    destination.mkdir(exist_ok=True)
    write_json(destination / "status.json", {"status": "running"})
    for name, table in tables.items():
        write_csv(destination / f"{name}.csv", table)
    summary = {"accuracy": tables["summary"], "effects": tables["effects_summary"],
               "units": "fractions; multiply by 100 for percent or percentage-point effects",
               "uncertainty": "sample SD across dataset seeds; not a confidence interval"}
    write_json(destination / "summary.json", summary)
    make_figures(rows, tables, destination, config["dataset"]["counts"])
    save_examples(rows, output_dir, destination, config["analysis"]["examples_per_group"])
    lines = ["# Results from this run", "", "All accuracies are percentages. +/- denotes sample SD across dataset seeds.",
             "One seed has no estimated SD. These are frozen-model evaluation seeds, not training seeds.", "",
             "| Model | Condition | Seeds | Accuracy (%) |", "| --- | --- | --- | --- |"]
    for row in tables["summary"]:
        lines.append(f"| {row['model']} | {row['condition']} ({CONDITIONS[row['condition']]}) | "
                     f"{row['n_seeds']} | {format_percent(row['mean_accuracy'], row['std_accuracy'])} |")
    lines += ["", "Uniform random prediction has expected accuracy 20% on five balanced classes.", "",
              "| Model | Comparison | Mean +/- SD (percentage points) | Negative in every seed? |",
              "| --- | --- | --- | --- |"]
    for row in tables["effects_summary"]:
        lines.append(f"| {row['model']} | {row['comparison']} | "
                     f"{format_percent(row['mean_delta'], row['std_delta'])} | {row['negative_in_every_seed']} |")
    lines += ["", "Primary comparisons are B-A (layout) and C-A (size). SD is computed on the paired",
              "per-seed differences, not by combining the two conditions' SDs. The interaction is",
              "D-B-C+A; it is exploratory. For B-A, C-A, and D-A, negative values mean lower",
              "accuracy than A. A negative interaction means the combined effect is more negative",
              "than the sum of the separate layout and size effects.", "",
              "Inspect per_seed.csv and the primary effects before interpreting the hypothesis.",
              "A negative mean alone does not establish a consistent effect or statistical significance.",
              "For count one, preserving total circle area makes the size manipulation identical.",
              "Continuous circle area is controlled; rasterized pixel areas can differ slightly.",
              "The conclusions apply to this synthetic circle probe, not all visual counting tasks.", "",
              "Confusion CSVs contain counts; heatmaps show row percentages, pooled across dataset seeds.",
              "examples.csv and the galleries select examples deterministically by ID within each",
              "model/condition/count/correctness group. They illustrate errors rather than estimate their frequency.", ""]
    (destination / "results.md").write_text("\n".join(lines))
    write_json(destination / "status.json", {
        "status": "completed", "prediction_rows": len(rows),
        "analysis_source_sha256": sha256_file(Path(__file__)),
        "config_fingerprint": config_fingerprint(config),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Existing run directory containing config.json and predictions/.")
    analyze_results(parser.parse_args().output_dir)
