"""Compare a completed repeat run with the project's original evidence.

This uses only Python's standard library. It never imports the project pipeline,
loads a model, or changes either run. Example, from the original repository:

    python scripts/check_reproduction.py . ../Project_repro_2026-10-25 \
        --run full --output outputs/reproducibility_2026-10-25/full_audit.json

The full-run reference is the committed results/2026-10-22 snapshot. The smoke
reference is outputs/smoke, because smoke predictions were not archived in Git.
Image and prediction bytes must match exactly. A small arithmetic tolerance is
used only when independently recomputing summaries with Python's statistics
module; it does not permit changes to the saved model scores.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import statistics


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_bytes(folder, relative):
    """The archive compresses large files; a live run stores them uncompressed."""
    path = folder / relative
    if path.exists():
        return path.read_bytes()
    return gzip.decompress(path.with_suffix(path.suffix + ".gz").read_bytes())


def read_json(folder, relative):
    return json.loads(read_bytes(folder, relative))


def read_csv(folder, relative):
    return list(csv.DictReader(io.StringIO(read_bytes(folder, relative).decode())))


def changes(left, right, prefix=""):
    """Keep provenance differences visible even when they do not affect scores."""
    if isinstance(left, dict) and isinstance(right, dict):
        return [item for key in sorted(set(left) | set(right))
                for item in changes(left.get(key), right.get(key),
                                    f"{prefix}.{key}".strip("."))]
    return [] if left == right else [{"field": prefix, "original": left, "repeat": right}]


class Audit:
    def __init__(self):
        self.count = 0
        self.failed_count = 0
        self.failures = []

    def check(self, condition, description):
        self.count += 1
        if not condition:
            self.failed_count += 1
            # Keep the JSON usable even if thousands of scores changed.
            if len(self.failures) < 100:
                self.failures.append(description)

    def number(self, actual, expected, description):
        if expected is None:
            self.check(actual in (None, ""), description)
        else:
            self.check(math.isclose(float(actual), expected, rel_tol=0, abs_tol=1e-10),
                       description)


def sd(values):
    return statistics.stdev(values) if len(values) > 1 else None


def check_metrics(audit, repeat, rows, config):
    """Recompute scientific summaries from predictions, independently of analyze.py."""
    models = config["evaluation"]["models"]
    seeds = config["dataset"]["seeds"]
    counts = config["dataset"]["counts"]
    grouped = {}
    for model in models:
        for seed in seeds:
            for condition in "ABCD":
                group = [r for r in rows if r["model"] == model
                         and int(r["seed"]) == seed and r["condition"] == condition]
                grouped[model, seed, condition] = group

    def accuracy(model, seed, condition, allowed=counts):
        group = [r for r in grouped[model, seed, condition] if int(r["count"]) in allowed]
        return sum(int(r["correct"]) for r in group) / len(group)

    for name in ("per_seed", "per_count"):
        for row in read_csv(repeat, f"analysis/{name}.csv"):
            group = grouped[row["model"], int(row["seed"]), row["condition"]]
            if name == "per_count":
                group = [r for r in group if r["count"] == row["count"]]
            correct = sum(int(r["correct"]) for r in group)
            audit.check(int(row["n"]) == len(group), f"{name}: group size {row}")
            audit.check(int(row["correct"]) == correct, f"{name}: correct count {row}")
            audit.number(row["accuracy"], correct / len(group), f"{name}: accuracy {row}")

    accuracies = {m: {c: [accuracy(m, s, c) for s in seeds] for c in "ABCD"}
                  for m in models}
    effects = {}
    for model in models:
        a = accuracies[model]
        effects[model] = {
            "layout_B_minus_A": [b-x for b, x in zip(a["B"], a["A"])],
            "size_C_minus_A": [c-x for c, x in zip(a["C"], a["A"])],
            "combined_D_minus_A": [d-x for d, x in zip(a["D"], a["A"])],
            "interaction_D_minus_B_minus_C_plus_A":
                [d-b-c+x for x, b, c, d in zip(a["A"], a["B"], a["C"], a["D"])],
        }
    for row in read_csv(repeat, "analysis/summary.csv"):
        values = accuracies[row["model"]][row["condition"]]
        audit.number(row["mean_accuracy"], statistics.mean(values), f"accuracy mean {row}")
        audit.number(row["std_accuracy"], sd(values), f"accuracy SD {row}")
        audit.number(row["chance_accuracy"], 1 / len(counts), f"chance {row}")
    for row in read_csv(repeat, "analysis/effects_per_seed.csv"):
        expected = effects[row["model"]][row["comparison"]][seeds.index(int(row["seed"]))]
        audit.number(row["delta"], expected, f"paired seed effect {row}")
    for row in read_csv(repeat, "analysis/effects_summary.csv"):
        values = effects[row["model"]][row["comparison"]]
        audit.number(row["mean_delta"], statistics.mean(values), f"effect mean {row}")
        audit.number(row["std_delta"], sd(values), f"effect SD {row}")
        audit.check(row["negative_in_every_seed"] == str(all(v < 0 for v in values)),
                    f"effect sign consistency {row}")
    for model in models:
        slug = model.lower().replace("-", "_").replace("/", "_")
        for condition in "ABCD":
            matrix = Counter((int(r["count"]), int(r["predicted_count"]))
                             for r in rows if r["model"] == model and r["condition"] == condition)
            for row in read_csv(repeat, f"analysis/confusion_{slug}_{condition}.csv"):
                for count in counts:
                    audit.number(row[f"predicted_{count}"], matrix[int(row["true_count"]), count],
                                 f"confusion {model}/{condition}/{row['true_count']}/{count}")
    lookup = {(r["model"], r["image_id"]): r for r in rows}
    for row in read_csv(repeat, "analysis/examples.csv"):
        audit.check(row == lookup[row["model"], row["image_id"]],
                    f"saved example differs from raw scores: {row['image_id']}")
    return accuracy, accuracies, effects


def check_report(audit, original, rows, config, accuracy, accuracies, effects):
    """The post hoc slice still uses the original five-caption predictions."""
    evidence = read_json(original, "report/evidence.json")
    seeds = config["dataset"]["seeds"]
    audit.check(evidence["seed_order"] == seeds, "report seed order")
    audit.check(evidence["post_hoc_candidate_counts_unchanged"] == [1, 2, 3, 4, 5],
                "report must retain the five original candidate captions")
    secondary = {}
    names = {"B-A": "layout_B_minus_A", "C-A": "size_C_minus_A",
             "D-A": "combined_D_minus_A", "D-B-C+A": "interaction_D_minus_B_minus_C_plus_A"}
    for model in config["evaluation"]["models"]:
        secondary[model] = {}
        for condition in "ABCD":
            values = [100 * accuracy(model, s, condition, range(2, 6)) for s in seeds]
            secondary[model][condition] = values
            for i in range(len(seeds)):
                audit.number(evidence["primary_accuracy_percent_by_seed"][model][condition][i],
                             100 * accuracies[model][condition][i], "report primary accuracy")
                audit.number(evidence["post_hoc_counts_2_to_5_accuracy_percent_by_seed"][model][condition][i],
                             values[i], "report post hoc accuracy")
            for n in range(1, 6):
                value = statistics.mean(100 * accuracy(model, s, condition, [n]) for s in seeds)
                audit.number(evidence["per_count_accuracy_percent"][model][condition][n-1],
                             value, "report per-count accuracy")
        for short, long in names.items():
            for actual, expected in zip(evidence["primary_effects_pp_by_seed"][model][short],
                                        effects[model][long]):
                audit.number(actual, expected * 100, "report primary effect")
        matrix = [[sum(r["model"] == model and r["condition"] == "A"
                       and int(r["count"]) == n and int(r["predicted_count"]) == k
                       for r in rows) for k in range(1, 6)] for n in range(1, 6)]
        audit.check(evidence["baseline_confusion_counts"][model] == matrix, "report baseline confusion")
        deltas = [b-a for a, b in zip(secondary[model]["A"], secondary[model]["B"])]
        secondary[model]["B_minus_A_pp"] = {
            "by_seed": deltas, "mean": statistics.mean(deltas), "sample_sd": sd(deltas),
        }
    lookup = {(r["model"], r["image_id"]): r for r in rows}
    for row in evidence["selected_failure_examples"]:
        audit.check(row == lookup[row["model"], row["image_id"]], "report failure example and scores")
    return secondary


def compare(original, clone, run_name, audit, result):
    reference = original / ("results/2026-10-22" if run_name == "full" else "outputs/smoke")
    repeat = clone / "outputs" / run_name
    result.update(reference=str(reference), repeat=str(repeat))
    runs = [read_json(folder, "run.json") for folder in (reference, repeat)]
    if any(run["status"] != "completed" for run in runs):
        raise ValueError("Both runs must be completed before this comparison.")
    result["run_metadata_differences"] = changes(runs[0], runs[1])
    result["repeat_commit"] = runs[1]["git_commit"]
    result["repeat_recorded_clean"] = runs[1]["git_status"] == ""
    result["repeat_elapsed_seconds"] = runs[1]["elapsed_seconds"]
    audit.check(result["repeat_recorded_clean"], "repeat must have started from a clean checkout")
    audit.check(runs[0]["clip_base_commit"] == runs[1]["clip_base_commit"],
                "same recorded CLIP source revision")
    audit.check(not list((repeat / "predictions").glob("*.partial.csv")), "unfinished prediction files")

    checksums = reference / "SHA256SUMS"
    if checksums.exists():
        for line in checksums.read_text().splitlines():
            expected, relative = line.split(maxsplit=1)
            audit.check(digest((reference / relative.lstrip(" *")).read_bytes()) == expected,
                        f"reference archive checksum: {relative}")
    configs = [read_json(folder, "config.json") for folder in (reference, repeat)]
    result["config_differences"] = changes(*configs)
    for section in ("dataset", "evaluation", "analysis"):
        audit.check(configs[0][section] == configs[1][section], f"scientific config: {section}")
    config = configs[1]
    fingerprints = [digest(json.dumps(c, sort_keys=True, allow_nan=False).encode()) for c in configs]
    for i, run in enumerate(runs):
        audit.check(run["config_sha256"] == fingerprints[i], "run config fingerprint")
    manifests = [read_bytes(folder, "dataset/manifest.jsonl") for folder in (reference, repeat)]
    audit.check(manifests[0] == manifests[1], "manifest bytes differ")
    result["manifest_byte_equal"] = manifests[0] == manifests[1]
    result["manifest_sha256"] = digest(manifests[1])
    records = [json.loads(line) for line in manifests[1].decode().splitlines()]
    manifest = {r["image_id"]: r for r in records}
    audit.check(len(records) == len(manifest), "duplicate image IDs")
    settings = config["dataset"]
    expected_cells = {(s, c, n): settings["images_per_count"] for s in settings["seeds"]
                      for c in "ABCD" for n in settings["counts"]}
    audit.check(Counter((r["seed"], r["condition"], r["count"]) for r in records) == expected_cells,
                "dataset cell balance")
    for i, folder in enumerate((reference, repeat)):
        metadata = read_json(folder, "dataset/metadata.json")
        audit.check(metadata["manifest_sha256"] == digest(manifests[i]), "dataset manifest checksum")
    for row in records:
        data = (repeat / row["image_path"]).read_bytes()
        audit.check(digest(data) == row["image_sha256"], f"PNG bytes: {row['image_id']}")
        # Exact bytes reproduce the original audited dimensions, colors, and geometry.
    pngs = {p.relative_to(repeat).as_posix() for p in (repeat / "dataset/images").rglob("*.png")}
    audit.check(pngs == {r["image_path"] for r in records}, "unexpected or missing PNG files")
    result["png_hashes_checked"] = len(records)

    rows = []
    result["models"] = {}
    for model in config["evaluation"]["models"]:
        slug = model.lower().replace("-", "_").replace("/", "_")
        relative = f"predictions/{slug}.csv"
        raw = [read_bytes(folder, relative) for folder in (reference, repeat)]
        pairs = [read_csv(folder, relative) for folder in (reference, repeat)]
        mapped = [{r["image_id"]: r for r in group} for group in pairs]
        for group, indexed in zip(pairs, mapped):
            audit.check(len(group) == len(manifest) == len(indexed), f"{model}: unique prediction rows")
            audit.check(set(indexed) == set(manifest), f"{model}: prediction IDs")
        score_differences = []
        changed_decisions = 0
        changed_other_fields = 0
        for image_id, row in mapped[1].items():
            old = mapped[0][image_id]
            target = manifest[image_id]
            for field in ("pair_id", "image_path", "seed", "count", "condition", "layout", "size"):
                audit.check(row[field] == str(target[field]), f"{model}: prediction label {image_id}/{field}")
            audit.check(row["model"] == model, f"{model}: model label")
            for candidate in (old, row):
                scores = [float(candidate[f"score_{n}"]) for n in settings["counts"]]
                if not all(math.isfinite(v) for v in scores):
                    raise ValueError(f"{model}: nonfinite scores for {image_id}")
                chosen = settings["counts"][max(range(len(scores)), key=scores.__getitem__)]
                audit.check(int(candidate["predicted_count"]) == chosen, f"{model}: argmax {image_id}")
                audit.check(int(candidate["correct"]) == int(chosen == int(candidate["count"])),
                            f"{model}: correctness {image_id}")
            score_differences.extend(abs(float(old[f"score_{n}"])-float(row[f"score_{n}"]))
                                     for n in settings["counts"])
            changed_decisions += old["predicted_count"] != row["predicted_count"]
            changed_other_fields += sum(old[k] != row[k] for k in old if not k.startswith("score_"))
        audit.check(raw[0] == raw[1], f"{model}: prediction CSV bytes differ")
        metadata = [read_json(folder, f"predictions/{slug}.metadata.json") for folder in (reference, repeat)]
        for i, item in enumerate(metadata):
            audit.check(item["status"] == "completed", f"{model}: completed model metadata")
            audit.check(item["expected_images"] == item["completed_images"] == len(manifest),
                        f"{model}: completed image count")
            audit.check(item["manifest_sha256"] == digest(manifests[i]), f"{model}: metadata manifest hash")
            audit.check(item["config_fingerprint"] == fingerprints[i], f"{model}: metadata config hash")
            audit.check(item["frozen_weights"] is True, f"{model}: frozen weights")
            audit.check(item["checkpoint"]["sha256"] == item["checkpoint"]["expected_sha256"],
                        f"{model}: checkpoint hash")
        for field in ("model", "captions", "caption_counts", "score_type", "prediction_rule", "parameter_dtype"):
            audit.check(metadata[0][field] == metadata[1][field], f"{model}: metadata protocol {field}")
        audit.check(metadata[0]["checkpoint"]["sha256"] == metadata[1]["checkpoint"]["sha256"],
                    f"{model}: same checkpoint")
        result["models"][model] = {
            "rows": len(pairs[1]), "csv_byte_equal": raw[0] == raw[1],
            "cosine_values_compared": len(score_differences),
            "changed_cosine_values": sum(d != 0 for d in score_differences),
            "maximum_absolute_score_difference": max(score_differences),
            "changed_decisions": changed_decisions, "changed_non_score_fields": changed_other_fields,
            "metadata_differences": changes(*metadata),
        }
        rows.extend(pairs[1])

    analysis_files = [p.name for p in (reference / "analysis").glob("*.csv")]
    audit.check(set(analysis_files) == {p.name for p in (repeat / "analysis").glob("*.csv")},
                "analysis CSV inventory")
    result["analysis_byte_comparisons"] = {}
    for name in sorted(analysis_files) + ["summary.json", "results.md"]:
        equal = read_bytes(reference, f"analysis/{name}") == read_bytes(repeat, f"analysis/{name}")
        result["analysis_byte_comparisons"][name] = equal
        audit.check(equal, f"analysis bytes: {name}")
    status = read_json(repeat, "analysis/status.json")
    audit.check(status["status"] == "completed" and status["prediction_rows"] == len(rows),
                "completed analysis metadata")
    audit.check(status["config_fingerprint"] == fingerprints[1], "analysis config fingerprint")
    audit.check(status["analysis_source_sha256"] == digest((repeat / "source/analyze.py").read_bytes()),
                "analysis source fingerprint")
    accuracy, accuracies, effects = check_metrics(audit, repeat, rows, config)
    result["independent_metric_recomputation"] = True
    if run_name == "full":
        result["post_hoc_counts_2_to_5"] = check_report(
            audit, original, rows, config, accuracy, accuracies, effects)
    environments = [set(read_bytes(folder, "environment.txt").decode().splitlines())
                    for folder in (reference, repeat)]
    result["environment_original_only"] = sorted(environments[0] - environments[1])
    result["environment_repeat_only"] = sorted(environments[1] - environments[0])
    result["package_sources"] = {
        "original": read_json(reference, "package_sources.json"),
        "repeat": read_json(repeat, "package_sources.json"),
    }
    result["plot_policy"] = "Plot/PDF bytes are not compared; PDF creation metadata is nonsemantic."


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("original", type=Path, help="Original project repository")
    parser.add_argument("clone", type=Path, help="Repository containing the completed repeat run")
    parser.add_argument("--run", choices=("full", "smoke"), default="full")
    parser.add_argument("--output", type=Path, required=True, help="JSON audit destination")
    args = parser.parse_args()
    audit = Audit()
    result = {"checked_utc": datetime.now(timezone.utc).isoformat(), "run": args.run,
              "method": "Independent standard-library comparison; no model inference or pipeline imports.",
              "checker_sha256": digest(Path(__file__).read_bytes())}
    try:
        compare(args.original.resolve(), args.clone.resolve(), args.run, audit, result)
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as error:
        audit.check(False, f"Comparison could not complete: {type(error).__name__}: {error}")
    result.update(status="passed" if audit.failed_count == 0 else "failed",
                  scientific_equivalence="exact" if audit.failed_count == 0 else "not established",
                  provenance_policy="Timestamps, durations, source paths/commits, and environment differences are reported separately; they do not by themselves fail scientific equivalence.",
                  checks=audit.count, failed_checks=audit.failed_count, failures=audit.failures)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"{result['status']}: {audit.count} checks; {audit.failed_count} failures. {args.output.resolve()}")
    raise SystemExit(0 if audit.failed_count == 0 else 1)


if __name__ == "__main__":
    main()
