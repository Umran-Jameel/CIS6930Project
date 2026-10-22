"""Known-answer validation using synthetic test scores, never CLIP results.

All fixtures are created in a temporary directory. No model or real images are
needed: this tests whether saved prediction files are safe to analyze.
"""

import csv
import json
from pathlib import Path
import tempfile
import unittest

from analyze import read_predictions
from common import config_fingerprint, sha256_file, write_json


CSV_FIELDS = [
    "image_id", "pair_id", "image_path", "seed", "count", "condition",
    "layout", "size", "model", "predicted_count", "correct",
    *[f"score_{count}" for count in range(1, 6)],
]

# Deliberately artificial cosine-like values with explicit known answers.
# Cases include wrong counts and a tie: count 5 must choose 4, the lower tied
# caption index. These numbers do not describe any pretrained model's behavior.
SYNTHETIC_TEST_SCORES = {
    1: ([-0.1, 0.7, 0.1, 0.0, 0.2], 2, 0),
    2: ([-0.2, 0.6, 0.3, 0.1, 0.0], 2, 1),
    3: ([0.1, 0.1, 0.8, -0.2, 0.0], 3, 1),
    4: ([0.5, 0.2, 0.1, 0.3, 0.0], 1, 0),
    5: ([0.0, 0.2, 0.4, 0.7, 0.7], 4, 0),
}


class PredictionValidationTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)
        self.config = {
            "dataset": {"seeds": [17], "counts": [1, 2, 3, 4, 5], "images_per_count": 1},
            "evaluation": {"models": ["ViT-B/32"]},
        }
        dataset = self.output / "dataset"
        dataset.mkdir()
        predictions = self.output / "predictions"
        predictions.mkdir()
        self.csv_path = predictions / "vit_b_32.csv"
        self.metadata_path = predictions / "vit_b_32.metadata.json"

        manifest = []
        self.predictions = []
        for count in range(1, 6):
            for condition in "ABCD":
                pair_id = f"synthetic_seed17_count{count}"
                image_id = f"{pair_id}_{condition}"
                record = {
                    "image_id": image_id,
                    "pair_id": pair_id,
                    "image_path": f"dataset/images/{image_id}.png",
                    "seed": 17,
                    "count": count,
                    "condition": condition,
                    "layout": "fixed" if condition in "AC" else "random",
                    "size": "constant" if condition in "AB" else "variable",
                }
                manifest.append(record)
                scores, predicted_count, correct = SYNTHETIC_TEST_SCORES[count]
                self.predictions.append({
                    **record,
                    "model": "ViT-B/32",
                    "predicted_count": predicted_count,
                    "correct": correct,
                    **{f"score_{index}": score for index, score in enumerate(scores, start=1)},
                })
        manifest_path = dataset / "manifest.jsonl"
        manifest_path.write_text("".join(json.dumps(row) + "\n" for row in manifest), encoding="utf-8")
        self.metadata = {
            "status": "completed",
            "manifest_sha256": sha256_file(manifest_path),
            "config_fingerprint": config_fingerprint(self.config),
        }
        write_json(self.metadata_path, self.metadata)
        self.write_predictions(self.predictions)

    def write_predictions(self, rows):
        with self.csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    def test_valid_complete_predictions_are_accepted(self):
        rows = read_predictions(self.output, self.config)
        self.assertEqual(len(rows), 20)
        self.assertEqual(sum(row["correct"] for row in rows), 8)
        for row in rows:
            _, expected_prediction, expected_correct = SYNTHETIC_TEST_SCORES[row["count"]]
            self.assertEqual(row["predicted_count"], expected_prediction)
            self.assertEqual(row["correct"], expected_correct)
            self.assertEqual(row["seed"], 17)

    def test_wrong_stored_argmax_is_rejected(self):
        # This stored prediction/flag pair is internally consistent, but it
        # contradicts the scores, whose highest entry is for caption two.
        self.predictions[0]["predicted_count"] = 1
        self.predictions[0]["correct"] = 1
        self.write_predictions(self.predictions)
        with self.assertRaisesRegex(ValueError, "Incorrect argmax or correctness flag"):
            read_predictions(self.output, self.config)

    def test_wrong_correctness_flag_is_rejected(self):
        self.predictions[0]["correct"] = 1
        self.write_predictions(self.predictions)
        with self.assertRaisesRegex(ValueError, "Incorrect argmax or correctness flag"):
            read_predictions(self.output, self.config)

    def test_incomplete_model_predictions_are_rejected(self):
        self.write_predictions(self.predictions[:-1])
        with self.assertRaisesRegex(ValueError, "exactly one prediction for every image"):
            read_predictions(self.output, self.config)

    def test_incomplete_or_mismatched_metadata_is_rejected(self):
        changes = {
            "status": "failed",
            "manifest_sha256": "0" * 64,
            "config_fingerprint": "0" * 64,
        }
        for field, invalid_value in changes.items():
            with self.subTest(field=field):
                write_json(self.metadata_path, {**self.metadata, field: invalid_value})
                with self.assertRaisesRegex(ValueError, "Incomplete evaluation or mismatched provenance"):
                    read_predictions(self.output, self.config)


if __name__ == "__main__":
    unittest.main()
