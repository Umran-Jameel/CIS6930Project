"""Checks for scientific controls, without loading or downloading CLIP.

These tests are provided for the next validation stage; they have not been run.
"""

import json
import math
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from common import ROOT, load_config, sha256_file
from generate import generate_dataset


class GeneratorControlsTest(unittest.TestCase):
    def test_matched_controls_and_reproducibility(self):
        config = load_config(ROOT / "configs/smoke.json")
        with tempfile.TemporaryDirectory() as directory:
            first, second = Path(directory) / "first", Path(directory) / "second"
            manifest = generate_dataset(config, first)
            other = generate_dataset(config, second)
            self.assertEqual(manifest.read_bytes(), other.read_bytes())
            rows = [json.loads(line) for line in manifest.read_text().splitlines()]
            self.assertEqual(len(rows), 20)
            pairs = {}
            for row in rows:
                pairs.setdefault(row["pair_id"], {})[row["condition"]] = row
                self.assertEqual(len(row["circles"]), row["count"])
                self.assertEqual(row["image_sha256"], sha256_file(first / row["image_path"]))
                self.assertEqual(row["image_sha256"], sha256_file(second / row["image_path"]))
                with Image.open(first / row["image_path"]) as image:
                    self.assertEqual(image.size, (224, 224))
                    self.assertEqual(image.mode, "RGB")
                for index, circle in enumerate(row["circles"]):
                    x, y, radius = circle["x"], circle["y"], circle["radius"]
                    self.assertGreaterEqual(min(x - radius, y - radius), 0)
                    self.assertLessEqual(max(x + radius, y + radius), 224)
                    for previous in row["circles"][:index]:
                        distance = math.hypot(x - previous["x"], y - previous["y"])
                        self.assertGreaterEqual(distance + 1e-8, radius + previous["radius"] + 4)
            for pair in pairs.values():
                self.assertEqual(set(pair), set("ABCD"))
                for row in pair.values():
                    self.assertEqual(row["foreground"], pair["A"]["foreground"])
                    self.assertEqual(row["background"], pair["A"]["background"])
                    target = math.pi * row["count"] * 16**2
                    self.assertAlmostEqual(row["continuous_area"], target, places=7)
                centers = lambda key: [(c["x"], c["y"]) for c in pair[key]["circles"]]
                radii = lambda key: [c["radius"] for c in pair[key]["circles"]]
                self.assertEqual(centers("A"), centers("C"))
                self.assertEqual(centers("B"), centers("D"))
                self.assertEqual(radii("A"), radii("B"))
                self.assertEqual(radii("C"), radii("D"))
                if pair["A"]["count"] == 1:
                    self.assertEqual(pair["A"]["image_sha256"], pair["C"]["image_sha256"])
                    self.assertEqual(pair["B"]["image_sha256"], pair["D"]["image_sha256"])
            # The same color sequence is used for all counts, preventing colors
            # from accidentally providing different cues to different labels.
            baseline_colors = {(row["seed"], row["count"]): row["foreground"] for row in rows if row["condition"] == "A"}
            self.assertEqual(len({tuple(color) for color in baseline_colors.values()}), 1)
            with self.assertRaises(FileExistsError):
                generate_dataset(config, first)


if __name__ == "__main__":
    unittest.main()
