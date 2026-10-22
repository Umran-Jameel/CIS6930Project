"""Known-answer checks for seed uncertainty and paired condition differences."""

import unittest

from analyze import compute_tables


def example_rows():
    # Five observations per seed/condition. A has accuracy .2, .6, 1.0;
    # B has accuracy 0, .4, .8. B-A is therefore -.2 in every seed.
    rows = []
    for seed, successes in [(17, 1), (29, 3), (43, 5)]:
        for condition in "ABCD":
            correct_count = successes - 1 if condition in "BD" else successes
            for count in range(1, 6):
                rows.append({"model": "ViT-B/32", "seed": seed, "condition": condition,
                             "count": count, "correct": int(count <= correct_count)})
    return rows


class MetricsTest(unittest.TestCase):
    def test_sample_sd_and_paired_differences(self):
        tables = compute_tables(example_rows())
        baseline = next(row for row in tables["summary"] if row["condition"] == "A")
        self.assertAlmostEqual(baseline["mean_accuracy"], 0.6)
        self.assertAlmostEqual(baseline["std_accuracy"], 0.4)
        layout = next(row for row in tables["effects_summary"] if row["comparison"] == "layout_B_minus_A")
        self.assertAlmostEqual(layout["mean_delta"], -0.2)
        self.assertAlmostEqual(layout["std_delta"], 0.0)
        self.assertTrue(layout["negative_in_every_seed"])
        interaction = next(row for row in tables["effects_summary"] if row["comparison"].startswith("interaction"))
        self.assertAlmostEqual(interaction["mean_delta"], 0.0)

    def test_one_seed_has_no_estimated_sd(self):
        rows = [row for row in example_rows() if row["seed"] == 17]
        tables = compute_tables(rows)
        self.assertTrue(all(row["std_accuracy"] is None for row in tables["summary"]))
        self.assertTrue(all(row["std_delta"] is None for row in tables["effects_summary"]))


if __name__ == "__main__":
    unittest.main()
