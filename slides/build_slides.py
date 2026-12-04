"""Build the ten-minute presentation from the project's verified evidence.

No model inference runs here. Charts use saved numeric tables. Every displayed
circle image is an original evaluation PNG, checked against its manifest hash.
ReportLab writes vector text/charts directly into the requested PDF.

Run from any directory with ReportLab installed:
    python slides/build_slides.py
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import statistics

import reportlab
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
SNAPSHOT = ROOT / "results/2026-10-22"
OUT = ROOT / "output/pdf/jameel_slides.pdf"
W, H = 1280, 720
INK = "#142C3B"
MUTED = "#4B5E69"
RULE = "#D7E0E5"
ACCENT = "#006D77"
COND = {"A": "#1B6B9C", "B": "#C1512D", "C": "#248468", "D": "#8657A5"}
MODEL = {"ViT-B/32": "#1B6B9C", "ViT-L/14": "#008274"}
CAPTIONS = ["one circle", "two circles", "three circles", "four circles", "five circles"]
SEEDS = [17, 29, 43]

# These are rehearsal allocations, not a speaking script.
CONTENT = [
    ("Can CLIP count when the picture changes?", 20,
     ["Spatial arrangement and object size", "Umran Jameel", "CIS6930, Fall 2026"]),
    ("Does changing geometry lower counting accuracy?", 40,
     ["CLIP's counting weakness is already known.",
      "Hypothesis: random placement and variable radii each lower accuracy.",
      "Contribution: a paired evaluation of two unchanged CLIP checkpoints."]),
    ("CLIP ranks five captions for each image", 65,
     ["Encoders turn images and captions into numeric vectors.",
      "Normalize vectors and compare their cosine similarity.",
      "Choose the caption with the largest score.",
      "Pretraining aligns matching images and text.",
      "Frozen weights throughout. No new loss, optimizer, or training."]),
    ("Four matched images separate layout and size", 65,
     ["A: grid, equal radii", "B: random, equal radii",
      "C: grid, variable radii", "D: random, variable radii",
      "Count, colors, and continuous circle area match within each quartet."]),
    ("6,000 images and three dataset seeds", 45,
     ["Counts 1-5, four conditions, 100 examples per count/condition/seed.",
      "Seeds 17, 29, and 43 generate different evaluation data.",
      "ViT-B/32 and ViT-L/14 each score every image.",
      "Accuracy = correct predictions / images. Uniform random expectation = 20%."]),
    ("Both models lose accuracy under the manipulations", 60,
     ["A is the highest-accuracy condition for each checkpoint.",
      "Means and sample SD across three dataset seeds."]),
    ("Moving circles hurt more than mixing sizes", 55,
     ["Compare each change to equal circles on a fixed grid.",
      "Both changes lowered accuracy for both models in all three datasets."]),
    ("Moving circles hurt each model on different counts", 60,
     ["B/32 struggled when two circles moved.",
      "L/14 struggled when one circle moved.",
      "Moving two circles actually helped L/14."]),
    ("One-circle pictures drove L/14's overall drop", 65,
     ["Compare the effect of moving circles with and without one-circle pictures.",
      "The large drop on one circle pulled down the overall average.",
      "The counts 2-5 comparison was added after seeing the results."]),
    ("Moving the circles can change the winning caption", 50,
     ["Two-circle B/32 pair: A predicts 2, B predicts 4.",
      "One-circle L/14 pair: A predicts 1, B predicts 3.",
      "Examples illustrate errors. They do not estimate error frequency."]),
    ("What this circle test can tell us", 45,
     ["More circles covered more of the image, which CLIP could use as a clue.",
      "Each count used the same grid pattern every time.",
      "We tested circles, counts 1-5, and one set of captions.",
      "We drew three datasets and kept the models the same.",
      "Next, choose positions in advance and move one circle through them."]),
    ("What we learned about CLIP's counting", 30,
     ["Both changes made counting harder overall.",
      "One-circle pictures explain L/14's drop when circles moved.",
      "The two models struggled with different pictures."]),
]


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_evidence():
    # Verify the archived evidence before using any values in the presentation.
    for line in (SNAPSHOT / "SHA256SUMS").read_text().splitlines():
        expected, relative = line.split(maxsplit=1)
        if sha(SNAPSHOT / relative.lstrip(" *")) != expected:
            raise ValueError(f"Archive checksum mismatch: {relative}")
    accuracy = read_csv(SNAPSHOT / "analysis/summary.csv")
    effects = read_csv(SNAPSHOT / "analysis/effects_summary.csv")
    per_count = read_csv(SNAPSHOT / "analysis/per_count.csv")
    report = json.loads((ROOT / "report/evidence.json").read_text())
    with gzip.open(SNAPSHOT / "dataset/manifest.jsonl.gz", "rt") as handle:
        manifest = {r["image_id"]: r for r in map(json.loads, handle)}
    predictions = {}
    for model, slug in (("ViT-B/32", "vit_b_32"), ("ViT-L/14", "vit_l_14")):
        predictions[model] = {r["image_id"]: r for r in
                              read_csv(SNAPSHOT / "predictions" / f"{slug}.csv.gz")}
    return accuracy, effects, per_count, report, manifest, predictions


def register_fonts():
    # The experiment already depends on Matplotlib, whose bundled DejaVu fonts
    # are convenient here. ReportLab's bundled Vera is a portable fallback.
    candidates = list((ROOT / ".venv/lib").glob(
        "python*/site-packages/matplotlib/mpl-data/fonts/ttf"))
    candidates += [Path("/usr/share/fonts/truetype/dejavu")]
    folder = next((p for p in candidates if (p / "DejaVuSans.ttf").exists()), None)
    if folder:
        files = ["DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans-Oblique.ttf"]
    else:
        folder = Path(reportlab.__file__).parent / "fonts"
        files = ["Vera.ttf", "VeraBd.ttf", "VeraIt.ttf"]
    for name, file in zip(("Deck", "DeckBold", "DeckItalic"), files):
        pdfmetrics.registerFont(TTFont(name, str(folder / file)))


class Deck:
    """Coordinates use a top-left origin, which makes slide layouts readable."""

    def __init__(self):
        OUT.parent.mkdir(parents=True, exist_ok=True)
        self.c = canvas.Canvas(str(OUT), pagesize=(W, H), pageCompression=1, invariant=1)
        self.c.setTitle("CLIP Counting Probe - ten-minute presentation")
        self.c.setAuthor("Umran Jameel")
        self.c.setSubject("Paired layout and radius evaluation of frozen CLIP")
        self.page = 0
        self.boxes = []

    def text(self, text, x, top, size=26, color=INK, bold=False, width=None,
             leading=None, max_height=None):
        font = "DeckBold" if bold else "Deck"
        leading = leading or size * 1.33
        width = width or W-x-64
        lines = []
        for paragraph in str(text).split("\n"):
            line = ""
            for word in paragraph.split():
                candidate = (line + " " + word).strip()
                if pdfmetrics.stringWidth(candidate, font, size) > width:
                    if not line:
                        raise ValueError(f"Unbreakable text exceeds width: {word}")
                    lines.append(line)
                    line = word
                else:
                    line = candidate
            lines.append(line)
        height = size + max(0, len(lines)-1)*leading
        if max_height is not None and height > max_height:
            raise ValueError(f"Slide {self.page} text exceeds height: {text}")
        if x < 0 or top < 0 or x+width > W+0.01 or top+height > H-24:
            raise ValueError(f"Slide {self.page} text exceeds page: {text}")
        self.c.setFillColor(colors.HexColor(color))
        self.c.setFont(font, size)
        for i, line in enumerate(lines):
            self.c.drawString(x, H-top-size-i*leading, line)
        self.boxes.append({"page": self.page, "text": str(text), "x": x,
                           "top": top, "width": width, "height": height, "size": size})
        return top+height

    def line(self, x1, top1, x2, top2, color=RULE, width=1):
        self.c.setStrokeColor(colors.HexColor(color))
        self.c.setLineWidth(width)
        self.c.line(x1, H-top1, x2, H-top2)

    def rect(self, x, top, w, h, color):
        # Used only for chart marks and table/header rules, not decorative panels.
        self.c.setFillColor(colors.HexColor(color))
        self.c.rect(x, H-top-h, w, h, stroke=0, fill=1)

    def image(self, image_id, x, top, size):
        row = MANIFEST[image_id]
        target = ASSETS / (image_id+".png")
        if not target.exists():
            source = ROOT / "outputs/full" / row["image_path"]
            if not source.exists():
                source = ROOT.parent / "Project_repro_2026-10-25/outputs/full" / row["image_path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        if sha(target) != row["image_sha256"]:
            raise ValueError(f"Displayed PNG differs from evaluated image: {image_id}")
        self.c.drawImage(ImageReader(str(target)), x, H-top-size, size, size)
        USED_IMAGES[image_id] = {"sha256": sha(target), "record": row}

    def start(self, number, footer=""):
        self.page = number
        self.c.setFillColor(colors.white)
        self.c.rect(0, 0, W, H, stroke=0, fill=1)
        title = CONTENT[number-1][0]
        self.text(title, 64, 56, 38, bold=True,
                  width=1152, max_height=102)
        self.line(64, 668, 1216, 668)
        if footer:
            self.text(footer, 64, 680, 15, MUTED, width=1065, max_height=20)
        label = f"{number:02d} / {len(CONTENT)}"
        self.text(label, 1120, 680, 15, MUTED, width=96)

    def end(self):
        self.c.showPage()


def mean_effect(model, name):
    row = next(r for r in EFFECTS if r["model"] == model and r["comparison"] == name)
    return 100 * float(row["mean_delta"])


def count_accuracy(model, count, condition):
    """Average exact-count accuracy for one model, count, and condition."""
    return statistics.mean(
        100 * float(row["accuracy"])
        for row in PER_COUNT
        if row["model"] == model and int(row["count"]) == count
        and row["condition"] == condition
    )


def restricted_layout_effect(model):
    """Average random-minus-fixed accuracy on images with two to five circles."""
    scores = REPORT["post_hoc_counts_2_to_5_accuracy_percent_by_seed"][model]
    return statistics.mean(random - fixed for fixed, random in zip(scores["A"], scores["B"]))


def accuracy(model, condition):
    row = next(r for r in ACCURACY if r["model"] == model and r["condition"] == condition)
    return 100*float(row["mean_accuracy"]), 100*float(row["std_accuracy"])


def draw_table(d, headers, rows, x, top, widths, row_height=54, size=24):
    total = sum(widths)
    d.line(x, top, x+total, top, INK, 1.6)
    for i, label in enumerate(headers):
        d.text(label, x+sum(widths[:i])+10, top+12, size, bold=True,
               width=widths[i]-20, max_height=row_height-12)
    d.line(x, top+row_height, x+total, top+row_height, INK)
    for j, row in enumerate(rows):
        for i, value in enumerate(row):
            d.text(value, x+sum(widths[:i])+10, top+(j+1)*row_height+12,
                   size, width=widths[i]-20, max_height=row_height-12)
    bottom = top+(len(rows)+1)*row_height
    d.line(x, bottom, x+total, bottom, INK, 1.6)


def build():
    d = Deck()
    # 1. Minimal cover using an actual input image, not decorative generated art.
    d.page = 1
    d.text("CLIP counting probe", 64, 64, 23, ACCENT, bold=True)
    d.text("Can CLIP count\nwhen the picture\nchanges?", 64, 150, 58,
           bold=True, width=760, leading=76, max_height=230)
    d.text("Spatial arrangement and object size", 64, 425, 28, width=730)
    d.text("Umran Jameel\nCIS6930, Fall 2026", 64, 536, 24, MUTED, width=720)
    d.image("seed29_count5_example0012_D", 840, 179, 352)
    d.text("One input from the synthetic probe", 840, 553, 17, MUTED, width=352)
    d.text("01 / 12", 1120, 680, 15, MUTED, width=96)
    d.end()

    # 2. Question, literature, and honest positioning.
    d.start(2, "[1] Radford et al., 2021   [2] Paiss et al., 2023")
    d.text("Prior work", 64, 177, 22, ACCENT, bold=True)
    d.text("CLIP's counting weakness is already known.\nPaiss et al. improve counting with fine-tuning.",
           64, 220, 29, width=1100, leading=43)
    d.text("Hypothesis", 64, 346, 22, ACCENT, bold=True)
    d.text("Random placement and variable radii each lower accuracy.",
           64, 389, 33, bold=True, width=1120, max_height=95)
    d.text("Project contribution: paired geometry tests with two frozen checkpoints.",
           64, 543, 26, width=1100)
    d.end()

    # 3. The mechanism is concrete: show a real image and its five saved scores.
    d.start(3, "[1, 3] Official preprocessing and tokenizer. Scores are cosine similarities.")
    for top, label, text in [
        (174, "1  Encode", "Turn the image and each caption into numeric vectors."),
        (294, "2  Compare", "Normalize vector lengths, then take their dot product."),
        (414, "3  Select", "The largest cosine score supplies the predicted count."),
    ]:
        d.text(label, 64, top, 25, ACCENT, bold=True, width=570)
        d.text(text, 64, top+41, 25, width=570, max_height=80)
    d.text("Pretraining aligns matching images and text.", 64, 541, 22, width=620)
    d.text("Frozen weights. No new loss or optimizer.", 64, 600, 23, bold=True, width=620)
    example = PREDICTIONS["ViT-B/32"]["seed29_count2_example0000_A"]
    d.image(example["image_id"], 762, 169, 150)
    d.text("ViT-B/32\nTrue count: 2", 944, 204, 23, width=270)
    for i, caption in enumerate(CAPTIONS):
        winning = int(example["predicted_count"]) == i+1
        color = ACCENT if winning else INK
        d.text(caption, 748, 344+49*i, 25, color, bold=winning, width=285)
        d.text(f"{float(example[f'score_{i+1}']):.4f}", 1050, 344+49*i, 25,
               color, bold=winning, width=166)
    d.end()

    # 4. Four matched original PNGs, all from a different group than the examples.
    d.start(4, "All circles remain in bounds and non-overlapping. Continuous area matches within each quartet.")
    labels = [("A", "Grid / equal"), ("B", "Random / equal"),
              ("C", "Grid / variable"), ("D", "Random / variable")]
    for i, (condition, label) in enumerate(labels):
        x = 64+i*294
        d.text(condition, x, 174, 34, COND[condition], bold=True, width=262)
        d.text(label, x, 222, 21, width=262)
        d.image(f"seed17_count4_example0010_{condition}", x, 270, 262)
    d.text("Layout effect: B minus A", 64, 572, 27, bold=True, width=550)
    d.text("Size effect: C minus A", 664, 572, 27, bold=True, width=550)
    d.text("Count and colors stay the same in A-D.", 64, 620, 23, MUTED)
    d.end()

    # 5. Dataset arithmetic, model comparison, and what SD means.
    d.start(5, "Three seeds vary generated data. The pretrained models do not train again.")
    d.text("5 counts × 4 conditions × 100 examples × 3 seeds", 64, 184, 31, width=1152)
    d.text("6,000", 64, 281, 76, ACCENT, bold=True, width=510)
    d.text("generated images", 64, 382, 27, width=510)
    d.text("12,000", 664, 281, 76, ACCENT, bold=True, width=550)
    d.text("predictions across both checkpoints", 664, 382, 25, width=550)
    d.text("ViT-B/32 and ViT-L/14", 64, 475, 29, bold=True, width=1152)
    d.text("Accuracy = correct / total\nUniform random choice among five captions: 20%",
           64, 542, 27, leading=43, width=1152)
    d.end()

    # 6. Exact means and SD, horizontal bars begin at zero.
    d.start(6, "Accuracy (%), mean ± sample SD over seeds 17, 29, 43. Dotted line: 20% uniform random.")
    for panel, model in enumerate(MODEL):
        left = 64+panel*600
        d.text(model, left, 172, 30, bold=True, width=550)
        x0, chartw = left+44, 295
        for tick in (0, 20, 40, 60):
            x = x0+tick/60*chartw
            d.line(x, 242, x, 565, RULE)
            d.text(str(tick), x-12, 580, 18, MUTED, width=40)
        d.c.setDash(3, 5)
        d.line(x0+20/60*chartw, 242, x0+20/60*chartw, 565, MUTED, 1.5)
        d.c.setDash()
        for i, condition in enumerate("ABCD"):
            y = 258+77*i
            mean, spread = accuracy(model, condition)
            d.text(condition, left, y+5, 24, COND[condition], bold=True, width=35)
            d.rect(x0, y, mean/60*chartw, 38, COND[condition])
            d.line(x0+(mean-spread)/60*chartw, y+19,
                   x0+(mean+spread)/60*chartw, y+19, INK, 1.5)
            for value in (mean-spread, mean+spread):
                d.line(x0+value/60*chartw, y+11, x0+value/60*chartw, y+27, INK, 1.5)
            d.text(f"{mean:.2f} ± {spread:.2f}", left+360, y+6, 22,
                   width=204)
        d.text("Accuracy (%)", x0+60, 620, 20, MUTED, width=280)
    d.end()

    # 7. Compare the two drops directly, with the same starting point.
    d.start(7, "Drops are in percentage points, averaged across three generated datasets.")
    d.text("How many percentage points did accuracy drop from the equal-circle grid?",
           64, 133, 26, MUTED, width=1152)
    comparisons = [
        ("Move the circles", "layout_B_minus_A"),
        ("Mix circle sizes", "size_C_minus_A"),
    ]
    rows = [
        [label, *(f"{abs(mean_effect(model, key)):.2f}" for model in MODEL)]
        for label, key in comparisons
    ]
    draw_table(d, ["What changed", "ViT-B/32", "ViT-L/14"], rows,
               64, 222, [520, 316, 316], row_height=78, size=29)
    fixed_b32, _ = accuracy("ViT-B/32", "A")
    random_b32, _ = accuracy("ViT-B/32", "B")
    d.text(f"For example, B/32 went from {fixed_b32:.2f}% to {random_b32:.2f}% correct when the circles moved.",
           64, 493, 26, width=1152, max_height=68)
    d.text("Both changes lowered accuracy in all three datasets for both models.",
           64, 592, 27, ACCENT, bold=True, width=1152)
    d.end()

    # 8. Show the clearest drops using direct before/after labels.
    d.start(8, "Percent of pictures counted correctly, averaged across three generated datasets.")
    d.text("Here are two counts where changing only the positions made a big difference.",
           64, 133, 26, MUTED, width=1152)
    for left, model, count, count_label in (
        (64, "ViT-B/32", 2, "two circles"),
        (672, "ViT-L/14", 1, "one circle"),
    ):
        d.text(f"{model} with {count_label}", left, 242, 31, bold=True, width=544)
        d.line(left, 293, left+544, 293)
        for offset, condition, label in (
            (0, "A", "Fixed positions"), (285, "B", "Random positions"),
        ):
            x = left+offset
            score = count_accuracy(model, count, condition)
            d.text(label, x, 321, 21, MUTED, width=256)
            d.text(f"{score:.2f}%", x, 356, 46, COND[condition], bold=True, width=256)
    two_fixed = count_accuracy("ViT-L/14", 2, "A")
    two_random = count_accuracy("ViT-L/14", 2, "B")
    d.text("Moving two circles actually helped L/14",
           64, 520, 27, ACCENT, bold=True, width=1152)
    d.text(f"Its accuracy for two circles rose from {two_fixed:.2f}% to {two_random:.2f}%.",
           64, 568, 26, width=1152)
    d.end()

    # 9. Juxtapose the main result and the follow-up using plain-language labels.
    d.start(9, "Changes are in percentage points. CLIP still chose among all five captions in the follow-up.")
    d.text("How did moving the circles affect L/14's accuracy?",
           64, 133, 26, MUTED, width=1152)
    full_drop = abs(mean_effect("ViT-L/14", "layout_B_minus_A"))
    restricted_gain = restricted_layout_effect("ViT-L/14")
    for left, label, amount, direction, color in (
        (64, "All counts (1 to 5)", full_drop, "lower", COND["B"]),
        (672, "Only counts 2 to 5", restricted_gain, "higher", ACCENT),
    ):
        d.text(label, left, 228, 30, bold=True, width=544)
        d.line(left, 278, left+544, 278)
        d.text(f"{amount:.2f} points {direction}", left, 310, 41, color, bold=True, width=544)
    d.text("Follow-up after seeing the results", 672, 371, 20, MUTED, width=544)
    single_drop = count_accuracy("ViT-L/14", 1, "A") - count_accuracy("ViT-L/14", 1, "B")
    d.text(f"Moving one circle cut L/14's accuracy by {single_drop:.0f} points.",
           64, 429, 30, bold=True, width=1152)
    d.text("One-circle pictures made up a fifth of the test, so that drop pulled the full average down.",
           64, 481, 25, width=1152, max_height=70)
    b32_drop = abs(restricted_layout_effect("ViT-B/32"))
    d.text(f"B/32 still dropped {b32_drop:.2f} points on counts 2 to 5.",
           64, 586, 24, MUTED, width=1152)
    d.end()

    # 10. These IDs are identical to the report's documented illustrative pairs.
    d.start(10, "Seed 17, example 0000 for each count. These are illustrative pairs, not an estimate of error frequency.")
    examples = [("ViT-B/32", 2, "A"), ("ViT-B/32", 2, "B"),
                ("ViT-L/14", 1, "A"), ("ViT-L/14", 1, "B")]
    for i, (model, count, condition) in enumerate(examples):
        x = 64+i*294
        image_id = f"seed17_count{count}_example0000_{condition}"
        prediction = PREDICTIONS[model][image_id]
        d.text(f"{model} / {condition}", x, 180, 25, bold=True, width=262)
        d.image(image_id, x, 241, 262)
        d.text(f"True: {count}", x, 529, 25, width=262)
        d.text(f"Predicted: {prediction['predicted_count']}", x, 574, 27,
               ACCENT if int(prediction["correct"]) else COND["B"],
               bold=True, width=262)
    d.end()

    # 11. Name the clues the models might use and a way to test placement further.
    d.start(11)
    limits = [
        ("More filled space", "More circles covered more of the image. CLIP might use that as a clue."),
        ("Repeated grids", "CLIP might use familiar patterns as clues, like four circles in a square."),
        ("What we tested", "We tested circles, counts 1 to 5, and one set of captions. Photos might give different results."),
        ("Three datasets", "We drew three sets of pictures and kept the models the same."),
        ("What to test next", "Pick positions ahead of time and move one circle through them. See where L/14 gets the count wrong."),
    ]
    for index, (label, detail) in enumerate(limits):
        top = 151 + index * 97
        d.text(label, 64, top, 25, ACCENT, bold=True, width=276)
        d.text(detail, 354, top, 27, width=862, max_height=70)
        if index < len(limits) - 1:
            d.line(64, top+80, 1216, top+80)
    d.end()

    # 12. End the talk with three short, concrete takeaways.
    d.start(12)
    takeaways = [
        ("Both changes made counting harder overall",
         "Both changes lowered accuracy for both models in all three datasets."),
        ("One-circle pictures drove L/14's drop",
         "When we looked only at counts 2 to 5, moving circles helped L/14 on average."),
        ("The models struggled with different counts",
         "B/32 struggled when two circles moved. L/14 struggled when one moved."),
    ]
    for index, (heading, detail) in enumerate(takeaways):
        top = 151 + index * 144
        d.text(str(index+1), 64, top, 37, ACCENT, bold=True, width=65)
        d.text(heading, 142, top, 31, bold=True, width=1074)
        d.text(detail, 142, top+48, 26, width=1050, max_height=69)
    d.text("Questions?", 64, 615, 27, MUTED)
    d.end()

    d.c.save()
    return d.boxes


if __name__ == "__main__":
    ACCURACY, EFFECTS, PER_COUNT, REPORT, MANIFEST, PREDICTIONS = load_evidence()
    USED_IMAGES = {}
    register_fonts()
    assert sum(row[1] for row in CONTENT) == 600
    assert all(float(r["mean_delta"]) < 0 and r["negative_in_every_seed"] == "True"
               for r in EFFECTS if r["comparison"] in ("layout_B_minus_A", "size_C_minus_A"))
    boxes = build()
    content = {
        "timed_slides": len(CONTENT), "timed_seconds": 600,
        "slides": [{"number": i+1, "title": r[0], "seconds": r[1], "points": r[2]}
                   for i,r in enumerate(CONTENT)],
        "displayed_text": boxes,
        "accuracy": ACCURACY, "effects": EFFECTS,
        "report_evidence": REPORT, "used_images": USED_IMAGES,
        "mechanism_example": PREDICTIONS["ViT-B/32"]["seed29_count2_example0000_A"],
        "source_hashes": {str(p.relative_to(ROOT)): sha(p) for p in [
            SNAPSHOT/"analysis/summary.csv", SNAPSHOT/"analysis/effects_summary.csv",
            SNAPSHOT/"analysis/per_count.csv", ROOT/"report/evidence.json", Path(__file__)]},
        "output_pdf_sha256": sha(OUT),
        "policy": "12 timed slides. No model inference or new scientific results.",
    }
    (HERE/"slide_content.json").write_text(json.dumps(content,indent=2)+"\n")
    print(f"Created {OUT} with 12 slides (600s).")
