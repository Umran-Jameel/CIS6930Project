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
    ("Layout changes have the larger aggregate effect", 55,
     ["Primary effects: B minus A for layout, C minus A for size.",
      "Both effects are negative in every seed for each checkpoint.",
      "SD describes paired seed differences. No significance claim."]),
    ("Average accuracy hides different count errors", 60,
     ["The two checkpoints fail on different counts.",
      "L/14's single-circle accuracy falls from 98.67% to 56.67% with random placement."]),
    ("L/14's layout drop comes from single-circle images", 65,
     ["All counts: -6.60 +/- 3.67 percentage points.",
      "Post hoc counts 2-5: +2.25 +/- 2.65 percentage points.",
      "The five caption choices remain unchanged.",
      "The restricted slice explains the aggregate result without replacing it."]),
    ("Moving the circles can change the winning caption", 50,
     ["Two-circle B/32 pair: A predicts 2, B predicts 4.",
      "One-circle L/14 pair: A predicts 1, B predicts 3.",
      "Examples illustrate errors. They do not estimate error frequency."]),
    ("The result is limited to this synthetic probe", 45,
     ["Foreground area increases with count.",
      "Each count has one fixed grid template.",
      "Only circles, counts 1-5, and one caption set.",
      "Three seeds measure data variation, not training variation.",
      "Next: a prespecified single-circle position sweep on fresh data."]),
    ("Aggregate losses need count-specific interpretation", 30,
     ["Both manipulations lower five-count accuracy in every seed.",
      "L/14's layout effect reverses when count one is excluded.",
      "The paired probe reveals checkpoint-specific failure patterns."]),
    ("Reproduction and execution record", 0, []),
    ("Area controls and the combined effect", 0, []),
    ("Selected references", 0, []),
    ("Contribution and AI assistance", 0, []),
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

    def dot(self, x, top, radius=6, color=ACCENT):
        self.c.setFillColor(colors.HexColor(color))
        self.c.circle(x, H-top, radius, stroke=0, fill=1)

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
        if number > 12:
            self.text("Backup", 64, 24, 17, MUTED)
        self.text(title, 64, 56 if number <= 12 else 62, 38, bold=True,
                  width=1152, max_height=102)
        self.line(64, 668, 1216, 668)
        if footer:
            self.text(footer, 64, 680, 15, MUTED, width=1065, max_height=20)
        label = f"{number:02d} / 12" if number <= 12 else f"B{number-12} / 4"
        self.text(label, 1120, 680, 15, MUTED, width=96)

    def end(self):
        self.c.showPage()


def mean_sd(values):
    return statistics.mean(values), statistics.stdev(values)


def effect(model, name):
    row = next(r for r in EFFECTS if r["model"] == model and r["comparison"] == name)
    return 100*float(row["mean_delta"]), 100*float(row["std_delta"])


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

    # 7. Paired differences: reference is the matching A condition in that seed.
    d.start(7, "Effect in percentage points. Error bars are sample SD of paired seed differences, not a confidence interval.")
    comparisons = [("Layout: B minus A", "layout_B_minus_A"),
                   ("Size: C minus A", "size_C_minus_A")]
    x0, chartw = 545, 590
    for tick in (-20, -15, -10, -5, 0):
        x = x0+(tick+23)/26*chartw
        d.line(x, 220, x, 533, RULE if tick else MUTED, 1.5 if tick==0 else 1)
        d.text(str(tick), x-18, 550, 20, MUTED, width=50)
    for i, (label, key) in enumerate(comparisons):
        top = 237+i*178
        d.text(label, 64, top, 27, bold=True, width=435)
        for j, model in enumerate(MODEL):
            mean, spread = effect(model, key)
            y = top+67*j
            d.text(f"{model}  {mean:+.2f} ± {spread:.2f}", 64, y+44, 22,
                   MODEL[model], width=445)
            x = lambda value: x0+(value+23)/26*chartw
            d.line(x(mean-spread), y+51, x(mean+spread), y+51, MODEL[model], 3)
            d.dot(x(mean), y+51, 7, MODEL[model])
    d.text("Lower accuracy than A", x0+45, 591, 22, MUTED, width=550)
    d.text("Both primary effects are negative in every seed.", 64, 621, 25, bold=True)
    d.end()

    # 8. Two conditions per panel keep the count-specific pattern legible.
    d.start(8, "Per-count accuracy (%), mean ± sample SD. Each count/condition has 100 images per seed.")
    for panel, model in enumerate(MODEL):
        left = 64+panel*600
        d.text(model, left, 168, 29, bold=True, width=550)
        x0, y0, cw, ch = left+64, 247, 460, 283
        # Allow full mean +/- SD error bars to extend beyond the 0-100%
        # accuracy range. SD is a spread estimate, not a bounded confidence band.
        y_for = lambda value: y0+(105-value)/110*ch
        for tick in (0, 20, 40, 60, 80, 100):
            y = y_for(tick)
            d.line(x0, y, x0+cw, y, RULE)
            d.text(str(tick), left, y-12, 18, MUTED, width=56)
        for condition in "AB":
            coords = []
            for n in range(1, 6):
                rows = [r for r in PER_COUNT if r["model"] == model
                        and r["condition"] == condition and int(r["count"]) == n]
                mean, spread = mean_sd([100*float(r["accuracy"]) for r in rows])
                x, y = x0+(n-1)/4*cw, y_for(mean)
                d.line(x, y_for(mean+spread), x, y_for(mean-spread),
                       COND[condition], 1.7)
                coords.append((x,y))
                d.dot(x, y, 5.5, COND[condition])
            for a,b in zip(coords, coords[1:]):
                d.line(*a, *b, COND[condition], 2.3)
        for n in range(1,6):
            d.text(str(n), x0+(n-1)/4*cw-8, 548, 22, width=40)
        d.text("True count", left+225, 588, 23, MUTED, width=300)
    d.text("Both plots: A = grid/equal (blue), B = random/equal (orange)",
           64, 211, 22, width=1152)
    d.text("L/14 at count 1: 98.67% in A, 56.67% in B", 64, 628, 24, bold=True)
    d.end()

    # 9. A descriptive restriction does not replace the prespecified result.
    d.start(9, "Mean ± sample SD over three seeds. The post hoc slice retains all five caption choices.")
    rows = []
    for label, key, counts in [("Counts 1-5", "primary_accuracy_percent_by_seed", "main"),
                                ("Counts 2-5", "post_hoc_counts_2_to_5_accuracy_percent_by_seed", "post hoc")]:
        values = REPORT[key]["ViT-L/14"]
        delta = [b-a for a,b in zip(values["A"], values["B"])]
        mean, spread = mean_sd(delta)
        rows.append([label, counts, f"{mean:+.2f} ± {spread:.2f} pp"])
    draw_table(d, ["L/14 true counts", "Analysis", "Layout: B minus A"],
               rows, 64, 190, [360, 290, 502], row_height=83, size=27)
    d.text("Single-circle placement contributes -8.40 pp\nto the full five-count average.",
           64, 487, 31, bold=True, width=1145, leading=45)
    d.text("B/32 still loses 22.33 ± 1.46 pp on counts 2-5.", 64, 606, 26, width=1152)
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

    # 11. Concrete shortcuts and an experiment that could resolve one mechanism.
    d.start(11, "Area is exact in continuous geometry and approximate after rasterization.")
    limits = [("Area cue", "Total foreground area still increases with count."),
              ("Template cue", "Each count has one repeated fixed grid."),
              ("Scope", "Only circles, counts 1-5, and one caption set."),
              ("Uncertainty", "Three seeds vary the data, not model training.")]
    for i, (label, text) in enumerate(limits):
        y = 177+i*89
        d.text(label, 64, y, 24, ACCENT, bold=True, width=265)
        d.text(text, 350, y, 27, width=860, max_height=76)
    d.text("Next test", 64, 563, 24, ACCENT, bold=True, width=265)
    d.text("A prespecified single-circle position sweep\nwith fresh colors and seeds.",
           350, 563, 27, width=850, max_height=80)
    d.end()

    # 12. End the timed talk here. The remaining slides are explicitly backups.
    d.start(12)
    takeaways = [
        "Both manipulations lower five-count accuracy in every seed.",
        "L/14's layout effect reverses when count one is excluded.",
        "The paired probe reveals checkpoint-specific failure patterns.",
    ]
    for i, text in enumerate(takeaways):
        d.text(str(i+1), 64, 185+i*135, 42, ACCENT, bold=True, width=80)
        d.text(text, 170, 188+i*135, 32, width=1020, max_height=95)
    d.text("Questions", 64, 615, 27, MUTED)
    d.end()

    # B1. Provenance and the measured compute targets.
    d.start(13, "Same Apple M2 / MPS, 24 GB, float32. Cached checkpoints. Pipeline times exclude installation.")
    draw_table(d, ["Validation run", "Images", "Model predictions", "Time"],
               [["Smoke repeat", "20", "20", "15.01 s"],
                ["Full repeat", "6,000", "12,000", "1,031.21 s"],
                ["Reduced fallback", "3,000", "3,000", "52.34 s"]],
               64, 174, [370, 185, 320, 277], row_height=63, size=24)
    d.text("Fresh local clone and new environment: all eight tests passed.",
           64, 472, 27, width=1152)
    d.text("Full repeat: all 60,000 cosine values and scientific tables match exactly.",
           64, 530, 26, width=1152)
    d.text("Original run: db008dd. Clean repeat: 39d4bb5. CLIP source: a1d0717.",
           64, 605, 21, MUTED, width=1152)
    d.end()

    # B2. Enough detail to defend pairing, raster limits, and nonadditivity.
    d.start(14, "Mean ± sample SD over three dataset seeds. Interaction is exploratory.")
    d.text("Variable radii preserve Σ radius² = n × 16² within each quartet.",
           64, 169, 27, width=1152)
    d.text("Count 1: A = C and B = D. Raster area can differ slightly.",
           64, 222, 26, width=1152)
    keys = [("B - A", "layout_B_minus_A"), ("C - A", "size_C_minus_A"),
            ("D - A", "combined_D_minus_A"),
            ("D - B - C + A", "interaction_D_minus_B_minus_C_plus_A")]
    rows = []
    for label, key in keys:
        rows.append([label]+[f"{effect(m,key)[0]:+.2f} ± {effect(m,key)[1]:.2f}"
                            for m in MODEL])
    draw_table(d, ["Effect (pp)", "ViT-B/32", "ViT-L/14"], rows,
               64, 300, [440, 350, 362], row_height=52, size=24)
    d.text("B/32: D = 26.00% versus B = 25.07%. Combined changes do not always compound.",
           64, 599, 23, width=1152, max_height=64)
    d.end()

    # B3. Selected references are linked. The report contains the full bibliography.
    d.start(15)
    refs = [
        ("[1] Radford et al.  Learning Transferable Visual Models From Natural Language Supervision",
         "ICML 2021", "https://proceedings.mlr.press/v139/radford21a.html"),
        ("[2] Paiss et al.  Teaching CLIP to Count to Ten",
         "ICCV 2023", "https://openaccess.thecvf.com/content/ICCV2023/html/Paiss_Teaching_CLIP_to_Count_to_Ten_ICCV_2023_paper.html"),
        ("[3] OpenAI  Official CLIP implementation and pretrained checkpoints",
         "Pinned revision a1d071733d7111c9c014f024669f959182114e33", "https://github.com/openai/CLIP/tree/a1d071733d7111c9c014f024669f959182114e33"),
        ("[4] Yuksekgonul et al.  When and why vision-language models behave like bags-of-words",
         "ICLR 2023", "https://arxiv.org/abs/2210.01936"),
        ("[5] Thrush et al.  Winoground: Probing Vision and Language Models for Visio-Linguistic Compositionality",
         "CVPR 2022", "https://openaccess.thecvf.com/content/CVPR2022/html/Thrush_Winoground_Probing_Vision_and_Language_Models_for_Visio-Linguistic_Compositionality_CVPR_2022_paper.html"),
    ]
    for i, (title, detail, url) in enumerate(refs):
        y = 165+i*91
        bottom = d.text(title, 64, y, 22, width=1152, max_height=62)
        d.text(detail, 64, bottom+8, 17, MUTED, width=1152)
        d.c.linkURL(url, (64, H-bottom-30, 1216, H-y), relative=0, thickness=0)
    d.text("The final report contains 14 research papers plus the official implementation.",
           64, 632, 19, MUTED, width=1152)
    d.end()

    # B4. Accurate disclosure, without claiming the student has already reviewed it.
    d.start(16)
    d.text("Existing work", 64, 176, 24, ACCENT, bold=True, width=310)
    d.text("OpenAI CLIP encoders, tokenizer, preprocessing, and pretrained weights.",
           390, 176, 25, width=820, max_height=82)
    d.text("Project work", 64, 293, 24, ACCENT, bold=True, width=310)
    d.text("The paired synthetic probe, scoring harness, controlled ablations, "
           "audits, and count-specific failure analysis.",
           390, 293, 25, width=820, max_height=100)
    d.text("AI assistance", 64, 423, 24, ACCENT, bold=True, width=310)
    d.text("ChatGPT helped scope the design and proposal. Codex and delegated agents "
           "implemented code, ran and audited experiments, researched and drafted "
           "the report, and created these slides.",
           390, 423, 24, width=820, max_height=170)
    d.text("All model scores come from recorded inference. Independent student review is not claimed.",
           64, 620, 21, MUTED, width=1152, max_height=35)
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
        "timed_slides": 12, "backup_slides": 4, "timed_seconds": 600,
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
        "policy": "12 timed slides, then 4 labeled backups. No model inference or new scientific results.",
    }
    (HERE/"slide_content.json").write_text(json.dumps(content,indent=2)+"\n")
    print(f"Created {OUT} with 12 main slides (600s) and 4 backups.")
