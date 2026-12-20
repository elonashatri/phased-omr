"""A symbol detector on the encoder of a trained HanNoReE model, for OmniOMR staves.

    python scripts/detect_symbols.py --init .../musvit-tfdec-orig3-s42/best.pt --height 192 --output-dir .../detector-192

Finds the symbols of a staff (class, box, height on the staff) in the form the note-assembly
project reads, so a detected staff can be assembled into LMX. A CenterNet head on the ViT
features predicts class heatmaps, box sizes and offsets, and the staff lines per column, which
turn pixels into staff steps.

Trained on the OmniOMR train pages. Some of them are held out to set one confidence threshold per
class. Validation is used once, at the end, for the report; there is no checkpoint selection.
The input keeps the aspect of the 96 x 1024 band: a height of 192 reads 192 x 2048.
"""

import argparse
import json
import math
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import ground_tokens as grounding  # also puts note-assembly on the path
from hannoree.model import MusvitBackbone

import data  # note-assembly
import rules  # note-assembly

# Classes the assembler reads that have at least 10 examples on the train pages
CLASSES = """noteheadBlack noteheadHalf noteheadWhole noteheadBlackSmall stem beam
flag8thUp flag8thDown flag16thUp flag16thDown augmentationDot slur tie
restDoubleWhole restLonga restWhole restHalf restQuarter rest8th rest16th rest32nd
accidentalFlat accidentalSharp accidentalNatural gClef fClef cClef keySignature
timeSignature timeSigCommon timeSig2 timeSig3 timeSig4
articStaccatoAbove articStaccatoBelow articAccentAbove articAccentBelow articTenutoBelow
fermataAbove ornamentTrill tuplet tuplet3 tupletBracket tremolo1 tremolo2 tremolo3
graceNoteSlashStemUp repeat1Bar repeatBarSlash repeatLeft repeatRight
barlineSingle barlineHeavy barlineFinal""".split()
MERGED = {"measureSeparator": "barlineSingle", "gClefChange": "gClef", "fClefChange": "fClef", "cClefChange": "cClef"}
# Detections of one group at the same place exclude each other
GROUPS = [("notehead",), ("rest",), ("flag",), ("accidental",), ("gClef", "fClef", "cClef"), ("timeSig2", "timeSig3", "timeSig4"),
          ("slur", "tie"), ("barline", "repeatLeft", "repeatRight"), ("artic", "augmentationDot"), ("tremolo",),
          ("repeat1Bar", "repeatBarSlash")]
GRID = (48, 512)  # output cells, the same for every input size


def group_of(name):
    return next((i for i, group in enumerate(GROUPS) if name.startswith(group)), None)


# ==============================================================================
# Data
# ==============================================================================

def detectable(stem):
    """The annotated symbols the detector should find, in its classes."""
    symbols = []
    for s in grounding.load_symbols(stem):
        name = MERGED.get(s["c"], s["c"])
        if s["own"] and name in CLASSES:
            symbols.append(dict(s, c=name))
    # One line is often annotated both as a barline and as a measure separator, whose box is wide where a
    # system-high line is slanted: keep the narrower box
    middle = lambda s: s["x"] + s["w"] / 2
    bars = []
    for s in sorted((s for s in symbols if s["c"] == "barlineSingle"), key=lambda s: s["w"]):
        if all(abs(middle(s) - middle(o)) > 1.2 for o in bars):
            bars.append(s)
    return [s for s in symbols if s["c"] != "barlineSingle" or any(s is b for b in bars)]


def load_staff(args):
    """Image and targets of one staff, in fractions of the image size."""
    stem, height = args
    image = Image.open(data.GOLD / f"{stem}.jpg").convert("RGB")
    width_px, height_px = image.size
    pixels = np.asarray(image.resize((height * 1024 // 96, height)))
    nodes = list(grounding.ET.parse(data.staff_dir(stem) / "transcription.mung").getroot())
    lines = data._own_lines(nodes)
    upper, lower = data._line_profile(lines[0]), data._line_profile(lines[-1])
    columns = (np.arange(GRID[1]) + 0.5) / GRID[1] * width_px
    staff = np.stack([np.interp(columns, *lower), np.interp(columns, *upper)]) / height_px
    inside = (columns >= min(lower[0][0], upper[0][0])) & (columns <= max(lower[0][-1], upper[0][-1]))

    boxes, classes, shift = [], [], []
    for s in detectable(stem):
        name = s["c"]
        x, y, w, h = s["box"]
        left, top, right, bottom = max(x, 0), max(y, 0), min(x + w, width_px), min(y + h, height_px)
        if right <= left or bottom <= top:
            continue
        boxes.append([(left + right) / 2 / width_px, (top + bottom) / 2 / height_px,
                      (right - left) / width_px, (bottom - top) / height_px])
        classes.append(CLASSES.index(name))
        # What the ledger lines add to a notehead's measured height, in staff steps
        shift.append(s["pos"] - (s["top"] + s["bottom"]) / 2 if name.startswith("notehead") else 0.0)
    return {
        "stem": stem, "image": pixels, "size": (width_px, height_px),
        "boxes": np.array(boxes, np.float32).reshape(-1, 4), "classes": np.array(classes, np.int64),
        "shift": np.array(shift, np.float32), "staff": staff.astype(np.float32),
        "interline": float(np.median(lower[1]) - np.median(upper[1])) / (len(lines) - 1),
        "inside": inside, "five_lines": len(lines) == 5,
    }


def batch_of(staves, device, augment):
    """Images, heatmaps and regression targets of some staves on the device."""
    count = len(staves)
    images = torch.from_numpy(np.stack([s["image"] for s in staves])).to(device).permute(0, 3, 1, 2).float() / 255
    rows, columns = GRID
    heat = np.zeros((count, len(CLASSES), rows, columns), np.float32)
    staff_targets, inside = np.zeros((count, 2, columns), np.float32), np.zeros((count, columns), np.float32)
    cells, values = [], []
    affine = np.zeros((count, 2, 3), np.float32)
    for b, s in enumerate(staves):
        # New position = scale * old + move (+ slope * x for y), in fractions of the image
        sx, sy, mx, my, slope = 1.0, 1.0, 0.0, 0.0, 0.0
        if augment:
            sx, sy = random.uniform(0.85, 1.05), random.uniform(0.85, 1.1)
            mx = random.uniform(min(0, 1 - sx), max(0, 1 - sx)) + random.uniform(-0.01, 0.01)
            my, slope = (1 - sy) / 2 + random.uniform(-0.05, 0.05), random.uniform(-0.05, 0.05)
            my -= slope / 2
        # affine_grid maps new to old positions, in [-1, 1]
        a, c = 1 / sx, 1 / sy
        affine[b] = [[a, 0, a * (1 - 2 * mx) - 1], [-slope * a * c, c, c * (1 - 2 * my) - 1 - slope * a * c * (1 - 2 * mx)]]
        old = ((np.arange(columns) + 0.5) / columns - mx) / sx
        x_new = (np.arange(columns) + 0.5) / columns
        source = (np.arange(columns) + 0.5) / columns
        for k in range(2):
            staff_targets[b, k] = np.interp(old, source, s["staff"][k]) * sy + my + slope * old
        inside[b] = (np.interp(old, source, s["inside"].astype(np.float32), left=0, right=0) > 0.5) & (x_new > 0)
        for (cx, cy, w, h), k, shift in zip(s["boxes"], s["classes"], s["shift"]):
            cx, cy = cx * sx + mx, cy * sy + my + slope * cx
            gx, gy, gw, gh = cx * columns, cy * rows, w * sx * columns, h * sy * rows
            if not (0 <= gx < columns and 0 <= gy < rows):
                continue
            i, j = int(gy), int(gx)
            spread_x, spread_y = min(max(gw / 6, 0.6), 2.5), min(max(gh / 6, 0.6), 2.0)
            top, bottom, left, right = max(i - 5, 0), min(i + 6, rows), max(j - 7, 0), min(j + 8, columns)
            yy, xx = np.ogrid[top:bottom, left:right]
            bump = np.exp(-((xx - j) ** 2 / (2 * spread_x ** 2) + (yy - i) ** 2 / (2 * spread_y ** 2)))
            part = heat[b, k, top:bottom, left:right]
            np.maximum(part, bump, out=part)
            cells.append((b, i, j))
            values.append((gx - j, gy - i, math.log(max(gw, 0.25)), math.log(max(gh, 0.25)), shift,
                           float(CLASSES[k].startswith("notehead"))))
    if augment:
        grid = F.affine_grid(torch.from_numpy(affine).to(device), images.shape, align_corners=False)
        images = F.grid_sample(images, grid, padding_mode="border", align_corners=False)
        contrast = torch.empty(count, 1, 1, 1, device=device).uniform_(0.75, 1.25)
        brightness = torch.empty(count, 1, 1, 1, device=device).uniform_(-0.12, 0.12)
        images = ((images - 0.5) * contrast + 0.5 + brightness + 0.02 * torch.randn_like(images)).clamp(0, 1)
    to = lambda array: torch.from_numpy(np.asarray(array)).to(device)
    return images, {
        "heat": to(heat), "cells": to(np.array(cells, np.int64).reshape(-1, 3)),
        "values": to(np.array(values, np.float32).reshape(-1, 6)), "staff": to(staff_targets), "inside": to(inside),
        "five": to(np.array([s["five_lines"] for s in staves], np.float32)),
    }


# ==============================================================================
# Model
# ==============================================================================

def block(inputs, outputs, stride=1):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, stride, 1), nn.GroupNorm(16, outputs), nn.GELU())


class Detector(nn.Module):
    def __init__(self, vit_config, height):
        super().__init__()
        width = height * 1024 // 96
        self.backbone = MusvitBackbone(stave_height=height, max_width=width, vit_config=vit_config, bf16=True)
        self.backbone.set_trainable(True)
        stride = height // GRID[0]
        self.reduce = nn.Conv2d(self.backbone.hidden_size, 256, 1)
        self.up = nn.ModuleList(block(256, 256) for _ in range(int(math.log2(16 // stride))))
        # Fine detail straight from the pixels, at the output resolution
        self.fine = nn.Sequential(block(3, 64, 2), *[block(64, 64, 2) for _ in range(int(math.log2(stride)) - 1)], block(64, 64))
        self.merge = nn.Sequential(block(320, 256), block(256, 256))
        self.heat = nn.Sequential(block(256, 128), nn.Conv2d(128, len(CLASSES), 1))
        nn.init.constant_(self.heat[-1].bias, -4.6)
        self.box = nn.Sequential(block(256, 128), nn.Conv2d(128, 5, 1))
        self.staff = nn.Sequential(nn.Conv1d(128 * 12, 256, 5, padding=2), nn.GELU(), nn.Conv1d(256, 3, 5, padding=2))
        self.staff_in = block(256, 128)

    def forward(self, images):
        x = self.reduce(self.backbone(images).permute(0, 3, 1, 2))
        for layer in self.up:
            x = layer(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False))
        x = self.merge(torch.cat([x, self.fine(images)], 1))
        staff = F.adaptive_avg_pool2d(self.staff_in(x), (12, GRID[1])).flatten(1, 2)
        return self.heat(x).float(), self.box(x).float(), self.staff(staff).float()


def loss_of(output, target):
    heat, box, staff = output
    probability = heat.sigmoid().clamp(1e-5, 1 - 1e-5)
    gold = target["heat"]
    positive = gold.eq(1)
    focal = torch.where(positive, (1 - probability) ** 2 * probability.log(),
                        (1 - gold) ** 4 * probability ** 2 * (1 - probability).log())
    count = max(len(target["cells"]), 1)
    b, i, j = target["cells"].unbind(1)
    found, value = box[b, :, i, j], target["values"]
    boxes = F.l1_loss(found[:, :4], value[:, :4], reduction="sum") / count
    head = value[:, 5]
    ledger = ((found[:, 4] - value[:, 4]).abs() * head).sum() / head.sum().clamp(min=1)
    mask = target["inside"] * target["five"][:, None]
    lines = ((staff[:, :2] - target["staff"]).abs().sum(1) * mask).sum() / mask.sum().clamp(min=1)
    inside = F.binary_cross_entropy_with_logits(staff[:, 2], target["inside"])
    return -focal.sum() / count + boxes + 0.3 * ledger + 20 * lines + inside


# ==============================================================================
# From the output to an assembler's symbol list
# ==============================================================================

@torch.no_grad()
def detect(model, staves, device, floor=0.1, batch=8):
    """Raw detections of every staff: assembler symbols with a score, in interline units."""
    model.eval()
    out = []
    for at in range(0, len(staves), batch):
        part = staves[at:at + batch]
        images, _ = batch_of(part, device, augment=False)
        heat, box, staff = model(images)
        score = heat.sigmoid()
        peak = score * (F.max_pool2d(score, 3, 1, 1) == score) * (score > floor)
        for b, s in enumerate(part):
            width, height = s["size"]
            lines = staff[b].cpu().numpy()
            inside = lines[2] > 0
            if not inside.any():
                inside[:] = True
            columns = (np.arange(GRID[1]) + 0.5) / GRID[1] * width
            low, high = lines[0] * height, lines[1] * height
            interline = float(np.median((low - high)[inside])) / 4
            origin = float(columns[inside][0] - width / GRID[1] / 2)
            k, i, j = (t.cpu().numpy() for t in peak[b].nonzero(as_tuple=True))
            scores, values = peak[b].cpu().numpy()[k, i, j], box[b].cpu().numpy()[:, i, j]
            symbols = []
            for n in np.argsort(-scores)[:800]:
                dx, dy, w, h, ledger = values[:, n]
                cx, cy = (j[n] + dx) / GRID[1] * width, (i[n] + dy) / GRID[0] * height
                w, h = math.exp(w) / GRID[1] * width, math.exp(h) / GRID[0] * height
                base = float(np.interp(cx, columns[inside], low[inside]))
                step = lambda y: round((base - y) / (interline / 2), 1)
                name = CLASSES[k[n]]
                symbol = {"c": name, "x": round((cx - w / 2 - origin) / interline, 2), "w": round(w / interline, 2),
                          "h": round(h / interline, 2), "pos": step(cy), "top": step(cy - h / 2), "bottom": step(cy + h / 2),
                          "at": (cx, cy), "score": float(scores[n])}
                if name.startswith("notehead"):
                    symbol["pos"] = round(symbol["pos"] + float(ledger), 1)
                symbols.append(symbol)
            out.append(symbols)
    return out


def keep(symbols, threshold):
    """Detections above their class's threshold, without rivals at the same place."""
    kept = []
    for s in symbols:  # best score first
        if s["score"] < threshold[s["c"]]:
            continue
        group = group_of(s["c"])
        middle, level = s["x"] + s["w"] / 2, (s["top"] + s["bottom"]) / 2
        if any((o["c"] == s["c"] or group is not None and group_of(o["c"]) == group)
               and abs(o["x"] + o["w"] / 2 - middle) < 0.45 and abs((o["top"] + o["bottom"]) / 2 - level) < 0.8 for o in kept):
            continue
        kept.append(s)
    return sorted(({k: v for k, v in s.items() if k != "score"} for s in kept), key=lambda s: (s["x"], -s["pos"]))


def gold_symbols(stem, reduced=True):
    """The annotated symbols; `reduced` to what the detector can find. `at` is the centre in pixels."""
    symbols = detectable(stem) if reduced else [s for s in grounding.load_symbols(stem) if s["own"]]
    return [{k: v for k, v in s.items() if k not in ("id", "links", "box", "own")}
            | {"at": (s["box"][0] + s["box"][2] / 2, s["box"][1] + s["box"][3] / 2)} for s in symbols]


def match(gold, found, interline):
    """Pairs (gold, found) whose centres agree, closest first, whatever their classes."""
    options = []
    for g, a in enumerate(gold):
        for f, b in enumerate(found):
            dx, dy = abs(a["at"][0] - b["at"][0]) / interline, abs(a["at"][1] - b["at"][1]) / interline
            tall = a["c"].startswith(("barline", "repeatL", "repeatR"))
            if dx <= max(0.6, 0.35 * a["w"]) and (tall or dy <= max(0.6, 0.35 * a["h"])):
                options.append((a["c"] != b["c"], dx + (0 if tall else dy), g, f))
    pairs, used_g, used_f = [], set(), set()
    for _, _, g, f in sorted(options):
        if g not in used_g and f not in used_f and (gold[g]["c"] == found[f]["c"] or group_of(gold[g]["c"]) is not None
                                                    and group_of(gold[g]["c"]) == group_of(found[f]["c"])):
            pairs.append((g, f))
            used_g.add(g)
            used_f.add(f)
    return pairs


def thresholds(gold, raw, interlines, grid=None):
    """Per class, the threshold with the best F1 on the held-out train pages."""
    grid = grid or [round(0.1 + 0.05 * k, 2) for k in range(17)]
    counts = {t: defaultdict(Counter) for t in grid}
    for t in grid:
        flat = dict.fromkeys(CLASSES, t)
        for symbols, detections, interline in zip(gold, raw, interlines):
            found = keep(detections, flat)
            for s in symbols:
                counts[t][s["c"]]["gold"] += 1
            for s in found:
                counts[t][s["c"]]["found"] += 1
            for g, f in match(symbols, found, interline):
                counts[t][symbols[g]["c"]]["hit"] += symbols[g]["c"] == found[f]["c"]
    f1 = lambda c: 2 * c["hit"] / max(c["gold"] + c["found"], 1)
    total = {t: sum((counts[t][c] for c in CLASSES), Counter()) for t in grid}
    overall = max(grid, key=lambda t: f1(total[t]))
    return {c: max(grid, key=lambda t: (f1(counts[t][c]), -abs(t - overall)))
            if counts[grid[0]][c]["gold"] >= 15 else overall for c in CLASSES}


def report(gold, found, interlines):
    """Error rates in the terms of note-assembly's noise levels, and per class."""
    total, classes, heights = Counter(), defaultdict(Counter), Counter()
    for symbols, detections, interline in zip(gold, found, interlines):
        pairs = match(symbols, detections, interline)
        total.update(gold=len(symbols), found=len(detections), matched=len(pairs))
        for s in symbols:
            classes[s["c"]]["gold"] += 1
        for s in detections:
            classes[s["c"]]["found"] += 1
        for g, f in pairs:
            a, b = symbols[g], detections[f]
            total["wrong"] += a["c"] != b["c"]
            classes[a["c"]]["hit"] += a["c"] == b["c"]
            if a["c"].startswith("notehead"):
                heights["all"] += 1
                heights["right"] += round(a["pos"]) == round(b["pos"])
    percent = lambda part, whole: round(100 * part / max(whole, 1), 2)
    return {
        "symbols": total["gold"],
        "dropped": percent(total["gold"] - total["matched"], total["gold"]),
        "wrong_class": percent(total["wrong"], total["gold"]),
        "spurious": percent(total["found"] - total["matched"], total["gold"]),
        "notehead_height_right": percent(heights["right"], heights["all"]),
        "f1": {c: [percent(2 * n["hit"], n["gold"] + n["found"]), n["gold"]]
               for c, n in sorted(classes.items(), key=lambda t: -t[1]["gold"])},
    }


# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--init", required=True, help="A trained HanNoReE checkpoint with a MuSViT backbone")
    parser.add_argument("--height", type=int, default=96, choices=[96, 192])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="Use only some staves, to test the script")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train = data.subset("train", args.limit)
    pages = sorted({s.split("/")[1] for s in train})
    held_out = set(random.Random(0).sample(pages, max(1, len(pages) // 10)))
    validation = data.subset("validation", args.limit)
    with ProcessPoolExecutor(args.jobs) as pool:
        load = lambda stems: list(pool.map(load_staff, [(s, args.height) for s in stems], chunksize=4))
        fitting = load([s for s in train if s.split("/")[1] not in held_out])
        tuning = load([s for s in train if s.split("/")[1] in held_out])
        final = load(validation)
    print(f"{len(fitting)} training staves, {len(tuning)} for thresholds ({len(held_out)} pages), {len(final)} validation; "
          f"{sum(not s['five_lines'] for s in fitting)} training staves without 5 lines", flush=True)

    checkpoint = torch.load(args.init, map_location="cpu", weights_only=False)
    model = Detector(checkpoint["config"]["model"]["vit_config"], args.height)
    prefix = "encoder.backbone."
    model.backbone.load_state_dict({k[len(prefix):]: v for k, v in checkpoint["model"].items() if k.startswith(prefix)})
    model.to(device)
    backbone = list(model.backbone.parameters())
    rest = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    steps = args.epochs * math.ceil(len(fitting) / args.batch_size)
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": 3e-5}, {"params": rest, "lr": 5e-4}], weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda n: min((n + 1) / min(300, steps), 0.5 * (1 + math.cos(math.pi * n / steps)) + 0.01))

    for epoch in range(args.epochs):
        model.train()
        started, total = time.time(), 0.0
        order = random.sample(range(len(fitting)), len(fitting))
        batches = [order[k:k + args.batch_size] for k in range(0, len(order), args.batch_size)]
        for members in batches:
            images, target = batch_of([fitting[m] for m in members], device, augment=True)
            loss = loss_of(model(images), target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += loss.item()
        if epoch % 5 == 4 or epoch == 0:
            print(f"epoch {epoch + 1}/{args.epochs} loss {total / len(batches):.3f} {time.time() - started:.0f}s", flush=True)

    tuned = thresholds([gold_symbols(s["stem"]) for s in tuning], detect(model, tuning, device),
                       [s["interline"] for s in tuning])
    torch.save({"model": model.state_dict(), "classes": CLASSES, "thresholds": tuned, "height": args.height,
                "vit_config": checkpoint["config"]["model"]["vit_config"], "args": {k: str(v) for k, v in vars(args).items()}},
               args.output_dir / "detector.pt")

    import score  # note-assembly; needs the Zeus package
    results = {"thresholds": tuned}
    for name, staves in {"held-out train pages": tuning, "validation": final}.items():
        stems = [s["stem"] for s in staves]
        labels, gold = [data.gold(s) for s in stems], [gold_symbols(s) for s in stems]
        found = [keep(d, tuned) for d in detect(model, staves, device)]
        results[name] = {
            "detection": report(gold, found, [s["interline"] for s in staves]),
            "assembled from": {
                "all annotated symbols": score.score(labels, [rules.assemble(gold_symbols(s, reduced=False)) for s in stems]),
                "annotated, detector's classes": score.score(labels, [rules.assemble(g) for g in gold]),
                "detected symbols": score.score(labels, [rules.assemble(f) for f in found]),
            },
        }
        (args.output_dir / f"symbols.{name.split()[0]}.json").write_text(json.dumps(dict(zip(stems, found))))
    (args.output_dir / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
