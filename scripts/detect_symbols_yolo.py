"""YOLO as a standard detector to compare scripts/detect_symbols.py with, on the same staves and scores.

    python scripts/detect_symbols_yolo.py --model yolo26m-p2.yaml --height 192 \\
        --staff-lines .../detector-v2-96/detector.pt --output-dir .../yolo26m-p2-192

Same as for our detector: the training, threshold and validation staves, the input size, the number of
epochs, the classes, the choice of one threshold per class, no checkpoint selection, and the scoring.

What YOLO cannot predict comes from elsewhere:
- Staff lines: predicted by our detector (--staff-lines), so that only the symbols differ.
- The height of notes on ledger lines: YOLO also learns to find the ledger lines, and they are counted
  with note-assembly's rule.

Ultralytics (AGPL-3.0) lives outside the venv; slurm/yolo.sh puts it on the path.
"""

import argparse
import json
import random
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import detect_symbols as ours  # also puts note-assembly on the path
import data  # note-assembly
import rules  # note-assembly

LEDGER = "legerLine"
NAMES = ours.CLASSES + [LEDGER]
# Ultralytics drops boxes thinner than 2 px after augmentation: without a minimum, stems and ledger lines vanish
THINNEST = 3
GRID = [0.02, 0.05] + [round(0.1 + 0.05 * k, 2) for k in range(17)]  # YOLO's scores run lower than ours


def ledger_boxes(stem, size):
    """Ledger lines as centre x, centre y, width and height, in fractions of the image."""
    nodes = data.ET.parse(data.staff_dir(stem) / "transcription.mung").getroot()
    out = []
    for node in nodes:
        if node.findtext("ClassName") == LEDGER:
            x, y, w, h = data._box(node)
            left, top, right, bottom = max(x, 0), max(y, 0), min(x + w, size[0]), min(y + h, size[1])
            if right > left and bottom > top:
                out.append([(left + right) / 2 / size[0], (top + bottom) / 2 / size[1],
                            (right - left) / size[0], (bottom - top) / size[1]])
    return out


def write_staves(staves, folder):
    """Images and labels in YOLO's format; returns the image paths, in the order of the staves."""
    (folder / "images").mkdir(parents=True)
    (folder / "labels").mkdir()
    paths = []
    for n, s in enumerate(staves):
        height, width = s["image"].shape[:2]
        path = folder / "images" / f"{n:04}.png"
        Image.fromarray(s["image"]).save(path)
        rows = [(k, *box) for k, box in zip(s["classes"], s["boxes"])]
        rows += [(NAMES.index(LEDGER), *box) for box in ledger_boxes(s["stem"], s["size"])]
        text = []
        for k, x, y, w, h in rows:
            w, h = max(w, THINNEST / width), max(h, THINNEST / height)
            x, y = min(max(x, w / 2), 1 - w / 2), min(max(y, h / 2), 1 - h / 2)  # inside the image
            text.append(f"{int(k)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
        (folder / "labels" / f"{n:04}.txt").write_text("\n".join(text) + "\n")
        paths.append(str(path))
    return paths


@torch.no_grad()
def staff_lines(checkpoint, staves, device):
    """Per staff, what detect_symbols.detect derives from its staff-line output."""
    model = ours.Detector(checkpoint["vit_config"], checkpoint["height"])
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    out = []
    for s in staves:
        images, _ = ours.batch_of([s], device, augment=False)
        lines = model(images)[2][0].cpu().numpy()
        width, height = s["size"]
        inside = lines[2] > 0
        if not inside.any():
            inside[:] = True
        columns = (np.arange(ours.GRID[1]) + 0.5) / ours.GRID[1] * width
        low, high = lines[0] * height, lines[1] * height
        out.append({"columns": columns[inside], "low": low[inside],
                    "interline": float(np.median((low - high)[inside])) / 4,
                    "origin": float(columns[inside][0] - width / ours.GRID[1] / 2)})
    return out


def detect(model, paths, staves, lines, size, device):
    """YOLO's detections of every staff in our detector's form, ledger lines apart; best score first."""
    raw, ledgers = [], []
    for path, s, line in zip(paths, staves, lines):
        boxes = model.predict(path, imgsz=size, rect=True, conf=GRID[0], max_det=1000, device=device, verbose=False)[0].boxes
        width, height = s["size"]
        symbols, own = [], []
        for (cx, cy, w, h), k, score in sorted(zip(boxes.xywhn.tolist(), boxes.cls.tolist(), boxes.conf.tolist()),
                                               key=lambda t: -t[2]):
            cx, cy, w, h = cx * width, cy * height, w * width, h * height
            base = float(np.interp(cx, line["columns"], line["low"]))
            step = lambda y: round((base - y) / (line["interline"] / 2), 1)
            symbol = {"c": NAMES[int(k)], "x": round((cx - w / 2 - line["origin"]) / line["interline"], 2),
                      "w": round(w / line["interline"], 2), "h": round(h / line["interline"], 2), "pos": step(cy),
                      "top": step(cy - h / 2), "bottom": step(cy + h / 2), "at": (cx, cy), "score": score}
            (own if symbol["c"] == LEDGER else symbols).append(symbol)
        raw.append(symbols)
        ledgers.append(own)
    return raw, ledgers


def with_heights(raw, ledgers, threshold):
    """Noteheads' heights read off the ledger lines above the threshold."""
    out = []
    for symbols, own in zip(raw, ledgers):
        own = [line for line in own if line["score"] >= threshold]
        out.append([dict(s, pos=data._ledger_height(s, own)) if s["c"].startswith("notehead") else s for s in symbols])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="yolo26m.yaml", help="Architecture; -p2 adds a fine scale for tiny objects")
    parser.add_argument("--weights", required=True, help="COCO weights, loaded where the layers match")
    parser.add_argument("--staff-lines", required=True, help="detector.pt of scripts/detect_symbols.py")
    parser.add_argument("--height", type=int, default=96, choices=[96, 192])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="Use only some staves, to test the script")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--recipe", default="long", choices=["default", "long"],
                        help="default: Ultralytics' own choices, which update the weights only once per 64 images, "
                             "about 1,000 times here; long: once per batch, as for our detector, at Ultralytics' AdamW rate")
    args = parser.parse_args()
    from ultralytics import YOLO
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # The same split of the train pages as in detect_symbols.py
    train = data.subset("train", args.limit)
    pages = sorted({s.split("/")[1] for s in train})
    held_out = set(random.Random(0).sample(pages, max(1, len(pages) // 10)))
    with ProcessPoolExecutor(args.jobs) as pool:
        load = lambda stems: list(pool.map(ours.load_staff, [(s, args.height) for s in stems], chunksize=4))
        fitting = load([s for s in train if s.split("/")[1] not in held_out])
        tuning = load([s for s in train if s.split("/")[1] in held_out])
        final = load(data.subset("validation", args.limit))
    print(f"{len(fitting)} training staves, {len(tuning)} for thresholds, {len(final)} validation", flush=True)

    work = Path(tempfile.mkdtemp(prefix="yolo-data-"))  # on the node's own disk: the images would fill the troja quota
    folders = {"train": fitting, "held-out": tuning, "validation": final}
    paths = {name: write_staves(staves, work / name) for name, staves in folders.items()}
    # YOLO insists on a "val" set; the held-out train pages serve, and nothing is selected on them
    (work / "data.yaml").write_text(json.dumps({
        "path": str(work), "train": "train/images", "val": "held-out/images", "names": dict(enumerate(NAMES))}))

    width = args.height * 1024 // 96
    recipe = {"nbs": args.batch_size, "optimizer": "AdamW", "lr0": 1e-3, "cos_lr": True} if args.recipe == "long" else {}
    model = YOLO(args.model).load(args.weights)
    model.train(
        data=str(work / "data.yaml"), imgsz=width, rect=True, epochs=args.epochs, patience=0, batch=args.batch_size,
        device=0 if device == "cuda" else "cpu", workers=args.jobs, seed=args.seed, val=False, plots=False,
        project=str(args.output_dir), name="train", exist_ok=True,
        # Music must not be mirrored; otherwise close to our detector's augmentation
        fliplr=0.0, flipud=0.0, degrees=0.3, translate=0.05, scale=0.12, **recipe)
    last = args.output_dir / "train" / "weights" / "last.pt"
    model = YOLO(last)

    checkpoint = torch.load(args.staff_lines, map_location="cpu", weights_only=False)
    at_its_size = folders if checkpoint["height"] == args.height else None
    if at_its_size is None:
        with ProcessPoolExecutor(args.jobs) as pool:
            at_its_size = {name: list(pool.map(ours.load_staff, [(s["stem"], checkpoint["height"]) for s in folders[name]], chunksize=4))
                           for name in ("held-out", "validation")}
    raw, ledgers = {}, {}
    for name in ("held-out", "validation"):
        lines = staff_lines(checkpoint, at_its_size[name], device)
        raw[name], ledgers[name] = detect(model, paths[name], folders[name], lines, width, device)

    interlines = [s["interline"] for s in tuning]
    gold = [ours.gold_symbols(s["stem"]) for s in tuning]
    tuned = ours.thresholds(gold, raw["held-out"], interlines, GRID)
    # The ledger lines' threshold: the one that gets most noteheads to the right height
    right = lambda t: ours.report(gold, [ours.keep(d, tuned) for d in with_heights(raw["held-out"], ledgers["held-out"], t)],
                                  interlines)["notehead_height_right"]
    ledger = max(GRID, key=right)

    import score  # note-assembly; needs the Zeus package
    results = {"thresholds": tuned | {LEDGER: ledger}, "args": {k: str(v) for k, v in vars(args).items()}}
    for name, label in {"held-out": "held-out train pages", "validation": "validation"}.items():
        staves = folders[name]
        stems = [s["stem"] for s in staves]
        labels, gold = [data.gold(s) for s in stems], [ours.gold_symbols(s) for s in stems]
        found = [ours.keep(d, tuned) for d in with_heights(raw[name], ledgers[name], ledger)]
        results[label] = {
            "detection": ours.report(gold, found, [s["interline"] for s in staves]),
            "assembled from": {
                "annotated, detector's classes": score.score(labels, [rules.assemble(g) for g in gold]),
                "detected symbols": score.score(labels, [rules.assemble(f) for f in found]),
            },
        }
        (args.output_dir / f"symbols.{name}.json").write_text(json.dumps(dict(zip(stems, found))))
    (args.output_dir / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    shutil.rmtree(work)
    (last.parent / "best.pt").unlink(missing_ok=True)  # chosen on the held-out pages, not used


if __name__ == "__main__":
    main()
