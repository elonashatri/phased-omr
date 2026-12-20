"""Symbols of every staff of an OmniOMR split from a trained detector, read from the images alone.

    python scripts/predict_symbols.py --run .../runs/detector-192 --split test
    python scripts/predict_symbols.py --run .../runs/yolo26m-p2-192 --split validation      # with slurm/yolo.sh's path

Writes <run>/symbols.<split>-all.json: staff -> symbols, in the format of symbols.validation.json. It covers all
staves of the split's pages in splits.json (260 test, 226 validation), also the few without an LMX label that
samples.<split>.txt leaves out. No annotation is opened and nothing is scored or chosen here: the thresholds
are the ones the run stored.
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import detect_symbols as ours  # also puts note-assembly on the path
import data  # note-assembly


def stems_of(split):
    pages = json.loads((data.DATASET / "splits.json").read_text())[split]
    return [f"samples/{page}/Staves_{folder.name}" for page in pages
            for folder in sorted((data.DATASET / page / "Staves").iterdir(), key=lambda f: int(f.name))]


def load_image(stem, height):
    """A staff as detect_symbols.load_staff gives it, with empty targets."""
    image = Image.open(data.staff_dir(stem) / "image.jpg").convert("RGB")
    columns = ours.GRID[1]
    return {"stem": stem, "image": np.asarray(image.resize((height * 1024 // 96, height))), "size": image.size,
            "boxes": np.zeros((0, 4), np.float32), "classes": np.zeros(0, np.int64), "shift": np.zeros(0, np.float32),
            "staff": np.zeros((2, columns), np.float32), "inside": np.zeros(columns, bool), "interline": 1.0, "five_lines": True}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="Output folder of detect_symbols.py or detect_symbols_yolo.py")
    parser.add_argument("--split", required=True, choices=["validation", "test"])
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stems = stems_of(args.split)

    if (args.run / "detector.pt").exists():
        checkpoint = torch.load(args.run / "detector.pt", map_location="cpu", weights_only=False)
        assert checkpoint["classes"] == ours.CLASSES
        staves = [load_image(s, checkpoint["height"]) for s in stems]
        model = ours.Detector(checkpoint["vit_config"], checkpoint["height"])
        model.load_state_dict(checkpoint["model"])
        found = [ours.keep(d, checkpoint["thresholds"]) for d in ours.detect(model.to(device), staves, device)]
    else:
        import detect_symbols_yolo as yolo
        from ultralytics import YOLO
        results = json.loads((args.run / "results.json").read_text())
        height = int(results["args"]["height"])
        checkpoint = torch.load(results["args"]["staff_lines"], map_location="cpu", weights_only=False)
        assert checkpoint["height"] == height, "the staff lines come from a detector of another input size"
        staves = [load_image(s, height) for s in stems]
        lines = yolo.staff_lines(checkpoint, staves, device)
        with tempfile.TemporaryDirectory(prefix="yolo-predict-") as work:  # on the node's own disk
            paths = []
            for n, s in enumerate(staves):
                paths.append(f"{work}/{n:04}.png")
                Image.fromarray(s["image"]).save(paths[-1])
            model = YOLO(args.run / "train" / "weights" / "last.pt")
            raw, ledgers = yolo.detect(model, paths, staves, lines, height * 1024 // 96, device)
        thresholds = results["thresholds"]
        found = [ours.keep(d, thresholds) for d in yolo.with_heights(raw, ledgers, thresholds[yolo.LEDGER])]

    output = args.run / f"symbols.{args.split}-all.json"
    output.write_text(json.dumps(dict(zip(stems, found))))
    print(f"{len(stems)} staves, {sum(map(len, found))} symbols -> {output}")
    stored = args.run / f"symbols.{args.split}.json"
    if stored.exists():  # the run's own output for the staves with a label must come out the same
        old, new = json.loads(stored.read_text()), json.loads(output.read_text())
        same = sum(old[s] == new[s] for s in old)
        counts = sum(len(old[s]) == len(new[s]) for s in old)
        print(f"check against {stored.name}: {same} of {len(old)} staves identical, {counts} with the same number of symbols")


if __name__ == "__main__":
    main()
