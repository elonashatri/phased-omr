"""Verify data/mixes.yaml against the datasets on disk.

Checks that every source's train count matches the staves that actually have an image,
that every mix sums to its declared size, that selection and test splits have the declared
sizes, and that no stem of a training mix occurs in a validation or test split of the same
dataset. Exits with status 1 if anything is wrong.

    python scripts/check_mixes.py [data/mixes.yaml]
"""

import os
import sys
from pathlib import Path

import yaml


def read_stems(root: Path, dataset: str, split: str) -> list[str] | None:
    path = root / dataset / f"samples.{split}.txt"
    if not path.exists():
        return None
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


_listings: dict[Path, set[str]] = {}


def file_exists(path: Path) -> bool:
    """Existence check through one cached listing per folder: the datasets are on network
    storage, where one stat call per staff takes many minutes."""
    folder = path.parent
    if folder not in _listings:
        try:
            _listings[folder] = {entry.name for entry in os.scandir(folder)}
        except FileNotFoundError:
            _listings[folder] = set()
    return path.name in _listings[folder]


def stems_with_image(root: Path, source: dict, split: str) -> list[str] | None:
    stems = read_stems(root, source["dataset"], split)
    if stems is None:
        return None
    folder = root / source["dataset"]
    return [s for s in stems if file_exists(folder / f"{s}{source['image']}")]


def main() -> int:
    config_path = Path(sys.argv[1] if len(sys.argv) > 1 else "data/mixes.yaml")
    cfg = yaml.safe_load(config_path.read_text())
    root = Path(cfg["root"])
    sources = cfg["sources"]
    errors: list[str] = []

    def check(ok: bool, message: str):
        print(("ok    " if ok else "ERROR ") + message)
        if not ok:
            errors.append(message)

    # Sources: train counts
    train_stems: dict[str, set[str]] = {}
    for name, src in sources.items():
        if src.get("pickle_only"):
            pickles = sorted(p.name for p in (root / src["dataset"]).glob("samples.*.pickle"))
            check(bool(pickles), f"source {name}: pickle only, found {pickles}")
            continue
        stems = stems_with_image(root, src, "train")
        if stems is None:
            check(False, f"source {name}: samples.train.txt is missing")
            continue
        train_stems[name] = set(stems)
        check(len(stems) == src["train"], f"source {name}: {len(stems)} train staves with image (declared {src['train']})")

    # Mixes: sizes, and no pickle-only or unknown source
    for name, mix in cfg["mixes"].items():
        unknown = [s for s in mix["sources"] if s not in train_stems]
        if unknown:
            check(False, f"mix {name}: sources not usable for training: {unknown}")
            continue
        total = sum(len(train_stems[s]) for s in mix["sources"])
        check(total == mix["staves"], f"mix {name}: {total} staves per epoch (declared {mix['staves']})")

    # Leakage: a training stem must not be in validation or test of its dataset
    for name, stems in train_stems.items():
        for split in ("validation", "test"):
            held_out = read_stems(root, sources[name]["dataset"], split)
            if held_out is None:
                check(False, f"source {name}: samples.{split}.txt is missing")
                continue
            overlap = stems & set(held_out)
            check(not overlap, f"source {name}: {len(overlap)} train staves also in {split}")

    # Selection and test sizes
    def check_split(entry: dict, split: str, label: str):
        src = sources[entry["source"]]
        if src.get("pickle_only"):
            exists = (root / src["dataset"] / f"samples.{split}.pickle").exists()
            check(exists, f"{label} {entry['source']}/{split}: pickle exists")
            return
        stems = stems_with_image(root, src, split)
        if stems is None:
            check(False, f"{label} {entry['source']}/{split}: manifest is missing")
        elif "staves" in entry:
            check(len(stems) == entry["staves"], f"{label} {entry['source']}/{split}: {len(stems)} staves (declared {entry['staves']})")
        else:
            check(len(stems) > 0, f"{label} {entry['source']}/{split}: {len(stems)} staves with image")

    check_split(cfg["selection"], cfg["selection"]["split"], "selection")
    for entry in cfg["test_suite"]:
        check_split(entry, "test", "test")

    # Selection must not use a forbidden split
    sel = cfg["selection"]
    forbidden = {(f["source"], f["split"]) for f in cfg["forbidden_for_selection"]}
    check((sel["source"], sel["split"]) not in forbidden, "selection split is not a forbidden one")

    # Protocols reference existing mixes
    for name, proto in cfg["protocols"].items():
        for stage in ("train", "finetune"):
            mix = proto[stage]
            check(mix is None or mix in cfg["mixes"], f"protocol {name}: {stage} mix {mix!r} is defined")

    print(f"\n{len(errors)} error(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
