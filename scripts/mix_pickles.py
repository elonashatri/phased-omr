"""Print the Zeus pickle paths of a training mix, the selection split or the test suite of data/mixes.yaml,
one per line, for passing to `hannoree train` and `hannoree evaluate`.

    python scripts/mix_pickles.py mix nosmash-withomni     # --train
    python scripts/mix_pickles.py selection                # --dev
    python scripts/mix_pickles.py test                     # --test
"""

import argparse
import sys
from pathlib import Path

import yaml

CONFIG = Path(__file__).resolve().parent.parent / "data" / "mixes.yaml"


def pickle_path(root: Path, source: dict, split: str) -> Path:
    """`zeus pickle --image-suffix X` names the pickle after the suffix without its extension."""
    image = source.get("image") or ".jpg"
    variant = Path(image).stem if image.startswith("_") else ""
    return root / source["dataset"] / f"samples{variant}.{split}.pickle"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["mix", "selection", "test"])
    parser.add_argument("name", nargs="?", help="The mix, with 'mix'.")
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    root, sources = Path(cfg["root"]), cfg["sources"]

    if args.what == "mix":
        if args.name not in cfg["mixes"]:
            parser.error(f"unknown mix '{args.name}', expected one of: {', '.join(cfg['mixes'])}")
        entries = [(name, "train") for name in cfg["mixes"][args.name]["sources"]]
    elif args.what == "selection":
        entries = [(cfg["selection"]["source"], cfg["selection"]["split"])]
    else:
        entries = [(entry["source"], "test") for entry in cfg["test_suite"]]

    paths = [pickle_path(root, sources[name], split) for name, split in entries]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        print("Missing pickles:\n  " + "\n  ".join(missing), file=sys.stderr)
        return 1
    print("\n".join(str(p) for p in paths))
    return 0


if __name__ == "__main__":
    sys.exit(main())
