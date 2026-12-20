"""What the detected symbols are worth, as an e-mail: run after slurm/detector.sh.

    python scripts/detector_report.py --runs detector-96 detector-192 [--outbox]

Compares on the 218 OmniOMR validation staves, never on test:
- the rule-based assembler fed with detected symbols, against perfect and damaged symbols;
- a vote of the end-to-end models, with and without the detector's transcription as one more voter.
With --yolo it compares our detectors with YOLO runs (slurm/yolo.sh) instead of the vote.
The vote has nothing to tune: per staff, the output closest to all the others wins.

With --outbox the report is queued for scripts/training_report.py, which e-mails it.
"""

import argparse
import json
import random
from datetime import datetime
from pathlib import Path

from rapidfuzz.distance import Levenshtein

import detect_symbols as detector  # also puts note-assembly on the path
import data  # note-assembly
import rules  # note-assembly

WORK = Path("/lnet/troja/work/people/shatri/phased-omr")
MODELS = {  # musibench model name -> what it is
    "hannoree-v1.0.0": "MuSViT + Zeus decoder (released)",
    "musvit-tfdec-orig3-s42": "MuSViT + transformer decoder",
    "cradio-orig3-s42": "C-RADIO + Zeus decoder",
    "cradio-nosmash-withomni-s42": "C-RADIO + Zeus decoder, with rendered images",
}
# The rules with damaged symbols (note-assembly, rules v4, before the second fix of its symbol list, which
# lowers the perfect-symbols SER from 15.69 to 14.73; not measured again since)
DAMAGED = {2: 25.14, 5: 37.06, 10: 49.53}


def predictions(model, stems):
    """The model's newest complete set of validation transcriptions, or None."""
    for folder in sorted((WORK / "external/musibench/predictions").glob(model + "__*"), reverse=True):
        info = json.loads((folder / "prediction.json").read_text())
        if info["split"]["name"] != "validation" or info["model"]["name"] != model:
            continue
        paths = []
        for stem in stems:
            _, page, name = stem.split("/")
            paths.append(folder / "pages" / page / "Staves" / name.split("_", 1)[1] / "transcription.lmx")
        if all(p.exists() for p in paths):
            return [" ".join(p.read_text().split()) for p in paths]
    return None


def vote(candidates):
    tokens = [c.split() for c in candidates]
    return candidates[min(range(len(tokens)), key=lambda i: sum(Levenshtein.distance(tokens[i], t) for t in tokens))]


class Scores:
    """Edits per staff, for SER and for its difference between two systems with an interval over pages."""

    def __init__(self, stems, gold):
        self.gold = [g.split() for g in gold]
        self.pages = {}
        for i, stem in enumerate(stems):
            self.pages.setdefault(stem.split("/")[1], []).append(i)
        rng = random.Random(0)
        names = sorted(self.pages)
        self.samples = [[i for p in rng.choices(names, k=len(names)) for i in self.pages[p]] for _ in range(5000)]

    def edits(self, output):
        return [Levenshtein.distance(g, o.split()) for g, o in zip(self.gold, output)]

    def ser(self, output):
        return 100 * sum(self.edits(output)) / sum(map(len, self.gold))

    def difference(self, a, b):
        delta = [x - y for x, y in zip(self.edits(a), self.edits(b))]
        values = sorted(100 * sum(delta[i] for i in s) / sum(len(self.gold[i]) for i in s) for s in self.samples)
        return self.ser(a) - self.ser(b), values[125], values[-126]


SHOWN = ["noteheadBlack", "noteheadHalf", "stem", "beam", "restQuarter", "rest8th", "augmentationDot", "accidentalSharp",
         "accidentalFlat", "accidentalNatural", "slur", "tie", "articStaccatoAbove", "articAccentAbove", "tuplet"]


def yolo_report(runs, yolo_runs, stems, scores):
    """Our detectors against YOLO: subject and lines."""
    found, results, failed = {}, {}, []
    for run in runs + yolo_runs:
        folder = WORK / "runs" / run
        if not (folder / "results.json").exists():
            failed.append(run)
            continue
        symbols = json.loads((folder / "symbols.validation.json").read_text())
        found[run] = [rules.assemble(symbols[s]) for s in stems]
        results[run] = json.loads((folder / "results.json").read_text())
    lines = [
        "WHAT WAS RUNNING",
        "  YOLO26, a standard object detector, trained to find the symbols on a staff, as a comparison for",
        "  our own detector. Same training staves, image sizes, number of epochs and scoring.",
        "  Why: reviewers will ask whether a standard detector would do as well as ours.",
        "  Names: p2 = with an extra fine scale for tiny objects; default = YOLO's own training settings;",
        "  the others update the weights as often as ours does. 96 and 192 = image height in pixels.",
        "",
        "RESULTS (218 OmniOMR validation staves; the test set was not used)",
        "",
        "  SER of the rule-based transcription from the detected symbols (lower is better), % of symbols",
        "  missed, given the wrong class and extra, and % of found noteheads at the right height on the staff.",
        "  'train pages' = SER on 5 training pages kept out of training; only these may be used to choose.",
        "",
        f"     {'':<26} {'SER':>6} {'missed':>7} {'wrong':>6} {'extra':>6} {'height':>7} {'train pages':>12}",
    ]
    choice = lambda run: results[run]["held-out train pages"]["assembled from"]["detected symbols"]["SER"]
    for run in found:
        d = results[run]["validation"]["detection"]
        lines.append(f"     {run:<26} {scores.ser(found[run]):6.2f} {d['dropped']:7.2f} {d['wrong_class']:6.2f} {d['spurious']:6.2f} "
                     f"{d['notehead_height_right']:7.2f} {choice(run):12.2f}")
    mine, theirs = [r for r in runs if r in found], [r for r in yolo_runs if r in found]
    if mine and theirs:
        a, b = min(mine, key=choice), min(theirs, key=choice)
        change, low, high = scores.difference(found[b], found[a])
        f1 = {run: results[run]["validation"]["detection"]["f1"] for run in (a, b)}
        lines += ["", f"  Per symbol type, F1 in % (higher is better): {a} against {b},", "  the best of each on the training pages kept out", ""]
        lines += [f"     {c:<22} {f1[a].get(c, [0])[0]:7.2f} {f1[b].get(c, [0])[0]:7.2f}   ({f1[a][c][1]} in validation)"
                  for c in SHOWN if c in f1[a]]
        clear = "better" if high < 0 else "worse" if low > 0 else None
        lines += ["", "WHAT IT MEANS", f"  YOLO's SER minus ours: {change:+.2f} (95% range {low:+.2f} to {high:+.2f}).",
                  f"  YOLO is clearly {clear} than our detector." if clear else "  No clear difference: the 95% range includes zero."]
    if failed:
        lines.append(f"  NO RESULTS for {', '.join(failed)}: the job stopped early. See logs/phased-yolo.*.err")
    lines += ["", "CAUTION", "  One training run each. YOLO predicts no staff lines, so it was given the ones our detector predicts.",
              "  YOLO started from everyday photos (COCO), ours from a model that already reads music.", ""]
    return "OMR detector against YOLO: " + ("results" if theirs else "stopped without results"), lines


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", default=["detector-96", "detector-192"])
    parser.add_argument("--yolo", nargs="+", default=[], help="YOLO runs to compare the --runs with")
    parser.add_argument("--outbox", action="store_true")
    args = parser.parse_args()

    stems = data.stems("validation")
    scores = Scores(stems, [data.gold(s) for s in stems])
    if args.yolo:
        return send(*yolo_report(args.runs, args.yolo, stems, scores), args.outbox)
    perfect = [rules.assemble(detector.gold_symbols(s)) for s in stems]
    models = {name: predictions(name, stems) for name in MODELS}
    missing = [name for name, output in models.items() if output is None]
    models = {name: output for name, output in models.items() if output is not None}
    voters = list(models.values())
    baseline = [vote(list(c)) for c in zip(*voters)] if len(voters) > 2 else None

    lines = [
        "WHAT WAS RUNNING",
        "  A symbol detector: it looks at a staff image and finds every notehead, stem, rest, accidental",
        "  and so on, with its position. It starts from the encoder of your MuSViT + transformer model and",
        "  was trained on the OmniOMR training pages, once per image size.",
        "  Why: the ISMIR idea needs symbols as independent evidence to check and correct what the",
        "  end-to-end models write. This tells whether detected symbols are accurate enough for that.",
        "",
        "RESULTS (218 OmniOMR validation staves; SER, lower is better; the test set was not used)",
        "",
        "1. Transcribing from symbols only, with the rule-based assembler",
        f"     perfect symbols                {scores.ser(perfect):6.2f}",
    ]
    lines += [f"     symbols damaged at {rate:2}%         {ser:6.2f}" for rate, ser in DAMAGED.items()]
    found, failed = {}, []
    for run in args.runs:
        folder = WORK / "runs" / run
        if not (folder / "results.json").exists():
            failed.append(run)
            continue
        symbols = json.loads((folder / "symbols.validation.json").read_text())
        found[run] = [rules.assemble(symbols[s]) for s in stems]
        lines.append(f"     {'DETECTED, ' + run:<30} {scores.ser(found[run]):6.2f}")
    lines += ["     (Damaged: that share missed, the same share mislabelled and as many added. Measured on a slightly",
              "      older symbol list, so compare roughly.)"]
    if "detector-96" in found and "detector-v2-96" in found:
        lines.append("     (detector-96 learned from that older list too; detector-v2-96 and detector-192 from the new one.)")
    lines.append("")
    for run in found:
        r = json.loads((WORK / "runs" / run / "results.json").read_text())["validation"]["detection"]
        lines.append(f"     {run}: {r['dropped']}% of symbols missed, {r['wrong_class']}% given the wrong class, "
                     f"{r['spurious']}% extra; staff height right for {r['notehead_height_right']}% of the noteheads found")
    lines += ["", "2. End-to-end models, and a vote between them"]
    lines += [f"     {MODELS[name]:<46} {scores.ser(output):6.2f}" for name, output in models.items()]
    helps = []
    if baseline:
        lines.append(f"     {'vote of these ' + str(len(voters)):<46} {scores.ser(baseline):6.2f}")
        for label, extra in [*found.items(), ("perfect symbols", perfect)]:
            joined = [vote(list(c)) for c in zip(*voters, extra)]
            change, low, high = scores.difference(joined, baseline)
            lines.append(f"     {'  + rules on ' + label:<46} {scores.ser(joined):6.2f}   ({change:+.2f}, 95% range {low:+.2f} to {high:+.2f})")
            if label in found and high < 0:
                helps.append(label)

    lines += ["", "WHAT IT MEANS"]
    if found:
        best = min(found, key=lambda run: scores.ser(found[run]))
        ser = scores.ser(found[best])
        if ser <= DAMAGED[2]:
            verdict = "Good enough: better than symbols damaged at 2%. Go on to the checking and correction step."
        elif ser <= DAMAGED[5]:
            verdict = "In between: worse than 2% damage, better than 5%. Useful as a second opinion at most, for now."
        else:
            verdict = ("Not good enough yet: worse than symbols damaged at 5%. It needs more training data (e.g. Smashcima),\n"
                       "  or the paper should rely on training with positions only.")
        lines += [f"  Best: {best}. {verdict}"]
        if baseline:
            lines.append("  Adding it to the vote " + (f"helps clearly ({', '.join(helps)})." if helps else
                         "gives no clear gain: the 95% range includes zero."))
    if failed:
        lines.append(f"  NO RESULTS for {', '.join(failed)}: the job stopped early. See logs/phased-detect.*.err")
    if missing:
        lines.append(f"  Left out of the vote, no validation output: {', '.join(missing)}")
    lines += ["", "CAUTION", "  One training run per size. The end-to-end models were selected on these same staves, so their",
              "  scores are slightly flattering; the detector was not.", ""]

    send("OMR detector: " + ("results" if found else "stopped without results"), lines, args.outbox)


def send(subject, lines, to_outbox):
    text = f"{datetime.now():%a %d %b %H:%M}\n\n" + "\n".join(lines)
    print(f"Subject: {subject}\n\n{text}")
    if to_outbox:
        outbox = WORK / "logs" / "outbox"
        outbox.mkdir(exist_ok=True)
        path = outbox / f"detector-{datetime.now():%Y%m%d-%H%M%S}.txt"
        path.with_suffix(".part").write_text(f"Subject: {subject}\n\n{text}")
        path.with_suffix(".part").rename(path)  # never picked up half-written


if __name__ == "__main__":
    main()
