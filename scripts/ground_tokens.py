"""Match every LMX token of an OmniOMR staff to the symbol it was written as.

    python scripts/ground_tokens.py --split train --output grounding.train.jsonl

Gold notes, rests and barlines are aligned with the annotated noteheads, rests and
barlines by dynamic programming: both are read left to right, and a notehead's height on
the staff has to fit the note's pitch under the clef in force. The remaining tokens
(accidentals, dots, stems, beams, slurs, ...) follow the annotated links (MuNG Outlinks)
of the matched noteheads. The result is training data for positions, so links are used
freely here; they are not available to a model.

One JSON line per staff: the stem, the crop size, and per token its status, symbol class
and box [left, top, width, height] in pixels of the staff image. Statuses:
    ok        matched, and for a pitch the height on the staff agrees
    shifted   a pitch matched to a notehead whose measured height disagrees
    missing   should be visible, but no symbol was found
    undrawn   in the transcription but not on paper: no clef, key or time signature at that
              place, or a tuplet without a sign (e.g. triplets continued without a 3)
    repeat    written out from a bar-repeat sign, which is the box given
    abstract  has no symbol of its own (voice, backup, chord, invisible rests, ...)

The staff geometry comes from the note-assembly project (NOTE_ASSEMBLY: its assembly folder).
"""

import argparse
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction

import numpy as np

# A frozen copy (commit 0f5a0e3): the project is still changing, and its symbol list with it
NOTE_ASSEMBLY = os.environ.get(
    "NOTE_ASSEMBLY", "/lnet/troja/work/people/shatri/phased-omr/external/note-assembly-0f5a0e3/assembly")
sys.path.insert(0, NOTE_ASSEMBLY)
import data  # noqa: E402  (note-assembly)

# note-assembly drops symbols of neighbouring staves by geometry, and a few real notes with them.
# Here the gold notes are known, so nothing is dropped, only marked.
_on_this_staff = data._on_this_staff


def _mark_own(symbols, ledgers):
    kept = {id(s) for s in _on_this_staff(symbols, ledgers)}
    for s in symbols:
        s["own"] = id(s) in kept
    return symbols


data._on_this_staff = _mark_own

PITCH = re.compile(r"([A-G])(\d)$")
TUPLET = re.compile(r"(\d+)in(\d+)$")
TYPES = {"long": Fraction(4), "breve": Fraction(2), "whole": Fraction(1), "half": Fraction(1, 2),
         "quarter": Fraction(1, 4), "eighth": Fraction(1, 8)}
TYPES |= {f"{2 ** i}{'nd' if i == 5 or i == 9 else 'th'}": Fraction(1, 2 ** i) for i in range(4, 11)}
PREFIXES = {"chord", "grace", "grace:slash", "print-object:no"}

HEAD_TYPES = {"noteheadWhole": {"whole"}, "noteheadHalf": {"half"}}
REST_TYPES = {"restWhole": {"whole"}, "restHalf": {"half"}, "restQuarter": {"quarter"}, "rest8th": {"eighth"},
              "rest16th": {"16th"}, "rest32nd": {"32nd"}, "rest64th": {"64th"}, "restDoubleWhole": {"breve"}}
# Attribute token (or its part before ':') -> prefixes of the symbol classes it is written as
ATTRIBUTES = {
    "sharp": ["accidentalSharp"], "flat": ["accidentalFlat"], "natural": ["accidentalNatural"],
    "double-sharp": ["accidentalDouble"], "flat-flat": ["accidentalDouble", "accidentalFlat"],
    "natural-sharp": ["accidental"], "natural-flat": ["accidental"],
    "dot": ["augmentationDot"], "stem": ["stem"], "beam": ["beam"],
    "slur": ["slur", "tie"], "tied": ["tie", "slur"],
    "staccato": ["articStacc"], "accent": ["articAccent"], "strong-accent": ["articMarcato"],
    "tenuto": ["articTenuto"], "fermata": ["fermata"], "trill-mark": ["ornamentTrill", "wiggleTrill"],
    "tremolo": ["tremolo"], "tuplet": ["tuplet"], "arpeggiate": ["arpeggi", "wiggleArpegg"],
}
SKIP_GOLD, SKIP_SYMBOL, SKIP_BAR, SKIP_REPEAT = 1.0, 0.8, 0.15, 0.5
REPEAT_BAR = 0.3  # a whole gold bar matched with one bar-repeat sign
FOREIGN = 0.3     # extra cost of a symbol that seems to belong to a neighbouring staff
CLEF_PITCH = {"G": 7 * 4 + 4, "F": 7 * 3 + 3, "C": 7 * 4}


def parse(tokens):
    """Events in LMX order: kind, token indices, and for notes and rests the measure,
    onset, duration and the staff height the note should have."""
    events, pending = [], []
    event, measure, time, grace = None, -1, Fraction(0), 0

    def close():
        nonlocal time, grace
        if event is None or event["kind"] not in ("note", "rest", "backup", "forward"):
            return
        length = TYPES.get(event["type"], Fraction(0)) * (2 - Fraction(1, 2 ** event["dots"])) * event["ratio"]
        if event["grace"]:
            grace += 1
        elif event["chord"]:
            pass
        else:
            time += -length if event["kind"] == "backup" else length
            grace = 0

    def start(kind, i):
        nonlocal event, pending
        close()
        names = {tokens[p] for p in pending}
        event = {"kind": kind, "tokens": pending + [i], "measure": measure, "type": None, "dots": 0,
                 "ratio": Fraction(1), "chord": "chord" in names, "hidden": "print-object:no" in names,
                 "grace": any(n.startswith("grace") for n in names)}
        if event["chord"] and events:
            first = next(e for e in reversed(events) if e["kind"] == "note")
            event["onset"] = first["onset"]
        else:
            event["onset"] = (time, 0 if not event["grace"] else grace - 1000)
        events.append(event)
        pending = []

    for i, token in enumerate(tokens):
        if token in PREFIXES:
            pending.append(i)
        elif token == "measure":
            measure += 1
            start("measure", i)
            time, grace = Fraction(0), 0
        elif match := PITCH.match(token):
            start("note", i)
            event["pitch"] = 7 * int(match[2]) + "CDEFGAB".index(match[1])
        elif token in ("rest", "backup", "forward"):
            start(token, i)
        elif token.startswith("clef:"):
            start("clef", i)
            event["clef"] = token[5:]
        elif token.startswith("key:"):
            start("key", i)
        elif token == "time":
            start("time", i)
        else:
            event["tokens"].append(i)
            if token in TYPES and event["type"] is None:
                event["type"] = token
            elif token == "rest:measure":
                event["type"] = "whole"
            elif token == "dot":
                event["dots"] += 1
            elif match := TUPLET.match(token):
                event["ratio"] = Fraction(int(match[2]), int(match[1]))
    close()

    clefs = sorted(((e["measure"], e["onset"][0], n, e["clef"]) for n, e in enumerate(events) if e["kind"] == "clef"),
                   key=lambda c: c[:3])
    for e in events:
        if e["kind"] == "note":
            clef = "G2"
            for m, onset, _, name in clefs:
                if (m, onset) <= (e["measure"], e["onset"][0]):
                    clef = name
            bottom = CLEF_PITCH[clef[0]] - 2 * (int(clef[1]) - 1)
            e["pos"] = e["pitch"] - bottom
    return events


def load_symbols(stem):
    """Symbols of the staff with ids, links and pixel boxes."""
    nodes = list(ET.parse(data.staff_dir(stem) / "transcription.mung").getroot())
    lines = data._own_lines(nodes)
    upper, lower = data._line_profile(lines[0]), data._line_profile(lines[-1])
    interline = float(np.median(lower[1]) - np.median(upper[1])) / (len(lines) - 1)
    origin = float(min(lower[0][0], upper[0][0]))
    by_id = {n.findtext("Id"): n for n in nodes}
    symbols = data.symbols(stem, ids=True)
    for s in symbols:
        node = by_id.get(s["id"])
        if node is not None:
            s["box"] = data._box(node)
            s["links"] = (node.findtext("Outlinks") or "").split()
        else:  # barlines come from the page file
            x = s["x"] * interline + origin
            middle = x + s["w"] * interline / 2
            base = float(np.interp(middle, *lower))
            top = base - s["top"] * interline / 2
            s["box"] = [round(x), round(top), round(s["w"] * interline), round(s["h"] * interline)]
            s["links"] = []
    return symbols


def is_bar(symbol):
    return symbol["c"].startswith(data.BARS)


def is_repeat(symbol):
    return symbol["c"].startswith("repeat") and symbol["c"].endswith(("Bar", "Bars"))


def pair_cost(event, symbol):
    """Cost of matching one gold event with one anchor symbol; 9 is never matched."""
    name = symbol["c"]
    if event["kind"] == "measure":
        return 0.0 if is_bar(symbol) else 9.0
    if event["kind"] == "rest":
        if not name.startswith("rest"):
            return 9.0
        return (0.0 if event["type"] in REST_TYPES.get(name, ()) else 0.4) + FOREIGN * (not symbol["own"])
    if not name.startswith("notehead"):
        return 9.0
    off = abs(symbol["pos"] - event["pos"])
    cost = 0.0 if off <= 0.75 else 0.3 if off <= 1.5 else 0.6 if off <= 2.5 or abs(off - 7) <= 0.75 else 1.2
    filled = event["type"] not in ("whole", "half", "breve", "long")
    if filled != name.startswith("noteheadBlack"):
        cost += 0.3
    if event["grace"] != name.endswith("Small"):
        cost += 0.2
    if not symbol["own"]:
        cost += FOREIGN
    return cost


def assign(costs):
    """Cheapest one-to-one pairs (row, column); a pair must cost less than leaving both out."""
    rows, columns = len(costs), len(costs[0])
    if columns > 7:  # greedy for the rare very wide chord
        pairs, used_rows, used_columns = [], set(), set()
        for cost, r, c in sorted((costs[r][c], r, c) for r in range(rows) for c in range(columns)):
            if cost < SKIP_GOLD + SKIP_SYMBOL and r not in used_rows and c not in used_columns:
                pairs.append((r, c))
                used_rows.add(r)
                used_columns.add(c)
        return pairs
    states = {0: (0.0, ())}
    for r, row in enumerate(costs):
        new = {}
        for used, (total, pairs) in states.items():
            options = [(used, total, pairs)]
            options += [(used | 1 << c, total + cost - SKIP_GOLD - SKIP_SYMBOL, pairs + ((r, c),))
                        for c, cost in enumerate(row)
                        if cost < SKIP_GOLD + SKIP_SYMBOL and not used >> c & 1]
            for key, value, chosen in options:
                if key not in new or value < new[key][0]:
                    new[key] = (value, chosen)
        states = new
    return min(states.values())[1]


def align(events, symbols):
    """Event index -> symbol index for notes, rests and barlines."""
    columns = {}
    for n, e in enumerate(events):
        if e["kind"] in ("note", "rest") and not e["hidden"]:
            columns.setdefault((e["measure"], 1, e["onset"]), []).append(n)
        elif e["kind"] == "measure" and e["measure"] > 0:
            columns.setdefault((e["measure"], 0, (Fraction(0), 0)), []).append(n)
    keys = sorted(columns)
    columns = [columns[k] for k in keys]
    # i -> number of columns of a bar's notes, if column i is its last one
    bar_end = {}
    for i, (measure, is_note, _) in enumerate(keys):
        if is_note and (i + 1 == len(keys) or keys[i + 1][:2] != (measure, 1)):
            bar_end[i + 1] = sum(k[:2] == (measure, 1) for k in keys)
    middle = lambda s: s["x"] + s["w"] / 2
    music = [middle(s) for s in symbols if s["own"] and not is_bar(s)]
    anchors, last_bar = [], -1e9
    for i in sorted(range(len(symbols)), key=lambda i: middle(symbols[i])):
        s = symbols[i]
        if is_bar(s):
            # The line that opens the staff starts no new bar, and a double barline is one
            opening = middle(s) < 2 and middle(s) < min(music, default=0)
            if not opening and middle(s) - last_bar > 1.2:
                anchors.append(i)
                last_bar = middle(s)
        elif s["c"].startswith(("notehead", "rest")) or is_repeat(s) and s["own"]:
            anchors.append(i)
    xs = [middle(symbols[i]) for i in anchors]
    skip = [SKIP_BAR if is_bar(symbols[i]) else 0.0 if not symbols[i]["own"]
            else SKIP_REPEAT if is_repeat(symbols[i]) else SKIP_SYMBOL for i in anchors]

    costs = [[[pair_cost(events[n], symbols[a]) for a in anchors] for n in members] for members in columns]

    # best[i][j]: the first i columns are done with the first j anchors
    best = np.full((len(columns) + 1, len(anchors) + 1), np.inf)
    back = {}
    best[0, 0] = 0.0
    for i in range(len(columns) + 1):
        for j in range(len(anchors) + 1):
            if j and best[i, j - 1] + skip[j - 1] < best[i, j]:
                best[i, j], back[i, j] = best[i, j - 1] + skip[j - 1], (i, j - 1, ())
            if not i:
                continue
            members = columns[i - 1]
            if best[i - 1, j] + SKIP_GOLD * len(members) < best[i, j]:
                best[i, j], back[i, j] = best[i - 1, j] + SKIP_GOLD * len(members), (i - 1, j, ())
            if j and i in bar_end and is_repeat(symbols[anchors[j - 1]]):
                start = i - bar_end[i]
                if best[start, j - 1] + REPEAT_BAR < best[i, j]:
                    best[i, j], back[i, j] = best[start, j - 1] + REPEAT_BAR, (start, j - 1, ())
            for size in range(1, min(j, len(members) + 3) + 1):
                first = j - size
                spread = xs[j - 1] - xs[first]
                if spread > 5:
                    break
                if best[i - 1, first] >= best[i, j]:
                    continue
                part = [row[first:j] for row in costs[i - 1]]
                chosen = assign(part)
                if not chosen:
                    continue
                used = {c for _, c in chosen}
                total = (best[i - 1, first] + sum(part[r][c] for r, c in chosen)
                         + SKIP_GOLD * (len(members) - len(chosen))
                         + sum(skip[first + c] for c in range(size) if c not in used)
                         + 0.15 * max(0.0, spread - 2))
                if total < best[i, j]:
                    best[i, j] = total
                    back[i, j] = (i - 1, first, tuple((members[r], anchors[first + c]) for r, c in chosen))
    matched, state = {}, (len(columns), len(anchors))
    while state != (0, 0):
        *previous, pairs = back[state]
        matched.update(pairs)
        state = tuple(previous)
    return matched


def ground(stem):
    tokens = data.gold(stem).split()
    events, symbols = parse(tokens), load_symbols(stem)
    matched = align(events, symbols)
    index = {s["id"]: i for i, s in enumerate(symbols) if s["id"] is not None}
    middle = lambda s: s["x"] + s["w"] / 2
    result = [("abstract", None)] * len(tokens)

    # A chord shares its stem, beams and marks: tokens on one note may be linked to another head
    chords, current = {}, None
    for n, e in enumerate(events):
        if e["kind"] == "note":
            current = n if not e["chord"] else current
            chords.setdefault(current, []).append(n)
            e["first"] = current

    bars = sorted(middle(s) for s in symbols if is_bar(s))
    repeats = [i for i, s in enumerate(symbols) if is_repeat(s)]
    bar_x = {events[n]["measure"]: middle(symbols[i]) for n, i in matched.items() if events[n]["kind"] == "measure"}

    def repeat_sign(measure):
        """The bar-repeat sign inside a measure, if its barlines were found."""
        left, right = bar_x.get(measure, 0.0 if measure == 0 else None), bar_x.get(measure + 1)
        if left is None:
            return None
        if right is None:
            right = next((x for x in bars if x > left + 0.5), 1e9)
        return next((i for i in repeats if left < middle(symbols[i]) < right), None)

    used_signs = set()

    def sign(prefixes, after, before):
        """Last unused clef, key or time signature between two positions."""
        options = [i for i, s in enumerate(symbols) if s["c"].startswith(prefixes) and s["own"] and i not in used_signs
                   and after - 4 <= middle(s) <= before + 1]
        if not options:
            return None
        chosen = max(options, key=lambda i: middle(symbols[i]))
        used_signs.add(chosen)
        return chosen

    for n, e in enumerate(events):
        kind, own = e["kind"], [i for i in e["tokens"] if tokens[i] not in PREFIXES]
        if e["hidden"] or kind in ("backup", "forward"):
            continue
        if kind == "measure":
            if e["measure"] > 0:
                result[own[0]] = ("ok", matched[n]) if n in matched else ("missing", None)
            continue
        if kind in ("clef", "key", "time"):
            before = next((middle(symbols[matched[m]]) for m in range(n + 1, len(events)) if m in matched), 1e9)
            after = max((middle(symbols[matched[m]]) for m in range(n) if m in matched
                         and middle(symbols[matched[m]]) <= before), default=-1e9)
            prefixes = {"clef": ("gClef", "fClef", "cClef"), "key": ("keySignature",), "time": ("timeSig",)}[kind]
            if kind == "clef":
                prefixes = (e["clef"][0].lower() + "Clef",)
            found = sign(prefixes, after, before)
            for i in own:
                result[i] = ("ok", found) if found is not None else ("undrawn", None)
            continue

        head = matched.get(n)
        if head is None:
            sign_index = repeat_sign(e["measure"])
            for i in own:
                if not tokens[i].startswith("voice:"):
                    result[i] = ("repeat", sign_index) if sign_index is not None else ("missing", None)
            continue
        group = [n] + [m for m in chords.get(e.get("first"), []) if m != n]
        linked = [[index[o] for o in symbols[matched[m]]["links"] if o in index] for m in group if m in matched]
        shifted = kind == "note" and abs(symbols[head]["pos"] - e["pos"]) > 1.0
        taken = set()
        for position, i in enumerate(own):
            token, name = tokens[i], tokens[i].split(":")[0]
            if position == 0:
                result[i] = ("shifted" if shifted else "ok", head)
            elif name == "voice":
                continue
            elif token in TYPES or token == "rest:measure":
                result[i] = ("ok", head)
            elif name in ATTRIBUTES or TUPLET.match(token):
                prefixes = ATTRIBUTES.get(name, ["tuplet"])
                options = []
                for own_first, links in enumerate(linked):
                    options += [(own_first > 0, rank, l) for l in links for rank, p in enumerate(prefixes)
                                if symbols[l]["c"].startswith(p) and (l not in taken or name not in ("dot", "slur", "tied"))]
                if name in ("slur", "tied") and options:
                    # A start is at the curve's left end, a stop at its right end
                    x, start = middle(symbols[head]), token.endswith("start")
                    fits = [o for o in options if (x < middle(symbols[o[2]])) == start]
                    options = fits or options
                if options:
                    found = min(options)[2]
                    taken.add(found)
                    result[i] = ("ok", found)
                elif prefixes == ["tuplet"]:
                    near = any(s["c"].startswith("tuplet") and s["x"] - 1.5 <= middle(symbols[head])
                               <= s["x"] + s["w"] + 1.5 for s in symbols)
                    result[i] = ("missing" if near else "undrawn", None)
                elif token != "stem:none":
                    result[i] = ("missing", None)
    return {
        "stem": stem,
        "tokens": tokens,
        "status": [status for status, _ in result],
        "class": [symbols[i]["c"] if i is not None else None for _, i in result],
        "box": [symbols[i]["box"] if i is not None else None for _, i in result],
        "unused_noteheads": sum(s["c"].startswith("notehead") and s["own"] and i not in matched.values()
                                for i, s in enumerate(symbols)),
        "noteheads": sum(s["c"].startswith("notehead") and s["own"] for s in symbols),
    }


def safe_ground(stem):
    try:
        return ground(stem)
    except Exception as error:
        return {"stem": stem, "error": f"{type(error).__name__}: {error}"}


def family(token):
    if PITCH.match(token):
        return "pitch"
    if token in TYPES or token == "rest:measure":
        return "duration"
    if TUPLET.match(token):
        return "tuplet"
    if token in ("sharp", "flat", "natural", "double-sharp", "flat-flat", "natural-sharp", "natural-flat"):
        return "accidental"
    if token in ("staccato", "accent", "strong-accent", "tenuto", "fermata", "trill-mark", "arpeggiate"):
        return "marks"
    if token.startswith(("beats", "beat-type")):
        return "time"
    return token.split(":")[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="train", choices=["train", "validation"])
    parser.add_argument("--output", help="JSON lines file; without it only the summary is printed")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()

    stems = data.subset(args.split, args.limit)
    with ProcessPoolExecutor(args.jobs) as pool:
        staves = list(pool.map(safe_ground, stems, chunksize=4))
    failed = [s for s in staves if "error" in s]
    staves = [s for s in staves if "error" not in s]
    if args.output:
        with open(args.output, "w") as file:
            file.writelines(json.dumps(s) + "\n" for s in staves)

    statuses = ["ok", "shifted", "repeat", "missing"]  # shares of the tokens that are drawn
    table = {}
    for s in staves:
        for token, status in zip(s["tokens"], s["status"]):
            table.setdefault(family(token), Counter())[status] += 1
            table.setdefault("ALL", Counter())[status] += 1
    print(f"{len(staves)} staves, {len(failed)} failed")
    for s in failed[:10]:
        print("  ", s["stem"], s["error"])
    print(f"{'tokens':14}{'count':>8}{'undrawn':>9}{'drawn':>9}" + "".join(f"{x:>9}" for x in statuses) + "   (% of drawn)")
    for name, counts in sorted(table.items(), key=lambda t: -sum(t[1].values())):
        total = sum(counts.values())
        visible = total - counts["abstract"] - counts["undrawn"]
        print(f"{name:14}{total:8}{counts['undrawn']:9}{visible:9}" + "".join(
            f"{100 * counts[x] / visible if visible else 0:9.1f}" for x in statuses))
    heads, unused = sum(s["noteheads"] for s in staves), sum(s["unused_noteheads"] for s in staves)
    print(f"noteheads matched to no note: {unused} of {heads} ({100 * unused / max(heads, 1):.1f}%)")


if __name__ == "__main__":
    main()
