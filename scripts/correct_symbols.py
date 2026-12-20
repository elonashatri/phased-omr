"""Does the LLM correction of note-assembly still help when the symbols are detected, not annotated?

    python scripts/correct_symbols.py                            # dry run, sends nothing
    python scripts/correct_symbols.py --send --max-usd 1         # 20 validation staves

The LLM gets the detected symbols and the rule-based transcription of them, and corrects it. Same prompt as
note-assembly's hybrid, plus its note that the symbols come from an imperfect detector. The 20 staves are the
ones the prompt was developed on. Needs ANTHROPIC_API_KEY; replies are cached, so a rerun sends only what is missing.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import detector_report as report  # also puts note-assembly on the path
import data  # note-assembly
import llm  # note-assembly
import noise  # note-assembly
import rules  # note-assembly

PROJECT = Path("/lnet/work/home-students-external/shatri/note-assembly")
PERFECT = PROJECT / ".claude/worktrees/rules-v4-6629d2/assembly/outputs/llm-rules-claude-opus-5-5-medium-9dd8eb62-draft-rules"
MODEL, EFFORT = "claude-opus-5-5", "medium"
llm.MAX_TOKENS = 10000  # the longest of 284 earlier replies had 9,507; the budget check assumes this much per call


def annotated(stem):
    """The annotated symbols of this staff as note-assembly sees them. ground_tokens.py (imported through
    detector_report) makes data.symbols keep the neighbouring staves' symbols and only mark them."""
    return [{k: v for k, v in s.items() if k != "own"} for s in data.symbols(stem) if s["own"]]


def perfect_replies(stems):
    """note-assembly's stored corrections with annotated symbols (None where the request differs)."""
    out = []
    for stem in stems:
        symbols = annotated(stem)
        request = hashlib.sha1(llm.request_text(symbols, rules.assemble(symbols)).encode()).hexdigest()[:12]
        path = PERFECT / f"{stem.split('/', 1)[1].replace('/', '__')}__{request}.json"
        out.append(json.loads(path.read_text()) if path.exists() else None)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="detector-192")
    parser.add_argument("-n", type=int, default=20, help="validation staves, 0 for all")
    parser.add_argument("--send", action="store_true", help="really call the API")
    parser.add_argument("--max-usd", type=float, help="never spend more than this")
    args = parser.parse_args()
    if args.send and args.max_usd is None:
        parser.error("--send needs --max-usd")

    stems = data.subset("validation", args.n)
    detected = json.loads((report.WORK / "runs" / args.run / "symbols.validation.json").read_text())
    symbols = {s: detected[s] for s in stems}
    drafts = {s: rules.assemble(symbols[s]) for s in stems}
    perfect = perfect_replies(stems)
    scores = report.Scores(stems, [data.gold(s) for s in stems])
    methods = {"rules, annotated symbols": [rules.assemble(annotated(s)) for s in stems],
               f"rules, {args.run}": [drafts[s] for s in stems]}
    if all(perfect):
        methods["rules + LLM, annotated symbols"] = [r["pred"] for r in perfect]
    models = {name: report.predictions(name, stems) for name in report.MODELS}
    methods |= {report.MODELS[name]: output for name, output in models.items() if output}
    if all(models.values()):
        methods["vote of these 4 end-to-end models"] = [report.vote(list(c)) for c in zip(*models.values())]

    ours = f"rules + LLM, {args.run}"
    if args.send:
        sys.path.insert(0, str(PROJECT / "assembly/_deps"))
        out = report.WORK / "correction"
        out.mkdir(exist_ok=True)
        records, spent = llm.transcribe(symbols, "rules", MODEL, EFFORT, args.max_usd, out,
                                        note=noise.NOTE + llm.REFINE, suffix=f"-{args.run}-draft-rules", drafts=drafts)
        print(f"spent now: ${spent:.2f}; finished {len(records)} of {len(stems)} staves")
        if len(records) < len(stems):
            return print("Not scored. Run the same command again to finish; finished staves are not paid for twice.")
        methods[ours] = [records[s]["pred"] for s in stems]
        print("cut off:", sum(records[s]["stop_reason"] != "end_turn" for s in stems))
    else:
        known = [r["usd"] for r in perfect if r]
        print(f"DRY RUN, nothing sent. {len(stems)} requests to {MODEL}; the same staves with annotated symbols cost "
              f"${sum(known):.2f} ({len(known)} of {len(stems)} on file), dearest ${max(known, default=0):.2f}")
    print(f"\n{len(stems)} validation staves, {len(scores.pages)} pages: SER (lower is better)")
    for name, output in sorted(methods.items(), key=lambda m: scores.ser(m[1])):
        print(f"  {name:<46} {scores.ser(output):6.2f}")
    if ours in methods:
        print(f"\n{ours}, difference with 95% range over pages:")
        for name, output in methods.items():
            if name != ours:
                print("  minus {:<40} {:+6.2f}  [{:+.2f}, {:+.2f}]".format(name, *scores.difference(methods[ours], output)))


if __name__ == "__main__":
    main()
