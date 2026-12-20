"""Plain-text progress report of the training runs and their musibench scores, for the terminal or a cron e-mail.
Needs only the standard library.

  python3 scripts/training_report.py                 print the report
  python3 scripts/training_report.py --mail-to FILE  e-mail it to the address in FILE, through the local sendmail
  python3 scripts/training_report.py --attach MODEL  also attach the musibench report of MODEL (with --mail-to)
  python3 scripts/training_report.py --events-only   print or send only if a run stopped, finished, got its musibench
                                                     report (then attached) or crossed a multiple of --every-epochs
                                                     since the last --events-only call

With --events-only and --mail-to, it also sends the messages other jobs left in $WORK/logs/outbox: text files
whose first line is "Subject: ...". Compute nodes need not be able to send e-mail. Sent ones move to outbox/sent.
"""
import argparse
import json
import re
import subprocess
from datetime import datetime, timedelta
from email.message import EmailMessage
from pathlib import Path

WORK = Path("/lnet/troja/work/people/shatri/phased-omr")
PREDICTIONS = WORK / "external" / "musibench" / "predictions"
MAX_ATTACHMENTS = 18_000_000  # bytes; Gmail refuses messages over 25 MB, and attachments grow by a third in transit
EPOCH = re.compile(r"^Epoch (\d+)/(\d+) \|.*?Val Loss: ([\d.]+) \| Token Acc: ([\d.]+)% \| Val SER: ([\d.]+)% \| Time: ([\d.]+)s")
TEST_MARK = "Running Test Set Evaluation"


def queue() -> dict[str, str] | None:
    """State of my jobs by job ID, or None when Slurm does not answer."""
    try:
        out = subprocess.run(["squeue", "--me", "-h", "-o", "%i %T"], capture_output=True, text=True, timeout=60, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return dict(line.split() for line in out.stdout.splitlines() if line.strip())


def read_runs() -> dict[str, dict]:
    runs: dict[str, dict] = {}
    logs = [p for p in (WORK / "logs").glob("phased-train.*.out") if p.name.split(".")[1].isdigit()]
    for log in sorted(logs, key=lambda p: int(p.name.split(".")[1])):
        text = log.read_text(errors="replace")
        name = re.search(re.escape(str(WORK / "runs")) + r"/([\w.-]+?)(?:/|'|\s)", text)
        if not name:
            continue
        run = runs.setdefault(name.group(1), {"epochs": {}})
        run["job"], run["test"] = log.name.split(".")[1], []
        for line in text.splitlines():
            if m := EPOCH.match(line):  # an epoch repeated after resuming replaces the earlier one
                loss, acc, ser, seconds = map(float, m.groups()[2:])
                run["epochs"][int(m[1])] = {"loss": loss, "acc": acc, "ser": ser, "sec": seconds}
                run["total"] = int(m[2])
        if TEST_MARK in text:
            run["test"] = [s for s in text.split(TEST_MARK, 1)[1].splitlines() if "SER" in s or "%" in s][:14]
    return runs


def explain(name: str) -> list[str]:
    """What a run is, in words, from the settings it was submitted with."""
    try:
        line = (WORK / "runs" / name / "submissions.txt").read_text().strip().splitlines()[-1]
    except (OSError, IndexError):
        return []
    settings = dict(re.findall(r"(\w+)=(\S+)", line))
    encoder = {"cradio": "C-RADIO (large general-purpose)", "musvit": "MuSViT (trained on sheet music)"}
    decoder = "transformer" if "--decoder transformer" in line else "Zeus (LSTM)"
    data = {"orig3": "OLiMPiC synthetic + Dolores + OmniOMR", "nosmash-withomni": "OLiMPiC synthetic + Dolores + OmniOMR, plus rendered images",
            "gboth-s1-withomni": "real, rendered and Smashcima images", "omniomr-ft": "OmniOMR only (fine-tuning)"}
    seed = re.search(r"--seed (\d+)", line)
    return [f"  what: {encoder.get(settings.get('BACKBONE'), settings.get('BACKBONE'))} encoder, {decoder} decoder,",
            f"        trained on {data.get(settings.get('MIX'), settings.get('MIX'))}" + (f", seed {seed[1]}" if seed else "")]


def describe(name: str, run: dict, jobs: dict[str, str] | None) -> tuple[str, list[str]]:
    epochs, last = run["epochs"], max(run["epochs"], default=0)
    total = run.get("total", 0)
    done = bool(total) and last >= total
    if jobs is None:
        state = "UNKNOWN (Slurm did not answer)"
    elif run["job"] in jobs:
        state = jobs[run["job"]]
    elif done and run["test"]:
        state = "FINISHED"
    else:
        state = "STOPPED BEFORE THE END: resubmit it, or look at its .err log"
    lines = [name, *explain(name), f"  job {run['job']}: {state}"]
    if epochs:
        now = epochs[last]
        best = min(epochs, key=lambda e: epochs[e]["ser"])
        lines.append(f"  epoch {last}/{total} | val SER {now['ser']:.2f}% | token acc {now['acc']:.2f}% | val loss {now['loss']:.4f}")
        lines.append(f"  best val SER {epochs[best]['ser']:.2f}% (epoch {best})")
        if not done:
            left = timedelta(seconds=now["sec"] * (total - last))
            lines.append(f"  {now['sec'] / 60:.1f} min per epoch, about {left.total_seconds() / 3600:.0f} h of training left at this pace")
    else:
        lines.append("  no finished epoch yet")
    if run["test"]:
        lines += ["  TEST RESULTS:"] + ["    " + s.strip() for s in run["test"]]
    return state, lines


def read_benchmarks() -> dict[str, dict]:
    """The newest finished musibench evaluation of each model on the test split, by model name."""
    found: dict[str, dict] = {}
    for report in sorted(PREDICTIONS.glob("*/reports/report.html"), key=lambda p: p.stat().st_mtime):
        folder = report.parent.parent
        info = json.loads((folder / "prediction.json").read_text())
        if info["split"]["name"] != "test":
            continue
        values = {}
        for metric, key in (("omr-ned", "NED"), ("ser-lmx", "SER"), ("failures__transcription.musicxml", "failed")):
            for path in folder.glob(f"metrics/{metric}*/aggregates.json"):
                values[key] = json.loads(path.read_text())["split"]["values"].get(key)
        found[info["model"]["name"]] = {"folder": folder.name, "report": report, **values}
    return found


def benchmark_table(benchmarks: dict[str, dict]) -> list[str]:
    if not benchmarks:
        return []
    def percent(value):
        return f"{100 * value:6.2f}%" if value is not None else "      -"
    best_first = sorted(benchmarks.items(), key=lambda b: (b[1].get("NED") is None, b[1].get("NED")))
    lines = ["MUSIBENCH, OmniOMR test staves (lower is better, best first)"]
    for name, b in best_first:
        failed = f"{b['failed']:.0f}" if b.get("failed") is not None else "-"
        lines += [f"  {name}", f"    OMR-NED {percent(b.get('NED'))} | SER {percent(b.get('SER'))} | no valid MusicXML: {failed}"]
    return lines + [""]


def send(address: str, subject: str, text: str, reports: dict[str, Path]):
    message = EmailMessage()
    message["To"], message["Subject"] = address, subject
    size, left_out = 0, []
    for name, path in reports.items():
        size += path.stat().st_size
        if size > MAX_ATTACHMENTS:
            left_out.append(f"Not attached, too large: {path}")
    message.set_content("\n".join([text, *left_out]))
    for name, path in reports.items():
        if not any(str(path) in line for line in left_out):
            message.add_attachment(path.read_bytes(), maintype="text", subtype="html", filename=f"musibench-{name}.html")
    subprocess.run(["/usr/sbin/sendmail", "-t", "-oi"], input=message.as_bytes(), timeout=60, check=True)


def send_outbox(address: str):
    outbox = WORK / "logs" / "outbox"
    for path in sorted(outbox.glob("*.txt")):
        subject, _, text = path.read_text().partition("\n")
        send(address, subject.removeprefix("Subject:").strip(), text.strip() + "\n", {})
        (outbox / "sent").mkdir(exist_ok=True)
        path.rename(outbox / "sent" / path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mail-to", type=Path, help="File holding the e-mail address (kept out of the repository).")
    parser.add_argument("--events-only", action="store_true")
    parser.add_argument("--every-epochs", type=int, default=50)
    parser.add_argument("--attach", nargs="+", default=[], metavar="MODEL", help="Models whose musibench report to attach.")
    args = parser.parse_args()

    if args.events_only and args.mail_to:
        send_outbox(args.mail_to.read_text().strip())
    jobs = queue()
    if jobs is None and args.events_only:
        return  # do not mistake a Slurm hiccup for stopped runs
    events, snapshot, body = [], {}, []
    for name, run in sorted(read_runs().items()):
        state, lines = describe(name, run, jobs)
        body += lines + [""]
        step = max(run["epochs"], default=0) // args.every_epochs
        snapshot[name] = {"state": state.split()[0], "step": step, "test": bool(run["test"])}

    benchmarks = read_benchmarks()
    body = benchmark_table(benchmarks) + body
    attached = {name: benchmarks[name]["report"] for name in args.attach}

    if args.events_only:
        seen_path = WORK / "logs" / "training_report.seen.json"
        seen = json.loads(seen_path.read_text()) if seen_path.exists() else {}
        for name, now in snapshot.items():
            old = seen.get(name)
            if old is None:
                continue
            if now["test"] and not old["test"]:
                events.append(f"{name}: test results")
            elif now["state"] == "STOPPED" and old["state"] != "STOPPED":
                events.append(f"{name}: stopped")
            elif now["step"] > old["step"]:
                events.append(f"{name}: epoch {now['step'] * args.every_epochs}")
        folders = {name: b["folder"] for name, b in benchmarks.items()}
        for name, folder in folders.items():
            if seen.get("_musibench", folders).get(name) != folder:
                events.append(f"{name}: musibench report")
                attached[name] = benchmarks[name]["report"]
        snapshot["_musibench"] = folders
        if not events:
            seen_path.write_text(json.dumps(snapshot))
            return

    subject = "OMR training: " + ("; ".join(events) if events else "progress")
    text = f"{datetime.now():%a %d %b %H:%M}\n\n" + "\n".join(body)
    if args.mail_to:
        send(args.mail_to.read_text().strip(), subject, text, attached)
    else:
        print(f"Subject: {subject}\n{text}")
        for path in attached.values():
            print(f"Attachment: {path}")
    if args.events_only:  # only once delivered, so that a failed e-mail is tried again
        seen_path.write_text(json.dumps(snapshot))


if __name__ == "__main__":
    main()
