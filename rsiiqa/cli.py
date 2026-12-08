"""Command-line entry points."""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from .config import load_study
from .data import prepare_koniq, prepare_vqa
from .demo import setup_demo
from .evaluate import finalize
from .io import fingerprint, read_json, study_lock, write_json
from .train import Paused
from .workflow import research, run_study


def _print(data):
    print(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))


def _status(root):
    data = {"workdir": str(root)}
    for artifact in ("study", "research", "frozen", "ready", "final_report"):
        data[artifact] = (root / f"{artifact}.json").exists()
    if data["research"]:
        research_result = read_json(root / "research.json")
        data["papers"] = len(research_result["papers"])
        data["search_failures"] = [search for search in research_result["searches"] if "error" in search]
    if data["frozen"]:
        data["selected"] = read_json(root / "frozen.json")["selected"]
    db_path = root / "events.sqlite3"
    if db_path.is_file():
        with sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True) as db:
            data["events"] = dict(db.execute("SELECT kind, COUNT(*) FROM events GROUP BY kind"))
    return data


def _compare(left, right):
    def load(root):
        snapshot = read_json(root / "study.json")
        record = read_json(root / "frozen.json")
        budget = snapshot["config"]["schedule"]
        comparable = {
            "inputs": snapshot["inputs"], "engine": snapshot["engine"],
            "modality": snapshot["config"]["modality"], "question": snapshot["config"]["question"],
            "schedule": budget, "candidates": snapshot["config"]["candidates"],
        }
        all_pilots = [record["baseline"]] + record["pilots"]
        total = sum(item.get("training_seconds", item.get("attempt_seconds", 0)) for item in all_pilots)
        report = root / "final_report.json"
        summary = {
            "workdir": str(root),
            "planner": snapshot["config"]["research"].get("planner", "rules"),
            "selected": record["selected"],
            "pilot_trials": len(record["pilots"]),
            "successful_trials": sum(item["status"] == "succeeded" for item in record["pilots"]),
            "baseline_val_srocc": record["baseline"]["metrics"]["srocc"],
            "best_eligible_val_delta": record["best_eligible_delta"],
            "pilot_training_seconds": total,
            "paired_test_deltas": read_json(report)["delta_summary"] if report.exists() else None,
        }
        return fingerprint(comparable), summary

    first, left_summary = load(left)
    second, right_summary = load(right)
    if first != second:
        raise ValueError("Comparisons require identical datasets, schedules, candidates and runtime")
    return {"left": left_summary, "right": right_summary}


def _parser():
    parser = argparse.ArgumentParser(prog="rsiiqa", description="Evidence-grounded IQA/VQA experiments")
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser("demo", help="Run and evaluate the deterministic synthetic fixture")
    demo.add_argument("--workdir", type=Path, default=Path(".runs/demo"))
    demo.add_argument("--modality", choices=("image", "video"), default="image")

    run = commands.add_parser("run", help="Run or resume a study and seal its test predictions")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--workdir", type=Path, required=True)
    for subcommand in (run, demo):
        subcommand.add_argument("--pause-after-epochs", type=int, metavar="N")

    literature = commands.add_parser("research", help="Retrieve papers and write architecture evidence")
    literature.add_argument("--config", type=Path, required=True)
    literature.add_argument("--out", type=Path, required=True)

    final = commands.add_parser("finalize", help="Independently evaluate sealed test predictions")
    final.add_argument("--workdir", type=Path, required=True)
    final.add_argument("--labels", type=Path, required=True)

    status = commands.add_parser("status", help="Show the study state and event counts")
    status.add_argument("--workdir", type=Path, required=True)

    compare = commands.add_parser("compare", help="Compare two studies with the same controlled budget")
    compare.add_argument("--left", type=Path, required=True)
    compare.add_argument("--right", type=Path, required=True)

    for name, flag in (("prepare-koniq", "images"), ("prepare-vqa", "videos")):
        prepare = commands.add_parser(name, help=f"Prepare offline data and sealed labels from {flag}")
        prepare.add_argument("--metadata", type=Path, required=True)
        prepare.add_argument(f"--{flag}", type=Path, required=True)
        prepare.add_argument("--out", type=Path, required=True)
    return parser


def _dispatch(args):
    command = args.command
    if command in {"demo", "run"}:
        if args.pause_after_epochs is not None and args.pause_after_epochs < 1:
            raise ValueError("pause-after-epochs must be positive")
        root = args.workdir.resolve()
        if command == "demo":
            with study_lock(root):
                config = setup_demo(root, args.modality)
            study = load_study(config)
            if study.modality != args.modality:
                raise ValueError("Choose another workdir or the existing demo modality")
            result = run_study(root / "study", study, pause_after=args.pause_after_epochs)
            report = finalize(root / "study", root / "test_labels.csv")
            _print({"selected": result["selected"], "test": report["summary"],
                    "report": str(root / "study" / "final_report.json"), "data": "synthetic"})
            return
        result = run_study(root, load_study(args.config), pause_after=args.pause_after_epochs)
        _print({"selected": result["selected"], "test_prediction_runs": len(result["runs"]),
                "ready": str(root / "ready.json")})
    elif command == "research":
        result = research(load_study(args.config))
        write_json(args.out, result)
        _print({"papers": len(result["papers"]), "searches": result["searches"], "artifact": str(args.out)})
    elif command == "finalize":
        result = finalize(args.workdir.resolve(), args.labels)
        _print({"selected": result["selected"], "test": result["summary"],
                "report": str(args.workdir.resolve() / "final_report.json")})
    elif command == "status":
        _print(_status(args.workdir.resolve()))
    elif command == "compare":
        _print(_compare(args.left.resolve(), args.right.resolve()))
    else:
        function = prepare_koniq if command == "prepare-koniq" else prepare_vqa
        media = args.images if command == "prepare-koniq" else args.videos
        manifest, labels = function(args.metadata, media, args.out.resolve())
        _print({"manifest": str(manifest), "test_labels": str(labels)})


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        _dispatch(args)
    except Paused as error:
        print(str(error), file=sys.stderr)
        return 75
    except KeyboardInterrupt:
        print("Interrupted. Run again with the same study directory to resume.", file=sys.stderr)
        return 130
    except (KeyError, OSError, TypeError, ValueError, sqlite3.Error) as error:
        print(f"rsiiqa: {error}", file=sys.stderr)
        return 1
    return 0
