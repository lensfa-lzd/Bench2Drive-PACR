#!/usr/bin/env python3
"""Run, resume and export local Bench2Drive-PACR evaluations."""
import argparse
from pathlib import Path
import sys
from xml.etree.ElementTree import ParseError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from b2d_pacr.queue import execute, status
from b2d_pacr.results import export_official, read_json


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def gpus(value):
    try:
        devices = [int(item) for item in value.split(",")]
    except ValueError:
        devices = []
    if not devices or min(devices) < 0 or len(devices) != len(set(devices)):
        raise argparse.ArgumentTypeError("expected distinct GPU indices, e.g. 0,1")
    return devices


def parser():
    app = argparse.ArgumentParser(description=__doc__)
    commands = app.add_subparsers(dest="command", required=True)
    for name, help_text in (("run", "Start or resume unprocessed routes"),
                            ("retry", "Give pending routes another attempt budget"),
                            ("status", "Show route coverage"),
                            ("merge", "Export official shards and matching per-frame metrics")):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--output", required=True, type=Path, help="experiment directory")
        if name not in ("run", "retry"):
            continue
        defaults = name == "run"
        sub.add_argument("--gpus", type=gpus, default=[0] if defaults else None,
                         help="physical GPU indices for CARLA and the agent, e.g. 0,1")
        sub.add_argument("--workers", type=positive, help="concurrent evaluators (default one per GPU)")
        sub.add_argument("--routes-per-task", type=positive, default=5 if defaults else None,
                         help="maximum routes per evaluator invocation (default 5)")
        sub.add_argument("--max-attempts", type=positive, default=3 if defaults else None,
                         help="failure budget per route (default 3)")
        sub.add_argument("--stall-timeout", type=positive, default=1200 if defaults else None,
                         help="watchdog interval in seconds without evaluator output (default 1200)")
        if defaults:
            sub.add_argument("--agent", type=Path, required=True)
            sub.add_argument("--agent-config", default="", help="native B2D agent configuration string")
            sub.add_argument("--vehicle", choices=["micro", "passenger", "performance", "van"],
                             default="passenger")
            sub.add_argument("--routes", type=Path,
                             default=ROOT / "Bench2Drive/leaderboard/data/bench2drive220.xml")
            sub.add_argument("--route-id", help="evaluate a single XML route ID")
            sub.add_argument("--friction-config", type=Path, default=ROOT / "configs/weather_friction.yaml")
            sub.add_argument("--fingerprint-file", action="append", type=Path, default=[],
                             help="also hash this native agent asset on run and retry (repeatable)")
    return app


def report(state):
    print("Terminal %d/%d | pending %d | unfinished %d" % (
        state["terminal"], state["total"], len(state["pending"]), len(state["unfinished"])))
    for row in state["pending"]:
        print("  %s: %s (%d attempts), %s" % (
            row["route_id"], row["reason"], row["attempts"], row["log"]))


def main(argv=None):
    args = parser().parse_args(argv)
    directory = args.output.resolve()
    try:
        if args.command == "status":
            report(status(directory))
        elif args.command == "merge":
            destination = export_official(directory)
            coverage = read_json(destination / "coverage.json")
            print("Official scoring inputs: %s (%d/%d terminal routes)" %
                  (destination, coverage["terminal"], coverage["total"]))
            if not coverage["official_220_complete"]:
                print("Full-benchmark scores require 220 terminal routes from the official XML.")
            if coverage["missing_metrics"]:
                print("Missing metric_info.json for driving efficiency and smoothness on: %s" %
                      ", ".join(coverage["missing_metrics"]))
        else:
            config = None
            options = {key: getattr(args, key) for key in
                       ("gpus", "workers", "routes_per_task", "max_attempts", "stall_timeout")
                       if getattr(args, key) is not None}
            if args.gpus is not None and args.workers is None:
                options["workers"] = len(args.gpus)
            if args.command == "run":
                config = {
                    "routes": str(args.routes.resolve()), "route_id": args.route_id,
                    "agent": str(args.agent.resolve()), "agent_config": args.agent_config,
                    "vehicle": args.vehicle, "friction_config": str(args.friction_config.resolve()),
                    "cwd": str(Path.cwd()),
                    "fingerprint_files": [str(path.resolve()) for path in args.fingerprint_file],
                }
            state, interrupted = execute(directory, config, options, retry=args.command == "retry")
            report(state)
            if interrupted:
                return 130
            if state["terminal"] != state["total"]:
                return 1
    except (ValueError, OSError, ParseError) as exc:
        print("Evaluation error: %s" % exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
