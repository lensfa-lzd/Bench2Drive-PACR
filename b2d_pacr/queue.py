"""Persistent, route-granular scheduling for a single Bench2Drive experiment."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
from queue import Empty, Queue
import signal
import subprocess
import threading
import time
import uuid
import xml.etree.ElementTree as ET

from b2d_pacr import runner
from b2d_pacr.results import history, inspect_attempt, read_json, write_json


@contextmanager
def run_lock(directory):
    with (directory / ".queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another evaluator queue or merge owns %s" % directory) from exc
        yield lock.fileno()


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def fingerprint(config):
    paths = {key: Path(config[key]) for key in ("routes", "agent", "friction_config")}
    paths["vehicle profiles"] = runner.ROOT / "configs/vehicles.yaml"
    for name in config["fingerprint_files"]:
        paths[name] = Path(name)
    # DiffAD identifies both the FM YAML and checkpoint as '+'-separated paths.
    # A native agent can supply additional assets with --fingerprint-file.
    for piece in [config["agent_config"], *config["agent_config"].split("+")]:
        path = Path(config["cwd"]) / piece.strip()
        try:
            exists = path.is_file()
        except (OSError, ValueError):
            exists = False  # opaque native option, possibly longer than NAME_MAX
        if exists:
            paths[str(path)] = path
    identity = {}
    diffad = runner.ROOT / "agents/diffad"
    if Path(config["agent"]) == diffad / "agent.py":
        for helper in ("preprocess.py", "planner.py", "pid_controller.py"):
            paths["DiffAD " + helper] = diffad / helper
        pacr = runner.ROOT / "dependencies/PACR"
        if not (pacr / ".git").exists():
            raise ValueError("Initialize DiffAD's PACR source with git submodule update --init -- dependencies/PACR")
        revision = subprocess.run(["git", "-C", str(pacr), "rev-parse", "--verify", "HEAD"],
                                  capture_output=True, text=True)
        if revision.returncode:
            raise ValueError("Cannot identify the PACR source revision in %s" % pacr)
        identity["PACR source revision"] = revision.stdout.strip()
    identity.update({label: digest(path) for label, path in paths.items()})
    return identity


def initial_manifest(config, options):
    ids = [node.get("id") for node in ET.parse(config["routes"]).getroot().findall("route")]
    if not ids or any(not rid for rid in ids) or len(ids) != len(set(ids)):
        raise ValueError("--routes must contain nonempty, unique route IDs")
    if config["route_id"] is not None:
        if config["route_id"] not in ids:
            raise ValueError("Unknown route ID %s" % config["route_id"])
        ids = [config["route_id"]]
    return {"config": config, "route_ids": ids, "fingerprint": fingerprint(config),
            "options": options}


def validate(manifest, config):
    old = manifest["config"]
    changes = [key for key in old if old[key] != config[key]]
    actual = fingerprint(config)
    expected = manifest["fingerprint"]
    changes += [key for key in sorted(set(actual) | set(expected))
                if actual.get(key) != expected.get(key)]
    if changes:
        raise ValueError("Run configuration changed (%s). Use a separate --output."
                         % ", ".join(changes))


def budgets_for(run_dir, manifest):
    path = run_dir / "budgets.json"
    return read_json(path) if path.exists() else {
        rid: manifest["options"]["max_attempts"] for rid in manifest["route_ids"]}


def summarize(run_dir, manifest, selected, failures, budgets):
    pending, unfinished = [], []
    for rid in manifest["route_ids"]:
        if rid in selected:
            continue
        previous = failures.get(rid, [])
        if len(previous) >= budgets[rid]:
            directory, reason = previous[-1]
            pending.append({"route_id": rid, "reason": reason, "attempts": len(previous),
                            "log": str((directory / "evaluator.log").relative_to(run_dir))})
        else:
            unfinished.append(rid)
    return {"total": len(manifest["route_ids"]), "terminal": len(selected),
            "pending": pending, "unfinished": unfinished}


def status(run_dir):
    manifest = read_json(run_dir / "run.json")
    return summarize(run_dir, manifest, *history(run_dir, manifest), budgets_for(run_dir, manifest))


@contextmanager
def cancellation():
    stop = threading.Event()
    def interrupt(signum, frame):
        stop.set()
    old = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield stop
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)


def execute(run_dir, config=None, options=None, retry=False):
    if not retry:
        run_dir.mkdir(exist_ok=True, parents=True)
    with run_lock(run_dir) as lock_fd, cancellation() as stop:
        manifest_path = run_dir / "run.json"
        if manifest_path.exists():
            manifest = read_json(manifest_path)
            if retry:
                config = manifest["config"]
                options = dict(manifest["options"], **(options or {}))
            validate(manifest, config)
        else:
            if retry:
                raise ValueError("No saved run at %s" % run_dir)
            if any(path.name != ".queue.lock" for path in run_dir.iterdir()):
                raise ValueError("--output must be empty or contain a matching run")
            manifest = initial_manifest(config, options)
            write_json(manifest_path, manifest)
        (run_dir / "attempts").mkdir(exist_ok=True)
        selected, failures = history(run_dir, manifest)
        budgets = budgets_for(run_dir, manifest)
        def summary():
            return summarize(run_dir, manifest, selected, failures, budgets)
        before = summary()
        if retry:
            ids = [entry["route_id"] for entry in before["pending"]]
        else:
            ids = before["unfinished"]
        if ids:
            carla = os.environ.get("CARLA_ROOT")
            if not carla or not (Path(carla) / "CarlaUE4.sh").is_file():
                raise ValueError("Set CARLA_ROOT to a CARLA 0.9.15 installation with CarlaUE4.sh")
        if retry and ids:
            for rid in ids:
                budgets[rid] = len(failures.get(rid, [])) + options["max_attempts"]
            write_json(run_dir / "budgets.json", budgets)
        write_json(run_dir / "pending.json", summary()["pending"])
        packages = Queue()
        size = options["routes_per_task"]
        for offset in range(0, len(ids), size):
            packages.put(ids[offset:offset + size])
        progress_lock = threading.Lock()

        def work(slot):
            gpu = options["gpus"][slot % len(options["gpus"])]
            while not stop.is_set():
                try:
                    package = packages.get_nowait()
                except Empty:
                    return
                while package and not stop.is_set():
                    tag = "%020d-%s" % (time.time_ns(), uuid.uuid4().hex[:12])
                    directory = run_dir / "attempts" / tag
                    directory.mkdir()
                    write_json(directory / "request.json", {"route_ids": package, "gpu": gpu})
                    try:
                        reason = runner.run_attempt(config, directory, package, gpu, stop,
                                                    options["stall_timeout"], lock_fd)
                    except (OSError, RuntimeError) as exc:
                        reason = "could not run evaluator: %s" % exc
                        with (directory / "evaluator.log").open("a") as log:
                            print(reason, file=log)
                    terminal, failed = inspect_attempt(directory, package)
                    if not failed and not stop.is_set() and reason != "interrupted":
                        # An abrupt process exit has no record for its current route.
                        # Only charge that route. Every later route retains its budget.
                        first_missing = next((rid for rid in package if rid not in terminal), None)
                        if first_missing is not None:
                            failed[first_missing] = reason
                    write_json(directory / "outcome.json", {"reason": reason, "failures": failed})
                    with progress_lock:
                        selected.update(terminal)
                        for rid, detail in failed.items():
                            failures.setdefault(rid, []).append((directory, detail))
                        package = [rid for rid in package if rid not in selected
                                   and len(failures.get(rid, [])) < budgets[rid]]
                        write_json(run_dir / "pending.json", summary()["pending"])

        slots = min(options["workers"], packages.qsize())
        if slots:
            with ThreadPoolExecutor(max_workers=slots) as pool:
                futures = [pool.submit(work, slot) for slot in range(slots)]
                for future in futures:
                    future.result()
        return summary(), stop.is_set()
