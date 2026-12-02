"""Read retained evaluator attempts and export matching leaderboard scoring inputs."""
import json
import math
import os
from pathlib import Path
import shutil
import tempfile


# SHA-256 of leaderboard/data/bench2drive220.xml at upstream Bench2Drive 7ec25d1.
OFFICIAL_ROUTES_SHA256 = "ffff24b3a2b8584632730fb42de7cb6036af780c3952cfef08ee8cf96a712f88"

# These are outcomes of driving a route, including the leaderboard's 4000-tick limit.
TERMINAL = {
    "Completed", "Perfect", "Failed - Agent got blocked", "Failed - Agent timed out",
    "Failed - Agent deviated from the route", "Failed - TickRuntime",
}


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8",
                                     delete=False, prefix=".writing-") as stream:
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.replace(stream.name, path)
        finally:
            if os.path.exists(stream.name):
                os.unlink(stream.name)


def ego_friction_failure(record):
    """Only an explicit failed ego application invalidates a physics run."""
    ego = record
    for key in ("physics_context", "rain_friction", "ego"):
        if not isinstance(ego, dict):
            return None
        ego = ego.get(key)
    if isinstance(ego, dict) and ego.get("ok") is False:
        return "Ego friction failed: " + str(ego.get("error") or "application could not be verified")
    return None


def inspect_attempt(directory, route_ids):
    """Return verified terminals and retry reasons from one possibly partial checkpoint."""
    try:
        data = read_json(directory / "result.json")
        records = data["_checkpoint"]["records"]
        if not isinstance(records, list):
            return {}, {}
    except (OSError, ValueError, TypeError, KeyError):
        return {}, {}
    expected = {"RouteScenario_%s_rep0" % rid: rid for rid in route_ids}
    terminal, failed = {}, {}
    for i, record in enumerate(records):
        if not isinstance(record, dict):
            continue
        record_id = record.get("route_id")
        rid = expected.get(record_id) if isinstance(record_id, str) else None
        if rid is None:
            continue
        status = record.get("status")
        scores = record.get("scores")
        score = scores.get("score_composed") if isinstance(scores, dict) else None
        name = record.get("save_name")
        fields_valid = (isinstance(score, (float, int)) and math.isfinite(score)
                        and isinstance(record.get("infractions"), dict)
                        and isinstance(record.get("index"), int)
                        and isinstance(name, str) and name not in ("", ".", "..")
                        and Path(name).name == name)
        entry = data.get("entry_status")
        physics_error = ego_friction_failure(record)
        if physics_error is not None:
            failed[rid] = physics_error
        elif entry == "Invalid" or (entry in ("Rejected", "Crashed") and i + 1 == len(records)):
            failed[rid] = "%s (%s)" % (status, entry)
        elif isinstance(status, str) and status in TERMINAL and fields_valid:
            terminal[rid] = (directory, record)
        elif status != "Started":
            failed[rid] = str(status) if fields_valid else "invalid route record"
    return terminal, failed


def history(run_dir, manifest):
    selected, failures = {}, {}
    expected = set(manifest["route_ids"])
    # The earliest verified terminal wins. No best-score selection across attempts.
    for directory in sorted((run_dir / "attempts").glob("*")):
        request = directory / "request.json"
        if not request.is_file():
            continue
        ids = [rid for rid in read_json(request)["route_ids"] if rid in expected]
        terminal, failed = inspect_attempt(directory, ids)
        for rid, result in terminal.items():
            selected.setdefault(rid, result)
        outcome = directory / "outcome.json"
        if outcome.is_file():
            # A journal may add a failure for an evaluator exit before a record.
            # A lost queue may have only the evaluator's earlier route records.
            failed.update(read_json(outcome)["failures"])
        for rid, reason in failed.items():
            failures.setdefault(rid, []).append((directory, reason))
    return selected, failures


def export_official(run_dir):
    """Publish one raw route record and its corresponding metrics per verified route."""
    from b2d_pacr.queue import run_lock
    run_dir = Path(run_dir).resolve()
    with run_lock(run_dir):
        manifest = read_json(run_dir / "run.json")
        selected, _ = history(run_dir, manifest)
        ids = manifest["route_ids"]
        output = run_dir / "official"
        previous = run_dir / ".official-previous"
        if previous.exists():
            if output.exists():
                shutil.rmtree(previous)
            else:
                previous.rename(output)
        staging = Path(tempfile.mkdtemp(dir=run_dir, prefix=".official-"))
        try:
            (staging / "records").mkdir()
            (staging / "metrics").mkdir()
            missing_metrics = []
            for index, rid in enumerate(ids):
                if rid not in selected:
                    continue
                directory, record = selected[rid]
                # Preserve evaluator fields verbatim. A package checkpoint may
                # contain other routes, so export a one-record input to the official merger.
                shard = {"_checkpoint": {"records": [record]}}
                write_json(staging / "records" / ("%04d.json" % index), shard)
                name = record["save_name"]
                metric = directory / "metrics" / name / "metric_info.json"
                if not metric.is_file():
                    # Several native Zoo agents prefix save_name with the ROUTES
                    # file stem ("routes" for every isolated invocation).
                    metric = directory / "metrics" / ("routes_" + name) / "metric_info.json"
                if metric.is_file():
                    target = staging / "metrics" / name
                    target.mkdir()
                    shutil.copyfile(metric, target / "metric_info.json")
                else:
                    missing_metrics.append(rid)
            write_json(staging / "coverage.json", {
                "total": len(ids), "terminal": len(selected), "complete": len(selected) == len(ids),
                "official_220_complete": (
                    len(selected) == len(ids) == 220
                    and manifest["fingerprint"]["routes"] == OFFICIAL_ROUTES_SHA256
                ),
                "missing_routes": [rid for rid in ids if rid not in selected],
                "missing_metrics": missing_metrics,
            })
            if output.exists():
                output.rename(previous)
            staging.rename(output)
            if previous.exists():
                shutil.rmtree(previous)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        return output
