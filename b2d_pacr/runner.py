"""Start one owned leaderboard evaluation and supervise its CARLA server on Linux."""
from contextlib import contextmanager
import ctypes
import errno
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import sys
import time
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
B2D = ROOT / "Bench2Drive"
EVALUATOR = B2D / "leaderboard/leaderboard/leaderboard_evaluator.py"


@contextmanager
def port_block():
    """Reserve disjoint RPC, streaming, secondary and TM ports across local queues."""
    for base in range(20000, 50000, 5):
        guard = socket.socket()
        try:
            guard.bind(("0.0.0.0", base))
            for port in range(base + 1, base + 5):
                with socket.socket() as probe:
                    probe.bind(("0.0.0.0", port))
        except OSError as exc:
            guard.close()
            if exc.errno != errno.EADDRINUSE:
                raise
            continue
        try:
            yield guard, base + 1, base + 4
        finally:
            guard.close()
        return
    raise RuntimeError("No available CARLA port block")


def write_subset(routes_path, ids, output):
    tree = ET.parse(routes_path)
    root = tree.getroot()
    selected = set(ids)
    for route in root.findall("route"):
        if route.attrib["id"] not in selected:
            root.remove(route)
    tree.write(output, encoding="utf-8", xml_declaration=True)


def child_environment(config, gpu, directory):
    carla = Path(os.environ["CARLA_ROOT"]).resolve()
    leaderboard = B2D / "leaderboard"
    scenario_runner = B2D / "scenario_runner"
    paths = [ROOT, B2D, leaderboard, leaderboard / "team_code", scenario_runner,
             carla / "PythonAPI", carla / "PythonAPI/carla"]
    env = os.environ.copy()
    if env.get("PYTHONPATH"):
        paths.extend(env["PYTHONPATH"].split(os.pathsep))
    env.update(
        PYTHONPATH=os.pathsep.join(map(str, paths)), PYTHONUNBUFFERED="1",
        CARLA_ROOT=str(carla), CARLA_SERVER=str(carla / "CarlaUE4.sh"),
        LEADERBOARD_ROOT=str(leaderboard), SCENARIO_RUNNER_ROOT=str(scenario_runner),
        IS_BENCH2DRIVE="True", CHALLENGE_TRACK_CODENAME="SENSORS",
        ROUTES=str(directory / "routes.xml"), TEAM_AGENT=config["agent"],
        TEAM_CONFIG=config["agent_config"], CHECKPOINT_ENDPOINT=str(directory / "result.json"),
        GPU_RANK=str(gpu), REPETITIONS="1", RESUME="False", DEBUG_CHALLENGE="0",
        SAVE_PATH=str(directory / "metrics"), CUDA_VISIBLE_DEVICES=str(gpu),
        B2D_PACR_MANAGED_SERVER="1",
        B2D_PACR_VEHICLE=config["vehicle"],
        B2D_PACR_FRICTION_CONFIG=config["friction_config"],
    )
    env.setdefault("PLANNER_TYPE", "traj")
    return env


def run_attempt(config, directory, ids, gpu, stop, stall_timeout, lock_fd):
    write_subset(config["routes"], ids, directory / "routes.xml")
    (directory / "metrics").mkdir()
    env = child_environment(config, gpu, directory)
    log_path = directory / "evaluator.log"
    with log_path.open("wb") as log, port_block() as (guard, port, tm_port):
        env.update(PORT=str(port), TM_PORT=str(tm_port))
        command = [
            sys.executable, str(EVALUATOR), "--routes", str(directory / "routes.xml"),
            "--agent", config["agent"], "--agent-config=" + config["agent_config"],
            "--checkpoint", str(directory / "result.json"),
            "--debug-checkpoint", str(directory / "live.txt"),
            "--port", str(port), "--traffic-manager-port", str(tm_port), "--gpu-rank", str(gpu),
        ]
        # The guardian retains the lock and port reservation while draining its process
        # group, even if the queue itself disappears. Closing stdin signals cancellation.
        with subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), *command],
            stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, env=env,
            cwd=config["cwd"], pass_fds=(lock_fd, guard.fileno()), start_new_session=True,
        ) as guardian:
            reason = ""
            while guardian.poll() is None:
                if stop.wait(0.2):
                    reason = "interrupted"
                elif time.time() - log_path.stat().st_mtime > stall_timeout:
                    reason = "watchdog: no evaluator output for %s s" % stall_timeout
                if reason:
                    guardian.stdin.close()
                    break
            returncode = guardian.wait()
    return reason or "evaluator exited with code %s" % returncode


def reap_descendants():
    """Kill and wait for orphaned descendants, including children that called setsid."""
    children = Path("/proc/self/task") / str(os.getpid()) / "children"
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid:
            continue
        # No child is reaped between reading these PIDs and signalling them,
        # so their PIDs cannot be recycled to unrelated processes.
        for child in children.read_text().split():
            try:
                os.kill(int(child), signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(0.02)


def supervise(command):
    """Exit on parent pipe EOF and reap only this evaluator and its descendants."""
    # A Linux subreaper adopts descendants when their parent dies. This also
    # covers agents or simulator helpers that create their own process groups.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    with subprocess.Popen(command, start_new_session=True, stdin=subprocess.DEVNULL) as evaluator:
        try:
            # Keep the leader PID reserved until the entire group is signalled.
            flags = os.WEXITED | os.WNOHANG | os.WNOWAIT
            while True:
                state = os.waitid(os.P_PID, evaluator.pid, flags)
                if state is not None and state.si_pid == evaluator.pid:
                    break
                if select.select([sys.stdin], [], [], 0.25)[0]:
                    break
        finally:
            # CarlaUE4.sh and its UE4 binary inherit this group in managed mode.
            # Kill remaining CARLA children even after a clean evaluator exit.
            try:
                os.killpg(evaluator.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            evaluator.wait()
            reap_descendants()
        return evaluator.returncode if evaluator.returncode >= 0 else 128 - evaluator.returncode


if __name__ == "__main__":
    sys.exit(supervise(sys.argv[1:]))
