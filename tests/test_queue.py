"""Exercise the public queue with a subprocess that writes leaderboard checkpoints."""
import fcntl
import json
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import pytest

from b2d_pacr.runner import port_block


ROOT = Path(__file__).resolve().parents[1]
CLI = """import sys
from pathlib import Path
from b2d_pacr import runner
from tools.evaluate import main
runner.EVALUATOR = Path(sys.argv.pop(1))
sys.exit(main())
"""
STAND_IN = """
import argparse, json, os, pathlib, subprocess, sys, time
import xml.etree.ElementTree as ET
p = argparse.ArgumentParser()
for key in ('routes','checkpoint','agent','agent-config','gpu-rank'):
    p.add_argument('--'+key, required=True)
a, _ = p.parse_known_args()
root = pathlib.Path(a.agent).parent
attempt = pathlib.Path(a.checkpoint).parent
assert a.agent_config == 'arbitrary native options + config.json'
assert os.environ['CUDA_VISIBLE_DEVICES'] == a.gpu_rank
assert pathlib.Path(os.environ['B2D_PACR_FRICTION_CONFIG']).is_absolute()
assert os.environ['B2D_PACR_VEHICLE'] == 'van'
assert os.environ['KEEP_CUSTOM_AGENT_ENV'] == 'preserved'
assert a.agent.endswith('agent with space.py')
assert os.environ['TEAM_CONFIG'] == a.agent_config and os.environ['ROUTES'] == a.routes
child = subprocess.Popen([sys.executable,'-c','import time; time.sleep(300)'],
                         start_new_session=True)
(attempt/'child.pid').write_text(str(child.pid))
records = []
routes = ET.parse(a.routes).getroot().findall('route')
for index, route in enumerate(routes):
    rid = route.attrib['id']
    with (root/'calls').open('a') as f:
        f.write(rid+'\\n')
    if (root/('pause-'+rid)).exists():
        time.sleep(300)
    save = 'save_'+rid+'_'+attempt.name
    status = 'Failed - Agent got blocked' if rid == 'A' else 'Perfect'
    if (root/('agent-crash-'+rid)).exists():
        status = 'Failed - Agent crashed'
    crash = (root/('crash-'+rid)).exists()
    if crash:
        status = 'Failed - Simulation crashed'
    rec = dict(index=index, route_id='RouteScenario_'+rid+'_rep0', status=status,
               save_name=save, scores={'score_composed':0.0}, infractions={})
    records.append(rec)
    pathlib.Path(a.checkpoint).write_text(json.dumps(dict(
        entry_status='Crashed' if crash else 'Finished',
        _checkpoint=dict(progress=[index+1,len(routes)],records=records))))
    if crash:
        sys.exit(9)
    if rid != 'C':
        prefix = 'routes_' if rid == 'A' else ''
        out = pathlib.Path(os.environ['SAVE_PATH'])/(prefix+save)
        out.mkdir(parents=True)
        (out/'metric_info.json').write_text(json.dumps({'origin':attempt.name}))
"""


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    monkeypatch.setenv("KEEP_CUSTOM_AGENT_ENV", "preserved")
    monkeypatch.setenv("CARLA_ROOT", str(tmp_path))
    (tmp_path / "CarlaUE4.sh").touch()
    evaluator = tmp_path / "stub.py"
    evaluator.write_text(STAND_IN)
    agent = tmp_path / "agent with space.py"
    agent.touch()
    (tmp_path / "config.json").write_text("{}")
    routes = tmp_path / "routes.xml"
    routes.write_text('<routes><route id="A"/><route id="B"/><route id="C"/></routes>')
    out = tmp_path / "run"

    def command(verb, *extra, wait=True, check=True):
        args = [sys.executable, "-c", CLI, str(evaluator), verb, "--output", str(out)]
        if verb == "run":
            args.extend(["--agent", str(agent), "--agent-config", "arbitrary native options + config.json",
                         "--vehicle", "van", "--gpus", "0", "--routes", str(routes),
                         "--routes-per-task", "3", "--max-attempts", "2"])
        proc = subprocess.Popen(args + list(extra), cwd=tmp_path, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        if not wait:
            return proc
        output = proc.communicate(timeout=40)[0]
        if check:
            assert proc.returncode == 0, output
        return proc.returncode, output

    return tmp_path, out, command


def read(path):
    return json.loads(path.read_text())


def wait_for(predicate):
    end = time.monotonic() + 15
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(0.05)
    pytest.fail("timed out waiting for subprocess state")


def alive(pid):
    stat = Path('/proc') / str(pid) / 'stat'
    try:
        return stat.read_text().split(') ')[1][0] != 'Z'
    except FileNotFoundError:
        return False


def test_package_tail_resume_retry_and_official_export(experiment):
    root, out, command = experiment
    (root / 'crash-B').touch()
    assert command('run', check=False)[0] != 0
    assert (root / 'calls').read_text().splitlines() == ['A', 'B', 'B', 'C']
    pending = read(out / 'pending.json')
    assert [(r['route_id'], r['attempts']) for r in pending] == [('B', 2)]
    assert (out / pending[0]['log']).exists()
    raw = {p: p.read_bytes() for p in (out / 'attempts').glob('*/result.json')}
    assert command('run', check=False)[0] != 0
    assert (root / 'calls').read_text().splitlines() == ['A', 'B', 'B', 'C']
    (root / 'crash-B').unlink()
    command('retry')
    assert (root / 'calls').read_text().splitlines() == ['A', 'B', 'B', 'C', 'B']
    assert read(out / 'pending.json') == []
    assert all(p.read_bytes() == content for p, content in raw.items())
    command('merge')
    records = out / 'official' / 'records'
    shards = [read(p)['_checkpoint']['records'][0] for p in sorted(records.glob('*.json'))]
    assert [r['status'] for r in shards] == ['Failed - Agent got blocked', 'Perfect', 'Perfect']
    for rec in shards[:2]:
        metric = out / 'official' / 'metrics' / rec['save_name'] / 'metric_info.json'
        assert rec['save_name'].endswith(read(metric)['origin'])
    assert read(out / 'official' / 'coverage.json')['missing_metrics'] == ['C']
    (records / 'merged.json').write_text('{}')
    command('merge')
    assert len(list(records.glob('*.json'))) == 3
    (root / 'config.json').write_text('{"changed":true}')
    assert command('run', check=False)[0] != 0


def test_interrupt_and_restart(experiment):
    root, out, command = experiment
    pause = root / 'pause-B'
    pause.touch()
    unrelated = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)',
                                  '-graphicsadapter=0'])
    try:
        proc = command('run', wait=False)
        calls = root / 'calls'
        wait_for(lambda: calls.exists() and 'B' in calls.read_text().splitlines())
        assert command('run', check=False)[0] != 0
        proc.send_signal(signal.SIGTERM)
        proc.communicate(timeout=15)
        assert proc.returncode != 0
        assert read(out / 'pending.json') == []
        for child in (out/'attempts').glob('*/child.pid'):
            wait_for(lambda: not alive(int(child.read_text())))
        assert unrelated.poll() is None
        pause.unlink()
        command('run', '--workers', '2', '--routes-per-task', '1')
        got = calls.read_text().splitlines()
        assert {r: got.count(r) for r in 'ABC'} == {'A': 1, 'B': 2, 'C': 1}
    finally:
        unrelated.terminate()
        unrelated.wait()


def test_subset_and_changed_routes(experiment):
    root, out, command = experiment
    command('run', '--route-id', 'B')
    assert (root / 'calls').read_text().splitlines() == ['B']
    (root / 'routes.xml').write_text('<routes><route id="B"/></routes>')
    assert command('retry', check=False)[0] != 0


def test_port_collision():
    with port_block() as (first, rpc, tm):
        with socket.socket() as occupied:
            occupied.bind(('localhost', rpc))
            with port_block() as (second, other_rpc, other_tm):
                assert set(range(rpc, tm + 1)).isdisjoint(range(other_rpc, other_tm + 1))
                assert first.fileno() != second.fileno()


def test_duplicate_terminals_and_missing_route_export(experiment):
    root, out, command = experiment
    (root / 'crash-B').touch()
    command('run', check=False)
    attempts = sorted((out / 'attempts').iterdir())
    original = next(r for r in read(attempts[0] / 'result.json')['_checkpoint']['records']
                    if r['route_id'] == 'RouteScenario_A_rep0')
    duplicate = dict(original, save_name='subsequent_A', scores={'score_composed':99})
    directory = out / 'attempts' / 'later'
    directory.mkdir()
    (directory / 'request.json').write_text(json.dumps({'route_ids':['A']}))
    (directory / 'result.json').write_text(json.dumps({
        'entry_status':'Finished', '_checkpoint':{'records':[duplicate]}}))
    command('merge')
    coverage = read(out / 'official/coverage.json')
    assert coverage['terminal'] == 2
    assert coverage['missing_routes'] == ['B']
    assert not coverage['complete']
    shards = [read(p)['_checkpoint']['records'][0]
              for p in sorted((out / 'official/records').glob('*.json'))]
    assert shards[0] == original
    assert not (out / 'official/metrics/subsequent_A').exists()


def test_lost_queue_process_releases_children_and_route_claim(experiment):
    root, out, command = experiment
    pause = root / 'pause-B'
    pause.touch()
    proc = command('run', wait=False)
    wait_for(lambda: (root / 'calls').exists() and 'B' in (root / 'calls').read_text().splitlines())
    child = int(next((out / 'attempts').glob('*/child.pid')).read_text())
    proc.kill()
    proc.communicate(timeout=10)
    wait_for(lambda: not alive(child))
    pause.unlink()
    wait_for(lambda: lock_released(out))
    command('run')
    assert (root / 'calls').read_text().splitlines() == ['A', 'B', 'B', 'C']


def test_watchdog_preserves_raw_attempt(experiment):
    root, out, command = experiment
    (root / 'pause-B').touch()
    command('run', '--route-id', 'B', '--max-attempts', '1', '--stall-timeout', '1', check=False)
    pending = read(out / 'pending.json')
    assert len(pending) == 1 and 'watchdog' in pending[0]['reason']
    assert pending[0]['route_id'] == 'B'
    assert (out / pending[0]['log']).exists()


@pytest.mark.parametrize("changed", ["weight.pt", "friction.yaml"])
def test_retry_checks_asset_contents(experiment, changed):
    root, out, command = experiment
    weight = root / 'weight.pt'
    friction = root / 'friction.yaml'
    weight.write_bytes(b'first checkpoint')
    friction.write_bytes((ROOT / 'configs/weather_friction.yaml').read_bytes())
    command('run', '--route-id', 'B', '--friction-config', str(friction),
            '--fingerprint-file', str(weight))
    (root / changed).write_bytes(b'changed content')
    code, output = command('retry', check=False)
    assert code == 2 and "Run configuration changed" in output
    assert (root / 'calls').read_text().splitlines() == ['B']


def lock_released(out):
    # A guardian retains this lock until it finishes reaping its descendants.
    with (out / '.queue.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGKILL])
def test_interruption_retains_completed_failure(experiment, signum):
    root, out, command = experiment
    agent_crash = root / 'agent-crash-A'
    pause = root / 'pause-B'
    agent_crash.touch()
    pause.touch()
    proc = command('run', '--max-attempts', '1', wait=False)
    calls = root / 'calls'
    wait_for(lambda: calls.exists() and 'B' in calls.read_text().splitlines())
    proc.send_signal(signum)
    proc.communicate(timeout=15)
    wait_for(lambda: lock_released(out))
    attempt, = (out / 'attempts').iterdir()
    if signum == signal.SIGKILL:
        assert not (attempt / 'outcome.json').exists()
    else:
        assert read(attempt / 'outcome.json')['failures'] == {'A': 'Failed - Agent crashed'}
        assert [r['route_id'] for r in read(out / 'pending.json')] == ['A']
    _, status = command('status')
    assert 'Terminal 0/3 | pending 1 | unfinished 2' in status
    pause.unlink()
    code, _ = command('run', '--max-attempts', '1', check=False)
    assert code == 1
    assert calls.read_text().splitlines() == ['A', 'B', 'B', 'C']
    pending = read(out / 'pending.json')
    assert [(r['route_id'], r['attempts'], r['reason']) for r in pending] == [
        ('A', 1, 'Failed - Agent crashed')]
    agent_crash.unlink()
    command('retry')
    assert calls.read_text().splitlines() == ['A', 'B', 'B', 'C', 'A']


def test_diffad_identity_uses_helpers_and_checked_out_pacr_revision(tmp_path, monkeypatch):
    from b2d_pacr import queue, runner

    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    agents = tmp_path / 'agents/diffad'
    agents.mkdir(parents=True)
    (tmp_path / 'configs').mkdir()
    for name in ('agent.py', 'pid_controller.py', 'planner.py', 'preprocess.py'):
        (agents / name).touch()
    for name in ('routes.xml', 'friction.yaml', 'configs/vehicles.yaml', 'fm.yaml', 'fm.pt'):
        (tmp_path / name).touch()
    config = dict(agent=str(agents/'agent.py'), routes=str(tmp_path/'routes.xml'),
                  friction_config=str(tmp_path/'friction.yaml'), fingerprint_files=[],
                  cwd=str(tmp_path), agent_config='fm.yaml+fm.pt')
    with pytest.raises(ValueError, match='submodule update'):
        queue.fingerprint(config)
    pacr = tmp_path / 'dependencies/PACR'
    pacr.mkdir(parents=True)
    subprocess.run(['git', 'init', '-q', str(pacr)], check=True)

    def commit_revision():
        subprocess.run(['git', '-C', str(pacr), '-c', 'user.name=test', '-c',
                        'user.email=t@example.invalid', '-c', 'commit.gpgsign=false',
                        'commit', '--allow-empty', '-qm', 'model update'], check=True)

    commit_revision()
    first = queue.fingerprint(config)
    (agents / 'planner.py').write_text('# updated navigation')
    assert queue.fingerprint(config)['DiffAD planner.py'] != first['DiffAD planner.py']
    commit_revision()
    assert queue.fingerprint(config)['PACR source revision'] != first['PACR source revision']


def load_evaluator_module(monkeypatch, carla):
    import importlib.util
    from types import ModuleType
    from b2d_pacr.runner import EVALUATOR

    # Exercise the shipped evaluator method without loading an actual CARLA ABI,
    # navigation package, sensors or model.
    imports = {
        'carla': carla,
        'srunner.scenariomanager.carla_data_provider': {},
        'srunner.scenariomanager.timer': {'GameTime': object},
        'srunner.scenariomanager.watchdog': {'Watchdog': object},
        'leaderboard.scenarios.scenario_manager': {'ScenarioManager': object},
        'leaderboard.scenarios.route_scenario': {'RouteScenario': object},
        'leaderboard.envs.sensor_interface': {'SensorConfigurationInvalid': Exception},
        'leaderboard.autoagents.agent_wrapper': {'AgentError': Exception, 'TickRuntimeError': Exception,
                                                 'validate_sensor_configuration': None},
        'leaderboard.utils.statistics_manager': {'StatisticsManager': object, 'FAILURE_MESSAGES': {}},
        'leaderboard.utils.route_indexer': {'RouteIndexer': object},
        'pkg_resources': {},
    }
    for name, attributes in imports.items():
        placeholder = ModuleType(name)
        vars(placeholder).update(attributes)
        monkeypatch.setitem(sys.modules, name, placeholder)
    spec = importlib.util.spec_from_file_location('startup_evaluator', EVALUATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("stage", ["early exit", "exit during RPC", "world exhausted",
                                    "TM exhausted", "ready"])
def test_evaluator_startup_bounds(monkeypatch, tmp_path, stage):
    from types import SimpleNamespace

    state = dict(exitcode=None, world=0, tm=0, timeouts=[])
    class Client:
        def __init__(self, host, port):
            pass

        def set_timeout(self, seconds):
            state['timeouts'].append(seconds)

        def get_world(self):
            state['world'] += 1
            if stage == "exit during RPC":
                state['exitcode'] = 139
            if stage == "world exhausted":
                raise RuntimeError('world unavailable')
            return SimpleNamespace(apply_settings=lambda settings: None)

        def get_trafficmanager(self, port):
            state['tm'] += 1
            if stage == "TM exhausted":
                raise RuntimeError('TM unavailable')
            return SimpleNamespace(set_synchronous_mode=lambda value: None,
                                   set_hybrid_physics_mode=lambda value: None)

    class Server:
        pid = 123

        def wait(self, timeout):
            if state['exitcode'] is None:
                raise subprocess.TimeoutExpired('owned CARLA', timeout)
            return state['exitcode']

    module = load_evaluator_module(monkeypatch, {'Client': Client, 'WorldSettings': lambda **kwargs: kwargs})
    monkeypatch.setenv('CARLA_ROOT', str(tmp_path))
    monkeypatch.setenv('B2D_PACR_MANAGED_SERVER', '1')
    monkeypatch.setattr(subprocess, 'Popen', lambda *args, **kw: Server())
    evaluator = object.__new__(module.LeaderboardEvaluator)
    args = SimpleNamespace(host='127.0.0.1', port=2000, traffic_manager_port=8000,
                           gpu_rank=0, timeout=600.0)
    if stage == "early exit":
        state['exitcode'] = 139
    if stage == "ready":
        client, timeout, tm = evaluator._setup_simulation(args)
        assert isinstance(client, Client) and timeout == 600.0
        assert state['timeouts'] == [10.0, 600.0]
    else:
        expected = 'exited with code 139' if 'exit' in stage else 'failed after'
        with pytest.raises(RuntimeError, match=expected):
            evaluator._setup_simulation(args)
        assert all(t <= 10 for t in state['timeouts'])
    assert state['world'] == {'early exit': 0, 'world exhausted': 20}.get(stage, 1)
    assert state['tm'] == {'TM exhausted': 40, 'ready': 1}.get(stage, 0)


@pytest.mark.parametrize("dataset,subset,expected", [
    ("copy", False, True),
    ("modified default", False, False),
    ("copy", True, False),
])
def test_official_coverage_uses_upstream_routes(experiment, monkeypatch, dataset, subset, expected):
    from b2d_pacr import runner
    from b2d_pacr.results import export_official

    root, out, command = experiment
    relative = Path("leaderboard/data/bench2drive220.xml")
    upstream = (runner.B2D / relative).read_bytes()
    copy = root / "custom.xml"
    copy.write_bytes(upstream)
    monkeypatch.setattr(runner, "B2D", root / "checkout")
    default = runner.B2D / relative
    default.parent.mkdir(parents=True)
    default.write_bytes(upstream.replace(b'town="Town12"', b'town="Town13"', 1))

    routes = copy if dataset == "copy" else default
    extra = ["--route-id", "1711"] if subset else []
    command("run", "--routes", str(routes), "--routes-per-task", "220", *extra)
    coverage = read(export_official(out) / "coverage.json")
    assert coverage["terminal"] == (1 if subset else 220)
    assert coverage["complete"]
    assert coverage["official_220_complete"] is expected


def test_terminal_with_explicit_ego_physics_failure_is_retryable(tmp_path):
    from b2d_pacr.results import inspect_attempt

    contexts = {
        "failed": {"rain_friction": {"ego": {"ok": False, "error": "wheel readback mismatch"}}},
        "verified": {"rain_friction": {"ego": {"ok": True}}},
        "legacy": {"rain_friction": {"ego": None}},
        "traffic": {"rain_friction": {"traffic": {"n_failed": 1}}},
        "native": None,
    }
    records = []
    for index, (rid, context) in enumerate(contexts.items()):
        record = dict(index=index, route_id=f"RouteScenario_{rid}_rep0", save_name=rid,
                      status="Perfect", scores={"score_composed": 100.}, infractions={})
        if context is not None:
            record["physics_context"] = context
        records.append(record)
    checkpoint = tmp_path / "result.json"
    original = json.dumps({"entry_status": "Finished", "_checkpoint": {"records": records}})
    checkpoint.write_text(original)
    terminals, failed = inspect_attempt(tmp_path, contexts)
    assert set(terminals) == {"verified", "legacy", "traffic", "native"}
    assert failed == {"failed": "Ego friction failed: wheel readback mismatch"}
    assert checkpoint.read_text() == original


def test_managed_sensor_setup_failure_persists_before_teardown(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from b2d_pacr import runtime
    from b2d_pacr.results import inspect_attempt

    monkeypatch.syspath_prepend(str(ROOT / "Bench2Drive/leaderboard"))
    monkeypatch.syspath_prepend(str(ROOT / "Bench2Drive/scenario_runner"))
    monkeypatch.setenv("B2D_PACR_MANAGED_SERVER", "1")
    monkeypatch.setenv("B2D_PACR_VEHICLE", "van")
    monkeypatch.setenv("B2D_PACR_FRICTION_CONFIG", str(ROOT / "configs/weather_friction.yaml"))
    # The offline test uses only the local-file writer and the new-route path.
    monkeypatch.setitem(sys.modules, "dictor", SimpleNamespace(dictor=None))
    from leaderboard.utils import statistics_manager as stats

    monkeypatch.setattr(stats, "pacr", runtime)
    checkpoint = tmp_path / "result.json"
    archive = stats.StatisticsManager(str(checkpoint), None)
    module = load_evaluator_module(monkeypatch, {})
    module.FAILURE_MESSAGES = stats.FAILURE_MESSAGES
    module.AgentError = type("AgentError", (Exception,), {})
    module.TickRuntimeError = type("TickRuntimeError", (Exception,), {})
    module.get_weather_id = lambda weather: "Wet"
    module.Watchdog = Mock()
    module.RouteScenario = Mock(return_value=SimpleNamespace(route=[], gps_route=[]))

    vehicle = SimpleNamespace(
        type_id="vehicle.mercedes.sprinter",
        get_world=lambda: SimpleNamespace(get_weather=lambda: SimpleNamespace(precipitation=60)),
        get_physics_control=lambda: SimpleNamespace(wheels=[SimpleNamespace(tire_friction=3.5)]),
    )
    monkeypatch.setattr(runtime, "_submit_physics_control", lambda actor, control: [
        SimpleNamespace(has_error=lambda: True, error="physics disabled")])

    def load_scenario(*args):
        runtime.observe_ego(vehicle)
        runtime.apply_ego(vehicle)

    persisted_at_cleanup = []
    def cleanup():
        persisted_at_cleanup.append(read(checkpoint))
        raise RuntimeError("server disconnected during cleanup")

    evaluator = object.__new__(module.LeaderboardEvaluator)
    evaluator.world = object()
    evaluator.statistics_manager = archive
    evaluator._load_and_wait_for_world = Mock()
    evaluator.manager = Mock(load_scenario=load_scenario)
    evaluator._cleanup = cleanup
    evaluator.sensors = ["previously validated"]
    agent_class = Mock()
    agent_class.get_ros_version.return_value = 0
    evaluator.module_agent = SimpleNamespace(get_entry_point=lambda: "Agent", Agent=agent_class)
    args = SimpleNamespace(debug=False, timeout=30, host="localhost", port=2000, agent_config="", record=False)
    config = SimpleNamespace(name="RouteScenario_1711", repetition_index=0, town="Town12", index=0,
                             scenario_configs=[SimpleNamespace(name="Example")], weather=[(0, object())])

    assert evaluator._load_and_run_scenario(args, config)
    evaluator.manager.run_scenario.assert_not_called()
    evaluator.manager.stop_scenario.assert_not_called()
    raw = read(checkpoint)
    assert persisted_at_cleanup == [raw]
    assert raw["entry_status"] == "Crashed"
    record, = raw["_checkpoint"]["records"]
    assert record["status"] == "Failed - Simulation crashed"
    assert "physics disabled" in record["setup_error"]
    context = record["physics_context"]
    assert context["ego_blueprint"] == vehicle.type_id
    assert context["rain_friction"]["ego"]["ok"] is False
    assert "physics disabled" in context["rain_friction"]["ego"]["error"]
    selected, failures = inspect_attempt(tmp_path, ["1711"])
    assert not selected and "physics disabled" in failures["1711"]
