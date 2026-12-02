"""Input conventions and controller behavior, independent of CARLA and the model."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def adapter(monkeypatch):
    # CARLA owns the top-level "agents" package. The evaluator adds the file's
    # directory to sys.path when it imports an agent by filename.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "agents"))
    from diffad import pid_controller, planner, preprocess
    return preprocess, planner, pid_controller


def test_fixed_projection_and_sensor_order(adapter):
    preprocess, _, _ = adapter
    sensors = preprocess.sensor_specs()
    cameras = [spec for spec in sensors if spec["type"] == "sensor.camera.rgb"]
    assert [spec["id"] for spec in cameras] == [
        "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"
    ]
    projection = preprocess.projection_matrices()
    rows = [
        [1142.51841, 800, 0, -952], [0, 1394.75744, 0, -920.539908],
        [1310.64327, -477.035138, 0, -406.010608], [-560.166031, -800, 0, -1288],
        [-1142.51841, 800, 0, -684.385123], [360.989788, -1347.23223, 0, -104.238127],
    ]
    for cam, row in zip(cameras, rows):
        cam["x"] += 3.0
        np.testing.assert_allclose(projection[cam["id"].lower()][0], row, atol=1e-5)
    assert preprocess.sensor_specs()[0]["x"] == 0.8


def test_pixel_encoding_and_padding(adapter):
    import cv2

    preprocess, _, _ = adapter
    # Independent nonuniform channels also catch an extra swap or use of alpha.
    y, x = np.indices((35, 61))
    image = np.stack((3*x + 7*y, 11*x - 2*y, 5*x + y*y, x ^ y), axis=-1).astype(np.uint8)
    encoded = preprocess.camera_image(image)

    rgb = np.ascontiguousarray(image[:, :, [2, 1, 0]])
    ok, jpeg = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 20])
    assert ok
    decoded = cv2.imdecode(jpeg, cv2.IMREAD_COLOR).astype(np.float32)
    mean = np.array([103.530, 116.280, 123.675], dtype=np.float32)
    normalized = (decoded - mean).transpose(2, 0, 1)
    expected = np.pad(normalized, ((0, 0), (0, 29), (0, 3)), mode="constant")

    assert encoded.dtype == np.float32
    assert encoded.flags.c_contiguous
    np.testing.assert_array_equal(encoded, expected)


def test_route_command_lookahead(adapter):
    _, planner, _ = adapter
    meters = 180 / (np.pi * 6378137.0)
    gps_route = [({"lat": 0, "lon": x * meters}, i + 1) for i, x in enumerate([0, 5, 11, 16])]
    world_start = SimpleNamespace(x=0.0, y=0.0)
    route = planner.RoutePlanner(gps_route, world_start)
    for x, expected in [(0, 2), (4, 3), (11, 4), (100, 4)]:
        position = route.position([0, x * meters])
        _, command = route.next_waypoint(position)
        assert command == expected


def test_pid_straight_turn_and_stop(adapter):
    _, _, pid = adapter
    controller = pid.PIDController()
    straight = np.array([[0.0, float(i)] for i in range(1, 7)])
    assert controller.control(straight, 0.0, [0, 15], 0.5) == pytest.approx((0, 0.75, 0))
    assert controller.control(straight, 4.0, [0, 15], 0.5) == pytest.approx((0, 0, 1))
    turn = straight + np.array([1.0, 0.0])
    steer, _, _ = controller.control(turn, 1.8, [4, 15], 0.5)
    assert 0 < steer < 1


@pytest.fixture
def native_module(monkeypatch, adapter):
    import importlib.util
    import sys
    import types

    carla = types.ModuleType("carla")
    carla.VehicleControl = SimpleNamespace
    native = types.ModuleType("leaderboard.autoagents.autonomous_agent")
    native.AutonomousAgent = object
    native.Track = SimpleNamespace(SENSORS="SENSORS")
    monkeypatch.setitem(sys.modules, "carla", carla)
    monkeypatch.setitem(sys.modules, native.__name__, native)
    filename = Path(__file__).resolve().parents[1] / "agents/diffad/agent.py"
    spec = importlib.util.spec_from_file_location("diffad_agent_test_entry", filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_missing_submodule_diagnostic(native_module, monkeypatch, tmp_path):
    monkeypatch.setattr(native_module, "PACR_ROOT", tmp_path)
    with pytest.raises(FileNotFoundError, match="git submodule update"):
        native_module._initialize_model(["fm.yaml", "weight.pt"])


@pytest.mark.parametrize("complete", [False, True], ids=["reject-missing-keys", "reference-vae-init"])
def test_checkpoint_initialization(native_module, monkeypatch, tmp_path, complete):
    import sys
    from unittest.mock import Mock
    torch = pytest.importorskip("torch")
    pacr = native_module.PACR_ROOT
    if not (pacr / "models/diffad/checkpoint.py").is_file():
        pytest.skip("Initialize dependencies/PACR for the strict loading check")
    (tmp_path / "config.json").write_text("{}")
    monkeypatch.setenv("DIFFAD_VAE_PATH", str(tmp_path))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    # Keep the real checkpoint loader. A tiny model lets CI exercise strict
    # rejection without allocating the released GPU model or initializing CARLA.
    class TinyFM(torch.nn.Linear):
        def __init__(self, config, num_inference_steps):
            super().__init__(1, 1)
            assert num_inference_steps == 4

        def build_diffad(self):
            pass

        def cuda(self):
            return self

    vae = Mock()
    monkeypatch.setitem(sys.modules, "MultiScaleDeformableAttention", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "model.fm_diffad", SimpleNamespace(FMDiffad=TinyFM))
    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(AutoencoderKL=vae))
    checkpoint = tmp_path / "weights.pt"
    spec = [pacr / "configs/diffad/carla_fm.yaml", checkpoint]
    torch.save({"model": torch.nn.Linear(1, 1).state_dict() if complete else {}}, checkpoint)
    if complete:
        native_module._initialize_model(spec)
        vae.from_pretrained.assert_called_once_with(str(tmp_path), local_files_only=True, low_cpu_mem_usage=False)
    else:
        with pytest.raises(RuntimeError, match="Missing key"):
            native_module._initialize_model(spec)
        vae.from_pretrained.assert_not_called()


def test_recurrent_frames_and_route_restart(native_module, monkeypatch, tmp_path):
    import json
    torch = pytest.importorskip("torch")
    calls = []

    class RecordingModel(torch.nn.Linear):
        def sample_single_step(self, images, projection, poses, hidden, cell, prior, noise, conditioning):
            assert list(images) == list(projection)
            assert len(images) == 6
            assert conditioning["command"].tolist() == [[0, 0, 0, 1, 0, 0]]
            if poses is None:
                assert hidden is None and cell is None
                assert not prior.any()
            else:
                assert poses.shape == (1, 2, 4, 4)
                assert hidden == 1 and cell == 2
                assert (prior == 3).all()
            calls.append(poses is None)
            plan = torch.tensor([[[[0., 1.], [0., 2.], [0., 3.], [0., 4.]]]])
            return torch.full_like(prior, 3), plan, 1, 2

    config = {"Global": {"sample_interval": 5}, "VAE": {"latent_channels": 4, "latent_size": [4, 2, 2]}}
    monkeypatch.setattr(native_module, "_initialize_model", lambda paths: (config, RecordingModel(1, 1)))
    monkeypatch.setenv("SAVE_PATH", str(tmp_path))
    agent = getattr(native_module, native_module.get_entry_point())()
    agent._global_plan = [({"lat": 0.0, "lon": 0.0}, 4)]
    agent._global_plan_world_coord = [(SimpleNamespace(location=SimpleNamespace(x=0, y=0)), 4)]
    agent.get_metric_info = lambda: {"location": [0, 0, 0]}
    for name, steps in (("route-one", 2), ("route-two", 1)):
        agent.setup(f"fm.yaml+weights.pt+{name}")
        frame = {
            camera["id"]: (1, np.zeros((32, 32, 4), dtype=np.uint8))
            for camera in agent.sensors() if camera["type"] == "sensor.camera.rgb"
        }
        frame.update(GPS=(1, np.zeros(3)), IMU=(1, np.zeros(7)), SPEED=(1, {"speed": 0.0}))
        for i in range(steps):
            control = agent.run_step(frame, i / 20.0)
            assert control.throttle == 0.75
        agent.destroy()
        metrics = json.loads((tmp_path / name / "metric_info.json").read_text())
        assert list(metrics) == [str(i) for i in range(steps)]
    assert calls == [True, False, True]
