"""Opt-in acceptance on a machine with CARLA, additional maps and DiffAD assets."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    os.environ.get("B2D_RUN_CLOSED_LOOP") != "1",
    reason="Set B2D_RUN_CLOSED_LOOP=1 to launch real CARLA and DiffAD",
)


@pytest.mark.parametrize("vehicle,checkpoint_env,filename", [
    ("passenger", "DIFFAD_BASE_CHECKPOINT", "diffad-fm.pt"),
    ("micro", "DIFFAD_PACR_CHECKPOINT", "diffad-fm-pacr.pt"),
    ("van", "DIFFAD_BASE_CHECKPOINT", "diffad-fm.pt"),
    ("performance", "DIFFAD_PACR_CHECKPOINT", "diffad-fm-pacr.pt"),
])
def test_route_with_published_weights(tmp_path, vehicle, checkpoint_env, filename):
    checkpoint = Path(os.environ.get(checkpoint_env, ROOT / "ckpts" / filename)).resolve()
    config = ROOT / "dependencies/PACR/configs/diffad/carla_fm.yaml"
    route_id = os.environ.get("B2D_TEST_ROUTE_ID", "1711")
    output = tmp_path / vehicle
    cli = [sys.executable, str(ROOT / "tools/evaluate.py")]
    subprocess.run(cli + [
        "run", "--agent", "agents/diffad/agent.py", "--agent-config", f"{config}+{checkpoint}",
        "--vehicle", vehicle, "--route-id", route_id, "--gpus", os.environ.get("B2D_TEST_GPU", "0"),
        "--output", str(output),
    ], cwd=ROOT, check=True)
    subprocess.run(cli + ["merge", "--output", str(output)], cwd=ROOT, check=True)
    records = []
    for path in (output / "official/records").glob("*.json"):
        records.extend(json.loads(path.read_text())["_checkpoint"]["records"])
    assert len(records) == 1
    record = records[0]
    assert record["route_id"].split("_")[1] == route_id
    context = record["physics_context"]
    profile = yaml.safe_load((ROOT / "configs/vehicles.yaml").read_text())[vehicle]
    assert context["ego_profile"] == vehicle
    assert context["ego_blueprint"] == profile["blueprint"]
    expected_mounts = profile["sensors"] if vehicle != "passenger" else {
        "CAM_FRONT": (.8, 0, 1.6), "CAM_BACK": (-2, 0, 1.6),
        "CAM_FRONT_LEFT": (.27, -.55, 1.6), "CAM_FRONT_RIGHT": (.27, .55, 1.6),
        "CAM_BACK_LEFT": (-.32, -.55, 1.6), "CAM_BACK_RIGHT": (-.32, .55, 1.6),
        "IMU": (-1.4, 0, 0), "GPS": (-1.4, 0, 0),
    }
    requested = context["requested_sensor_mounts"]
    observed = context["observed_sensor_mounts"]
    assert set(requested) == set(observed) == set(expected_mounts)
    for name, xyz in expected_mounts.items():
        assert [requested[name][axis] for axis in "xyz"] == pytest.approx(xyz)
        # The relative transform is reconstructed from CARLA's world-space floats.
        assert [observed[name][axis] for axis in "xyz"] == pytest.approx(xyz, abs=.01)
    ego = context["rain_friction"]["ego"]
    assert ego["ok"] and ego["wheel_friction"]
    assert ego["wheel_friction"] == pytest.approx([ego["target"]] * len(ego["wheel_friction"]))
    if route_id == "1711":
        assert ego["precipitation"] == pytest.approx(50.0)
        assert ego["scale"] == pytest.approx(0.75 - 0.20 * 20 / 30)
        traffic = context["rain_friction"]["traffic"]
        assert traffic["n_ok"] > 0 and traffic["n_failed"] == 0
        sample = traffic["sample"]
        assert sample["ok"] and sample["wheel_friction"]
        assert sample["wheel_friction"] == pytest.approx([sample["target"]] * len(sample["wheel_friction"]))
    frames = json.loads((output / "official/metrics" / record["save_name"] / "metric_info.json").read_text())
    assert len(frames) >= 2
    for index in range(len(frames)):
        frame = frames[str(index)]
        for field in ("acceleration", "angular_velocity", "forward_vector", "right_vector", "location", "rotation"):
            assert len(frame[field]) == 3
