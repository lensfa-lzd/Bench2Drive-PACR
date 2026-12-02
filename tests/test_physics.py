"""Physics acceptance with CARLA-shaped, copy-on-read vehicle controls."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from b2d_pacr import runtime
from b2d_pacr.friction import apply_friction, friction_scale, load_table
from b2d_pacr.vehicles import load_profile, remap_sensor


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "weather_friction.yaml"
CAMERAS = ("CAM_FRONT", "CAM_BACK", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
           "CAM_BACK_LEFT", "CAM_BACK_RIGHT")


class Wheel:
    def __init__(self, friction=2.0):
        self.tire_friction = friction


class Vehicle:
    def __init__(self, blueprint, rain, baseline, ignore_write=False):
        self.type_id = blueprint
        self.rain = rain
        self.control = SimpleNamespace(wheels=[Wheel(baseline) for _ in range(4)], mass=600)
        self.ignore_write = ignore_write
        self.writes = 0

    def get_world(self):
        return SimpleNamespace(get_weather=lambda: SimpleNamespace(precipitation=self.rain))

    def get_physics_control(self):
        return copy.deepcopy(self.control)

    def accept_control(self, control):
        self.writes += 1
        if not self.ignore_write:
            self.control = copy.deepcopy(control)


def accept_control(vehicle, control):
    vehicle.accept_control(control)
    return [SimpleNamespace(has_error=lambda: False)]


@pytest.mark.parametrize("vehicle,blueprint,positions", [
    ("micro", "vehicle.micro.microlino", [
        (.36, 0, 1.47), (-.9, 0, 1.47), (.12, -.44, 1.47), (.12, .44, 1.47),
        (-.14, -.44, 1.47), (-.14, .44, 1.47), (-.76, 0, 0), (-.76, 0, 0)]),
    ("performance", "vehicle.mercedes.coupe_2020", [
        (.76, 0, 1.55), (-1.91, 0, 1.55), (.26, -.54, 1.55), (.26, .54, 1.55),
        (-.31, -.54, 1.55), (-.31, .54, 1.55), (-1.42, 0, 0), (-1.42, 0, 0)]),
    ("van", "vehicle.mercedes.sprinter", [
        (2.63, 0, 2.67), (-2.53, 0, 2.97), (1.83, -.82, 2.67), (1.83, .82, 2.67),
        (-.68, -.82, 2.67), (-.68, .82, 2.67), (-1.84, 0, 0), (-1.84, 0, 0)]),
])
def test_profile_changes_only_mount_position(vehicle, blueprint, positions):
    profile = load_profile(vehicle)
    assert profile["blueprint"] == blueprint
    for sensor_id, position in zip(CAMERAS + ("IMU", "GPS"), positions):
        sensor_type = {"IMU": "sensor.other.imu", "GPS": "sensor.other.gnss"}.get(
            sensor_id, "sensor.camera.rgb")
        spec = dict(id=sensor_id, type=sensor_type, x=1, y=2, z=3, yaw=-43, pitch=1, roll=2)
        original = spec.copy()
        expected = dict(spec, **dict(zip(("x", "y", "z"), position)))
        assert remap_sensor(spec, profile) == expected
        assert spec == original


def test_native_and_unknown_sensor_layouts():
    profile = load_profile("passenger")
    assert profile["blueprint"] == "vehicle.lincoln.mkz_2020"
    sensor = dict(id="CAM_FRONT", type="sensor.camera.rgb", x=1, y=2, z=3, yaw=-15)
    assert remap_sensor(sensor, profile) == sensor
    custom = dict(sensor, type="sensor.lidar.ray_cast", id="custom_lidar")
    with pytest.warns(UserWarning, match="custom_lidar"):
        assert remap_sensor(custom, load_profile("van")) == custom
    pseudo = dict(sensor, type="sensor.speedometer")
    assert remap_sensor(pseudo, load_profile("van")) == pseudo
    with pytest.raises(ValueError, match="Unknown vehicle"):
        load_profile("unknown")


def test_rain_lookup():
    table = load_table(CONFIG)
    assert [friction_scale(p, table) for p in (-5, 0, 30, 45, 60, 100, 105)] == pytest.approx(
        [1, 1, .75, .65, .55, .35, .35])


def test_route_context_uses_actor_readbacks_and_resets(monkeypatch):
    monkeypatch.setattr(runtime, "_submit_physics_control", accept_control)
    monkeypatch.setenv("B2D_PACR_VEHICLE", "van")
    monkeypatch.setenv("B2D_PACR_FRICTION_CONFIG", str(CONFIG))
    runtime.begin_route()
    vehicle = Vehicle(runtime.ego_blueprint(), 60, 3.0)
    runtime.observe_ego(vehicle)
    runtime.apply_ego(vehicle)
    runtime.prepare_sensor(dict(id="GPS", type="sensor.other.gnss", x=0, y=0, z=0))
    traffic = Vehicle("vehicle.audi.a2", 60, 2.0)
    runtime.apply_traffic(traffic)
    # A second fresh actor of this blueprint must use the same factory baseline.
    bad_traffic = Vehicle(traffic.type_id, 60, 9.0, ignore_write=True)
    with pytest.warns(UserWarning, match="readback"):
        runtime.apply_traffic(bad_traffic)
    wet = runtime.snapshot()
    assert wet["ego_blueprint"] == "vehicle.mercedes.sprinter"
    assert wet["requested_sensor_mounts"]["GPS"] == dict(x=-1.84, y=0, z=0)
    ego = wet["rain_friction"]["ego"]
    assert ego["precipitation"] == 60 and ego["ok"]
    assert (ego["baseline"], ego["scale"], ego["target"]) == pytest.approx((3, .55, 1.65))
    assert ego["wheel_friction"] == pytest.approx([1.65] * 4)
    background = wet["rain_friction"]["traffic"]
    assert (background["n_ok"], background["n_failed"]) == (1, 1)
    assert background["sample"]["wheel_friction"] == pytest.approx([1.1] * 4)
    assert background["last_failure"]["target"] == pytest.approx(1.1)
    assert background["last_failure"]["wheel_friction"] == [9.0] * 4
    assert vehicle.writes == traffic.writes == bad_traffic.writes == 1

    runtime.begin_route()
    dry_vehicle = Vehicle(runtime.ego_blueprint(), 0, 3.0)
    runtime.observe_ego(dry_vehicle)
    runtime.apply_ego(dry_vehicle)
    dry = runtime.snapshot()
    assert dry["rain_friction"]["ego"]["wheel_friction"] == [3.0] * 4
    assert dry["rain_friction"]["traffic"]["n_ok"] == dry["rain_friction"]["traffic"]["n_failed"] == 0
    assert dry["rain_friction"]["traffic"]["sample"] is None
    assert not dry["requested_sensor_mounts"] and not dry["observed_sensor_mounts"]
    assert wet["rain_friction"]["traffic"]["n_ok"] == 1


def test_failed_rpc_and_wheel_floor(monkeypatch):
    monkeypatch.setattr(runtime, "_submit_physics_control", accept_control)
    monkeypatch.setenv("B2D_PACR_VEHICLE", "passenger")
    monkeypatch.setenv("B2D_PACR_FRICTION_CONFIG", str(CONFIG))
    runtime.begin_route()
    vehicle = Vehicle(runtime.ego_blueprint(), 100, .1)
    runtime.apply_ego(vehicle)
    assert runtime.snapshot()["rain_friction"]["ego"]["wheel_friction"] == [.05] * 4

    def disconnected():
        raise RuntimeError("simulator disconnected")

    vehicle.get_physics_control = disconnected
    with pytest.warns(UserWarning, match="disconnected"):
        runtime.apply_traffic(vehicle)
    failed = runtime.snapshot()["rain_friction"]["traffic"]["last_failure"]
    assert failed["wheel_friction"] is None and not failed["ok"]


def test_substitute_blueprint_is_rejected_and_archived(monkeypatch):
    monkeypatch.setenv("B2D_PACR_VEHICLE", "micro")
    monkeypatch.setenv("B2D_PACR_FRICTION_CONFIG", str(CONFIG))
    runtime.begin_route()
    substitute = Vehicle("vehicle.audi.a2", 0, 2.0)
    with pytest.raises(RuntimeError, match=r"vehicle\.micro\.microlino.*spawned 'vehicle\.audi\.a2'"):
        runtime.observe_ego(substitute)
    assert runtime.snapshot()["ego_blueprint"] == substitute.type_id
    assert runtime.snapshot()["rain_friction"]["ego"] is None


@pytest.mark.parametrize("profile", ["passenger", "van"])
def test_native_sensor_readback_is_independent_of_requested_mounts(monkeypatch, profile):
    monkeypatch.setenv("B2D_PACR_VEHICLE", profile)
    monkeypatch.setenv("B2D_PACR_FRICTION_CONFIG", str(CONFIG))
    runtime.begin_route()
    runtime.prepare_sensor(dict(type="sensor.camera.rgb", id="CAM_FRONT", x=.8, y=0, z=1.6))
    # Ego at (20, -10, 2), yaw +90°. Supply a deliberately different observed mount.
    inverse = [[0, 1, 0, 10], [-1, 0, 0, 20], [0, 0, 1, -2], [0, 0, 0, 1]]
    ego = SimpleNamespace(get_transform=lambda: SimpleNamespace(get_inverse_matrix=lambda: inverse))
    location = SimpleNamespace(x=23.0, y=-9.0, z=2.25)
    camera = SimpleNamespace(get_transform=lambda: SimpleNamespace(location=location))
    snapshot = SimpleNamespace(find={1: ego, 2: camera}.get, frame=38)
    runtime.observe_sensor_mounts(snapshot, 1, {"CAM_FRONT": 2})
    route = runtime.snapshot()
    assert route["observed_sensor_mounts"]["CAM_FRONT"] == {"x": 1., "y": -3., "z": .25}
    expected = {"x": .8, "y": 0, "z": 1.6} if profile == "passenger" else {"x": 2.63, "y": 0, "z": 2.67}
    assert route["requested_sensor_mounts"]["CAM_FRONT"] == expected


def test_nonfinite_target_rejected_before_write():
    vehicle = Vehicle("vehicle.audi.a2", 0.0, 1e200)
    record = apply_friction(vehicle, [(0.0, 1e200)], {}, accept_control)
    assert not vehicle.writes and not record["ok"]
    assert record["target"] is None and "nonfinite target" in record["error"]
    json.dumps(record, allow_nan=False)


def test_nonfinite_readback_can_be_archived_as_json():
    class BrokenReadback(Vehicle):
        def accept_control(self, control):
            super().accept_control(control)
            self.control.wheels[0].tire_friction = float("nan")
            self.control.wheels[1].tire_friction = float("inf")

    vehicle = BrokenReadback("vehicle.audi.a2", 0, 3.)
    record = apply_friction(vehicle, [(0., 1.)], {}, accept_control)
    assert not record["ok"] and "readback" in record["error"]
    assert record["wheel_friction"] == [None, None, 3., 3.]
    json.dumps(record, allow_nan=False)


@pytest.mark.parametrize("result", ["applied", "rejected", "missing"])
def test_friction_readback_follows_acknowledged_command(result):
    vehicle = Vehicle("vehicle.nissan.patrol", 50, 3.5)
    events = []
    get_physics = vehicle.get_physics_control

    def read():
        events.append("read")
        return get_physics()

    vehicle.get_physics_control = read

    def submit(actor, control):
        events.append("submit")
        if result == "missing":
            return []
        if result == "applied":
            actor.accept_control(control)

        def has_error():
            events.append("check receipt")
            return result == "rejected"

        return [SimpleNamespace(has_error=has_error, error="actor destroyed")]

    record = apply_friction(vehicle, load_table(CONFIG), {}, submit)
    if result == "applied":
        assert events == ["read", "submit", "check receipt", "read"]
        assert record["ok"] and record["wheel_friction"] == pytest.approx([3.5 * (0.75 - .2 * 20 / 30)] * 4)
    else:
        assert events == (["read", "submit"] if result == "missing" else ["read", "submit", "check receipt"])
        assert not record["ok"] and record["wheel_friction"] is None
        assert ("received 0" if result == "missing" else "actor destroyed") in record["error"]


@pytest.mark.parametrize("rejected", [True, False], ids=["rejected", "readback_mismatch"])
def test_failed_ego_application_is_archived_and_stops_setup(monkeypatch, rejected):
    vehicle = Vehicle("vehicle.lincoln.mkz_2020", 60, 3.5, ignore_write=True)
    monkeypatch.setenv("B2D_PACR_VEHICLE", "passenger")
    monkeypatch.setenv("B2D_PACR_FRICTION_CONFIG", str(CONFIG))
    submit = accept_control
    if rejected:
        def submit(actor, control):
            return [SimpleNamespace(has_error=lambda: True, error="physics disabled")]
    monkeypatch.setattr(runtime, "_submit_physics_control", submit)
    runtime.begin_route()
    with pytest.raises(RuntimeError, match=r"Ego friction failed on vehicle\.lincoln\.mkz_2020"):
        runtime.apply_ego(vehicle)
    ego = runtime.snapshot()["rain_friction"]["ego"]
    assert ego["ok"] is False
    assert ("physics disabled" if rejected else "wheel readback") in ego["error"]
