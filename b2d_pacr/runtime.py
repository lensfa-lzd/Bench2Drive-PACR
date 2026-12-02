"""Hooks for an evaluator process, which executes one route at a time."""
import math
import os
import warnings

from b2d_pacr.friction import apply_friction, load_table
from b2d_pacr.physics_context import PhysicsContext
from b2d_pacr.vehicles import AXES, PSEUDO_SENSORS, load_profile, remap_sensor


def _submit_physics_control(vehicle, control):
    import carla
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

    command = carla.command.ApplyVehiclePhysicsControl(vehicle, control)
    return CarlaDataProvider.get_client().apply_batch_sync([command], False)


class RoutePhysics:
    def __init__(self, vehicle, friction_config):
        self.profile = load_profile(vehicle)
        self.table = load_table(friction_config)
        self.baselines = {}
        self.context = PhysicsContext(vehicle)

    def apply(self, vehicle):
        return apply_friction(vehicle, self.table, self.baselines, _submit_physics_control)


_route = None


def begin_route():
    """Called before world loading, including on the first route after a failure."""
    global _route
    _route = RoutePhysics(os.environ["B2D_PACR_VEHICLE"], os.environ["B2D_PACR_FRICTION_CONFIG"])


def ego_blueprint():
    return _route.profile["blueprint"]


def observe_ego(vehicle):
    actual = vehicle.type_id
    expected = ego_blueprint()
    _route.context.ego_blueprint = actual
    if actual != expected:
        raise RuntimeError(
            f"Requested {expected!r} for profile {_route.context.profile!r}, but CARLA spawned "
            f"{actual!r}. Check that the server's blueprint library includes {expected!r}."
        )


def prepare_sensor(spec):
    mapped = remap_sensor(spec, _route.profile)
    if mapped["type"] not in PSEUDO_SENSORS and all(axis in mapped for axis in AXES):
        mount = {axis: float(mapped[axis]) for axis in AXES}
        if not all(math.isfinite(value) for value in mount.values()):
            raise ValueError(f"Nonfinite requested mount for sensor {mapped['id']!r}")
        _route.context.requested_sensor_mounts[mapped["id"]] = mount
    return mapped


def observe_sensor_mounts(world_snapshot, ego_id, sensor_ids):
    """Read vehicle-relative positions from the same post-spawn simulation frame."""
    ego = world_snapshot.find(ego_id)
    if ego is None:
        raise RuntimeError(f"Ego {ego_id} missing from snapshot {world_snapshot.frame}")
    inverse = ego.get_transform().get_inverse_matrix()
    for name, actor_id in sensor_ids.items():
        sensor = world_snapshot.find(actor_id)
        if sensor is None:
            raise RuntimeError(f"Sensor {name!r} missing from snapshot {world_snapshot.frame}")
        position = sensor.get_transform().location
        point = (position.x, position.y, position.z, 1.0)
        mount = {axis: sum(a * b for a, b in zip(row, point)) for axis, row in zip(AXES, inverse)}
        if not all(math.isfinite(value) for value in mount.values()):
            raise ValueError(f"Nonfinite observed mount for sensor {name!r} in frame {world_snapshot.frame}")
        _route.context.observed_sensor_mounts[name] = mount


def apply_ego(vehicle):
    record = _route.apply(vehicle)
    _route.context.ego = record
    if not record["ok"]:
        raise RuntimeError(f"Ego friction failed on {vehicle.type_id}: {record['error']}")


def apply_traffic(vehicle):
    record = _route.apply(vehicle)
    _route.context.record_traffic(record)
    if not record["ok"]:
        warnings.warn(f"Friction on {vehicle.type_id}: {record['error']}", stacklevel=2)


def snapshot():
    return _route.context.snapshot()
