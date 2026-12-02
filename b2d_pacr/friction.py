"""Deterministic precipitation mapping and CARLA wheel-control readback."""
import math
from pathlib import Path

import yaml


def load_table(path):
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    try:
        table = [(float(row["rain"]), float(row["scale"])) for row in config["precipitation_table"]]
    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError(f"{path}: expected a precipitation_table of rain/scale pairs") from exc
    if (not table or any(not math.isfinite(rain) or not math.isfinite(scale) or scale < 0
                         for rain, scale in table)
            or any(right[0] <= left[0] for left, right in zip(table, table[1:]))):
        raise ValueError(f"{path}: supply ascending finite rain values and nonnegative finite scales")
    return table


def friction_scale(precipitation, table):
    """Interpolate between knots, clamping outside the configured rain range."""
    if not math.isfinite(precipitation):
        raise ValueError("CARLA precipitation must be finite")
    if precipitation <= table[0][0]:
        return table[0][1]
    for (a, sa), (b, sb) in zip(table, table[1:]):
        if precipitation <= b:
            return sa + (sb - sa) * ((precipitation - a) / (b - a))
    return table[-1][1]


def apply_friction(vehicle, table, baselines, submit_control):
    """Apply the PACR wheel recipe and verify every tire against a fresh CARLA read."""
    blueprint = vehicle.type_id
    record = dict(blueprint=blueprint, ok=False, precipitation=None, scale=None,
                  baseline=None, target=None, wheel_friction=None)
    try:
        rain = float(vehicle.get_world().get_weather().precipitation)
        scale = friction_scale(rain, table)
        record["precipitation"] = rain
        if not math.isfinite(scale):
            raise ValueError("nonfinite friction scale")
        record["scale"] = scale
        control = vehicle.get_physics_control()
        factory_wheels = control.wheels
        if not factory_wheels:
            raise ValueError("vehicle returned no wheels")
        if blueprint not in baselines:
            factory_friction = float(factory_wheels[0].tire_friction)
            if not math.isfinite(factory_friction):
                raise ValueError("nonfinite baseline tire friction")
            baselines[blueprint] = factory_friction
        baseline = baselines[blueprint]
        target = baseline * scale
        record["baseline"] = baseline
        if not math.isfinite(target):
            raise ValueError("nonfinite target tire friction")
        target = max(.05, target)
        record["target"] = target

        # Reproduce the reference recipe: use fresh CARLA WheelPhysicsControl
        # objects (their other fields take the CARLA defaults). The binding
        # returns wheel copies, so assign the complete list back to the VPC.
        wheels = []
        for factory_wheel in factory_wheels:
            wheel = type(factory_wheel)()
            wheel.tire_friction = target
            if not math.isfinite(wheel.tire_friction):
                raise ValueError("target tire friction exceeds the wheel control's range")
            wheels.append(wheel)
        control.wheels = wheels
        # Wait for the server's command response before reading physics. The
        # vehicle-level setter returns before the server processes its write.
        responses = submit_control(vehicle, control)
        if len(responses) != 1:
            raise RuntimeError(f"Expected one physics command response, received {len(responses)}")
        if responses[0].has_error():
            raise RuntimeError(f"CARLA rejected the physics command: {responses[0].error}")
        observed = [float(w.tire_friction) for w in vehicle.get_physics_control().wheels]
        record["wheel_friction"] = [v if math.isfinite(v) else None for v in observed]
        if len(observed) != len(wheels) or not all(
                math.isclose(value, target, rel_tol=1e-5, abs_tol=1e-5) for value in observed):
            raise ValueError(f"wheel readback {observed} differs from target {target}")
        record["ok"] = True
    except (RuntimeError, ValueError, OverflowError) as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record
