"""CARLA ego blueprints and vehicle-relative sensor mounting positions."""
import warnings
from pathlib import Path

import yaml


VEHICLES = Path(__file__).resolve().parents[1] / "configs" / "vehicles.yaml"
AXES = ("x", "y", "z")
PSEUDO_SENSORS = {"sensor.opendrive_map", "sensor.speedometer"}


def load_profile(name):
    with VEHICLES.open(encoding="utf-8") as stream:
        profiles = yaml.safe_load(stream)
    if name not in profiles:
        raise ValueError(f"Unknown vehicle {name!r}. Choose from {', '.join(profiles)}.")
    return profiles[name]


def remap_sensor(spec, profile):
    """Replace the translation only. Agents can reuse their original specs."""
    mounts = profile["sensors"]
    if not mounts or spec["type"] in PSEUDO_SENSORS or not all(axis in spec for axis in AXES):
        return spec
    sensor_id = spec["id"]
    if sensor_id not in mounts:
        warnings.warn(f"Keeping agent mount for sensor {sensor_id!r} on {profile['blueprint']}.",
                      stacklevel=2)
        return spec
    return dict(spec, **dict(zip(AXES, mounts[sensor_id])))
