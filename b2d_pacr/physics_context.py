"""Per-route observations persisted on the official route record."""
from copy import deepcopy


class PhysicsContext:
    def __init__(self, profile):
        self.profile = profile
        self.ego_blueprint = None
        self.requested_sensor_mounts = {}
        self.observed_sensor_mounts = {}
        self.ego = None
        self.traffic = dict(n_ok=0, n_failed=0, sample=None, last_failure=None)

    def record_traffic(self, record):
        if record["ok"]:
            self.traffic["n_ok"] += 1
            if self.traffic["sample"] is None:
                self.traffic["sample"] = record
        else:
            self.traffic["n_failed"] += 1
            self.traffic["last_failure"] = record

    def snapshot(self):
        return deepcopy({
            "ego_profile": self.profile, "ego_blueprint": self.ego_blueprint,
            "requested_sensor_mounts": self.requested_sensor_mounts,
            "observed_sensor_mounts": self.observed_sensor_mounts,
            "rain_friction": {"ego": self.ego, "traffic": self.traffic},
        })
