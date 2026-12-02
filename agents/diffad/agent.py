"""Native Bench2Drive agent for the two published DiffAD FM checkpoints."""
import json
import os
from collections import deque
from pathlib import Path
import sys

import carla
import numpy as np
from leaderboard.autoagents.autonomous_agent import AutonomousAgent, Track

# The evaluator imports this file directly. CARLA owns the "agents" package.
AGENT_DIR = Path(__file__).resolve().parent
if str(AGENT_DIR.parent) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR.parent))
from diffad.pid_controller import PIDController
from diffad.planner import RoutePlanner
from diffad.preprocess import CAMERAS, camera_image, motion_inputs, projection_matrices, sensor_specs


PACR_ROOT = AGENT_DIR.parents[1] / "dependencies" / "PACR"


def get_entry_point():
    return "DiffADAgent"


def _initialize_model(spec):
    model_dir = PACR_ROOT / "models" / "diffad"
    if not (model_dir / "model" / "fm_diffad.py").is_file():
        raise FileNotFoundError("Initialize the PACR source with git submodule update --init -- dependencies/PACR")
    config_path, ckpt_path = map(Path, spec)
    for label, path in (("FM config", config_path), ("DiffAD checkpoint", ckpt_path)):
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")

    for folder in (model_dir, model_dir / "ops" / "bevformer"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    from util.config_util import load_yaml, update_config

    config = load_yaml(config_path)
    if config["Global"]["diffusion_type"] != "fm":
        raise ValueError("DiffAD evaluation requires a flow-matching (fm) config")
    update_config(config)
    vae_path = Path(os.environ.get("DIFFAD_VAE_PATH", config["VAE"]["model_path"]))
    if not (vae_path / "config.json").is_file():
        raise FileNotFoundError(f"Missing VAE at {vae_path}. Set DIFFAD_VAE_PATH to the local sd-vae-ft-mse directory.")

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("DiffAD evaluation requires CUDA in the evaluator process")
    try:
        import MultiScaleDeformableAttention  # noqa: F401
    except (ImportError, OSError) as exc:
        raise ImportError(
            "Cannot load the DiffAD CUDA operator. Build it with python -m pip install "
            "--no-build-isolation ./dependencies/PACR/models/diffad/ops/bevformer"
        ) from exc
    from checkpoint import load_model
    from diffusers import AutoencoderKL
    from model.fm_diffad import FMDiffad

    torch.manual_seed(config["Global"]["global_seed"])
    model = FMDiffad(config, num_inference_steps=4)
    model.build_diffad()
    load_model(model, ckpt_path)
    model.cuda().eval()
    # Standard VAE construction advances the CPU RNG used by ActionProp's
    # randperm each frame. Keep this behavior even when accelerate is installed.
    AutoencoderKL.from_pretrained(str(vae_path), local_files_only=True, low_cpu_mem_usage=False).eval()
    return config, model


class DiffADAgent(AutonomousAgent):
    def setup(self, path_to_conf_file):
        fields = path_to_conf_file.split("+")
        if len(fields) != 3 or not all(fields):
            raise ValueError("DiffAD expects config.yaml+checkpoint.pt followed by the evaluator's +save_name")
        save_name = fields[-1]
        if Path(save_name).name != save_name or save_name in (".", ".."):
            raise ValueError(f"Invalid evaluator route save name: {save_name!r}")
        self.track = Track.SENSORS
        self.metric_frames = {}
        self.metric_file = Path(os.environ.get("SAVE_PATH", "metrics")) / save_name / "metric_info.json"
        self.metric_file.parent.mkdir(parents=True, exist_ok=True)
        self._save_metrics()

        self.config, self.model = _initialize_model(fields[:2])
        import torch
        self.device = next(self.model.parameters()).device
        self.projection = {
            name: torch.from_numpy(matrix).unsqueeze(0).to(self.device)
            for name, matrix in projection_matrices().items()
        }
        latent_config = self.config["VAE"]
        self.noise_shape = (1, 3 * latent_config["latent_channels"], *latent_config["latent_size"][1:])
        self.dt = self.config["Global"]["sample_interval"] * 0.1
        self.route = RoutePlanner(self._global_plan, self._global_plan_world_coord[0][0].location)
        self.controller = PIDController()
        self.steering_history = deque(maxlen=10)
        self.prev_pose = self.prev_sample = self.prev_h = self.prev_c = None

    def sensors(self):
        return sensor_specs()

    def run_step(self, input_data, timestamp):
        import torch
        position = self.route.position(input_data["GPS"][1][:2])
        waypoint, command = self.route.next_waypoint(position)
        history = self.steering_history
        past_steer = history[0] if len(history) == history.maxlen else 0.0
        ego, one_hot, pose, target = motion_inputs(position, waypoint, command, input_data["IMU"][1], past_steer)
        with torch.no_grad():
            images = {
                name.lower(): torch.from_numpy(camera_image(input_data[name][1])).unsqueeze(0).to(self.device)
                for name, *_ in CAMERAS
            }
            poses = None
            if self.prev_pose is not None:
                poses = torch.as_tensor(np.stack([self.prev_pose, pose]), dtype=torch.float32,
                                        device=self.device).unsqueeze(0)
            conditioning = {
                "task_label": torch.ones(1, 4, device=self.device),
                "command": torch.from_numpy(one_hot).unsqueeze(0).to(self.device),
                "ego_status": torch.from_numpy(ego).unsqueeze(0).to(self.device),
            }
            noise = torch.randn(self.noise_shape, device=self.device)
            prior = torch.zeros_like(noise) if self.prev_sample is None else self.prev_sample
            self.prev_sample, plan, self.prev_h, self.prev_c = self.model.sample_single_step(
                images, self.projection, poses, self.prev_h, self.prev_c, prior, noise, conditioning)
            self.prev_pose = pose
            trajectory = plan[0, 0].cpu().numpy()

        steer, throttle, brake = self.controller.control(trajectory, input_data["SPEED"][1]["speed"], target, self.dt)
        control = carla.VehicleControl(steer=steer, throttle=throttle, brake=brake)
        history.append(control.steer)
        self.metric_frames[len(self.metric_frames)] = self.get_metric_info()
        if len(self.metric_frames) % 20 == 0:
            self._save_metrics()
        return control

    def _save_metrics(self):
        temporary = self.metric_file.with_suffix(".tmp")
        with temporary.open("w") as stream:
            json.dump(self.metric_frames, stream, separators=(",", ":"))
        temporary.replace(self.metric_file)

    def destroy(self):
        if hasattr(self, "metric_file"):
            self._save_metrics()
        if hasattr(self, "model"):
            import torch
            self.model = self.prev_sample = self.prev_h = self.prev_c = self.projection = None
            torch.cuda.empty_cache()
