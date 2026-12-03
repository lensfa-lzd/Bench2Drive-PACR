# Bench2Drive-PACR

Evaluate a Bench2Drive driving agent on the official 220 routes with four ego vehicles and precipitation-dependent tire friction. The bundled DiffAD agent runs either the DiffAD or DiffAD + PACR checkpoint using the same four-step flow-matching configuration and PID controller.

[Paper (arXiv:2612.03194)](https://arxiv.org/abs/2612.03194) · [Project page](https://lensfa-lzd.github.io/PACR/) · [PACR training code](https://github.com/lensfa-lzd/PACR) · [Model weights](https://huggingface.co/lensfa/PACR/tree/f93e114e40f3a6581cfb979064fb8a7ed0c3fc1d/DiffAD) · [Evaluate DiffAD](#evaluate-diffad) · [Use your own agent](#evaluate-your-own-bench2drive-agent)

## What Bench2Drive-PACR adds

| Area | Official Bench2Drive 0.0.4 | Bench2Drive-PACR extension |
|---|---|---|
| Routes and agents | 220 routes with scenarios and weather, `AutonomousAgent` interface, evaluator and sensor installation | Select the ego blueprint and mount the standard six RGB cameras, GNSS and IMU for that body. [Profiles](configs/vehicles.yaml) · [Vehicle spawn](Bench2Drive/leaderboard/leaderboard/scenarios/route_scenario.py) · [Sensor mounts](Bench2Drive/leaderboard/leaderboard/autoagents/agent_wrapper.py) |
| Physics | CARLA world weather, vehicle physics, background traffic | Scale wheel friction when the ego and newly created background vehicles enter the route. Record the applied values and failures per route. [Weather table](configs/weather_friction.yaml) · [Background traffic](Bench2Drive/scenario_runner/srunner/scenarios/background_activity.py) · [Route statistics](Bench2Drive/leaderboard/leaderboard/utils/statistics_manager.py) |
| Evaluation | Native agent loading, route records and official scoring programs | DiffAD agent, single-machine GPU queue, per-route recovery and export of matching official inputs. [Agent](agents/diffad/agent.py) · [CLI](tools/evaluate.py) |

Use `micro` (Microlino), `passenger` (Lincoln MKZ), `performance` (Mercedes Coupe) or `van` (Mercedes Sprinter). The default precipitation table maps CARLA values 0, 30, 60 and 100 to friction multipliers 1.00, 0.75, 0.55 and 0.35; intermediate values use linear interpolation. The recipe sets each wheel's tire friction using the blueprint baseline and CARLA wheel-control defaults. The simulator mounts follow the vehicle profile. The reference DiffAD model retains its evaluated camera calibration.

## Repository layout

```text
Bench2Drive/                   Official Bench2Drive source and routes, with integration points above
  leaderboard/data/bench2drive220.xml
  leaderboard/                 Evaluator, sensors and route statistics
  scenario_runner/             Scenario and traffic execution
  tools/                       Official scoring scripts
b2d_pacr/
  vehicles.py, friction.py     Vehicle selection, sensor placement and wheel physics
  runtime.py, physics_context.py
                               Apply and record the route configuration
  runner.py, queue.py          Owned CARLA processes, multi-GPU scheduling and recovery
  results.py                   Select route outcomes and export official scoring inputs
configs/                       Vehicle profiles and precipitation table
agents/diffad/                 Native agent, image processing, navigation, PID and model dependencies
dependencies/PACR/             Pinned model source, CUDA operator, checkpoint loader and FM config
tools/evaluate.py              Run, inspect, retry and merge evaluations
requirements.txt               Python dependencies for evaluation
tests/                         Fast behavior tests and opt-in CARLA acceptance
THIRD_PARTY_NOTICES.md         Component origins, changes and licenses
```

## Install and prepare assets

Use Linux x86-64 and Python 3.8.20. Install the CARLA **0.9.15** Linux server and **Additional Maps** into the same installation. Set `CARLA_ROOT` to the directory containing `CarlaUE4.sh`. The server needs a working NVIDIA Vulkan renderer for RGB cameras. The official ability scorer also uses the town OpenDRIVE files and the CARLA PythonAPI navigation module. [Official simulator and map installation](https://github.com/Thinklab-SJTU/Bench2Drive/tree/7ec25d1c9f7522d923ce5f3420986cef1cb2d956#setup)

```bash
git clone https://github.com/lensfa-lzd/Bench2Drive-PACR.git
cd Bench2Drive-PACR
conda create -n b2d-pacr python=3.8.20 -y
conda activate b2d-pacr
python -m pip install pip==24.3.1 setuptools==75.3.0 wheel==0.45.1
python -m pip install -r requirements.txt
export CARLA_ROOT=/path/to/CARLA_0.9.15
export PYTHONPATH="$CARLA_ROOT/PythonAPI/carla${PYTHONPATH:+:$PYTHONPATH}"
python tools/evaluate.py run --help
```

**DiffAD setup.** Initialize the model submodule (or clone with `--recurse-submodules`). Install a CUDA 11.8 toolkit with `nvcc`, GCC/G++ 11 and a compatible driver. The reference GPU is an RTX 3090 with 24 GiB. Build the operator with the target GPU visible. Set `CUDA_HOME` if the toolkit is outside the standard location.

```bash
git submodule update --init -- dependencies/PACR
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r agents/diffad/requirements.txt
python -m pip install --no-build-isolation ./dependencies/PACR/models/diffad/ops/bevformer
python -m pip check
```

Download the VAE's `config.json` and `diffusion_pytorch_model.safetensors` into `ckpts/sd-vae-ft-mse/`, or set `DIFFAD_VAE_PATH` to their directory. Save the checkpoints in `ckpts/`. Both use the [same FM configuration](https://github.com/lensfa-lzd/PACR/blob/06d52ae80dde45ad49c1ca0bda436f17300fdb94/configs/diffad/carla_fm.yaml). [VAE download](https://huggingface.co/stabilityai/sd-vae-ft-mse)

| Checkpoint | Configuration | Download | SHA-256 |
|---|---|---|---|
| DiffAD | `carla_fm.yaml` | [diffad-fm.pt](https://huggingface.co/lensfa/PACR/resolve/f93e114e40f3a6581cfb979064fb8a7ed0c3fc1d/DiffAD/diffad-fm.pt) | `c81a62b373a490e996b84aa80532c0828bc6c9c421a3f15ae9ba718d54f6fc3d` |
| DiffAD + PACR | `carla_fm.yaml` | [diffad-fm-pacr.pt](https://huggingface.co/lensfa/PACR/resolve/f93e114e40f3a6581cfb979064fb8a7ed0c3fc1d/DiffAD/diffad-fm-pacr.pt) | `e8c6253ffdb3b3079f13599dc90778211662fb03deddb49d76cc4a7adfb655af` |

## Evaluate DiffAD

From the repository root, run one Passenger route in Town12. Route 1711 has precipitation 50. After the run, inspect the evaluator's `result.json` in the attempt directory. Each route record includes the blueprint, sensor mounts and observed wheel friction in `physics_context`.

```bash
CONFIG=dependencies/PACR/configs/diffad/carla_fm.yaml
python tools/evaluate.py run --route-id 1711 --vehicle passenger --gpus 0 \
  --agent agents/diffad/agent.py --agent-config "$CONFIG+ckpts/diffad-fm.pt" \
  --output runs/diffad-passenger-1711
```

To run DiffAD + PACR on the same route, substitute `ckpts/diffad-fm-pacr.pt` and a fresh output directory.

## Evaluate your own Bench2Drive agent

Use your native Python agent and its configuration string. Only the DiffAD reference agent requires the PACR submodule, VAE and DiffAD weights.

```bash
python tools/evaluate.py run --route-id 1711 --vehicle van --gpus 0 \
  --agent "$AGENT_FILE" --agent-config "$AGENT_CONFIG" --output runs/custom-van-1711
```

The evaluator calls `get_entry_point()` and appends the route save name to the configuration using the B2D convention. Physical sensor positions are remapped by ID. Unlisted IDs retain the poses declared by your agent. To support official efficiency and smoothness scoring, save the frame-wise values from `get_metric_info()` to `$SAVE_PATH/<save_name>/metric_info.json`. The exporter also recognizes the native route-file-stem prefix.

## Run a local evaluation queue

Omit `--route-id` to run all official routes. Use one output directory per agent, checkpoint, vehicle and weather configuration. Select a different route XML with `--routes` or a friction table with `--friction-config`. `--gpus` takes physical GPU indices. The default is one worker per selected GPU; `--workers` and `--routes-per-task` control concurrency and package size.

```bash
CONFIG=dependencies/PACR/configs/diffad/carla_fm.yaml
RUN=runs/pacr-passenger-220
python tools/evaluate.py run --vehicle passenger --gpus 0,1 \
  --agent agents/diffad/agent.py --agent-config "$CONFIG+ckpts/diffad-fm-pacr.pt" \
  --output "$RUN"
python tools/evaluate.py status --output "$RUN"
python tools/evaluate.py retry --output "$RUN"
python tools/evaluate.py merge --output "$RUN"
```

After an interruption, repeat the original `run` command. A route that exhausts its retries goes into `pending.json` with its attempts and last log; the remaining routes in the package continue. Use `retry` for those pending routes. An evaluator-reported driving failure with a valid terminal record keeps its recorded score. When the requested ego friction cannot be verified, the attempt retains the CARLA diagnostic and the route is retried. Use `--fingerprint-file` for auxiliary assets that determine a custom agent's behavior. A changed experiment needs its own output directory.

## Results and official scoring

| Output | Contents |
|---|---|
| `attempts/<attempt>/` | Route subset, evaluator log, unmodified attempt results and saved agent metrics |
| `pending.json` | Routes that exhausted their retry budget |
| `official/coverage.json` | Obtained and missing route IDs or counts, complete official-220 coverage, and missing frame metrics |
| `official/records/` | One selected official input per terminal route |
| `official/metrics/<save_name>/metric_info.json` | Frame metrics paired with the selected attempt |

Run `merge` to prepare these inputs. For full benchmark scores, verify `official_220_complete` in the coverage file and check for missing metric files. The official DS/SR script uses 220 as the denominator. Score each vehicle and checkpoint separately.

```bash
RESULT=runs/pacr-passenger-220/official
python Bench2Drive/tools/merge_route_json.py -f "$RESULT/records"
cp "$RESULT/records/merged.json" "$RESULT/merged.json"
python Bench2Drive/tools/ability_benchmark.py \
  -f Bench2Drive/leaderboard/data/bench2drive220.xml -r "$RESULT/merged.json"
python Bench2Drive/tools/efficiency_smoothness_benchmark.py \
  -f "$RESULT/merged.json" -m "$RESULT/metrics"
```

The merged JSON contains Driving Score and Success Rate. The ability script writes a sibling `_ability.json`; the final script prints Driving Efficiency and Driving Smoothness. PVR, CSR and PTR computation is planned for a later release.

## Verification and licenses

```bash
python -m pip install pytest==8.3.5
python -m pytest -q tests/test_physics.py tests/test_queue.py
# With the DiffAD environment, GPU, assets and maps prepared
python -m pytest -q tests/test_diffad_agent.py
B2D_RUN_CLOSED_LOOP=1 python -m pytest -q tests/test_closed_loop.py
```

Release verification covered both checkpoints and all four vehicles on wet routes 1711 (Town12) and 28048 (Town02). Checks include the spawned blueprints, eight measured sensor mounts, tire-friction readback on ego and background vehicles, and frame metrics. The opt-in tests use route 1711 by default. `B2D_TEST_GPU` selects a GPU; `B2D_TEST_ROUTE_ID` selects a representative official route. Set `DIFFAD_BASE_CHECKPOINT` and `DIFFAD_PACR_CHECKPOINT` if using alternative local weight paths. CARLA closed-loop scores may vary between runs.

Original Bench2Drive-PACR code is licensed under Apache-2.0. The embedded sources, DiffAD and external assets retain their respective terms. [License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)

## Citation

```bibtex
@misc{liang2026pacr,
  title         = {{PACR}: Physics-Aware Constraint Regularization for Bridging
                   the Planning-to-Execution Gap in End-to-End Autonomous Driving},
  author        = {Liang, Zhuding and Yan, Tianyi and Gui, Xingtai and Wang, Jikai
                   and Gong, Jiahao and Tan, Feiyang and Xu, Cheng-zhong and Shen, Jianbing},
  year          = {2026},
  eprint        = {2612.03194},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.03194}
}
```
