# Third-party code

## Bench2Drive

The source snapshot in `Bench2Drive/` comes from [Bench2Drive 0.0.4, commit 7ec25d1](https://github.com/Thinklab-SJTU/Bench2Drive/tree/7ec25d1c9f7522d923ce5f3420986cef1cb2d956). The original README specifies CC BY-NC-ND 4.0 unless indicated otherwise. The original files retain their notices, including the [Bench2Drive license](Bench2Drive/LICENSE), [CARLA Leaderboard MIT license](Bench2Drive/leaderboard/LICENSE) and [ScenarioRunner MIT license](Bench2Drive/scenario_runner/LICENSE).

| Modified component | Purpose |
|---|---|
| `leaderboard/leaderboard/scenarios/route_scenario.py` | Select the ego blueprint and check the spawned actor. |
| `leaderboard/leaderboard/autoagents/agent_wrapper.py` | Apply ego friction, mount sensors and capture their positions. |
| `scenario_runner/srunner/scenarios/background_activity.py` | Apply friction to newly spawned background vehicles. |
| `leaderboard/leaderboard/utils/statistics_manager.py` | Reset physics observations per route and include them in the result. |
| `leaderboard/leaderboard/leaderboard_evaluator.py` | Support owned CARLA process cleanup, bounded managed startup and per-route agent configuration. |
| `leaderboard/leaderboard/utils/checkpoint_tools.py` | Write managed local checkpoints atomically. |

Paths in the table are relative to the embedded snapshot. The official route XML and scoring programs are distributed with their original content.

## DiffAD

The reference agent uses the model, model configuration and checkpoint loader from the [PACR submodule](https://github.com/lensfa-lzd/PACR/tree/06d52ae80dde45ad49c1ca0bda436f17300fdb94). Refer to its [third-party notices](https://github.com/lensfa-lzd/PACR/blob/06d52ae80dde45ad49c1ca0bda436f17300fdb94/THIRD_PARTY_NOTICES.md) for DiffAD and its components. The CARLA adapter implements the evaluated six-camera rig, navigation, JPEG preprocessing and PID conventions for [DiffAD](https://github.com/kudan-filip/DiffAD). CARLA, its maps, the VAE and model weights are obtained separately from their respective publishers. See the README for downloads and terms.
