<p align="center">
    <img src="https://raw.githubusercontent.com/Farama-Foundation/Miniworld/master/miniworld-text.png" width="500px"/>
</p>

**See the instructions after the Installation for the [3D Dynamic Blockworld dataset generation instructions](#3d-dynamic-blockworld-usage), used in the paper [Flow Equivariant World Models](https://flowequivariantworldmodels.github.io). The frozen code for that paper is available [at this branch](https://github.com/hlillemark/Miniworld/tree/flowm_release). This repository is based off Miniworld, see the link [here](https://github.com/Farama-Foundation/Miniworld) for more information on the original repo.**

Contents:
- [Introduction](#introduction)
- [Installation](#installation)
- [3D Dynamic Blockworld Generation](#3d-dynamic-blockworld-usage)
- [Original Miniworld Usage](#original-miniworld-usage)
- [Other Miniworld Environments](https://miniworld.farama.org/content/env_list/)
- [Miniworld Design and Customization](https://miniworld.farama.org/content/design/)
- [Troubleshooting](https://miniworld.farama.org/content/troubleshooting/)

<!-- ## Introduction

MiniWorld is a minimalistic 3D interior environment simulator for reinforcement
learning &amp; robotics research. It can be used to simulate environments with
rooms, doors, hallways and various objects (eg: office and home environments, mazes).
MiniWorld can be seen as a simpler alternative to VizDoom or DMLab. It is written
100% in Python and designed to be easily modified or extended by students.

<p align="center">
    <img src="images/maze_top_view.jpg" width=260 alt="Figure of Maze environment from top view">
    <img src="images/sidewalk_0.jpg" width=260 alt="Figure of Sidewalk environment">
    <img src="images/collecthealth_0.jpg" width=260 alt="Figure of Collect Health environment">
</p> -->

## Introduction

3D Dynamic Blockworld uses Miniworld as the simulator for partially observed dynamic
environment simulation. Some examples of the dataset, agent view on the left and top down map view on the right:
<p align="center">
  <img src="images/blockworld_vis_1.png" width="260" alt="Blockworld Vis 1" style="margin-right: 24px;">
  <img src="images/blockworld_vis_2.png" width="260" alt="Blockworld Vis 2">
</p>

## Installation

Install from source:

```console
git clone https://github.com/hlillemark/Miniworld.git
cd Miniworld
conda create -n miniworld python=3.10 -y
conda activate miniworld
python3 -m pip install -e ".[dataset]"
```

If you run into any problems, please take a look at the [troubleshooting guide](docs/content/troubleshooting.md).

## 3D Dynamic Blockworld Quick Usage:

This section describes the dataset generation for the 3D Dynamic Blockworld dataset used in the [Flow Equivariant World Models paper](https://flowequivariantworldmodels.github.io). Static, Dynamic, Textures, and different agent options can be configured. Example commands are available below: 

Command to generate one sample from the textured training set used in the FloWM paper: 
```console 
python -m scripts.generate_videos \
  --env-name MiniWorld-MovingBlockWorld-v0 \
  --turn-step-deg 90 --forward-step 1.0 --heading-zero \
  --grid-mode --grid-vel-min -1 --grid-vel-max 1 --no-time-limit \
  --render-width 256 --render-height 256 --obs-width 256 --obs-height 256 \
  --steps 500 --output-2d-map --room-size 16 \
  --block-size-xy 0.7 --block-height 1.5 \
  --agent-box-allow-overlap --box-allow-overlap --grid-cardinal-only \
  --policy biased_walk_v2 --forward-prob 0.90 --cam-fov-y 60 \
  --num-blocks-min 6 --num-blocks-max 10 --ensure-base-palette \
  --out-prefix ./out/tex --debug-join \
  --randomize-wall-tex --randomize-floor-tex --randomize-box-tex --box-and-ball
```

To run parallel dataset generation, set the settings from this command. This will generate the textured validation set used in the FloWM paper:
```console 
python -m scripts.generate_videos_batch \
  --env-name MiniWorld-MovingBlockWorld-v0 \
  --dataset-root /data/hansen/projects/wm-memory/data/blockworld/tex_validation \
  --num-videos 1000 --block-size 64 --num-processes 48 \
  -- \
  --turn-step-deg 90 --forward-step 1.0 --heading-zero \
  --grid-mode --grid-vel-min -1 --grid-vel-max 1 --no-time-limit \
  --render-width 128 --render-height 128 --obs-width 128 --obs-height 128 \
  --steps 500 --output-2d-map --room-size 16 \
  --block-size-xy 0.7 --block-height 1.5 \
  --agent-box-allow-overlap --box-allow-overlap --grid-cardinal-only \
  --policy biased_walk_v2 --forward-prob 0.90 --cam-fov-y 60 \
  --num-blocks-min 6 --num-blocks-max 10 --ensure-base-palette \
  --randomize-wall-tex --randomize-floor-tex --randomize-box-tex --box-and-ball
```

python -m scripts.generate_videos_batch \
  --env-name MiniWorld-MovingBlockWorld-v0 \
  --dataset-root /Users/hansen/Desktop/ucsd/Miniworld/out/tex_validation \
  --num-videos 64 --block-size 4 --num-processes 16 \
  -- \
  --turn-step-deg 90 --forward-step 1.0 --heading-zero \
  --grid-mode --grid-vel-min -1 --grid-vel-max 1 --no-time-limit \
  --render-width 256 --render-height 256 --obs-width 256 --obs-height 256 \
  --steps 500 --output-2d-map --room-size 16 \
  --block-size-xy 0.7 --block-height 1.5 \
  --agent-box-allow-overlap --box-allow-overlap --grid-cardinal-only \
  --policy biased_walk_v2 --forward-prob 0.90 --cam-fov-y 60 \
  --num-blocks-min 6 --num-blocks-max 10 --ensure-base-palette \
  --randomize-wall-tex --randomize-floor-tex --randomize-box-tex --box-and-ball --debug-join

## 3D Dynamic Blockworld Details:
At each timestep, the agent makes an action and the blocks update according to the velocity they were initialized with. The agent is controlled by the policy and various parameters related to setting options for that policy. 

#### Action convention
For the environment used, the following discrete actions are used and stored in the metadata `<out_prefix>_actions.pt` file. They are stored under `actions` after loading the `.pt` file. The position and viewing direction are also stored in the `_actions.pt` file. 
- turn_left: 0
- turn_right: 1
- move_forward: 2
- move_back: 3 (used by `blockmover`)
- do_nothing: 4 (added, not in the original miniworld env)
- pick_up: 5 (used by `blockmover`)
- drop: 6 (used by `blockmover`)

#### Pickup/carry/drop samples

To generate three small single-agent samples, with two completed box transfers per sample:

```console
MINIWORLD_HEADLESS=1 .venv/bin/python -m scripts.generate_blockmover_samples
```

Run long jobs in a detached process and retain their log. Outputs are saved under
`out/blockmover_samples/seed_<seed>/`: `sample.mp4` (agent, top, and fixed-camera
views), `preview.gif`, before/pickup/carry/drop PNGs, frame contact sheets,
`trajectory.json`, and `report.json`. Use `--output` to choose a new directory
when rerunning; existing sample directories are not overwritten.

These previews use four static boxes, a 12-unit room, 0.5-unit steps, 90-degree
turns, and no grid snapping. Both overlap flags are disabled. Box height is 0.7
rather than the dataset's 1.5 so the existing carry offset visibly lifts the
box base to 0.5. Existing datasets and their generation presets are unchanged.

`blockmover` uses environment coordinates and bounded BFS, not a learned visual
policy. It approaches a reachable box, validates pickup, then chooses among
reachable drop positions. Completed transfers require at least 2 units of both
agent translation and box displacement. It checks actual movement results and
replans after failures. The intended configuration is fixed-step motion with
static boxes, 90-degree turns, and grid mode disabled. The environment uses
discrete pickup/drop and endpoint checks for carried-box turns; it does not
simulate a grasping arm or continuous rigid-body physics. Coordinated
multi-agent pickup is not validated by these samples.

#### Success-filtered four-agent pickup dataset

```console
mkdir -p out/pickplace_5k_500
nohup .venv/bin/python -u -m scripts.generate_pickplace_dataset \
  --output out/pickplace_5k_500 --train 1000 --validation 100 --workers 64 \
  > out/pickplace_5k_500/generation.log 2>&1 < /dev/null &
```

This is a data-generation job, not a training run. The launcher configures
headless CPU rendering and limits native thread pools. It preserves the old
`<split>/<block>/<item>/multi_*` format: four 64×64 agent videos, four 512×512
CCTV videos, 120 frames at 15 FPS, `multi_map_2d.png`, and `multi_actions.pt`.
The room remains size 16 with 6–10 boxes/balls, 12 background objects, and
randomized textures. All four agents use the pickup policy. Boxes have height
0.7; agent steps are 0.5 and turns are 90 degrees. Both overlap flags are off.

An episode is accepted only after at least two full box transfers occur within
saved frames 0–119. Each transfer must move the agent and the box by at least
2 units and end with the box on the floor. Action 119 still has a recorded
terminal state, but a drop visible only in state 120 does not qualify. Pending
transfers at the end are recorded separately; not every agent must complete a
transfer. Unheld objects must stay still, ownership must be unique, and agent
and object cylinders must stay inside the room. These checks do not assert
continuous swept collision detection for pickup or rotation.

Each accepted episode also contains `scene.json`, `multi_object_states.pt`
(full 121-state trajectories and ownership), `report.json`, and before/pickup/
carry/drop reference PNGs. All eight videos are fully decoded for frame-count,
shape, and FPS checks. Four reference frames per stream are compared against
the encoded video. Failed trajectories are resampled with a recorded seed;
unexpected worker errors stop new scheduling rather than silently reducing
split counts.

The launcher writes `progress.json` during generation. Only after all requested
episodes pass does it write `metadata/train.pt`, `metadata/validation.pt`, and
`dataset_summary.json`. Train and validation use disjoint seed ranges. Source
and asset hashes are stored in `manifest.json`, and Python sources are copied
to `provenance/`. Do not edit generator/environment code during a run. Rerun
the same command to resume compatible completed episodes; change the output
root for a different generator version. Other datasets are not modified.

To append 4,000 training and 400 validation episodes to a completed 1,000/100
run, specify the **new totals**, not the increments:

```console
nohup .venv/bin/python -u -m scripts.generate_pickplace_dataset \
  --output out/pickplace_5k_500 --extend --train 5000 --validation 500 --workers 64 \
  > out/pickplace_5k_500/generation_extend_5k_500.log 2>&1 < /dev/null &
```

`--extend` checks that episode-generation code, assets, settings, and seed rules
are unchanged. It archives the previous manifest, summary, indexes, and
coordinator provenance under `history/`, then generates only missing episode
IDs. Existing episodes are not rewritten. The old indexes remain usable while
new episodes are generated; finalization replaces them with indexes for all
5,000/500 episodes. A subsequent rerun with the same totals resumes unfinished
work. The directory was renamed from `pickplace_1k_100` to `pickplace_5k_500`
on 2026-11-04. `out/pickplace_1k_100` is kept as a symlink so external paths still work.

**Training compatibility:** filenames and tensor shapes match the previous
raw dataset, but action IDs 3, 5, and 6 are now used. Existing loaders that
restrict actions to walking must be updated before training. Background
reconstruction must use the saved scene settings and object motion rather
than old hard-coded static-scene seed rules. This command does not modify or
start any training pipeline.

#### Important configuration tags
Some notable configuration tags for dataset generation are listed below:
- steps: number of environment steps to record
- policy: name of the policy to use
- randomize-wall-tex, randomize-floor-tex, randomize-box-tex: whether or not to use randomized textures for dataset generation
- box-and-ball: whether to spawn both boxes and balls instead of just boxes. 


#### Important parallel generation tags
Some notable configuration options for parallel dataset generation:
- num-videos: number of videos to generate
- block-size: items per block directory
- num-processes: number of parallel processes to spawn

## Original Miniworld Usage

There is a simple UI application which allows you to control the simulation or real robot manually.
The `manual_control.py` application will launch the Gym environment, display camera images and send actions
(keyboard commands) back to the simulator or robot. The `--env-name` argument specifies which environment to load.
See the list of [available environments](docs/environments.md) for more information.

```
./manual_control.py --env-name MiniWorld-Hallway-v0

# Display an overhead view of the environment
./manual_control.py --env-name MiniWorld-Hallway-v0 --top_view
```

### Multi-agent camera rollouts

`MovingBlockWorld` can run up to four agents in the same simulation. Each agent
has an independent action, pose, and first-person camera. The video generator
saves an individual stream for every agent and a synchronized grid view:

```bash
python -m scripts.generate_videos \
  --env-name MiniWorld-MovingBlockWorld-v0 \
  --num-agents 4 --steps 300 --out-prefix ./out/multi
```

For multi-agent runs, `--out-prefix` is treated as a directory. The command
above creates `./out/multi/multi_agent_0_rgb.mp4` through
`multi_agent_3_rgb.mp4` and `multi_agents_grid.mp4`. Use `--num-agents 3` for a
three-camera layout.

For interactive control, run `./scripts/manual_control.py --env-name
MiniWorld-MovingBlockWorld-v0 --num-agents 4`; use number keys `1`–`4` to
choose which agent the arrow keys control.

For the static-scene WAN 2.2 experiment, run
`./scripts/multi-agent-static-with-cctv-dataset.sh`. It retains randomized
scene layouts and textures but passes `--blocks-static`, so only agents move.
The `agent_robot` mesh used by this recipe has a protruding conical eye, making
its facing direction visible from side and corner-camera views.

There is also a script to run automated tests (`run_tests.py`) and a script to gather performance metrics (`benchmark.py`).

### Offscreen Rendering (Clusters and Colab)

When running MiniWorld on a cluster or in a Colab environment, you need to render to an offscreen display. You can
run `gym-miniworld` offscreen by setting the environment variable `PYOPENGL_PLATFORM` to `egl` before running MiniWorld, e.g.

```
PYOPENGL_PLATFORM=egl python3 your_script.py
```

Alternatively, if this doesn't work, you can also try running MiniWorld with `xvfb`, e.g.

```
xvfb-run -a -s "-screen 0 1024x768x24 -ac +extension GLX +render -noreset" python3 your_script.py
```

# Citation

To cite this project please use:

```bibtex
@misc{lillemark2026flowequivariantworldmodels,
    title={Flow Equivariant World Models: Memory for Partially Observed Dynamic Environments}, 
    author={Hansen Jin Lillemark and Benhao Huang and Fangneng Zhan and Yilun Du and Thomas Anderson Keller},
    year={2026},
    eprint={2601.01075},
    archivePrefix={arXiv},
    primaryClass={cs.LG},
    url={https://arxiv.org/abs/2601.01075}, 
  }
```
