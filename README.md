# Reproducing "Playing Atari with Deep Reinforcement Learning" (Mnih et al., 2013)

UZH Reinforcement Learning, Fall 2026, reproducibility project P01.
Paper: https://arxiv.org/abs/1312.5602

A PyTorch reimplementation of the **2013 NIPS workshop DQN**, not the 2015 Nature
DQN that most repositories implement. The difference matters: the 2013 agent has
**no target network**, a smaller network, and squared-error loss.

## Claims we test

1. **Breakout score** (paper Table 1): DQN 168, above random (1.2) and the human expert (31).
2. **Space Invaders score** (paper Table 1): DQN 581, above random (179), with the same
   architecture and hyperparameters as Breakout.
3. **Experience replay matters.** The paper argues for it but does not test it; we compare
   the full 1M replay memory with a 36-transition buffer.

Also checked: the smoothly rising held-out Q curve (paper Fig. 2). Beyond the paper: an
ablation from the 2015 Nature agent to find why Space Invaders fails (see NATURE2015.md).

## Results

All numbers come from `results/summary_runs.csv`. "Final" is the mean of the last 10
evaluations, "best" the best single evaluation (epsilon 0.05, 10k steps each).

| Claim | Paper | Ours | Verdict |
|---|---|---|---|
| Breakout score | 168 | final 88.4 ± 11.9 (3 seeds, 2.5M steps); 117.7 in a longer run (8.15M steps) | partially supported: far above baselines and human, below 168 |
| Space Invaders score | 581 | random level with deep_q_rl's RMSProp (final ~190); with DeepMind's RMSProp final 288.1 ± 12.7, best 484.7 ± 7.2 (3 seeds, 5M steps) | partially supported |
| Experience replay | argued, not tested | Breakout 88.4 -> 3.7 ± 0.3 (3 seeds); Space Invaders 288.1 -> 223.7 ± 51.8 (2 seeds) without replay | supported |
| Smooth Q curve | rises 0 -> ~3.5 | flat at ~0.4 in the 2013 setup; rises only with the 2015 update rule | not supported |

Everything needed to check these numbers is in the repo:

```
results/
  runs/<run>/          eval.csv, train_episodes.csv, config.yaml, run_info.json of every reported run
  summary_runs.csv     one row per run (final, best, training average, Q, hours, git commit)
  figures/             report figures
```

```bash
python scripts/summarize_runs.py        # rebuilds results/summary_runs.csv from results/runs/
python scripts/make_report_figures.py   # rebuilds results/figures/
python scripts/baselines.py             # random and "always fire" baselines under our eval protocol
```

Model checkpoints (`model_latest.pt`) are not in the repo; they are on the group's SWITCHdrive (`dqn-results/runs/`).

## Watching a trained agent

`scripts/play.py` shows a trained network playing, for demos. It does not
produce any of the reported numbers. It loads a run directory with
`config.yaml` and `model_latest.pt` (copy them from SWITCHdrive into
`runs/<name>/`) and plays with the same wrapper, preprocessing and
evaluation epsilon (0.05) as training. The window shows the game at normal
speed, the agent's 84x84 input and the Q-value of each action.

```bash
pip install pygame                                   # only needed for the window
python scripts/play.py runs/breakout_steps_seed1     # longer Breakout run (final 117.7)
python scripts/play.py runs/si_nature2015_seed1      # full 2015 agent on Space Invaders
python scripts/play.py runs/si_2013_dmrmsprop_seed2  # 2013 agent with DeepMind RMSProp
# without a window, e.g. on RenkuLab: write a video instead
python scripts/play.py runs/breakout_steps_seed1 --no-window --video breakout.mp4 --episodes 3
```

Keys: SPACE pause, UP/DOWN speed, A agent's view on/off, R restart, ESC quit.
`model_latest.pt` holds the weights after the last evaluation, not the best one.

## Repository layout

```
configs/
  base_nips2013.yaml        all hyperparameters, each tagged [paper] / [deep_q_rl] / [ours]
  breakout.yaml             game configs (inherit from the base)
  base_nature2015.yaml      2015 Nature agent (branch 2015-nature), see NATURE2015.md
  space_invaders_nature2015.yaml, breakout_nature2015.yaml
  space_invaders.yaml       frame_skip 3, as in the paper
  smoke_test.yaml           few-minute end-to-end check
  pilot_catch.yaml          pilot 1: 2013 agent on Catch, CPU, ~15 min (see TEST.md)
  pilot_pong.yaml           pilot 2: 2013 agent on Pong, shortened, GPU (see TEST.md)
dqn/
  env.py      ALE wrapper: frame skip, gray-scale, 110x84 resize, 84x84 crop
  catch.py    Catch, a tiny 84x84 pixel game for the pilot (same interface as env.py)
  model.py    2013 network
  optim.py    DeepMind's centered RMSProp (2015)
  replay.py   memory-efficient replay buffer (frames stored once, stacks built on sampling)
  train.py    training loop, evaluation, held-out Q tracking, logging
  config.py   YAML inheritance and --set overrides
scripts/
  run_experiments.sh   runs the reproduction block (both games, several seeds)
  plot_results.py      paper-style figures + results table vs Table 1
  check_pilot.py       PASS/FAIL check for pilot runs
  summarize_runs.py    results/summary_runs.csv from results/runs/
  make_report_figures.py  report figures in results/figures/
  baselines.py         random and "always fire" baselines
  play.py              watch a trained agent play (demo only, see above)
results/               logs of all reported runs, summary table, figures (see Results)
tests/test_basics.py   checks for config, network, preprocessing, replay boundaries
DEVIATIONS.md          every difference from the paper. Keep it up to date.
TEST.md                what the tests and pilots run and check, and their results
NATURE2015.md          2015 agent: components, sources, deviations, ablation plan
```

## Setup

### On RenkuLab

One-time setup (done once for the group):

1. In the RenkuLab project, add this GitHub repository as a **code repository**.
2. Add a **session launcher**, choose **Create from code**, select this repository,
   environment type **Python**, user interface **VSCodium** or **JupyterLab**.
   RenkuLab builds the image from `environment.yml`. Code-based environments
   require a **public** repository; a private one needs RenkuLab's GitHub Actions route.
3. Pick a resource class with a GPU and at least 10 GB RAM once the course staff has
   assigned project compute.
4. After changing `environment.yml`, open the launcher and press **Rebuild**.

In a session terminal (the repo is cloned into the session):

```bash
python -m pytest -q                                              # ~5 s
python -m dqn.train --config configs/smoke_test.yaml --seed 1    # a few minutes
```

### Locally

```bash
conda env create -f environment.yml && conda activate dqn2013
# or, with plain pip (Python 3.10+):
pip install torch "gymnasium[atari]==1.4.0" ale-py==0.12.1 opencv-python-headless numpy pandas matplotlib pyyaml pytest
```

The Atari ROMs ship with `ale-py`, nothing else to download.

If the GPU driver is older than the CUDA version of the default PyTorch wheel,
install PyTorch from https://pytorch.org with the matching CUDA version.

## Pilot first

Before any Atari run, validate the pipeline (TA's advice). Details and pass criteria are in `TEST.md`.

```bash
python -m pytest -q
mkdir -p logs
nohup bash scripts/run_experiments.sh pilot_catch > logs/pilot_catch.out 2>&1 &   # CPU, ~15 min per seed
```

## Running experiments

One run:

```bash
python -m dqn.train --config configs/breakout.yaml --seed 1
python -m dqn.train --config configs/breakout.yaml --seed 1 --set gamma=0.99   # any key can be overridden
```

A block of runs (seeds 1-3, both games), surviving a closed browser tab:

```bash
mkdir -p logs
nohup bash scripts/run_experiments.sh repro > logs/repro.out 2>&1 &
tail -f logs/repro.out
```

Figures and the results table:

```bash
python scripts/plot_results.py --runs runs --out figures
```

## What each run writes (`runs/<name>/`)

| File | Content |
|---|---|
| `config.yaml` | the fully resolved config, enough to rerun |
| `run_info.json` | command, git commit, library versions, device, GPU |
| `train_episodes.csv` | every training episode: raw score, length, epsilon |
| `eval.csv` | every epoch (50k updates): eval mean/max return (epsilon 0.05), held-out avg max Q, loss |
| `model_latest.pt` | weights after the latest evaluation |

`runs/` and `logs/` are git-ignored. Final logs, figures and tables go in `results/` (see Results).

### Keeping results: `RESULTS_DIR`

A Renku session's disk disappears with the session. Mount a persistent folder (we use
a SWITCHdrive data connector, read-only switched **off**) and point `RESULTS_DIR` at a
subfolder of it:

```bash
export RESULTS_DIR=/home/renku/work/synchronizing/dqn-atari-2013   # adapt to your mount
bash scripts/run_experiments.sh pilot_catch
```

Training still writes to the fast local `runs/`; the copy is made on top of that:

```
$RESULTS_DIR/
  runs/<run_name>/     mirrored at start, after every evaluation epoch, and at the end
  logs/<run_name>.log  copied after each run (run_experiments.sh)
  summaries/           pilot PASS/FAIL output (run_experiments.sh)
```

A crashed or deleted session loses at most one epoch. If the drive is not mounted, the
run refuses to start; if a copy fails mid-run, training continues and prints a
`[sync] WARNING`. `RESULTS_DIR` unset = no copy. `python -m dqn.train ... --sync-dir <dir>`
does the same for single runs.

## Compute

Measured on a 2-core CPU: about 65 agent steps/s, almost all of it in the
gradient update. A full run is 10M frames, i.e. 2.5M agent steps on Breakout and
3.33M on Space Invaders (frame skip 3), so a CPU run takes 11 to 15 hours. A GPU
should be several times faster; **measure it with the smoke test before planning
the sweep**, and put the number here.

- RAM: the 1M-frame replay buffer needs about 7 GB per run, plus ~1 GB overhead.
  Request at least 10 GB per concurrent run, or lower `replay_capacity` and log it as a deviation.
- Reproduction runs: 2 games x 3 seeds = 6 runs.

## Team rules

- Change hyperparameters only through configs, never in code, so every run is reproducible from its `config.yaml`.
- Any difference from the paper goes into `DEVIATIONS.md` in the same commit.
- Commit before launching a long run: `run_info.json` records the commit hash and marks uncommitted changes as `-dirty`.
