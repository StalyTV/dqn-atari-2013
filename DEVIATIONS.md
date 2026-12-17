# Implementation choices and deviations

The report must list every difference from the source paper (Mnih et al., 2013,
arXiv:1312.5602) and say how it could affect the conclusion. This file is the
running log. Add a row whenever you change something, with the date and who.

No official code exists for the 2013 paper. DeepMind's released code (DQN 3.0,
Lua/Torch) belongs to the 2015 Nature paper. Where the 2013 paper is silent we
follow Nathan Sprague's `deep_q_rl` (`run_nips.py`), an independent Theano
reimplementation with an explicit NIPS 2013 configuration
(https://github.com/spragunr/deep_q_rl).

## Taken directly from the paper

| Item | Value |
|---|---|
| Games (our subset) | Breakout, Space Invaders |
| Preprocessing | gray-scale, 110x84 downsample, 84x84 crop, last 4 frames stacked |
| Frame skip | k=4; k=3 for Space Invaders |
| Reward clipping | sign of the reward, training only |
| Network | conv 16x8x8/4, conv 32x4x4/2, fc 256, linear output per action, ReLU |
| Algorithm | Q-learning, experience replay, NO target network |
| Optimizer | RMSProp, minibatch 32 |
| Replay memory | last 1M frames |
| Exploration | epsilon 1.0 to 0.1 linearly over 1M frames, then fixed |
| Training length | 10M frames |
| Evaluation | epsilon = 0.05; epoch = 50k minibatch updates; 10k eval steps per epoch |
| Q tracking | average max Q over a fixed set of states collected by a random policy |

## Not stated in the paper: our choices (open questions for the TA)

| Item | Our value | Source | Possible effect |
|---|---|---|---|
| Discount gamma | 0.95 | deep_q_rl | Scale of Q-values (Fig. 2 right); maybe learning speed. Nature used 0.99 |
| Learning rate | 0.0002 | deep_q_rl | Large; DQN is sensitive to it |
| RMSProp rho, eps | 0.99, 1e-6 | deep_q_rl | PyTorch puts eps outside the sqrt, Theano/Lasagne inside: small numeric difference |
| Replay start size | 100 steps | deep_q_rl | Early updates on a tiny buffer |
| Weight init | PyTorch default | ours | deep_q_rl uses N(0, 0.01), bias 0.1 (`init: normal_0.01`) |
| Crop position | rows 18 to 101 of 110 | deep_q_rl | Paper: "roughly captures the playing area" |
| Loss | 0.5 * squared TD error (mean over batch) | paper implies, deep_q_rl | Huber/error clipping only in 2015 |
| "Frames" | emulator frames (10M frames = 2.5M agent steps at k=4) | ours | deep_q_rl counts agent steps for epsilon decay. Changes exploration length and total training by 4x |
| Episode end | game over, NOT life loss | paper implies, deep_q_rl | Nature-era repos often end on life loss |
| No-op starts | none | paper | Deterministic ALE + no random starts = evaluation can be very repetitive |
| Held-out set size | 1000 states | ours | Only noise in the Q curve |
| Eval episodes that do not finish | ignored; if none finish, the partial return is logged with eval_n_episodes = 0 | ours | |

## Environment differences we cannot avoid

| Item | Paper (2013) | Ours |
|---|---|---|
| Emulator | ALE as of 2013 (Stella) | ALE 0.12.1 via Gymnasium 1.4.0 (`ALE/<Game>-v5`, `frameskip=1`, `repeat_action_probability=0`) |
| Action set | minimal | minimal (`full_action_space=False`) |
| Max episode length | not stated | ALE default (108k frames) |
| Gray-scale conversion | not stated | ALE luminance (`obs_type="grayscale"`) |

## Change log

| Date | Who | Change | Reason |
|---|---|---|---|
| 2026-10-18 | Stanley | Initial setup | |
| 2026-11-07 | Luke | Added Catch/Pong pilots (`TEST.md`), `env` config key, `scripts/check_pilot.py` | TA: validate on a simple setup first. No change to the 2013 agent |
| 2026-11-07 | Luke | Fixed Space Invaders random/human baselines in `plot_results.py` and README to 179 / 3690 | Were the 2015 Nature values (148 / 1652); now match 2013 Table 1 |
| 2026-11-10 | Luke | `RESULTS_DIR` / `--sync-dir`: mirror runs, logs and pilot summaries to a persistent drive | Renku session storage is not permanent. No effect on training |
| 2026-11-17 | Luke | Space Invaders: `crop_offset` 8 -> 4 (run `space_invaders_crop4_seed1`) | With offset 8 the player's cannon is cut to its tip and the floor (incl. the movement-range marker) is lost, so the crop does not capture the playing area as the paper describes. Offset 4 shows cannon and floor; cost: the top invader row is cut at the start of a game. Decided from inspecting frames, not from scores. The original run `space_invaders_seed1` (offset 8, no learning) is kept and reported. |
| 2026-11-20 | Luke | Results of the main 2013 runs (emulator-frame reading, 2.5M agent steps). Breakout seeds 1-3 (run 13, 17, 20 Nov): final 96.9 / 93.5 / 74.8 = 88.4 ± 11.9, best 145.5 / 134.3 / 99.3 = 126.4 ± 24.1; held-out Q flat ~0.43 from epoch 1. Space Invaders `space_invaders_seed1` (crop 8, 13 Nov): no learning, final 194.9, best 359.5 | Breakout learns clearly but stays below the paper's 168. Space Invaders sits at random level (paper random 179), which started the crop/target/optimizer diagnostics |
| 2026-11-18 | Luke | Result `space_invaders_crop4_seed1`: no learning (eval 207 ± 67 after exploration, same as with crop 8). Crop ruled out as the cause; crop_offset 4 kept for Space Invaders | Decision on the crop was made from frames before this run (see 2026-11-17) |
| 2026-11-18 | Luke | Planned diagnostic `space_invaders_target_seed1`: crop_offset 4 + target network (update every 10k steps) + Huber loss, i.e. the 2015 Nature stabilisers; everything else unchanged | Question: is the missing target network why Space Invaders does not learn (loss ~10x Breakout and not falling, training scores rise then decay)? NOT a replacement for the 2013 runs, which remain the main result. Reported regardless of outcome |
| 2026-11-20 | Luke | Planned ablation `breakout_gamma099_seed1`: gamma 0.99 instead of 0.95, everything else unchanged (2013 setup, no target network) | Question: does the flat held-out Q curve (claim 2, paper Fig. 2) depend on gamma? Paper does not state gamma; 0.95 is from deep_q_rl, 0.99 is the 2015 Nature value. Effect on score is a secondary observation. One seed, exploratory. Reported regardless of outcome |
| 2026-11-22 | Luke | Result `breakout_gamma099_seed1`: unstable. Loss ~100 in epoch 1 (vs ~0.007 at gamma 0.95), then a frozen deterministic policy scoring ~11 per game for the rest of the run; held-out Q plateaus at ~0.9. Gamma stays 0.95 for all main runs | Without a target network, gamma 0.99 diverges early on Breakout (1 seed) |
| 2026-11-22 | Luke | Planned: "frames = agent steps" reading. `breakout_steps_seed1` (total_frames 40M, epsilon_decay_frames 4M) and `space_invaders_steps_seed1` (crop_offset 4, total_frames 30M, epsilon_decay_frames 3M): 10M agent steps = 200 epochs, epsilon 1 -> 0.1 over 1M agent steps; replay (1M observations) unchanged; 2013 setup otherwise (gamma 0.95, no target network) | Paper Sec. 5 says 10M "frames", but Fig. 2 shows 100 epochs x 50k updates = 5M updates, impossible under our reading (2.5M updates for Breakout). The replay memory of "1M frames" is 1M stored observations = 1M agent steps. deep_q_rl (run_nips.py) uses EPOCHS=100 and EPSILON_DECAY=1000000 in agent steps. With "frames = agent steps", Sec. 5, Fig. 2 and the replay size are consistent. Reported at epoch 100 (Fig. 2 / deep_q_rl) and epoch 200 (paper text) |
| 2026-11-22 | Luke | Note on timing | This reinterpretation was decided after seeing the first results (Breakout below the paper, Space Invaders not learning); the argument rests on the paper's own Fig. 2 and replay definition, not on scores. The emulator-frame runs remain reported as the first reading |
| 2026-11-24 | Luke | Branch `2015-nature`: full 2015 Nature agent as config `base_nature2015.yaml` (network, scaled frames, frame max, 30 no-op starts, life loss terminal in training, gamma 0.99, DeepMind RMSProp, error clipping, summed gradient, update every 4 steps, target network, 50k replay start). Every component is a separate key; 2013 configs unchanged (verified bit-identical) | TA's suggestion: start from the 2015 agent and ablate back to 2013 to find what makes Space Invaders learn. Details and deviations from the 2015 paper in NATURE2015.md |
| 2026-11-24 | Luke | Planned: `si_nature2015_seed1` - full 2015 agent (configs/space_invaders_nature2015.yaml) on Space Invaders, 10M agent steps (200 epochs), seed 1 | Step 0 of the ablation path (NATURE2015.md): does the full 2015 agent learn Space Invaders in our environment? Compare with 2015 ED Table 3 (10M steps, best evaluation; Space Invaders 1088.9 with target network) and with "always fire" (~254). Reported regardless of outcome |
| 2026-11-25 | Luke | Result `si_nature2015_seed1`: full 2015 agent learns Space Invaders. Training episodes rise to ~900 (moving avg), eval ~800-1000 at the end (peak ~1500); held-out Q rises smoothly 0 -> ~9 then plateaus (shape of 2013 Fig. 2) | Comparable to 2015 ED Table 3 (1088.9, best eval); far above "always fire" (~285). Our pipeline/environment can learn Space Invaders |
| 2026-11-25 | Luke | Planned and started: group ablations from full 2015. `si_n15_ablA_seed1` = 2013 update rule (no target net, mse, torch RMSProp 0.99/1e-6, mean, gamma 0.95, update every step, lr 0.0002); `si_n15_ablB_seed1` = 2013 data/input (2013 network, no life-loss terminal, replay start 100, no eps delay, crop 4, no frame max, frame skip 3, no no-op starts; 10M steps) | Split the 2013/2015 differences into two groups to locate the cause in few runs (NATURE2015.md). NOTE: this entry was written after the runs; the plan was made before them on 2026-11-25 |
| 2026-11-26 | Luke | Result `si_n15_ablA_seed1` (stopped by the Renku job deadline at ~7.1M steps, ~142 epochs, because update_frequency=1 runs at ~150 steps/s): loss spike ~70 in epoch 2; training avg rises to ~480 by ~5M frames, then declines to ~300; eval ~300 at the end; held-out Q flat ~1.2 with a spike to ~10 near the end | "Learn, then forget": with the 2013 update rule even the 2015 inputs/network do not give stable learning |
| 2026-11-26 | Luke | Result `si_n15_ablB_seed1`: steady learning; training avg rises slowly to ~500, eval ~550 at the end; held-out Q rises smoothly to ~6 | With the 2015 update rule, the 2013 network and preprocessing learn Space Invaders up to about the 2013 paper's 581. Main cause of the 2013 failure is in the update rule; the 2015 inputs speed learning up (~900 vs ~500) |
| 2026-11-27 | Luke | Planned: `si_2013_dmrmsprop_seed1` = 2013 setup (configs/space_invaders.yaml, crop 4, steps reading) with only the optimizer changed to DeepMind's RMSProp (alpha 0.95, eps 0.01 inside sqrt, summed gradient, lr 0.00025); 5M steps (100 epochs, fits the deadline with update every step); no target network, squared loss, gamma 0.95 as in 2013 | Main suspect for A's failure (early loss spike). The 2013 paper only says "RMSProp"; our 2013 values are deep_q_rl's guesses (run_nips.py: rmsprop, eps 1e-6, mean, lr 0.0002). DeepMind's variant is a legitimate reading of the 2013 text. Single-change comparison with `space_invaders_steps_seed1` at equal epochs. Reported regardless of outcome |
| 2026-12-01 | Luke | Result `si_2013_dmrmsprop_seed1` (5M steps, 100 epochs): steady learning without decay; training avg ~160 -> ~350 (holds), eval ~330 at the end (peak ~480); held-out Q flat ~0.9; no early loss spike | vs `space_invaders_steps_seed1` (same setup, deep_q_rl RMSProp) at equal steps: ~350 vs ~180 training avg, no "learn then forget". First 2013-faithful configuration that learns Space Invaders stably; below B (~500) and the paper's 581. One seed |
| 2026-12-01 | Luke | Planned: `si_2013_dmrmsprop_seed2`, `si_2013_dmrmsprop_seed3` (same config, seeds 2-3); optional `si_2013_dmrmsprop_gamma099_seed1` (same + gamma 0.99, also unstated in 2013) | Replicate the optimizer effect before claiming it; the gamma run tests whether the held-out Q curve then rises as in 2013 Fig. 2. Reported regardless of outcome |
| 2026-12-02 | Luke | Planned: `breakout_noreplay_seed1` = 2013 Breakout setup (configs/breakout.yaml) with replay memory reduced from 1M to 36 transitions (learning_starts 36), so each minibatch comes from the last ~32 steps; batch 32 and one update per step unchanged | Tests the paper's central claim that experience replay is needed (2013 argues for it but does not test it; 2015 ED Table 3 does). Compare with `breakout_seed1-3` (full replay, ~88). Reported regardless of outcome |
| 2026-11-18 | Luke | Result `space_invaders_target_seed1` (crop 4, emulator-frame reading, 66 epochs = 3.3M steps): slight learning; final eval 257.5, best 426.1; held-out Q flat ~0.6 | Target network + Huber alone help a little but do not give clear learning (1 seed). Diagnostic only |
| 2026-11-23 | Luke | Result `breakout_steps_seed1`: stopped by the Renku job deadline at 8.15M steps (163 of 200 epochs). Eval 93.9 at epoch 100 (mean of epochs 91-100), final 117.7, best 185.8; held-out Q flat ~0.45 | Closer to the paper's 168 than the emulator-frame runs (88 ± 12), still below it. Q curve stays flat under this reading too |
| 2026-11-23 | Luke | Result `space_invaders_steps_seed1`: stopped by the deadline at 8.15M steps (163 epochs). No learning: final 191.3, best 392.5; training scores rise then decay as before | The longer training of the agent-step reading does not fix Space Invaders |
| 2026-12-01 | Luke | Results `si_2013_dmrmsprop_seed2`, `seed3` (5M steps): final 302.7 / 280.6, best 479.0 / 482.2; Q flat ~1.0. Over seeds 1-3: final 288.1 ± 12.7, best 484.7 ± 7.2 | Optimizer effect replicates over 3 seeds: stable learning, below the paper's 581 |
| 2026-12-01 | Luke | Dropped the optional `si_2013_dmrmsprop_gamma099_seed1` (planned 2026-12-01) | Compute budget went to the replay ablation instead |
| 2026-12-02 | Luke | Result `breakout_noreplay_seed1`: near-random play, final 3.6, best 10.9 | Supports the replay claim; replicated with seeds 2-3 (below) |
| 2026-12-06 | Luke | Planned and run: `breakout_noreplay_seed2`, `seed3` (same config). Results: final 4.0 / 3.4. Over seeds 1-3: final 3.7 ± 0.3 vs 88.4 ± 11.9 with full replay | Replicate before claiming. Matches 2015 ED Table 3 (3.2 without replay and without target network) |
| 2026-12-07 | Luke | Planned and run: `si_2013_dmrmsprop_noreplay_seed1`, `seed2` = `si_2013_dmrmsprop` config with replay 36 / learning_starts 36, 5M steps. Results: final 260.3 / 187.0 (223.7 ± 51.8); training avg over the last 100 games ~165 vs ~333 with replay | Replay test on the second game. Without replay the agent stays at the "always fire" level (~254). 2 seeds only (compute budget) |
| 2026-12-08 | Luke | Re-measured scripted baselines with our wrapper and eval protocol (`baselines.py`, 5 seeds, 10k steps). Breakout random 1.2 ± 0.1 (paper 1.2); Space Invaders random 164 ± 35 (paper 179), always fire 254 ± 49 | Replaces the earlier rough "always fire ~285", which used other settings |
| 2026-12-08 | Luke | Report and poster: all numbers recomputed from the eval/train CSVs (`results/summary_runs.csv` from `scripts/summarize_runs.py`; report figures in `results/figures/` from `scripts/make_report_figures.py`; baselines from `scripts/baselines.py`). Raw logs of every reported run copied to `results/runs/` | No effect on training |
| 2026-12-17 | Jarno | Added `scripts/play.py` to watch trained agents play (live window or video), used for the poster-session demo | Demo only; no effect on training, evaluation or any reported number |


Rows from 2026-11-18 onwards were back-filled on 2026-12-10 from the run logs; each run's plan and config was fixed before it ran.