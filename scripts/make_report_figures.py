"""Report figures from the logged runs. Usage: python scripts/make_report_figures.py  (reads results/runs/, writes results/figures/)"""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os, sys
R = os.environ.get("RUNS_DIR", "results/runs"); OUT = os.environ.get("OUT_DIR", "results/figures")
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.5, "legend.frameon": False,
                     "lines.linewidth": 1.4, "axes.labelsize": 8, "legend.fontsize": 7})
C = ["#2a6fdb", "#e0732c", "#1f9e6e", "#c0398b", "#7a5cd6", "#8c8c8c", "#b8860b"]
ev = lambda r: pd.read_csv(f"{R}/{r}/eval.csv")
def group(runs, col="eval_mean_return", smooth=1):
    ds = [ev(r) for r in runs]; n = min(len(d) for d in ds)
    x = ds[0].agent_step.values[:n] / 1e6
    Y = np.stack([d[col].rolling(smooth, min_periods=1).mean().values[:n] for d in ds])
    return x, Y
def plot_group(ax, runs, label, c, col="eval_mean_return", smooth=1, ls="-"):
    x, Y = group(runs, col, smooth)
    ax.plot(x, Y.mean(0), color=c, label=label + (f" ({len(runs)} seeds)" if len(runs) > 1 else ""), ls=ls)
    if len(runs) > 1: ax.fill_between(x, Y.min(0), Y.max(0), color=c, alpha=0.18, lw=0)
def hline(ax, y, text, c="#555555"):
    ax.axhline(y, color=c, lw=0.8, ls=":"); ax.text(ax.get_xlim()[1], y, " " + text, va="center", ha="left", fontsize=6.5, color=c)

# Figure 1: Breakout scores
fig, ax = plt.subplots(figsize=(6.3, 2.6))
plot_group(ax, [f"breakout_seed{i}" for i in (1, 2, 3)], "2013 setup, frames = emulator frames", C[0], smooth=3)
plot_group(ax, ["breakout_steps_seed1"], "2013 setup, frames = agent steps (1 seed)", C[1], smooth=3)
plot_group(ax, [f"breakout_noreplay_seed{i}" for i in (1, 2, 3)], "no experience replay (36-step buffer)", C[2], smooth=3)
plot_group(ax, ["breakout_gamma099_seed1"], r"$\gamma=0.99$ (1 seed)", C[3], smooth=3)
ax.set_xlim(0, 8.2); ax.set_ylim(0, 235)
hline(ax, 168, "paper DQN 168"); hline(ax, 31, "human 31"); hline(ax, 1.2, "random 1.2")
ax.set_xlabel("agent steps (millions); 1 epoch = 50k steps"); ax.set_ylabel("eval. return per game")
ax.legend(loc="upper left", ncol=2); fig.tight_layout(); fig.savefig(f"{OUT}/breakout_scores.pdf"); plt.close(fig)

# Figure 2: held-out Q
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.4))
ax = axs[0]
plot_group(ax, [f"breakout_seed{i}" for i in (1, 2, 3)], "2013 setup", C[0], col="avg_max_q_holdout")
plot_group(ax, ["breakout_steps_seed1"], "2013, agent steps", C[1], col="avg_max_q_holdout")
plot_group(ax, ["breakout_gamma099_seed1"], r"2013, $\gamma=0.99$", C[3], col="avg_max_q_holdout")
ax.set_title("Breakout", fontsize=8); ax.set_xlabel("agent steps (millions)"); ax.set_ylabel("avg. max Q on held-out states")
ax.set_ylim(0, 4); ax.legend(loc="upper left")
ax.text(0.98, 0.60, "paper Fig. 2: rises\nsmoothly to $\\approx$3.5\nafter 100 epochs", transform=ax.transAxes, ha="right", fontsize=6.5, color="#555")
ax = axs[1]
plot_group(ax, [f"si_2013_dmrmsprop_seed{i}" for i in (1, 2, 3)], "2013 + DeepMind RMSProp", C[0], col="avg_max_q_holdout")
plot_group(ax, ["si_n15_ablA_seed1"], "A: 2015 inputs, 2013 update", C[3], col="avg_max_q_holdout")
plot_group(ax, ["si_n15_ablB_seed1"], "B: 2013 inputs, 2015 update", C[2], col="avg_max_q_holdout")
plot_group(ax, ["si_nature2015_seed1"], "full 2015 agent", C[4], col="avg_max_q_holdout")
ax.set_title("Space Invaders", fontsize=8); ax.set_xlabel("agent steps (millions)"); ax.set_ylim(0, 16); ax.legend(loc="upper left", fontsize=6.5)
fig.tight_layout(); fig.savefig(f"{OUT}/q_curves.pdf"); plt.close(fig)

# Figure 3: Space Invaders
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.7), sharey=True)
ax = axs[0]
plot_group(ax, ["space_invaders_steps_seed1"], "2013 (deep_q_rl RMSProp)", C[5], smooth=5)
plot_group(ax, ["space_invaders_target_seed1"], "+ target net + Huber", C[1], smooth=5)
plot_group(ax, [f"si_2013_dmrmsprop_seed{i}" for i in (1, 2, 3)], "DeepMind RMSProp", C[0], smooth=5)
plot_group(ax, [f"si_2013_dmrmsprop_noreplay_seed{i}" for i in (1, 2)], "DeepMind RMSProp, no replay", C[2], smooth=5)
ax.set_title("(a) 2013 agent and single changes", fontsize=8); ax.set_xlim(0, 8.2)
ax.set_xlabel("agent steps (millions)"); ax.set_ylabel("eval. return per game (5-epoch mean)"); ax.legend(loc="upper left")
ax = axs[1]
plot_group(ax, ["si_nature2015_seed1"], "full 2015 agent", C[4], smooth=5)
plot_group(ax, ["si_n15_ablB_seed1"], "B: 2013 inputs, 2015 update", C[2], smooth=5)
plot_group(ax, ["si_n15_ablA_seed1"], "A: 2015 inputs, 2013 update", C[3], smooth=5)
ax.set_title("(b) ablation from the 2015 agent (1 seed each)", fontsize=8); ax.set_xlim(0, 10.2); ax.set_ylim(0, 1150)
ax.set_xlabel("agent steps (millions)"); ax.legend(loc="upper left")
for a in axs:
    for y, t in [(581, "paper DQN 581"), (254, "always fire 254"), (164, "random 164")]:
        a.axhline(y, color="#555", lw=0.8, ls=":")
    a.text(a.get_xlim()[1]*0.99, 595, "paper 581", ha="right", fontsize=6.5, color="#555")
    a.text(a.get_xlim()[1]*0.99, 268, "always fire 254", ha="right", fontsize=6.5, color="#555")
    a.text(a.get_xlim()[1]*0.99, 120, "random 164", ha="right", fontsize=6.5, color="#555")
fig.tight_layout(); fig.savefig(f"{OUT}/spaceinvaders.pdf"); plt.close(fig)

# Appendix: all SI 2013-reading runs incl crop variants + per-seed Breakout
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.5))
ax = axs[0]
for i, c in zip((1, 2, 3), C):
    e = ev(f"breakout_seed{i}"); ax.plot(e.agent_step/1e6, e.eval_mean_return, color=c, lw=1, label=f"seed {i}")
ax.set_title("Breakout, 2013 setup, per seed (raw)", fontsize=8); ax.set_xlabel("agent steps (millions)"); ax.set_ylabel("eval. return"); ax.legend()
ax = axs[1]
for r, c, l in [("space_invaders_seed1", C[5], "crop offset 8, k=3 frames"), ("space_invaders_crop4_seed1", C[1], "crop offset 4"), ("space_invaders_steps_seed1", C[0], "crop 4, agent steps")]:
    e = ev(r); ax.plot(e.agent_step/1e6, e.eval_mean_return.rolling(5, min_periods=1).mean(), color=c, label=l)
ax.axhline(581, color="#555", lw=0.8, ls=":"); ax.axhline(164, color="#555", lw=0.8, ls=":")
ax.set_title("Space Invaders, 2013 setup (5-epoch mean)", fontsize=8); ax.set_xlabel("agent steps (millions)"); ax.set_ylim(0, 820); ax.legend(loc="upper left")
fig.tight_layout(); fig.savefig(f"{OUT}/appendix_runs.pdf"); plt.close(fig)
print("ok")
