"""Scripted baselines under OUR evaluation protocol: 10,000 agent steps, epsilon=0.05
(random action with prob. 0.05, else the scripted action); mean return of completed games."""
import sys, numpy as np
from dqn.env import AtariEnv
def run(game, k, policy, seed, crop=8, steps=10000, eps=0.05):
    env = AtariEnv(game, k, crop_offset=crop, seed=seed); env.reset()
    rng = np.random.default_rng(seed); rets, cur = [], 0.0
    for t in range(steps):
        a = int(rng.integers(env.num_actions)) if (policy == "random" or rng.random() < eps) else policy
        _, r, d = env.step(a); cur += r
        if d: rets.append(cur); cur = 0.0; env.reset()
    env.close(); return np.mean(rets) if rets else np.nan, len(rets)
out = []
for game, k, crop, fire in [("Breakout", 4, 8, 1), ("SpaceInvaders", 3, 4, 1)]:
    for pol in ["random", fire]:
        vals = [run(game, k, pol, s, crop)[0] for s in range(5)]
        name = "random" if pol == "random" else "always FIRE (eps 0.05)"
        print(f"{game:14s} {name:24s} mean {np.nanmean(vals):7.1f}  sd {np.nanstd(vals, ddof=1):6.1f}  per seed {np.round(vals,1).tolist()}", flush=True)
