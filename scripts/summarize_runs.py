"""Per-run summary table (results/summary_runs.csv) from the logged runs.
Usage: python scripts/summarize_runs.py  (reads results/runs/; override with RUNS_DIR=...)"""
import os, json, yaml, pandas as pd
R = os.environ.get("RUNS_DIR", "results/runs")
rows = []
for r in sorted(os.listdir(R)):
    if not os.path.exists(f"{R}/{r}/eval.csv"): continue
    e = pd.read_csv(f"{R}/{r}/eval.csv"); t = pd.read_csv(f"{R}/{r}/train_episodes.csv")
    c = yaml.safe_load(open(f"{R}/{r}/config.yaml")); i = json.load(open(f"{R}/{r}/run_info.json"))
    rows.append(dict(run=r, game=c.get("game", c.get("env")), epochs=len(e), agent_steps_M=round(e.agent_step.iloc[-1] / 1e6, 2),
                     final_last10=round(e.eval_mean_return.tail(10).mean(), 1), best_eval=round(e.eval_mean_return.max(), 1),
                     best_game=e.eval_max_return.max(), train_last100=round(t["return"].tail(100).mean(), 1),
                     q_last10=round(e.avg_max_q_holdout.tail(10).mean(), 2), hours=round(e.wall_clock_s.iloc[-1] / 3600, 1),
                     git_commit=i.get("git_commit")))
os.makedirs("results", exist_ok=True)
pd.DataFrame(rows).to_csv("results/summary_runs.csv", index=False); print(pd.DataFrame(rows).to_string(index=False))
