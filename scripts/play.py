"""Watch a trained agent play, live in a window or recorded to a video.

Loads a finished run directory (config.yaml + model_latest.pt) and plays with the
same environment wrapper and preprocessing as training and evaluation. Every
emulator frame is shown, so the game runs at normal speed and looks like the real
thing, not only the agent's every k-th frame.

Live window (needs `pip install pygame`, runs on CPU, fine on a laptop):
    python scripts/play.py runs/breakout_steps_seed1
    python scripts/play.py runs/si_nature2015_seed1 --speed 2 --epsilon 0.05

Video only, no window (works on a headless Renku session too):
    python scripts/play.py runs/breakout_steps_seed1 --video breakout.mp4 --episodes 1 --no-window

Window controls: SPACE pause, UP/DOWN speed, A agent's-eye view on/off, R restart, ESC quit.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dqn.model import QNetwork  # noqa: E402
from dqn.train import make_env, new_stack, push_frame  # noqa: E402

SCALE = 4          # 160x210 Atari screen -> 640x840 window
PANEL_W = 360      # side panel: agent's view, Q-values, score
FPS = 60           # Atari runs at 60 emulator frames per second


class FrameTap:
    """Sits between AtariEnv and the gym env and hands every emulator frame to a callback."""

    def __init__(self, env, on_frame):
        self._env = env
        self._on_frame = on_frame

    def step(self, action):
        out = self._env.step(action)
        self._on_frame()
        return out

    def reset(self, **kw):
        out = self._env.reset(**kw)
        self._on_frame()
        return out

    def __getattr__(self, name):
        return getattr(self._env, name)


def action_names(env) -> list[str]:
    try:
        return list(env.env.unwrapped.get_action_meanings())
    except Exception:  # noqa: BLE001
        return [str(i) for i in range(env.num_actions)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path, help="run directory with config.yaml and model_latest.pt")
    p.add_argument("--weights", type=Path, default=None, help="other .pt file (default: <run_dir>/model_latest.pt)")
    p.add_argument("--epsilon", type=float, default=None, help="random-action probability (default: the run's epsilon_eval, 0.05)")
    p.add_argument("--episodes", type=int, default=0, help="stop after this many games (0 = until you quit)")
    p.add_argument("--speed", type=float, default=1.0, help="1 = real time, 2 = twice as fast, ...")
    p.add_argument("--seed", type=int, default=None, help="game seed (default: random each start)")
    p.add_argument("--video", type=Path, default=None, help="also write an .mp4")
    p.add_argument("--no-window", action="store_true", help="no live window (for headless machines)")
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.run_dir / "config.yaml"))
    weights = args.weights or args.run_dir / "model_latest.pt"
    eps = cfg.get("epsilon_eval", 0.05) if args.epsilon is None else args.epsilon
    seed = args.seed if args.seed is not None else int(np.random.default_rng().integers(1_000_000))
    rng = np.random.default_rng(seed)

    env = make_env(cfg, seed)
    if cfg.get("env", "atari") != "atari":
        sys.exit("play.py shows Atari runs only")
    q_net = QNetwork(cfg["network"], env.num_actions, cfg.get("init", "torch_default"))
    q_net.load_state_dict(torch.load(weights, map_location="cpu"))
    q_net.eval()
    device = torch.device("cpu")
    names = action_names(env)
    ale = env.env.unwrapped.ale

    # ---------------------------------------------------------------- output setup
    show = not args.no_window
    if show:
        try:
            import pygame
        except ImportError:
            sys.exit("Live window needs pygame:  pip install pygame   (or use --no-window --video out.mp4)")
        pygame.init()
        screen = pygame.display.set_mode((160 * SCALE + PANEL_W, 210 * SCALE))
        pygame.display.set_caption(f"DQN plays {cfg['game']}  ({args.run_dir.name})")
        font = pygame.font.SysFont("menlo,dejavusansmono,courier", 20, bold=True)
        small = pygame.font.SysFont("menlo,dejavusansmono,courier", 16)
        clock = pygame.time.Clock()

    writer = None
    if args.video:
        import cv2

        writer = cv2.VideoWriter(str(args.video), cv2.VideoWriter_fourcc(*"mp4v"), FPS,
                                 (160 * SCALE + PANEL_W, 210 * SCALE))

    state = {"score": 0.0, "game": 1, "q": np.zeros(env.num_actions), "action": 0, "random": False,
             "stack": None, "paused": False, "speed": args.speed, "eye": True, "quit": False,
             "restart": False, "scores": []}

    def draw_panel(canvas: np.ndarray) -> None:
        """Side panel drawn with numpy (used for the video); pygame text goes on top in the window."""
        x0 = 160 * SCALE
        canvas[:, x0:] = (16, 20, 40)
        if state["eye"] and state["stack"] is not None:
            eye = np.repeat(np.repeat(state["stack"][-1], 3, axis=0), 3, axis=1)  # 84x84 -> 252x252
            canvas[60:312, x0 + 54:x0 + 306] = eye[..., None]
        # Q-value bars
        q = state["q"]
        lo, hi = float(q.min()), float(q.max())
        for i, v in enumerate(q):
            y = 400 + i * 34
            w = int(220 * (v - lo) / (hi - lo + 1e-8)) + 4
            col = (64, 255, 64) if i == state["action"] else (90, 100, 140)
            canvas[y:y + 22, x0 + 120:x0 + 120 + w] = col

    def on_frame() -> None:
        rgb = ale.getScreenRGB()
        canvas = np.zeros((210 * SCALE, 160 * SCALE + PANEL_W, 3), dtype=np.uint8)
        canvas[:, :160 * SCALE] = np.repeat(np.repeat(rgb, SCALE, axis=0), SCALE, axis=1)
        draw_panel(canvas)
        if writer is not None:
            import cv2

            frame = canvas.copy()
            x0 = 160 * SCALE + 20
            cv2.putText(frame, f"SCORE {int(state['score'])}", (x0, 380), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            for i, n in enumerate(names):
                cv2.putText(frame, n[:9], (x0, 418 + i * 34), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 205, 230), 1)
            cv2.putText(frame, "agent's view (84x84)", (x0, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 205, 230), 1)
            writer.write(frame[..., ::-1])
        if show:
            surf = pygame.surfarray.make_surface(canvas.swapaxes(0, 1))
            screen.blit(surf, (0, 0))
            x0 = 160 * SCALE + 20
            screen.blit(font.render(f"SCORE {int(state['score'])}", True, (255, 255, 255)), (x0, 350))
            screen.blit(small.render(f"GAME {state['game']}   eps {eps:g}   x{state['speed']:g}", True, (140, 150, 180)), (x0, 10))
            if state["eye"]:
                screen.blit(small.render("agent's view (84x84)", True, (140, 150, 180)), (x0 + 34, 36))
            for i, n in enumerate(names):
                screen.blit(small.render(n[:10], True, (200, 205, 230)), (x0, 402 + i * 34))
            if state["random"]:
                screen.blit(small.render("random action", True, (230, 90, 90)), (x0, 402 + len(names) * 34 + 10))
            if state["scores"]:
                last = ", ".join(str(int(s)) for s in state["scores"][-5:])
                screen.blit(small.render(f"last games: {last}", True, (140, 150, 180)), (x0, 210 * SCALE - 30))
            pygame.display.flip()
            handle_events()
            while state["paused"] and not state["quit"]:
                handle_events()
                time.sleep(0.03)
            clock.tick(FPS * state["speed"])

    def handle_events() -> None:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                state["quit"] = True
                state["paused"] = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_SPACE:
                    state["paused"] = not state["paused"]
                elif e.key == pygame.K_UP:
                    state["speed"] = min(16.0, state["speed"] * 2)
                elif e.key == pygame.K_DOWN:
                    state["speed"] = max(0.25, state["speed"] / 2)
                elif e.key == pygame.K_a:
                    state["eye"] = not state["eye"]
                elif e.key == pygame.K_r:
                    state["restart"] = True

    env.env = FrameTap(env.env, on_frame)

    # ---------------------------------------------------------------- play
    stack = new_stack(env.reset())
    state["stack"] = stack
    while not state["quit"]:
        with torch.no_grad():
            state["q"] = q_net(torch.as_tensor(stack).unsqueeze(0)).squeeze(0).numpy()
        if rng.random() < eps:
            action, state["random"] = int(rng.integers(env.num_actions)), True
        else:
            action, state["random"] = int(state["q"].argmax()), False
        state["action"] = action
        frame, reward, done = env.step(action)
        state["score"] += reward
        if done or state["restart"]:
            if done:
                print(f"game {state['game']}: score {int(state['score'])}", flush=True)
                state["scores"].append(state["score"])
            if args.episodes and len(state["scores"]) >= args.episodes:
                break
            state.update(score=0.0, restart=False, game=state["game"] + 1)
            stack = new_stack(env.reset())
        else:
            stack = push_frame(stack, frame)
        state["stack"] = stack

    if state["scores"]:
        print(f"{len(state['scores'])} games, mean score {np.mean(state['scores']):.1f}")
    if writer is not None:
        writer.release()
        print(f"video written to {args.video}")
    env.close()
    if show:
        pygame.quit()


if __name__ == "__main__":
    main()
