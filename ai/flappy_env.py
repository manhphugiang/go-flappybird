import json
import math
import random
import subprocess
import gymnasium as gym
import numpy as np
from gymnasium import spaces

# Shared decision cadence: 1 RL action every 4 game ticks (15 Hz at 60 FPS).
# Keeps optimal flap rate ~11-15% (avoiding 60 Hz ceiling glue) and matches
# zero-lag browser inference tick synchronization.
FRAME_SKIP = 3
OBS_DIM = 5
GAME_VERSION = "v4-moving0-wide260-tight104"

# Exact physics constants mirrored from game.go
SCREEN_WIDTH = 400.0
SCREEN_HEIGHT = 640.0
GROUND_HEIGHT = 84.0
PLAYABLE_H = SCREEN_HEIGHT - GROUND_HEIGHT  # 556.0

BIRD_X = 104.0
BIRD_RADIUS = 15.0
HIT_R = BIRD_RADIUS - 2.5  # 12.5

GRAVITY = 0.42
FLAP_VELOCITY = -6.2
MAX_FALL_SPEED = 10.5

PIPE_WIDTH = 64.0
PIPE_GAP = 104.0
PIPE_SPEED = 2.6
PIPE_SPACING = 260.0
MOVING_PIPE_SCORE_THRESHOLD = 0
MIN_GAP_Y = PIPE_GAP / 2.0 + 64.0
MAX_GAP_Y = PLAYABLE_H - PIPE_GAP / 2.0 - 64.0


def _circle_intersects_rect(
    cx: float, cy: float, r: float, rx: float, ry: float, rw: float, rh: float
) -> bool:
    closest_x = max(rx, min(cx, rx + rw))
    closest_y = max(ry, min(cy, ry + rh))
    dx = cx - closest_x
    dy = cy - closest_y
    return dx * dx + dy * dy < r * r


def compute_shaped_reward(obs: tuple[float, ...], pipes_passed: int, hit_ceiling: bool, done: bool) -> float:
    if done:
        return -5.0
    gap_align = 1.0 - min(1.0, abs(obs[3]) * 3.0)
    reward = 0.08 + 0.12 * gap_align
    if hit_ceiling:
        reward -= 0.15
    if pipes_passed > 0:
        reward += 5.0 * float(pipes_passed)
    return reward


class FlappyFastEnv(gym.Env):
    """High-speed pure-Python mirror of game.go + gym_cli.go for fast RL training."""

    metadata = {"render_modes": []}

    def __init__(self, frame_skip: int = FRAME_SKIP):
        super().__init__()
        self.frame_skip = max(1, int(frame_skip))
        self.observation_space = spaces.Box(
            low=-5.0, high=5.0, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(2)
        self._rng = random.Random()
        self.bird_y = PLAYABLE_H * 0.46
        self.bird_vel = FLAP_VELOCITY
        self.pipes: list[list] = []  # [x, gap_y, passed]
        self.score = 0
        self.tick = 0
        self.done = False

    def _spawn_pipe(self, x: float, gap_y: float | None = None) -> None:
        if gap_y is None:
            gap_y = MIN_GAP_Y + self._rng.random() * (MAX_GAP_Y - MIN_GAP_Y)
        vel_y = 0.0
        if self.score >= MOVING_PIPE_SCORE_THRESHOLD:
            speed = 0.9 + min(0.9, float(self.score - MOVING_PIPE_SCORE_THRESHOLD) * 0.006)
            vel_y = -speed if self._rng.randint(0, 1) == 0 else speed
        self.pipes.append([x, gap_y, False, vel_y])

    def _obs_tuple(self) -> tuple[float, float, float, float, float]:
        dx = 1.0
        dy = 0.0
        pipe_vel_y = 0.0
        for p in self.pipes:
            if p[0] + PIPE_WIDTH >= BIRD_X - BIRD_RADIUS:
                dx = (p[0] + PIPE_WIDTH - BIRD_X) / SCREEN_WIDTH
                dy = (p[1] - self.bird_y) / PLAYABLE_H
                pipe_vel_y = p[3] / 2.0
                break
        return (
            self.bird_y / PLAYABLE_H,
            self.bird_vel / MAX_FALL_SPEED,
            dx,
            dy,
            pipe_vel_y,
        )

    def _check_collision(self) -> bool:
        if self.bird_y + BIRD_RADIUS >= PLAYABLE_H:
            self.bird_y = PLAYABLE_H - BIRD_RADIUS
            return True
        for p in self.pipes:
            top_bottom = p[1] - PIPE_GAP / 2.0
            bottom_top = p[1] + PIPE_GAP / 2.0
            if _circle_intersects_rect(BIRD_X, self.bird_y, HIT_R, p[0], 0.0, PIPE_WIDTH, top_bottom):
                return True
            if _circle_intersects_rect(
                BIRD_X, self.bird_y, HIT_R, p[0], bottom_top, PIPE_WIDTH, PLAYABLE_H - bottom_top
            ):
                return True
        return False

    def _step_tick(self, flap: bool) -> bool:
        self.tick += 1
        if flap:
            self.bird_vel = FLAP_VELOCITY
        else:
            self.bird_vel += GRAVITY
            if self.bird_vel > MAX_FALL_SPEED:
                self.bird_vel = MAX_FALL_SPEED
        self.bird_y += self.bird_vel

        hit_ceiling = False
        if self.bird_y < BIRD_RADIUS:
            self.bird_y = BIRD_RADIUS
            self.bird_vel = 0.0
            hit_ceiling = True
        elif self.bird_y <= BIRD_RADIUS + 0.5:
            hit_ceiling = True

        for p in self.pipes:
            p[0] -= PIPE_SPEED
            if p[3] != 0.0:
                p[1] += p[3]
                if p[1] < MIN_GAP_Y:
                    p[1] = MIN_GAP_Y
                    p[3] = -p[3]
                elif p[1] > MAX_GAP_Y:
                    p[1] = MAX_GAP_Y
                    p[3] = -p[3]
            if not p[2] and p[0] + PIPE_WIDTH / 2.0 < BIRD_X:
                p[2] = True
                self.score += 1

        if self.pipes and self.pipes[0][0] + PIPE_WIDTH < -10.0:
            self.pipes.pop(0)

        if not self.pipes or (SCREEN_WIDTH - self.pipes[-1][0]) >= PIPE_SPACING:
            spawn_x = (self.pipes[-1][0] + PIPE_SPACING) if self.pipes else (SCREEN_WIDTH + 20.0)
            self._spawn_pipe(spawn_x)

        if self._check_collision():
            self.done = True
        return hit_ceiling

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng.seed(seed)
        self.bird_y = PLAYABLE_H * 0.46
        self.bird_vel = FLAP_VELOCITY
        self.pipes = []
        self.score = 0
        self.tick = 0
        self.done = False
        first_gap_y = options.get("first_gap_y") if isinstance(options, dict) else None
        self._spawn_pipe(SCREEN_WIDTH + 80.0, gap_y=first_gap_y)
        return np.array(self._obs_tuple(), dtype=np.float32), {"score": 0, "tick": 0}

    def step(self, action):
        act = int(action)
        prev_score = self.score
        hit_ceiling = False
        for i in range(self.frame_skip):
            if self._step_tick(i == 0 and act == 1):
                hit_ceiling = True
            if self.done:
                break

        obs_t = self._obs_tuple()
        reward = compute_shaped_reward(obs_t, self.score - prev_score, hit_ceiling, self.done)
        return (
            np.array(obs_t, dtype=np.float32),
            reward,
            self.done,
            False,
            {"score": self.score, "tick": self.tick},
        )


class FlappyGymEnv(gym.Env):
    """Headless Gymnasium wrapper around the Go flappy-gym binary (ground-truth eval)."""

    metadata = {"render_modes": []}

    def __init__(self, bin_path: str = "/app/flappy-gym", frame_skip: int = FRAME_SKIP):
        super().__init__()
        self.bin_path = bin_path
        self.frame_skip = max(1, int(frame_skip))
        self.proc = subprocess.Popen(
            [self.bin_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.observation_space = spaces.Box(
            low=-5.0, high=5.0, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(2)

    def _rpc(self, payload: dict) -> dict:
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("flappy-gym process exited unexpectedly")
        return json.loads(line)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        payload = {"cmd": "reset"}
        if seed is not None:
            payload["seed"] = int(seed)
        resp = self._rpc(payload)
        return (
            np.array(resp["obs"], dtype=np.float32),
            {"score": int(resp["score"]), "tick": int(resp.get("tick", 0))},
        )

    def step(self, action):
        resp = self._rpc(
            {"cmd": "step", "action": int(action), "frame_skip": self.frame_skip}
        )
        obs = np.array(resp["obs"], dtype=np.float32)
        reward = float(resp["reward"])
        terminated = bool(resp["done"])
        return (
            obs,
            reward,
            terminated,
            False,
            {"score": int(resp["score"]), "tick": int(resp.get("tick", 0))},
        )

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(timeout=3)
