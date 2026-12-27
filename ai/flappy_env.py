import json
import subprocess
import gymnasium as gym
import numpy as np
from gymnasium import spaces


class FlappyGymEnv(gym.Env):
    """Headless Gymnasium wrapper around the Go flappy-gym binary."""

    metadata = {"render_modes": []}

    def __init__(self, bin_path="/app/flappy-gym"):
        super().__init__()
        self.bin_path = bin_path
        self.proc = subprocess.Popen(
            [self.bin_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.observation_space = spaces.Box(
            low=-5.0, high=5.0, shape=(4,), dtype=np.float32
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
        resp = self._rpc({"cmd": "reset"})
        return np.array(resp["obs"], dtype=np.float32), {"score": resp["score"]}

    def step(self, action):
        resp = self._rpc({"cmd": "step", "action": int(action)})
        obs = np.array(resp["obs"], dtype=np.float32)
        reward = float(resp["reward"])
        terminated = bool(resp["done"])
        return obs, reward, terminated, False, {"score": resp["score"]}

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(timeout=3)
