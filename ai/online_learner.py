"""Continuous Online Double-DQN Learner (Ape-X Lite) consuming live Chromium gameplay from Redis."""

from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from flappy_env import FRAME_SKIP
from redis_store import LATEST_WEIGHTS_KEY, connect_redis, get_redis_url

TRANSITIONS_KEY = "flappy:rl:transitions"


class QNet(nn.Module):
    """Exact 4 -> 128 -> 128 -> 2 MLP compatible with browser synchronous JS forward pass."""

    def __init__(self, obs_dim: int = 4, hidden: int = 128, n_actions: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def export_layers(self) -> list[dict]:
        linears = [m for m in self.net if isinstance(m, nn.Linear)]
        return [
            {
                "w": layer.weight.detach().cpu().float().tolist(),
                "b": layer.bias.detach().cpu().float().tolist(),
                "relu": idx < len(linears) - 1,
            }
            for idx, layer in enumerate(linears)
        ]

    def load_layers(self, layers: list[dict]) -> bool:
        linears = [m for m in self.net if isinstance(m, nn.Linear)]
        if len(layers) != len(linears):
            return False
        with torch.no_grad():
            for layer, spec in zip(linears, layers):
                w = torch.tensor(spec["w"], dtype=torch.float32)
                b = torch.tensor(spec["b"], dtype=torch.float32)
                if w.shape != layer.weight.shape or b.shape != layer.bias.shape:
                    return False
                layer.weight.copy_(w)
                layer.bias.copy_(b)
        return True


class RingReplayBuffer:
    """Fast fixed-capacity NumPy replay buffer for online DQN."""

    def __init__(self, capacity: int = 80_000, obs_dim: int = 4):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity,), dtype=np.int64)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.dones = np.zeros((capacity,), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def clear(self) -> None:
        self.ptr = 0
        self.size = 0

    def add(self, obs, action: int, reward: float, next_obs, done: bool) -> None:
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = int(action)
        self.rewards[self.ptr] = float(reward)
        self.next_obs[self.ptr] = next_obs
        self.dones[self.ptr] = 1.0 if done else 0.0
        self.ptr = (self.ptr + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1

    def sample(self, batch_size: int):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.obs[idx]),
            torch.from_numpy(self.actions[idx]),
            torch.from_numpy(self.rewards[idx]),
            torch.from_numpy(self.next_obs[idx]),
            torch.from_numpy(self.dones[idx]),
        )


class OnlineLearner:
    """Continuous Double-DQN learner trained purely on live browser transitions from Redis."""

    def __init__(
        self,
        capacity: int = 80_000,
        batch_size: int = 128,
        lr: float = 1.5e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        min_buffer: int = 1_000,
        frame_skip: int = FRAME_SKIP,
    ):
        self.buffer = RingReplayBuffer(capacity=capacity)
        self.batch_size = batch_size
        self.gamma = gamma
        self.tau = tau
        self.min_buffer = min_buffer
        self.frame_skip = frame_skip

        self.q_net = QNet()
        self.target_net = QNet()
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)

        self.current_wasm_ver: str | None = None
        self.pending_ver: str | None = None
        self.pending_ver_count = 0

        self.transitions_total = 0
        self.updates_total = 0
        self.weights_published = 0
        self.ema_loss = 0.0
        self.recent_scores: deque[int] = deque(maxlen=25)
        self.best_live_score = 0

    def warm_start_from_redis(self, client) -> bool:
        try:
            raw = client.get(LATEST_WEIGHTS_KEY)
            if not raw:
                return False
            payload = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else str(raw))
            layers = payload.get("layers")
            if layers and self.q_net.load_layers(layers):
                self.target_net.load_state_dict(self.q_net.state_dict())
                self.frame_skip = int(payload.get("frame_skip", self.frame_skip))
                print(
                    f"Warm-started online Double-DQN from Redis weights "
                    f"(prev_avg={payload.get('avg_score', 0):.2f}, updates={payload.get('updates', 0)})"
                )
                return True
        except Exception as exc:
            print(f"Warm-start skipped ({exc})")
        return False

    def ingest_transition(self, item: dict) -> bool:
        s = item.get("s")
        ns = item.get("ns")
        if not s or not ns or len(s) != 4 or len(ns) != 4:
            return False

        ver = str(item.get("v", "unknown"))
        if self.current_wasm_ver is None:
            self.current_wasm_ver = ver
        elif ver != self.current_wasm_ver:
            if ver == self.pending_ver:
                self.pending_ver_count += 1
            else:
                self.pending_ver = ver
                self.pending_ver_count = 1
            if self.pending_ver_count >= 10:
                print(
                    f"New game version detected ({self.current_wasm_ver} -> {ver}); "
                    f"clearing stale replay buffer ({self.buffer.size} items) to adapt cleanly!"
                )
                self.current_wasm_ver = ver
                self.pending_ver = None
                self.pending_ver_count = 0
                self.buffer.clear()
                self.recent_scores.clear()
            else:
                return False

        done = bool(item.get("d", 0))
        self.buffer.add(s, int(item.get("a", 0)), float(item.get("r", 0.0)), ns, done)
        self.transitions_total += 1

        if done:
            ep_score = int(item.get("sc", 0))
            self.recent_scores.append(ep_score)
            if ep_score > self.best_live_score:
                self.best_live_score = ep_score
        return True

    def train_step(self) -> float | None:
        if self.buffer.size < max(self.min_buffer, self.batch_size):
            return None

        obs, actions, rewards, next_obs, dones = self.buffer.sample(self.batch_size)
        q_vals = self.q_net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            # Double-DQN: online net picks action, target net evaluates Q-value
            next_actions = self.q_net(next_obs).argmax(dim=1, keepdim=True)
            next_q = self.target_net(next_obs).gather(1, next_actions).squeeze(1)
            target = rewards + self.gamma * (1.0 - dones) * next_q

        loss = F.smooth_l1_loss(q_vals, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), 10.0)
        self.optimizer.step()

        # Soft Polyak target update
        with torch.no_grad():
            for p, tp in zip(self.q_net.parameters(), self.target_net.parameters()):
                tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)

        loss_val = float(loss.item())
        self.ema_loss = loss_val if self.updates_total == 0 else (0.95 * self.ema_loss + 0.05 * loss_val)
        self.updates_total += 1
        return loss_val

    def live_avg_score(self) -> float:
        if not self.recent_scores:
            return 0.0
        return sum(self.recent_scores) / len(self.recent_scores)

    def publish_weights(self, client) -> None:
        payload = {
            "mode": "online_dqn",
            "frame_skip": self.frame_skip,
            "avg_score": round(self.live_avg_score(), 2),
            "max_score": self.best_live_score,
            "updates": self.updates_total,
            "transitions": self.transitions_total,
            "wasm_ver": self.current_wasm_ver or "unknown",
            "promoted_at": time.time(),
            "run_id": f"online-{self.updates_total}",
            "layers": self.q_net.export_layers(),
        }
        client.set(LATEST_WEIGHTS_KEY, json.dumps(payload))
        self.weights_published += 1


def start_metrics_server(learner: OnlineLearner, port: int) -> HTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/healthz":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
                return
            if self.path == "/metrics":
                body = (
                    "# HELP flappy_online_rl_transitions_total Total live browser transitions consumed.\n"
                    "# TYPE flappy_online_rl_transitions_total counter\n"
                    f"flappy_online_rl_transitions_total {learner.transitions_total}\n"
                    "# HELP flappy_online_rl_updates_total Total online Double-DQN gradient updates.\n"
                    "# TYPE flappy_online_rl_updates_total counter\n"
                    f"flappy_online_rl_updates_total {learner.updates_total}\n"
                    "# HELP flappy_online_rl_buffer_size Current transitions in online replay buffer.\n"
                    "# TYPE flappy_online_rl_buffer_size gauge\n"
                    f"flappy_online_rl_buffer_size {learner.buffer.size}\n"
                    "# HELP flappy_online_rl_loss Exponential moving average Huber loss.\n"
                    "# TYPE flappy_online_rl_loss gauge\n"
                    f"flappy_online_rl_loss {learner.ema_loss:.6f}\n"
                    "# HELP flappy_online_rl_live_avg_score Rolling 25-episode average score from live Chromium actors.\n"
                    "# TYPE flappy_online_rl_live_avg_score gauge\n"
                    f"flappy_online_rl_live_avg_score {learner.live_avg_score():.2f}\n"
                    "# HELP flappy_online_rl_live_max_score Best live episode score observed by online learner.\n"
                    "# TYPE flappy_online_rl_live_max_score gauge\n"
                    f"flappy_online_rl_live_max_score {learner.best_live_score}\n"
                    "# HELP flappy_online_rl_weights_published_total Live weight broadcasts to Redis.\n"
                    "# TYPE flappy_online_rl_weights_published_total counter\n"
                    f"flappy_online_rl_weights_published_total {learner.weights_published}\n"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    srv = HTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    redis_url = get_redis_url()
    metrics_port = int(os.environ.get("METRICS_PORT", "8090"))
    capacity = int(os.environ.get("REPLAY_CAPACITY", "80000"))
    min_buffer = int(os.environ.get("MIN_BUFFER", "1000"))
    batch_size = int(os.environ.get("BATCH_SIZE", "128"))
    lr = float(os.environ.get("LEARNING_RATE", "0.00015"))
    utd_ratio = float(os.environ.get("UTD_RATIO", "1.0"))
    publish_every = float(os.environ.get("PUBLISH_SECONDS", "20.0"))

    learner = OnlineLearner(
        capacity=capacity,
        batch_size=batch_size,
        lr=lr,
        min_buffer=min_buffer,
    )
    start_metrics_server(learner, metrics_port)

    client = connect_redis(redis_url)
    learner.warm_start_from_redis(client)
    print(
        f"Online Double-DQN learner running (metrics=:{metrics_port}, min_buffer={min_buffer}, "
        f"capacity={capacity}, lr={lr}, utd={utd_ratio}, publish_every={publish_every}s)"
    )

    running = True

    def _stop(_sig, _frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    last_publish = time.time()
    last_log = time.time()
    updates_since_publish = 0

    while running:
        try:
            # Drain up to 256 live transitions per loop from Redis list
            raw_items = client.lpop(TRANSITIONS_KEY, 256)
            ingested = 0
            if raw_items:
                if not isinstance(raw_items, list):
                    raw_items = [raw_items]
                for raw in raw_items:
                    try:
                        text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                        if learner.ingest_transition(json.loads(text)):
                            ingested += 1
                    except Exception:
                        continue

            if ingested > 0 and learner.buffer.size >= min_buffer:
                steps = max(1, min(64, int(round(ingested * utd_ratio))))
                for _ in range(steps):
                    if learner.train_step() is not None:
                        updates_since_publish += 1

            now = time.time()
            if updates_since_publish >= 20 and (now - last_publish) >= publish_every:
                learner.publish_weights(client)
                print(
                    f"[online-dqn] Published live weights #{learner.weights_published}: "
                    f"updates={learner.updates_total}, transitions={learner.transitions_total}, "
                    f"buf={learner.buffer.size}, loss={learner.ema_loss:.4f}, "
                    f"live_avg={learner.live_avg_score():.2f}, best={learner.best_live_score}"
                )
                last_publish = now
                updates_since_publish = 0

            if now - last_log >= 30.0:
                last_log = now
                print(
                    f"[online-dqn] status: transitions={learner.transitions_total}, "
                    f"buf={learner.buffer.size}/{capacity}, updates={learner.updates_total}, "
                    f"loss={learner.ema_loss:.4f}, live_avg={learner.live_avg_score():.2f}, "
                    f"best={learner.best_live_score}, ver={learner.current_wasm_ver}"
                )

            if ingested == 0:
                time.sleep(0.25)
        except Exception as exc:
            print(f"[online-dqn] Loop error ({exc}); retrying in 2s...")
            time.sleep(2.0)
            try:
                client = connect_redis(redis_url)
            except Exception:
                pass

    print("Online Double-DQN learner stopped cleanly.")


if __name__ == "__main__":
    main()
