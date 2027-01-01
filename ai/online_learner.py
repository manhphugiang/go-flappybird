"""Continuous Online Dueling Double-DQN Learner (Ape-X Lite) with Live Champion Rollback Ratchet."""

from __future__ import annotations

import copy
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

from flappy_env import FRAME_SKIP, OBS_DIM
from redis_store import LATEST_WEIGHTS_KEY, connect_redis, get_redis_url

TRANSITIONS_KEY = "flappy:rl:transitions"
CHAMPION_STATE_KEY = "flappy:dqn:champion:state"


class DuelingQNet(nn.Module):
    """Dueling Double-DQN network (5 -> 128 -> 128 -> V(1) + A(2)).

    Because argmax_a [V(s) + A(s, a) - mean(A(s))] == argmax_a A(s, a), exporting
    [fc1, fc2, adv_head] produces bit-for-bit identical greedy actions in the browser's
    0.04ms synchronous JS MLP forward pass with zero extra ops.
    """

    def __init__(self, obs_dim: int = OBS_DIM, hidden: int = 128, n_actions: int = 2):
        super().__init__()
        self.obs_dim = obs_dim
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.val = nn.Linear(hidden, 1)
        self.adv = nn.Linear(hidden, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.trunk(x)
        v = self.val(z)
        a = self.adv(z)
        return v + a - a.mean(dim=-1, keepdim=True)

    def export_layers(self) -> list[dict]:
        """Export [fc1, fc2, adv] for synchronous browser JS argmax inference."""
        linears = [m for m in self.trunk if isinstance(m, nn.Linear)] + [self.adv]
        return [
            {
                "w": layer.weight.detach().cpu().float().tolist(),
                "b": layer.bias.detach().cpu().float().tolist(),
                "relu": idx < len(linears) - 1,
            }
            for idx, layer in enumerate(linears)
        ]

    def export_full_state(self) -> dict:
        """Serialize full Dueling state (trunk + val + adv) to JSON for lossless Redis resume."""
        return {k: v.detach().cpu().float().tolist() for k, v in self.state_dict().items()}

    def load_full_state(self, state_json: dict) -> bool:
        try:
            cur = self.state_dict()
            if set(state_json.keys()) != set(cur.keys()):
                return False
            loaded = {}
            for k, ref in cur.items():
                t = torch.tensor(state_json[k], dtype=torch.float32)
                if t.shape != ref.shape:
                    return False
                loaded[k] = t
            self.load_state_dict(loaded)
            return True
        except Exception:
            return False


# Keep alias for backwards compatibility in tests/tools
QNet = DuelingQNet


class RingReplayBuffer:
    """Fast fixed-capacity NumPy replay buffer for online DQN."""

    def __init__(self, capacity: int = 100_000, obs_dim: int = OBS_DIM):
        self.capacity = capacity
        self.obs_dim = obs_dim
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
    """Continuous Dueling Double-DQN learner trained purely on live Chromium transitions."""

    def __init__(
        self,
        capacity: int = 100_000,
        batch_size: int = 128,
        lr: float = 2.5e-4,
        weight_decay: float = 1e-4,
        gamma: float = 0.99,
        target_update_interval: int = 500,
        min_buffer: int = 2_000,
        frame_skip: int = FRAME_SKIP,
        obs_dim: int = OBS_DIM,
    ):
        self.obs_dim = obs_dim
        self.buffer = RingReplayBuffer(capacity=capacity, obs_dim=obs_dim)
        self.batch_size = batch_size
        self.base_lr = lr
        self.current_lr = lr
        self.gamma = gamma
        self.target_update_interval = max(1, int(target_update_interval))
        self.min_buffer = min_buffer
        self.frame_skip = frame_skip

        self.q_net = DuelingQNet(obs_dim=obs_dim)
        self.target_net = DuelingQNet(obs_dim=obs_dim)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = torch.optim.AdamW(
            self.q_net.parameters(), lr=lr, weight_decay=weight_decay
        )

        self.current_wasm_ver: str | None = None
        self.pending_ver: str | None = None
        self.pending_ver_count = 0

        self.transitions_total = 0
        self.updates_total = 0
        self.weights_published = 0
        self.ema_loss = 0.0

        self.recent_scores: deque[int] = deque(maxlen=25)
        self.greedy_episodes: deque[tuple[int, int]] = deque(maxlen=12)
        self.best_live_score = 0

        # Live Champion Rollback Ratchet (version-matched, trimmed-mean, cooldown-guarded)
        self.published_snapshots: dict[int, dict] = {}
        self.best_champion_avg = 0.0
        self.best_champion_sd: dict | None = None
        self.rollbacks_total = 0
        self.greedy_eps_since_rollback = 0
        self.updates_at_last_rollback = 0
        self.rollback_cooldown_updates = 1500
        self.champion_dirty = False
        self.force_publish = False

    def _set_lr(self, new_lr: float) -> None:
        self.current_lr = float(new_lr)
        for pg in self.optimizer.param_groups:
            pg["lr"] = self.current_lr

    def warm_start_from_redis(self, client) -> bool:
        try:
            raw = client.get(CHAMPION_STATE_KEY)
            if not raw:
                return False
            payload = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else str(raw))
            if int(payload.get("obs_dim", 0)) != self.obs_dim:
                print(
                    f"Skipping Redis champion state with obs_dim={payload.get('obs_dim')} "
                    f"(expected {self.obs_dim}); starting fresh Dueling Double-DQN."
                )
                return False
            state_json = payload.get("state")
            if state_json and self.q_net.load_full_state(state_json):
                self.target_net.load_state_dict(self.q_net.state_dict())
                self.best_champion_avg = float(payload.get("champion_avg", 0.0))
                self.best_champion_sd = copy.deepcopy(self.q_net.state_dict())
                self.current_wasm_ver = payload.get("wasm_ver")
                if self.best_champion_avg >= 30.0:
                    self._set_lr(min(self.current_lr, 1.2e-4))
                print(
                    f"Warm-started Dueling Double-DQN from Redis champion state "
                    f"(champ_avg={self.best_champion_avg:.2f}, lr={self.current_lr:.1e}, "
                    f"wasm_ver={self.current_wasm_ver})"
                )
                return True
        except Exception as exc:
            print(f"Warm-start skipped ({exc})")
        return False

    def _trimmed_greedy_avg(self) -> float:
        if not self.greedy_episodes:
            return 0.0
        scores = sorted(sc for sc, _ in self.greedy_episodes)
        if len(scores) >= 4:
            scores = scores[:-1]  # drop single top outlier so 1 lucky run cannot fake a champion
        return sum(scores) / len(scores)

    def _update_champion_ratchet(self, ep_score: int, weight_ver: int) -> None:
        self.greedy_episodes.append((ep_score, weight_ver))
        self.greedy_eps_since_rollback += 1
        if len(self.greedy_episodes) < 10:
            return

        ga = self._trimmed_greedy_avg()
        if ga > self.best_champion_avg:
            # Snapshot the EXACT published weight version that earned this score (zero async lag!)
            counts: dict[int, int] = {}
            for _, wv in self.greedy_episodes:
                if wv in self.published_snapshots:
                    counts[wv] = counts.get(wv, 0) + 1
            snap = None
            if counts:
                best_wv = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
                snap = self.published_snapshots[best_wv]
            elif weight_ver in self.published_snapshots:
                snap = self.published_snapshots[weight_ver]
            elif not self.published_snapshots:
                snap = self.q_net.state_dict()
            if snap is not None:
                self.best_champion_avg = ga
                self.best_champion_sd = copy.deepcopy(snap)
                self.champion_dirty = True
                if ga >= 30.0 and self.current_lr > 1.2e-4:
                    self._set_lr(1.2e-4)
                    print(
                        f"[online-dqn] New trimmed greedy champion avg={ga:.2f} >= 30; "
                        f"stepping lr down to {self.current_lr:.1e} for stability"
                    )
        elif (
            self.best_champion_sd is not None
            and self.best_champion_avg >= 18.0
            and self.greedy_eps_since_rollback >= 12
            and (self.updates_total - self.updates_at_last_rollback) >= self.rollback_cooldown_updates
            and ga < 0.45 * self.best_champion_avg
        ):
            self.q_net.load_state_dict(copy.deepcopy(self.best_champion_sd))
            self.target_net.load_state_dict(copy.deepcopy(self.best_champion_sd))
            old_champ = self.best_champion_avg
            self.best_champion_avg *= 0.85  # threshold decay prevents infinite rollback loops
            self._set_lr(max(8.0e-5, self.current_lr * 0.80))
            self.greedy_episodes.clear()
            self.greedy_eps_since_rollback = 0
            self.updates_at_last_rollback = self.updates_total
            self.rollbacks_total += 1
            self.force_publish = True
            print(
                f"[online-dqn] ROLLBACK #{self.rollbacks_total}: trimmed greedy avg dipped to {ga:.2f} "
                f"(<45% of champion {old_champ:.2f}); restored exact champion "
                f"(new thresh={self.best_champion_avg:.2f}, lr={self.current_lr:.1e})"
            )

    def ingest_transition(self, item: dict) -> bool:
        s = item.get("s")
        ns = item.get("ns")
        if not s or not ns or len(s) != self.obs_dim or len(ns) != self.obs_dim:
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
                    f"clearing stale replay buffer ({self.buffer.size} items) & champion ratchet!"
                )
                self.current_wasm_ver = ver
                self.pending_ver = None
                self.pending_ver_count = 0
                self.buffer.clear()
                self.recent_scores.clear()
                self.greedy_episodes.clear()
                self.published_snapshots.clear()
                self.best_champion_avg = 0.0
                self.best_champion_sd = None
                self.updates_at_last_rollback = self.updates_total
                self._set_lr(self.base_lr)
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
            if int(item.get("g", 0)) == 1:
                self._update_champion_ratchet(ep_score, int(item.get("wv", 0)))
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
            target = (rewards + self.gamma * (1.0 - dones) * next_q).clamp(-10.0, 80.0)

        loss = F.smooth_l1_loss(q_vals, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), 10.0)
        self.optimizer.step()

        self.updates_total += 1
        if self.updates_total % self.target_update_interval == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

        loss_val = float(loss.item())
        self.ema_loss = loss_val if self.updates_total == 1 else (0.95 * self.ema_loss + 0.05 * loss_val)
        return loss_val

    def live_avg_score(self) -> float:
        if not self.recent_scores:
            return 0.0
        return sum(self.recent_scores) / len(self.recent_scores)

    def greedy_avg_score(self) -> float:
        return self._trimmed_greedy_avg()

    def max_weight_abs(self) -> float:
        return max(float(p.detach().abs().max().item()) for p in self.q_net.parameters())

    def publish_weights(self, client) -> None:
        self.weights_published += 1
        wver = self.weights_published
        self.published_snapshots[wver] = copy.deepcopy(self.q_net.state_dict())
        for old_k in [k for k in self.published_snapshots if k < wver - 6]:
            del self.published_snapshots[old_k]

        display_avg = self.greedy_avg_score() if self.greedy_episodes else self.live_avg_score()
        payload = {
            "mode": "online_dueling_dqn",
            "obs_dim": self.obs_dim,
            "frame_skip": self.frame_skip,
            "weight_ver": wver,
            "avg_score": round(display_avg, 2),
            "champ_avg": round(self.best_champion_avg, 2),
            "max_score": self.best_live_score,
            "updates": self.updates_total,
            "transitions": self.transitions_total,
            "rollbacks": self.rollbacks_total,
            "wasm_ver": self.current_wasm_ver or "unknown",
            "promoted_at": time.time(),
            "run_id": f"online-{self.updates_total}",
            "layers": self.q_net.export_layers(),
        }
        client.set(LATEST_WEIGHTS_KEY, json.dumps(payload))
        if self.champion_dirty and self.best_champion_sd is not None:
            tmp = DuelingQNet(obs_dim=self.obs_dim)
            tmp.load_state_dict(self.best_champion_sd)
            champ_payload = {
                "obs_dim": self.obs_dim,
                "frame_skip": self.frame_skip,
                "champion_avg": round(self.best_champion_avg, 2),
                "wasm_ver": self.current_wasm_ver or "unknown",
                "saved_at": time.time(),
                "state": tmp.export_full_state(),
            }
            client.set(CHAMPION_STATE_KEY, json.dumps(champ_payload))
            self.champion_dirty = False
        self.force_publish = False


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
                    "# HELP flappy_online_rl_updates_total Total online Dueling Double-DQN gradient updates.\n"
                    "# TYPE flappy_online_rl_updates_total counter\n"
                    f"flappy_online_rl_updates_total {learner.updates_total}\n"
                    "# HELP flappy_online_rl_buffer_size Current transitions in online replay buffer.\n"
                    "# TYPE flappy_online_rl_buffer_size gauge\n"
                    f"flappy_online_rl_buffer_size {learner.buffer.size}\n"
                    "# HELP flappy_online_rl_loss Exponential moving average Huber loss.\n"
                    "# TYPE flappy_online_rl_loss gauge\n"
                    f"flappy_online_rl_loss {learner.ema_loss:.6f}\n"
                    "# HELP flappy_online_rl_live_avg_score Rolling 25-episode average score across all live actors.\n"
                    "# TYPE flappy_online_rl_live_avg_score gauge\n"
                    f"flappy_online_rl_live_avg_score {learner.live_avg_score():.2f}\n"
                    "# HELP flappy_online_rl_greedy_avg_score Rolling 8-episode average score of greedy ai_dqn_bot.\n"
                    "# TYPE flappy_online_rl_greedy_avg_score gauge\n"
                    f"flappy_online_rl_greedy_avg_score {learner.greedy_avg_score():.2f}\n"
                    "# HELP flappy_online_rl_champion_avg_score Best rolling greedy average snapshotted by champion ratchet.\n"
                    "# TYPE flappy_online_rl_champion_avg_score gauge\n"
                    f"flappy_online_rl_champion_avg_score {learner.best_champion_avg:.2f}\n"
                    "# HELP flappy_online_rl_live_max_score Best live episode score observed by online learner.\n"
                    "# TYPE flappy_online_rl_live_max_score gauge\n"
                    f"flappy_online_rl_live_max_score {learner.best_live_score}\n"
                    "# HELP flappy_online_rl_rollbacks_total Champion ratchet rollback count.\n"
                    "# TYPE flappy_online_rl_rollbacks_total counter\n"
                    f"flappy_online_rl_rollbacks_total {learner.rollbacks_total}\n"
                    "# HELP flappy_online_rl_lr Current AdamW learning rate.\n"
                    "# TYPE flappy_online_rl_lr gauge\n"
                    f"flappy_online_rl_lr {learner.current_lr:.8f}\n"
                    "# HELP flappy_online_rl_max_weight_abs Maximum absolute weight in Q-network.\n"
                    "# TYPE flappy_online_rl_max_weight_abs gauge\n"
                    f"flappy_online_rl_max_weight_abs {learner.max_weight_abs():.4f}\n"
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
    torch.set_num_threads(1)

    redis_url = get_redis_url()
    metrics_port = int(os.environ.get("METRICS_PORT", "8090"))
    capacity = int(os.environ.get("REPLAY_CAPACITY", "100000"))
    min_buffer = int(os.environ.get("MIN_BUFFER", "2000"))
    batch_size = int(os.environ.get("BATCH_SIZE", "128"))
    lr = float(os.environ.get("LEARNING_RATE", "0.00025"))
    utd_ratio = float(os.environ.get("UTD_RATIO", "0.33"))
    frame_skip = int(os.environ.get("FRAME_SKIP", str(FRAME_SKIP)))
    target_update = int(os.environ.get("TARGET_UPDATE_INTERVAL", "500"))
    publish_every = float(os.environ.get("PUBLISH_SECONDS", "20.0"))

    learner = OnlineLearner(
        capacity=capacity,
        batch_size=batch_size,
        lr=lr,
        min_buffer=min_buffer,
        frame_skip=frame_skip,
        target_update_interval=target_update,
    )
    start_metrics_server(learner, metrics_port)

    client = connect_redis(redis_url)
    learner.warm_start_from_redis(client)
    print(
        f"Online Dueling Double-DQN learner running (metrics=:{metrics_port}, obs_dim={learner.obs_dim}, "
        f"frame_skip={frame_skip}, min_buffer={min_buffer}, capacity={capacity}, lr={lr}, "
        f"utd={utd_ratio}, target_update={target_update}, publish_every={publish_every}s)"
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
            if learner.force_publish or (updates_since_publish >= 20 and (now - last_publish) >= publish_every):
                learner.publish_weights(client)
                print(
                    f"[online-dqn] Published live weights #{learner.weights_published}: "
                    f"updates={learner.updates_total}, transitions={learner.transitions_total}, "
                    f"buf={learner.buffer.size}, loss={learner.ema_loss:.4f}, "
                    f"greedy_avg={learner.greedy_avg_score():.2f}, champ={learner.best_champion_avg:.2f}, "
                    f"best={learner.best_live_score}, rb={learner.rollbacks_total}, "
                    f"lr={learner.current_lr:.1e}, wmax={learner.max_weight_abs():.2f}"
                )
                last_publish = now
                updates_since_publish = 0

            if now - last_log >= 30.0:
                last_log = now
                print(
                    f"[online-dqn] status: transitions={learner.transitions_total}, "
                    f"buf={learner.buffer.size}/{capacity}, updates={learner.updates_total}, "
                    f"loss={learner.ema_loss:.4f}, greedy_avg={learner.greedy_avg_score():.2f}, "
                    f"champ={learner.best_champion_avg:.2f}, best={learner.best_live_score}, "
                    f"rb={learner.rollbacks_total}, ver={learner.current_wasm_ver}"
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

    print("Online Dueling Double-DQN learner stopped cleanly.")


if __name__ == "__main__":
    main()
