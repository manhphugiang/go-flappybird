"""Continuous Online Rainbow-Lite Learner (Dueling Double-DQN + LayerNorm + LeakyReLU + SumTree PER + Champion Rollback)."""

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
LEAKY_SLOPE = 0.01


class RainbowLiteQNet(nn.Module):
    """Continual-RL Dueling Double-DQN: 5 -> 256 (LayerNorm+LeakyReLU) -> 256 (LayerNorm+LeakyReLU) -> V(1)+A(2).

    LayerNorm bounds activations and prevents weight-norm explosion over millions of steps;
    LeakyReLU eliminates dormant/dead neurons when game physics change.
    Because argmax_a [V(s) + A(s,a) - mean(A(s))] == argmax_a A(s,a), exporting
    [fc1+ln1, fc2+ln2, adv] yields bit-for-bit identical greedy actions in browser JS (~0.08ms).
    """

    def __init__(self, obs_dim: int = OBS_DIM, hidden: int = 256, n_actions: int = 2):
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden = hidden
        self.fc1 = nn.Linear(obs_dim, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.ln2 = nn.LayerNorm(hidden)
        self.val = nn.Linear(hidden, 1)
        self.adv = nn.Linear(hidden, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.leaky_relu(self.ln1(self.fc1(x)), negative_slope=LEAKY_SLOPE)
        z = F.leaky_relu(self.ln2(self.fc2(z)), negative_slope=LEAKY_SLOPE)
        v = self.val(z)
        a = self.adv(z)
        return v + a - a.mean(dim=-1, keepdim=True)

    def export_layers(self) -> list[dict]:
        """Export [fc1+ln1, fc2+ln2, adv] for zero-lag synchronous browser JS inference."""
        return [
            {
                "w": self.fc1.weight.detach().cpu().float().tolist(),
                "b": self.fc1.bias.detach().cpu().float().tolist(),
                "ln_w": self.ln1.weight.detach().cpu().float().tolist(),
                "ln_b": self.ln1.bias.detach().cpu().float().tolist(),
                "act": "leaky_relu",
                "slope": LEAKY_SLOPE,
            },
            {
                "w": self.fc2.weight.detach().cpu().float().tolist(),
                "b": self.fc2.bias.detach().cpu().float().tolist(),
                "ln_w": self.ln2.weight.detach().cpu().float().tolist(),
                "ln_b": self.ln2.bias.detach().cpu().float().tolist(),
                "act": "leaky_relu",
                "slope": LEAKY_SLOPE,
            },
            {
                "w": self.adv.weight.detach().cpu().float().tolist(),
                "b": self.adv.bias.detach().cpu().float().tolist(),
                "act": "linear",
            },
        ]

    def export_full_state(self) -> dict:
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

    def shrink_and_perturb(self, shrink: float = 0.2) -> None:
        """Restore continual-RL plasticity on game updates (Ash & Adams, NeurIPS 2020)."""
        fresh = RainbowLiteQNet(obs_dim=self.obs_dim, hidden=self.hidden, n_actions=self.adv.out_features)
        with torch.no_grad():
            for (name, p), (_, fp) in zip(self.named_parameters(), fresh.named_parameters()):
                if "ln" in name:
                    p.copy_(fp)
                else:
                    p.mul_(shrink).add_(fp, alpha=(1.0 - shrink))


# Backwards-compatible aliases
DuelingQNet = RainbowLiteQNet
QNet = RainbowLiteQNet


class PrioritizedReplayBuffer:
    """Vectorized O(B log N) SumTree Prioritized Experience Replay (PER) buffer."""

    def __init__(self, capacity: int = 100_000, obs_dim: int = OBS_DIM, alpha: float = 0.6):
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.alpha = alpha

        # Next power of 2 for fast vectorized binary tree traversal
        tree_cap = 1
        while tree_cap < capacity:
            tree_cap <<= 1
        self.tree_cap = tree_cap
        self.tree_depth = int(tree_cap.bit_length() - 1)
        self.tree = np.zeros(2 * tree_cap, dtype=np.float64)

        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity,), dtype=np.int64)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.dones = np.zeros((capacity,), dtype=np.float32)

        self.ptr = 0
        self.size = 0
        self.max_priority = 1.0

    def clear(self) -> None:
        self.tree.fill(0.0)
        self.ptr = 0
        self.size = 0
        self.max_priority = 1.0

    def _set_leaf(self, data_idx: int, value: float) -> None:
        node = data_idx + self.tree_cap
        delta = value - self.tree[node]
        self.tree[node] = value
        node >>= 1
        while node >= 1:
            self.tree[node] += delta
            node >>= 1

    def add(self, obs, action: int, reward: float, next_obs, done: bool) -> None:
        idx = self.ptr
        self.obs[idx] = obs
        self.actions[idx] = int(action)
        self.rewards[idx] = float(reward)
        self.next_obs[idx] = next_obs
        self.dones[idx] = 1.0 if done else 0.0
        self._set_leaf(idx, self.max_priority ** self.alpha)

        self.ptr = (idx + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1

    def sample(self, batch_size: int, beta: float = 0.4):
        total = float(self.tree[1])
        if total <= 0.0:
            indices = np.random.randint(0, self.size, size=batch_size)
            weights = np.ones(batch_size, dtype=np.float32)
        else:
            # Stratified sampling across [0, total)
            seg = total / batch_size
            targets = (np.arange(batch_size, dtype=np.float64) + np.random.random(batch_size)) * seg
            nodes = np.ones(batch_size, dtype=np.int64)
            for _ in range(self.tree_depth):
                left = nodes << 1
                left_vals = self.tree[left]
                go_right = targets > left_vals
                targets = np.where(go_right, targets - left_vals, targets)
                nodes = np.where(go_right, left + 1, left)
            indices = np.clip(nodes - self.tree_cap, 0, self.size - 1)
            leaf_vals = np.maximum(self.tree[indices + self.tree_cap], 1e-12)
            probs = leaf_vals / total
            weights = (self.size * probs) ** (-beta)
            weights = (weights / np.maximum(weights.max(), 1e-12)).astype(np.float32)

        return (
            indices,
            torch.from_numpy(self.obs[indices]),
            torch.from_numpy(self.actions[indices]),
            torch.from_numpy(self.rewards[indices]),
            torch.from_numpy(self.next_obs[indices]),
            torch.from_numpy(self.dones[indices]),
            torch.from_numpy(weights),
        )

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray) -> None:
        priorities = np.abs(td_errors) + 1e-3
        local_max = float(priorities.max())
        if local_max > self.max_priority:
            self.max_priority = min(local_max, 50.0)
        vals = np.minimum(priorities, 50.0) ** self.alpha
        for idx, val in zip(indices, vals):
            self._set_leaf(int(idx), float(val))


class OnlineLearner:
    """Continuous Rainbow-Lite learner trained purely on live Chromium transitions."""

    def __init__(
        self,
        capacity: int = 100_000,
        batch_size: int = 128,
        lr: float = 3.0e-4,
        weight_decay: float = 1e-4,
        gamma: float = 0.99,
        target_update_interval: int = 500,
        min_buffer: int = 2_000,
        frame_skip: int = FRAME_SKIP,
        obs_dim: int = OBS_DIM,
        hidden: int = 256,
        per_alpha: float = 0.6,
    ):
        self.obs_dim = obs_dim
        self.hidden = hidden
        self.buffer = PrioritizedReplayBuffer(capacity=capacity, obs_dim=obs_dim, alpha=per_alpha)
        self.batch_size = batch_size
        self.base_lr = lr
        self.current_lr = lr
        self.weight_decay = weight_decay
        self.gamma = gamma
        self.target_update_interval = max(1, int(target_update_interval))
        self.min_buffer = min_buffer
        self.frame_skip = frame_skip

        self.q_net = RainbowLiteQNet(obs_dim=obs_dim, hidden=hidden)
        self.target_net = RainbowLiteQNet(obs_dim=obs_dim, hidden=hidden)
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

    def _reset_optimizer(self, lr: float | None = None) -> None:
        if lr is not None:
            self.current_lr = float(lr)
        self.optimizer = torch.optim.AdamW(
            self.q_net.parameters(), lr=self.current_lr, weight_decay=self.weight_decay
        )

    def warm_start_from_redis(self, client) -> bool:
        try:
            raw = client.get(CHAMPION_STATE_KEY)
            if not raw:
                return False
            payload = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else str(raw))
            if (
                payload.get("arch") != "rainbow_lite"
                or int(payload.get("obs_dim", 0)) != self.obs_dim
                or int(payload.get("hidden", 0)) != self.hidden
            ):
                print(
                    f"Skipping incompatible Redis champion state (arch={payload.get('arch')}, "
                    f"obs_dim={payload.get('obs_dim')}, hidden={payload.get('hidden')}); "
                    f"starting fresh Rainbow-Lite ({self.obs_dim}->{self.hidden}->{self.hidden})."
                )
                return False
            state_json = payload.get("state")
            if state_json and self.q_net.load_full_state(state_json):
                self.target_net.load_state_dict(self.q_net.state_dict())
                self.best_champion_avg = float(payload.get("champion_avg", 0.0))
                self.best_champion_sd = copy.deepcopy(self.q_net.state_dict())
                self.current_wasm_ver = payload.get("wasm_ver")
                if self.best_champion_avg >= 120.0:
                    self._set_lr(min(self.current_lr, 1.0e-4))
                elif self.best_champion_avg >= 60.0:
                    self._set_lr(min(self.current_lr, 1.5e-4))
                print(
                    f"Warm-started Rainbow-Lite from Redis champion state "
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
            scores = scores[:-1]
        return sum(scores) / len(scores)

    def _update_champion_ratchet(self, ep_score: int, weight_ver: int) -> None:
        self.greedy_episodes.append((ep_score, weight_ver))
        self.greedy_eps_since_rollback += 1
        if len(self.greedy_episodes) < 10:
            return

        ga = self._trimmed_greedy_avg()
        if ga > self.best_champion_avg:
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
                if ga >= 120.0 and self.current_lr > 1.0e-4:
                    self._set_lr(1.0e-4)
                    print(
                        f"[rainbow-lite] New trimmed greedy champion avg={ga:.2f} >= 120; "
                        f"stepping lr down to {self.current_lr:.1e}"
                    )
                elif ga >= 60.0 and self.current_lr > 1.5e-4:
                    self._set_lr(1.5e-4)
                    print(
                        f"[rainbow-lite] New trimmed greedy champion avg={ga:.2f} >= 60; "
                        f"stepping lr down to {self.current_lr:.1e}"
                    )
        elif (
            self.best_champion_sd is not None
            and self.best_champion_avg >= 25.0
            and self.greedy_eps_since_rollback >= 12
            and (self.updates_total - self.updates_at_last_rollback) >= self.rollback_cooldown_updates
            and ga < 0.45 * self.best_champion_avg
        ):
            self.q_net.load_state_dict(copy.deepcopy(self.best_champion_sd))
            self.target_net.load_state_dict(copy.deepcopy(self.best_champion_sd))
            old_champ = self.best_champion_avg
            self.best_champion_avg *= 0.85
            self._reset_optimizer(max(8.0e-5, self.current_lr * 0.80))
            self.greedy_episodes.clear()
            self.greedy_eps_since_rollback = 0
            self.updates_at_last_rollback = self.updates_total
            self.rollbacks_total += 1
            self.force_publish = True
            print(
                f"[rainbow-lite] ROLLBACK #{self.rollbacks_total}: trimmed greedy avg dipped to {ga:.2f} "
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
                    f"applying Shrink-and-Perturb + fresh optimizer & clearing stale PER buffer ({self.buffer.size} items)!"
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
                self.q_net.shrink_and_perturb(shrink=0.2)
                self.target_net.load_state_dict(self.q_net.state_dict())
                self._reset_optimizer(self.base_lr)
                self.force_publish = True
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

    def per_beta(self) -> float:
        return min(1.0, 0.4 + 0.6 * (self.updates_total / 100_000.0))

    def train_step(self) -> float | None:
        if self.buffer.size < max(self.min_buffer, self.batch_size):
            return None

        indices, obs, actions, rewards, next_obs, dones, is_weights = self.buffer.sample(
            self.batch_size, beta=self.per_beta()
        )
        q_vals = self.q_net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_actions = self.q_net(next_obs).argmax(dim=1, keepdim=True)
            next_q = self.target_net(next_obs).gather(1, next_actions).squeeze(1)
            target = (rewards + self.gamma * (1.0 - dones) * next_q).clamp(-10.0, 90.0)

        td_errors = (q_vals - target).detach().cpu().numpy()
        self.buffer.update_priorities(indices, td_errors)

        per_item_loss = F.smooth_l1_loss(q_vals, target, reduction="none")
        loss = (is_weights * per_item_loss).mean()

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
            "mode": "rainbow_lite",
            "arch": "rainbow_lite",
            "obs_dim": self.obs_dim,
            "hidden": self.hidden,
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
            "run_id": f"rainbow-{self.updates_total}",
            "layers": self.q_net.export_layers(),
        }
        client.set(LATEST_WEIGHTS_KEY, json.dumps(payload))
        if self.champion_dirty and self.best_champion_sd is not None:
            tmp = RainbowLiteQNet(obs_dim=self.obs_dim, hidden=self.hidden)
            tmp.load_state_dict(self.best_champion_sd)
            champ_payload = {
                "arch": "rainbow_lite",
                "obs_dim": self.obs_dim,
                "hidden": self.hidden,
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
                    "# HELP flappy_online_rl_updates_total Total online Rainbow-Lite gradient updates.\n"
                    "# TYPE flappy_online_rl_updates_total counter\n"
                    f"flappy_online_rl_updates_total {learner.updates_total}\n"
                    "# HELP flappy_online_rl_buffer_size Current transitions in PER SumTree replay buffer.\n"
                    "# TYPE flappy_online_rl_buffer_size gauge\n"
                    f"flappy_online_rl_buffer_size {learner.buffer.size}\n"
                    "# HELP flappy_online_rl_loss Exponential moving average IS-weighted Huber loss.\n"
                    "# TYPE flappy_online_rl_loss gauge\n"
                    f"flappy_online_rl_loss {learner.ema_loss:.6f}\n"
                    "# HELP flappy_online_rl_live_avg_score Rolling 25-episode average score across all live actors.\n"
                    "# TYPE flappy_online_rl_live_avg_score gauge\n"
                    f"flappy_online_rl_live_avg_score {learner.live_avg_score():.2f}\n"
                    "# HELP flappy_online_rl_greedy_avg_score Trimmed rolling 12-episode average score of greedy ai_dqn_bot.\n"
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
    hidden = int(os.environ.get("HIDDEN_DIM", "256"))
    lr = float(os.environ.get("LEARNING_RATE", "0.0003"))
    utd_ratio = float(os.environ.get("UTD_RATIO", "0.35"))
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
        hidden=hidden,
    )
    start_metrics_server(learner, metrics_port)

    client = connect_redis(redis_url)
    learner.warm_start_from_redis(client)
    print(
        f"Online Rainbow-Lite learner running (metrics=:{metrics_port}, arch=Dueling+LN+LeakyReLU+PER, "
        f"obs_dim={learner.obs_dim}, hidden={hidden}, frame_skip={frame_skip}, min_buffer={min_buffer}, "
        f"capacity={capacity}, lr={lr}, utd={utd_ratio}, target_update={target_update}, publish_every={publish_every}s)"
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
                    f"[rainbow-lite] Published live weights #{learner.weights_published}: "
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
                    f"[rainbow-lite] status: transitions={learner.transitions_total}, "
                    f"buf={learner.buffer.size}/{capacity}, updates={learner.updates_total}, "
                    f"loss={learner.ema_loss:.4f}, greedy_avg={learner.greedy_avg_score():.2f}, "
                    f"champ={learner.best_champion_avg:.2f}, best={learner.best_live_score}, "
                    f"rb={learner.rollbacks_total}, wmax={learner.max_weight_abs():.2f}, ver={learner.current_wasm_ver}"
                )

            if ingested == 0:
                time.sleep(0.25)
        except Exception as exc:
            print(f"[rainbow-lite] Loop error ({exc}); retrying in 2s...")
            time.sleep(2.0)
            try:
                client = connect_redis(redis_url)
            except Exception:
                pass

    print("Online Rainbow-Lite learner stopped cleanly.")


if __name__ == "__main__":
    main()
