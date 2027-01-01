"""Unit tests for OnlineLearner Dueling Double-DQN, JS argmax parity, versioned champion rollback, and cooldown."""

import copy
import numpy as np
import torch
from online_learner import DuelingQNet, OnlineLearner


class DummyRedis:
    def __init__(self):
        self.data = {}

    def set(self, k, v):
        self.data[k] = v


def js_mlp_forward(obs, layers):
    x = np.array(obs, dtype=np.float32)
    for layer in layers:
        w = np.array(layer["w"], dtype=np.float32)
        b = np.array(layer["b"], dtype=np.float32)
        x = x @ w.T + b
        if layer["relu"]:
            x = np.maximum(0.0, x)
    return x


def main():
    learner = OnlineLearner(capacity=500, batch_size=32, min_buffer=64, lr=2.5e-4, obs_dim=5)
    learner.rollback_cooldown_updates = 2
    rdb = DummyRedis()

    # Publish weight_ver=1 and remember its exact weights
    learner.publish_weights(rdb)
    assert learner.weights_published == 1
    snap_v1 = copy.deepcopy(learner.q_net.state_dict())

    # Mutate q_net to simulate async training drift AFTER publishing v1
    with torch.no_grad():
        for p in learner.q_net.parameters():
            p.add_(1.0)

    # Ingest 120 transitions (12 greedy episodes scored under wv=1, including 1 outlier of 99)
    for i in range(120):
        obs = [0.45, 0.1, 0.5, -0.1, 0.25]
        next_obs = [0.40, -0.5, 0.45, -0.05, 0.25]
        done = 1 if (i % 10 == 9) else 0
        ep_idx = i // 10
        ep_score = 99 if ep_idx == 0 else 32
        ok = learner.ingest_transition(
            {
                "s": obs,
                "a": i % 2,
                "r": 0.20 if not done else -5.0,
                "ns": next_obs,
                "d": done,
                "sc": ep_score if done else 0,
                "g": 1,
                "wv": 1,
                "v": "v3",
            }
        )
        assert ok

    # Trimmed mean drops the single 99 outlier -> should equal 32.0, NOT ~37.6!
    assert abs(learner.best_champion_avg - 32.0) < 1e-6, f"Expected trimmed avg 32.0, got {learner.best_champion_avg}"
    assert learner.current_lr <= 1.2e-4
    # Champion snapshot MUST match exact v1 weights (not drifted q_net!)
    for k in snap_v1:
        assert torch.allclose(learner.best_champion_sd[k], snap_v1[k]), f"Async weight mismatch on {k}!"

    # Run 2 training steps to satisfy rollback cooldown
    loss = learner.train_step()
    assert loss is not None and np.isfinite(loss)
    learner.train_step()
    assert learner.updates_total == 2

    # Verify DuelingQNet exported [fc1, fc2, adv] produces identical argmax to full Dueling Q(s,a)
    layers = learner.q_net.export_layers()
    assert len(layers) == 3
    for _ in range(20):
        test_obs = np.random.uniform(-1, 1, size=(5,)).astype(np.float32)
        with torch.no_grad():
            q_full = learner.q_net(torch.from_numpy(test_obs).unsqueeze(0))[0].numpy()
        a_js = js_mlp_forward(test_obs, layers)
        assert int(np.argmax(q_full)) == int(np.argmax(a_js))

    # Verify full Dueling state JSON roundtrip
    full_state = learner.q_net.export_full_state()
    net2 = DuelingQNet(obs_dim=5)
    assert net2.load_full_state(full_state)

    # Trigger rollback #1 with 12 low greedy episodes (<45% of 32.0)
    for _ in range(12):
        learner.ingest_transition(
            {"s": [0.5, 0, 0.5, 0, 0], "a": 0, "r": -5.0, "ns": [0.5, 0, 0.5, 0, 0], "d": 1, "sc": 2, "g": 1, "wv": 1, "v": "v3"}
        )
    assert learner.rollbacks_total == 1
    assert learner.force_publish is True
    assert abs(learner.best_champion_avg - 32.0 * 0.85) < 1e-6

    # Immediate 12 more low episodes WITHOUT passing cooldown MUST NOT trigger rollback #2!
    for _ in range(12):
        learner.ingest_transition(
            {"s": [0.5, 0, 0.5, 0, 0], "a": 0, "r": -5.0, "ns": [0.5, 0, 0.5, 0, 0], "d": 1, "sc": 2, "g": 1, "wv": 1, "v": "v3"}
        )
    assert learner.rollbacks_total == 1

    # Verify automatic replay buffer & champion reset on new wasm_ver (>=10 transitions)
    for _ in range(12):
        learner.ingest_transition(
            {"s": [0.5, 0, 0.5, 0, 0], "a": 0, "r": 0.2, "ns": [0.51, 0.1, 0.48, 0.01, 0], "d": 0, "sc": 0, "g": 0, "wv": 1, "v": "v4"}
        )
    assert learner.current_wasm_ver == "v4"
    assert learner.buffer.size < 10
    assert learner.best_champion_avg == 0.0

    print(
        f"ONLINE LEARNER TEST PASS: loss={loss:.4f}, exact_versioned_snapshot=OK, "
        f"trimmed_mean=OK, cooldown_decay=OK, dueling_js_parity=OK"
    )


if __name__ == "__main__":
    main()
