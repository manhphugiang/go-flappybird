"""Unit tests for OnlineLearner Dueling Double-DQN, JS argmax parity, champion rollback, and version reset."""

import numpy as np
import torch
from online_learner import DuelingQNet, OnlineLearner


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

    # Ingest 100 synthetic 5-dim live transitions from wasm v1
    for i in range(100):
        obs = [0.45, 0.1, 0.5, -0.1, 0.25]
        next_obs = [0.40, -0.5, 0.45, -0.05, 0.25]
        done = 1 if (i % 10 == 9) else 0
        ok = learner.ingest_transition(
            {
                "s": obs,
                "a": i % 2,
                "r": 0.20 if not done else -5.0,
                "ns": next_obs,
                "d": done,
                "sc": 30 if done else 0,
                "g": 1,
                "v": "v3",
            }
        )
        assert ok

    assert learner.buffer.size == 100
    assert learner.transitions_total == 100
    assert learner.best_champion_avg >= 25.0
    assert learner.current_lr <= 1.0e-4

    loss = learner.train_step()
    assert loss is not None and np.isfinite(loss)
    assert learner.updates_total == 1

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

    # Verify Champion Rollback triggers if greedy actor collapses below 45% of champion
    for _ in range(8):
        learner.ingest_transition(
            {"s": [0.5, 0, 0.5, 0, 0], "a": 0, "r": -5.0, "ns": [0.5, 0, 0.5, 0, 0], "d": 1, "sc": 2, "g": 1, "v": "v3"}
        )
    assert learner.rollbacks_total == 1

    # Verify automatic replay buffer & champion reset on new wasm_ver (>=10 transitions)
    for _ in range(12):
        learner.ingest_transition(
            {"s": [0.5, 0, 0.5, 0, 0], "a": 0, "r": 0.2, "ns": [0.51, 0.1, 0.48, 0.01, 0], "d": 0, "sc": 0, "g": 0, "v": "v4"}
        )
    assert learner.current_wasm_ver == "v4"
    assert learner.buffer.size < 10
    assert learner.best_champion_avg == 0.0

    print(
        f"ONLINE LEARNER TEST PASS: loss={loss:.4f}, dueling_js_parity=OK, "
        f"champion_rollback=OK, version_reset=OK"
    )


if __name__ == "__main__":
    main()
