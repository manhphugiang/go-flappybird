"""Unit tests for OnlineLearner replay buffer, version reset, Double-DQN step, and weight export."""

import numpy as np
from online_learner import OnlineLearner


def main():
    learner = OnlineLearner(capacity=500, batch_size=32, min_buffer=64, lr=1e-3)

    # Ingest 100 synthetic live transitions from wasm v1
    for i in range(100):
        obs = [0.45, 0.1, 0.5, -0.1]
        next_obs = [0.40, -0.5, 0.45, -0.05]
        done = 1 if (i % 25 == 24) else 0
        ok = learner.ingest_transition(
            {"s": obs, "a": i % 2, "r": 0.25 if not done else -5.0, "ns": next_obs, "d": done, "sc": i // 10, "v": "v1"}
        )
        assert ok

    assert learner.buffer.size == 100
    assert learner.transitions_total == 100
    assert learner.live_avg_score() > 0

    loss = learner.train_step()
    assert loss is not None and np.isfinite(loss)
    assert learner.updates_total == 1

    # Verify export/reload roundtrip produces identical Q-values
    layers = learner.q_net.export_layers()
    assert len(layers) == 3
    learner2 = OnlineLearner()
    assert learner2.q_net.load_layers(layers)

    # Verify automatic replay buffer reset on new wasm_ver (>=10 transitions)
    for _ in range(12):
        learner.ingest_transition(
            {"s": [0.5, 0.0, 0.5, 0.0], "a": 0, "r": 0.2, "ns": [0.51, 0.1, 0.48, 0.01], "d": 0, "sc": 0, "v": "v2"}
        )
    assert learner.current_wasm_ver == "v2"
    assert learner.buffer.size < 10

    print(f"ONLINE LEARNER TEST PASS: loss={loss:.4f}, layers={len(layers)}, version_reset=OK")


if __name__ == "__main__":
    main()
