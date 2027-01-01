"""Unit tests for Rainbow-Lite learner: LayerNorm+LeakyReLU JS argmax parity, SumTree PER, Shrink-and-Perturb, and rollback."""

import copy
import numpy as np
import torch
from online_learner import OnlineLearner, RainbowLiteQNet


class DummyRedis:
    def __init__(self):
        self.data = {}

    def set(self, k, v):
        self.data[k] = v


def js_rainbow_forward(obs, layers):
    """Exact mirror of play_browser.py dqnForward() including LayerNorm and LeakyReLU."""
    x = np.array(obs, dtype=np.float32)
    for layer in layers:
        w = np.array(layer["w"], dtype=np.float32)
        b = np.array(layer["b"], dtype=np.float32)
        out = x @ w.T + b
        if layer.get("ln_w") is not None and layer.get("ln_b") is not None:
            mean = float(out.mean())
            vr = float(((out - mean) ** 2).mean())
            inv_std = 1.0 / np.sqrt(vr + 1e-5)
            ln_w = np.array(layer["ln_w"], dtype=np.float32)
            ln_b = np.array(layer["ln_b"], dtype=np.float32)
            out = ln_w * ((out - mean) * inv_std) + ln_b
        act = layer.get("act")
        if act == "leaky_relu":
            slope = float(layer.get("slope", 0.01))
            out = np.where(out < 0, out * slope, out)
        elif layer.get("relu") or act == "relu":
            out = np.maximum(0.0, out)
        x = out
    return x


def main():
    learner = OnlineLearner(capacity=500, batch_size=32, min_buffer=64, lr=3.0e-4, obs_dim=5, hidden=256)
    learner.rollback_cooldown_updates = 2
    rdb = DummyRedis()

    # Publish weight_ver=1 and snapshot exact weights
    learner.publish_weights(rdb)
    assert learner.weights_published == 1
    snap_v1 = copy.deepcopy(learner.q_net.state_dict())

    # Mutate q_net to simulate async drift
    with torch.no_grad():
        for p in learner.q_net.parameters():
            p.add_(0.5)

    # Ingest 120 transitions (12 greedy episodes under wv=1, 1 outlier=199, rest=64)
    for i in range(120):
        obs = [0.45, 0.1, 0.5, -0.1, 0.45]
        next_obs = [0.40, -0.5, 0.45, -0.05, 0.45]
        done = 1 if (i % 10 == 9) else 0
        ep_idx = i // 10
        ep_score = 199 if ep_idx == 0 else 64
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
                "v": "v5",
            }
        )
        assert ok

    assert abs(learner.best_champion_avg - 64.0) < 1e-6, f"Expected trimmed avg 64.0, got {learner.best_champion_avg}"
    assert learner.current_lr <= 1.5e-4
    for k in snap_v1:
        assert torch.allclose(learner.best_champion_sd[k], snap_v1[k]), f"Async weight mismatch on {k}!"

    # Run 3 PER SumTree training steps
    loss = learner.train_step()
    assert loss is not None and np.isfinite(loss)
    learner.train_step()
    learner.train_step()
    assert learner.updates_total == 3

    # Verify RainbowLiteQNet exported layers match full PyTorch forward argmax across 50 random states
    layers = learner.q_net.export_layers()
    assert len(layers) == 3
    for _ in range(50):
        test_obs = np.random.uniform(-1, 1, size=(5,)).astype(np.float32)
        with torch.no_grad():
            q_full = learner.q_net(torch.from_numpy(test_obs).unsqueeze(0))[0].numpy()
        a_js = js_rainbow_forward(test_obs, layers)
        assert int(np.argmax(q_full)) == int(np.argmax(a_js)), f"JS parity mismatch: {q_full} vs {a_js}"

    # Verify full Rainbow-Lite state JSON roundtrip
    full_state = learner.q_net.export_full_state()
    net2 = RainbowLiteQNet(obs_dim=5, hidden=256)
    assert net2.load_full_state(full_state)

    # Trigger rollback #1 with 12 low greedy episodes
    for _ in range(12):
        learner.ingest_transition(
            {"s": [0.5, 0, 0.5, 0, 0], "a": 0, "r": -5.0, "ns": [0.5, 0, 0.5, 0, 0], "d": 1, "sc": 3, "g": 1, "wv": 1, "v": "v5"}
        )
    assert learner.rollbacks_total == 1
    assert learner.force_publish is True
    assert abs(learner.best_champion_avg - 64.0 * 0.85) < 1e-6

    # Verify cooldown blocks immediate second rollback
    for _ in range(12):
        learner.ingest_transition(
            {"s": [0.5, 0, 0.5, 0, 0], "a": 0, "r": -5.0, "ns": [0.5, 0, 0.5, 0, 0], "d": 1, "sc": 3, "g": 1, "wv": 1, "v": "v5"}
        )
    assert learner.rollbacks_total == 1

    # Verify Shrink-and-Perturb + fresh optimizer + buffer clear on new wasm_ver
    before_wmax = learner.max_weight_abs()
    for _ in range(12):
        learner.ingest_transition(
            {"s": [0.5, 0, 0.5, 0, 0], "a": 0, "r": 0.2, "ns": [0.51, 0.1, 0.48, 0.01, 0], "d": 0, "sc": 0, "g": 0, "wv": 1, "v": "v6"}
        )
    assert learner.current_wasm_ver == "v6"
    assert learner.buffer.size < 10
    assert learner.best_champion_avg == 0.0
    assert learner.current_lr == learner.base_lr
    assert learner.max_weight_abs() < before_wmax + 1.0

    print(
        f"RAINBOW-LITE TEST PASS: loss={loss:.4f}, js_ln_leaky_parity=OK(50/50), "
        f"sumtree_per=OK, shrink_perturb_reset=OK, versioned_rollback=OK"
    )


if __name__ == "__main__":
    main()
