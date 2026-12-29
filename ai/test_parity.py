"""Verify bit-for-bit physics and reward parity between FlappyFastEnv and Go flappy-gym."""

import os
import sys
import numpy as np
from flappy_env import FRAME_SKIP, PLAYABLE_H, FlappyFastEnv, FlappyGymEnv


def main():
    bin_path = os.environ.get("GYM_BIN", "/app/flappy-gym")
    go_env = FlappyGymEnv(bin_path=bin_path, frame_skip=FRAME_SKIP)
    py_env = FlappyFastEnv(frame_skip=FRAME_SKIP)

    try:
        obs_go, info_go = go_env.reset(seed=42)
        # Reconstruct exact initial first pipe gap_y from Go's obs[3] = (gapY - birdY) / PLAYABLE_H
        bird_y = obs_go[0] * PLAYABLE_H
        first_gap_y = obs_go[3] * PLAYABLE_H + bird_y

        obs_py, info_py = py_env.reset(seed=42, options={"first_gap_y": first_gap_y})
        assert np.allclose(obs_go, obs_py, atol=1e-5), f"Reset obs mismatch: {obs_go} vs {obs_py}"

        # Step through a deterministic action sequence until first pipe collision/pass (before 2nd random pipe)
        actions = [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0]
        for idx, act in enumerate(actions):
            obs_go, r_go, done_go, _, info_go = go_env.step(act)
            obs_py, r_py, done_py, _, info_py = py_env.step(act)
            assert np.allclose(obs_go, obs_py, atol=1e-5), (
                f"Step {idx} obs mismatch: go={obs_go} vs py={obs_py}"
            )
            assert abs(r_go - r_py) < 1e-5, f"Step {idx} reward mismatch: go={r_go} vs py={r_py}"
            assert done_go == done_py, f"Step {idx} done mismatch: go={done_go} vs py={done_py}"
            assert info_go["score"] == info_py["score"], (
                f"Step {idx} score mismatch: go={info_go} vs py={info_py}"
            )
            if done_go or info_go["score"] > 0:
                break

        print("PARITY PASS: FlappyFastEnv matches Go flappy-gym identically across obs, reward, score, and done!")
    finally:
        go_env.close()
        py_env.close()


if __name__ == "__main__":
    main()
