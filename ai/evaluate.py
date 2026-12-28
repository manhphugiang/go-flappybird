import json
import os
import sys
from stable_baselines3 import PPO
from flappy_env import FlappyGymEnv


def main():
    model_dir = os.environ.get("MODEL_DIR", "/models")
    latest_path = os.path.join(model_dir, "ppo_flappy.zip")
    if not os.path.exists(latest_path):
        latest_path = os.path.join(model_dir, "flappy_ppo_latest.zip")
    episodes = int(os.environ.get("EVAL_EPISODES", "20"))
    min_avg = float(os.environ.get("MIN_AVG_SCORE", "0.0"))
    bin_path = os.environ.get("GYM_BIN", "/app/flappy-gym")

    if not os.path.exists(latest_path):
        print(f"Model not found at {latest_path}", file=sys.stderr)
        sys.exit(1)

    env = FlappyGymEnv(bin_path=bin_path)
    model = PPO.load(latest_path, device="cpu")

    scores = []
    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        score = 0
        steps = 0
        while not done and steps < 5000:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, _, info = env.step(action)
            score = info.get("score", score)
            steps += 1
        scores.append(score)

    env.close()
    avg_score = sum(scores) / len(scores)
    max_score = max(scores)
    report = {"episodes": episodes, "avg_score": avg_score, "max_score": max_score, "scores": scores}
    with open(os.path.join(model_dir, "eval_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(f"Eval over {episodes} episodes: avg={avg_score:.2f}, max={max_score}, min_gate={min_avg}")
    if avg_score < min_avg:
        print("Evaluation below gate!", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
