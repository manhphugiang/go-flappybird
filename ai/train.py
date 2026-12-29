import argparse
import os
import sys
import tempfile
import time
import zlib
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from flappy_env import FlappyGymEnv
from redis_store import (
    atomic_write_bytes,
    connect_redis,
    get_redis_url,
    pull_latest_model,
    push_worker_candidate,
)
from select_best import run_select_best


def _worker_seed(worker_id: str, base_seed: int) -> int:
    offset = int(worker_id) if worker_id.isdigit() else (zlib.crc32(worker_id.encode()) % 10000)
    return base_seed + offset * 1000


def _find_local_model(model_dir: str) -> str | None:
    for name in ("ppo_flappy.zip", "flappy_ppo_latest.zip"):
        path = os.path.join(model_dir, name)
        if os.path.exists(path):
            return path
    return None


def evaluate_model(model: PPO, bin_path: str, episodes: int) -> tuple[float, int, list[int]]:
    """Evaluate a PPO model deterministically over N episodes."""
    env = FlappyGymEnv(bin_path=bin_path)
    scores: list[int] = []
    try:
        for _ in range(episodes):
            obs, _ = env.reset()
            done = False
            score = 0
            steps = 0
            while not done and steps < 5000:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, done, _, info = env.step(action)
                score = int(info.get("score", score))
                steps += 1
            scores.append(score)
    finally:
        env.close()
    avg_score = sum(scores) / len(scores) if scores else 0.0
    max_score = max(scores) if scores else 0
    return avg_score, max_score, scores


def train_worker(args) -> None:
    """Train a single parallel RL worker, evaluate it, and push candidate to Redis."""
    worker_id = str(args.worker_id)
    run_id = args.run_id
    redis_url = get_redis_url(args.redis_url)
    base_seed = args.seed if args.seed is not None else (int(time.time()) % 100000)
    seed = _worker_seed(worker_id, base_seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    client = connect_redis(redis_url)
    with tempfile.TemporaryDirectory(prefix=f"flappy_w{worker_id}_") as tmpdir:
        base_path = os.path.join(tmpdir, "base_model.zip")
        trained_path = os.path.join(tmpdir, "trained_model.zip")

        pulled, prev_meta = pull_latest_model(client, base_path)
        env = FlappyGymEnv(bin_path=args.bin_path)
        env.reset(seed=seed)

        if pulled and prev_meta.get("max_score", 0) > 0:
            print(f"[worker={worker_id}] Pulled base model from Redis (meta={prev_meta})")
            model = PPO.load(base_path, env=env, device="cpu", ent_coef=0.02)
        else:
            local_path = _find_local_model(args.model_dir)
            if local_path and not pulled:
                print(f"[worker={worker_id}] Redis empty; resuming from local {local_path}")
                model = PPO.load(local_path, env=env, device="cpu", ent_coef=0.02)
            else:
                print(f"[worker={worker_id}] Starting fresh PPO model (seed={seed}, prev_meta={prev_meta})")
                model = PPO(
                    "MlpPolicy",
                    env,
                    verbose=1,
                    learning_rate=3e-4,
                    n_steps=2048,
                    batch_size=64,
                    gamma=0.99,
                    ent_coef=0.02,
                    seed=seed,
                    device="cpu",
                )

        print(f"[worker={worker_id}] Training for {args.timesteps} steps (seed={seed})...")
        model.learn(total_timesteps=args.timesteps, reset_num_timesteps=False)
        model.save(trained_path)
        env.close()

        avg_score, max_score, scores = evaluate_model(model, args.bin_path, args.eval_episodes)
        print(
            f"[worker={worker_id}] Eval over {args.eval_episodes} episodes: "
            f"avg={avg_score:.2f}, max={max_score}"
        )

        meta = {
            "worker_id": worker_id,
            "run_id": run_id,
            "seed": seed,
            "timesteps": args.timesteps,
            "eval_episodes": args.eval_episodes,
            "avg_score": avg_score,
            "max_score": max_score,
            "scores": scores,
            "timestamp": time.time(),
        }
        push_worker_candidate(client, run_id, worker_id, trained_path, meta)
        print(f"[worker={worker_id}] Pushed candidate model & score to Redis (run_id={run_id})")


def train_standalone(args) -> None:
    """Legacy single-pod training saving directly to MODEL_DIR."""
    os.makedirs(args.model_dir, exist_ok=True)
    latest_path = os.path.join(args.model_dir, "flappy_ppo_latest.zip")
    ppo_path = os.path.join(args.model_dir, "ppo_flappy.zip")
    existing = _find_local_model(args.model_dir)

    env = FlappyGymEnv(bin_path=args.bin_path)
    if existing:
        print(f"Resuming training from {existing} for {args.timesteps} steps...")
        model = PPO.load(existing, env=env, device="cpu", ent_coef=0.02)
    else:
        print(f"Starting fresh PPO model for {args.timesteps} steps...")
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            gamma=0.99,
            ent_coef=0.02,
            device="cpu",
        )

    ckpt_cb = CheckpointCallback(
        save_freq=25000,
        save_path=args.model_dir,
        name_prefix="flappy_ppo_ckpt",
    )
    model.learn(total_timesteps=args.timesteps, callback=ckpt_cb, reset_num_timesteps=False)
    model.save(latest_path)
    with open(latest_path, "rb") as f:
        atomic_write_bytes(ppo_path, f.read())
    print(f"Saved trained model to {latest_path} and {ppo_path}")
    env.close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train Flappy Bird PPO agent")
    parser.add_argument("--worker-id", default=os.environ.get("WORKER_ID"))
    parser.add_argument("--run-id", default=os.environ.get("RUN_ID", "default"))
    parser.add_argument("--redis-url", default=None)
    parser.add_argument(
        "--timesteps",
        type=int,
        default=int(os.environ.get("TOTAL_TIMESTEPS", "150000")),
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=int(os.environ.get("EVAL_EPISODES", "10")),
    )
    parser.add_argument("--model-dir", default=os.environ.get("MODEL_DIR", "/models"))
    parser.add_argument("--bin-path", default=os.environ.get("GYM_BIN", "/app/flappy-gym"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--select-best", action="store_true")
    parser.add_argument(
        "--min-avg-score",
        type=float,
        default=float(os.environ.get("MIN_AVG_SCORE", "0.0")),
    )
    return parser.parse_args(argv)


def main():
    args = parse_args()
    if args.select_best:
        code = run_select_best(
            run_id=args.run_id,
            redis_url=get_redis_url(args.redis_url),
            model_dir=args.model_dir,
            min_avg_score=args.min_avg_score,
        )
        sys.exit(code)

    if args.worker_id is not None and str(args.worker_id) != "":
        train_worker(args)
    else:
        train_standalone(args)


if __name__ == "__main__":
    main()
