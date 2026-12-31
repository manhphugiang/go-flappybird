import argparse
import os
import sys
import tempfile
import time
import zlib
import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from flappy_env import FRAME_SKIP, GAME_VERSION, FlappyFastEnv, FlappyGymEnv
from redis_store import (
    atomic_write_bytes,
    connect_redis,
    get_redis_url,
    pull_latest_model,
    push_worker_candidate,
)
from select_best import run_select_best


# Population-Based Training (PBT) hyperparameter profiles across parallel workers.
WORKER_PROFILES = [
    {
        "name": "steady",
        "lr_fresh": 5e-4,
        "lr_finetune": 1.5e-4,
        "exp_init_fresh": 0.45,
        "exp_init_finetune": 0.12,
        "exp_frac": 0.30,
        "exp_final": 0.02,
        "target_update": 500,
        "batch_size": 128,
        "finetune_champion": True,
    },
    {
        "name": "balanced",
        "lr_fresh": 7e-4,
        "lr_finetune": 2.5e-4,
        "exp_init_fresh": 0.55,
        "exp_init_finetune": 0.20,
        "exp_frac": 0.35,
        "exp_final": 0.02,
        "target_update": 400,
        "batch_size": 128,
        "finetune_champion": True,
    },
    {
        "name": "explorer",
        "lr_fresh": 1e-3,
        "lr_finetune": 5e-4,
        "exp_init_fresh": 0.65,
        "exp_init_finetune": 0.45,
        "exp_frac": 0.45,
        "exp_final": 0.03,
        "target_update": 300,
        "batch_size": 128,
        "finetune_champion": False,  # Always explores fresh to escape local optima
    },
]


def _worker_index(worker_id: str) -> int:
    if worker_id.isdigit():
        return int(worker_id)
    return zlib.crc32(worker_id.encode()) % 10000


def _worker_seed(worker_id: str, base_seed: int) -> int:
    return base_seed + _worker_index(worker_id) * 1000


def _worker_profile(worker_id: str) -> dict:
    return WORKER_PROFILES[_worker_index(worker_id) % len(WORKER_PROFILES)]


def evaluate_model(
    model: DQN,
    bin_path: str | None,
    episodes: int,
    frame_skip: int = FRAME_SKIP,
    max_steps: int = 30000,
    seed_base: int = 10000,
) -> tuple[float, int, list[int]]:
    """Evaluate a DQN model deterministically over N episodes.

    Uses the real Go flappy-gym binary when bin_path exists, otherwise FlappyFastEnv.
    """
    use_go_bin = bool(bin_path and os.path.exists(bin_path))
    env = FlappyGymEnv(bin_path=bin_path, frame_skip=frame_skip) if use_go_bin else FlappyFastEnv(frame_skip=frame_skip)
    scores: list[int] = []
    try:
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed_base + ep)
            done = False
            score = 0
            steps = 0
            while not done and steps < max_steps:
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


class BestScoreCheckpointCallback(BaseCallback):
    """Periodically evaluates on FlappyFastEnv and snapshots the peak-scoring policy."""

    def __init__(
        self,
        save_path: str,
        eval_freq: int = 15000,
        eval_episodes: int = 8,
        frame_skip: int = FRAME_SKIP,
        worker_label: str = "worker",
    ):
        super().__init__()
        self.save_path = save_path
        self.eval_freq = eval_freq
        self.eval_episodes = eval_episodes
        self.frame_skip = frame_skip
        self.worker_label = worker_label
        self.best_avg = -1.0
        self.best_max = -1

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq != 0:
            return True
        avg_s, max_s, _ = evaluate_model(
            self.model,
            bin_path=None,
            episodes=self.eval_episodes,
            frame_skip=self.frame_skip,
            max_steps=4000,
            seed_base=50000,
        )
        improved = (avg_s > self.best_avg) or (avg_s == self.best_avg and max_s > self.best_max)
        if improved:
            self.best_avg = avg_s
            self.best_max = max_s
            self.model.save(self.save_path)
            print(
                f"[{self.worker_label}] step={self.num_timesteps}: new peak fast-eval "
                f"avg={avg_s:.2f}, max={max_s} (saved snapshot)"
            )
        else:
            print(
                f"[{self.worker_label}] step={self.num_timesteps}: fast-eval "
                f"avg={avg_s:.2f}, max={max_s} (peak avg={self.best_avg:.2f})"
            )
        return True


def _build_dqn(env, profile: dict, seed: int, base_path: str | None = None) -> DQN:
    if base_path and os.path.exists(base_path):
        try:
            model = DQN.load(
                base_path,
                env=env,
                device="cpu",
                custom_objects={
                    "learning_rate": profile["lr_finetune"],
                    "exploration_initial_eps": profile["exp_init_finetune"],
                    "exploration_fraction": profile["exp_frac"],
                    "exploration_final_eps": profile["exp_final"],
                },
            )
            model.exploration_initial_eps = profile["exp_init_finetune"]
            model.exploration_rate = profile["exp_init_finetune"]
            return model
        except Exception as exc:
            print(f"Could not load base DQN from {base_path} ({exc}); starting fresh.")

    return DQN(
        "MlpPolicy",
        env,
        policy_kwargs={"net_arch": [128, 128]},
        learning_rate=profile["lr_fresh"],
        buffer_size=50_000,
        learning_starts=1_500,
        batch_size=profile["batch_size"],
        tau=1.0,
        gamma=0.99,
        train_freq=4,
        gradient_steps=1,
        target_update_interval=profile["target_update"],
        exploration_fraction=profile["exp_frac"],
        exploration_initial_eps=profile["exp_init_fresh"],
        exploration_final_eps=profile["exp_final"],
        seed=seed,
        verbose=1,
        device="cpu",
    )


def train_worker(args) -> None:
    """Train a single parallel DQN worker, snapshot peak weights, eval on Go gym, push to Redis."""
    worker_id = str(args.worker_id)
    run_id = args.run_id
    profile = _worker_profile(worker_id)
    redis_url = get_redis_url(args.redis_url)
    base_seed = args.seed if args.seed is not None else (int(time.time()) % 100000)
    seed = _worker_seed(worker_id, base_seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    client = connect_redis(redis_url)
    with tempfile.TemporaryDirectory(prefix=f"flappy_w{worker_id}_") as tmpdir:
        base_path = os.path.join(tmpdir, "base_model.zip")
        best_path = os.path.join(tmpdir, "best_model.zip")
        final_path = os.path.join(tmpdir, "final_model.zip")

        pulled, prev_meta = pull_latest_model(client, base_path)
        env = FlappyFastEnv(frame_skip=args.frame_skip)
        env.reset(seed=seed)

        should_finetune = (
            pulled
            and profile["finetune_champion"]
            and prev_meta is not None
            and float(prev_meta.get("avg_score", 0.0)) >= 1.0
            and int(prev_meta.get("frame_skip", FRAME_SKIP)) == args.frame_skip
        )

        if should_finetune:
            print(
                f"[worker={worker_id} ({profile['name']})] Fine-tuning Redis champion "
                f"(prev_avg={prev_meta.get('avg_score', 0):.2f}, seed={seed})"
            )
            model = _build_dqn(env, profile, seed, base_path=base_path)
            # Snapshot baseline so we can't return worse than the starting champion
            model.save(best_path)
        else:
            print(
                f"[worker={worker_id} ({profile['name']})] Training fresh DQN "
                f"(seed={seed}, prev_meta={prev_meta})"
            )
            model = _build_dqn(env, profile, seed, base_path=None)

        eval_freq = max(5000, min(15000, args.timesteps // 6))
        cb = BestScoreCheckpointCallback(
            save_path=best_path,
            eval_freq=eval_freq,
            eval_episodes=8,
            frame_skip=args.frame_skip,
            worker_label=f"worker={worker_id}/{profile['name']}",
        )

        t0 = time.time()
        print(
            f"[worker={worker_id}] Training for {args.timesteps} steps "
            f"(frame_skip={args.frame_skip}, profile={profile['name']})..."
        )
        model.learn(total_timesteps=args.timesteps, callback=cb, reset_num_timesteps=True)
        model.save(final_path)
        env.close()
        elapsed = time.time() - t0

        # Pick whichever is stronger on the REAL Go flappy-gym binary: peak snapshot or final model
        eval_seed = 20000 + _worker_index(worker_id) * 100
        final_avg, final_max, final_scores = evaluate_model(
            model, args.bin_path, args.eval_episodes, frame_skip=args.frame_skip, seed_base=eval_seed
        )
        chosen_path = final_path
        chosen_avg, chosen_max, chosen_scores = final_avg, final_max, final_scores

        if os.path.exists(best_path):
            snap_model = DQN.load(best_path, device="cpu")
            snap_avg, snap_max, snap_scores = evaluate_model(
                snap_model, args.bin_path, args.eval_episodes, frame_skip=args.frame_skip, seed_base=eval_seed
            )
            if (snap_avg, snap_max) > (final_avg, final_max):
                chosen_path = best_path
                chosen_avg, chosen_max, chosen_scores = snap_avg, snap_max, snap_scores

        print(
            f"[worker={worker_id}] Done in {elapsed:.1f}s ({args.timesteps / max(elapsed, 0.1):.0f} fps). "
            f"Go-gym eval ({args.eval_episodes} eps): avg={chosen_avg:.2f}, max={chosen_max}, scores={chosen_scores}"
        )

        meta = {
            "algo": "dqn",
            "game_version": GAME_VERSION,
            "frame_skip": args.frame_skip,
            "profile": profile["name"],
            "worker_id": worker_id,
            "run_id": run_id,
            "seed": seed,
            "timesteps": args.timesteps,
            "eval_episodes": args.eval_episodes,
            "avg_score": chosen_avg,
            "max_score": chosen_max,
            "scores": chosen_scores,
            "train_seconds": round(elapsed, 1),
            "timestamp": time.time(),
        }
        push_worker_candidate(client, run_id, worker_id, chosen_path, meta)
        print(f"[worker={worker_id}] Pushed candidate model & score to Redis (run_id={run_id})")


def train_standalone(args) -> None:
    """Standalone single-process DQN training (great for local benchmarking)."""
    os.makedirs(args.model_dir, exist_ok=True)
    best_path = os.path.join(args.model_dir, "flappy_dqn_latest.zip")
    legacy_path = os.path.join(args.model_dir, "flappy_ppo_latest.zip")
    seed = args.seed if args.seed is not None else 42
    profile = WORKER_PROFILES[1]

    env = FlappyFastEnv(frame_skip=args.frame_skip)
    env.reset(seed=seed)
    model = _build_dqn(env, profile, seed, base_path=None)

    cb = BestScoreCheckpointCallback(
        save_path=best_path,
        eval_freq=max(5000, min(15000, args.timesteps // 6)),
        eval_episodes=8,
        frame_skip=args.frame_skip,
        worker_label="standalone",
    )
    t0 = time.time()
    model.learn(total_timesteps=args.timesteps, callback=cb, reset_num_timesteps=True)
    if not os.path.exists(best_path):
        model.save(best_path)
    env.close()
    elapsed = time.time() - t0

    eval_model = DQN.load(best_path, device="cpu")
    avg_s, max_s, scores = evaluate_model(
        eval_model, args.bin_path, args.eval_episodes, frame_skip=args.frame_skip
    )
    with open(best_path, "rb") as f:
        atomic_write_bytes(legacy_path, f.read())
    print(
        f"[standalone] Finished {args.timesteps} steps in {elapsed:.1f}s "
        f"({args.timesteps / max(elapsed, 0.1):.0f} fps). "
        f"Go-gym eval ({args.eval_episodes} eps): avg={avg_s:.2f}, max={max_s}, scores={scores}"
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train Flappy Bird DQN agent")
    parser.add_argument("--worker-id", default=os.environ.get("WORKER_ID"))
    parser.add_argument("--run-id", default=os.environ.get("RUN_ID", "default"))
    parser.add_argument("--redis-url", default=None)
    parser.add_argument(
        "--timesteps",
        type=int,
        default=int(os.environ.get("TOTAL_TIMESTEPS", "100000")),
    )
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=int(os.environ.get("FRAME_SKIP", str(FRAME_SKIP))),
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=int(os.environ.get("EVAL_EPISODES", "20")),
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
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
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
