import argparse
import json
import os
import sys
import time
import torch
from stable_baselines3 import DQN
from flappy_env import GAME_VERSION
from redis_store import (
    clear_run_candidates,
    connect_redis,
    get_latest_meta,
    get_redis_url,
    list_worker_candidates,
    promote_best_candidate,
    publish_latest_weights,
    sync_latest_model_to_paths,
)


def export_dqn_weights(model_path: str, meta: dict) -> dict | None:
    """Export DQN MLP weights to compact JSON for pure-Go 60Hz flappy-bot."""
    try:
        model = DQN.load(model_path, device="cpu")
        linears = [m for m in model.q_net.q_net if isinstance(m, torch.nn.Linear)]
        if not linears:
            return None
        layers = []
        for idx, layer in enumerate(linears):
            layers.append(
                {
                    "w": layer.weight.detach().cpu().float().tolist(),
                    "b": layer.bias.detach().cpu().float().tolist(),
                    "relu": idx < len(linears) - 1,
                }
            )
        return {
            "frame_skip": int(meta.get("frame_skip", 4)),
            "avg_score": float(meta.get("avg_score", 0.0)),
            "max_score": int(meta.get("max_score", 0)),
            "promoted_at": float(meta.get("promoted_at", time.time())),
            "run_id": str(meta.get("run_id", "")),
            "layers": layers,
        }
    except Exception as exc:
        print(f"Warning: failed to export DQN JSON weights ({exc})", file=sys.stderr)
        return None


def run_select_best(
    run_id: str,
    redis_url: str,
    model_dir: str,
    min_avg_score: float,
    keep_candidates: bool = False,
    force_promote: bool = False,
) -> int:
    """Select the highest-scoring worker candidate and strictly ratchet above current champion."""
    client = connect_redis(redis_url)
    candidates = list_worker_candidates(client, run_id)
    if not candidates:
        print(f"No worker candidates found in Redis for run_id={run_id}", file=sys.stderr)
        return 1

    print(f"Found {len(candidates)} candidate(s) for run_id={run_id}:")
    for wid, meta in sorted(candidates.items()):
        print(
            f"  worker={wid} ({meta.get('profile', 'default')}): "
            f"avg_score={meta.get('avg_score', 0.0):.2f}, "
            f"max_score={meta.get('max_score', 0)}, seed={meta.get('seed')}"
        )

    best_wid, best_meta = max(
        candidates.items(),
        key=lambda item: (float(item[1].get("avg_score", 0.0)), int(item[1].get("max_score", 0))),
    )
    best_avg = float(best_meta.get("avg_score", 0.0))
    best_max = int(best_meta.get("max_score", 0))

    prev_meta = get_latest_meta(client)
    same_version = prev_meta is not None and prev_meta.get("game_version") == GAME_VERSION
    prev_avg = float(prev_meta.get("avg_score", -1.0)) if same_version else -1.0
    prev_max = int(prev_meta.get("max_score", -1)) if same_version else -1

    os.makedirs(model_dir, exist_ok=True)
    dest_paths = [
        os.path.join(model_dir, "flappy_dqn_latest.zip"),
        os.path.join(model_dir, "dqn_flappy.zip"),
        os.path.join(model_dir, "flappy_ppo_latest.zip"),
    ]

    should_promote = (
        force_promote
        or not same_version
        or (best_avg, best_max) > (prev_avg, prev_max)
    )

    if should_promote:
        promoted_meta = {
            **best_meta,
            "promoted_at": time.time(),
            "candidate_count": len(candidates),
            "previous_avg_score": prev_avg if prev_meta else None,
        }
        if not promote_best_candidate(client, run_id, best_wid, promoted_meta, dest_paths):
            print(
                f"Failed to fetch model bytes for winning worker={best_wid} (run_id={run_id})",
                file=sys.stderr,
            )
            return 1
        weights = export_dqn_weights(dest_paths[0], promoted_meta)
        if weights:
            publish_latest_weights(client, weights)
        status_msg = (
            f"PROMOTED worker={best_wid} (avg={best_avg:.2f}, max={best_max}) "
            f"over previous champion (avg={prev_avg:.2f}, max={prev_max}) + exported JSON weights"
        )
    else:
        sync_latest_model_to_paths(client, dest_paths)
        if prev_meta and os.path.exists(dest_paths[0]):
            weights = export_dqn_weights(dest_paths[0], prev_meta)
            if weights:
                publish_latest_weights(client, weights)
        status_msg = (
            f"KEPT existing champion (avg={prev_avg:.2f}, max={prev_max}); "
            f"run best worker={best_wid} scored avg={best_avg:.2f}, max={best_max}"
        )

    report = {
        "run_id": run_id,
        "promoted": should_promote,
        "winning_worker": best_wid,
        "avg_score": best_avg,
        "max_score": best_max,
        "champion_avg_score": best_avg if should_promote else prev_avg,
        "champion_max_score": best_max if should_promote else prev_max,
        "min_gate": min_avg_score,
        "candidates": candidates,
        "promoted_paths": dest_paths,
    }
    report_path = os.path.join(model_dir, "eval_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    if not keep_candidates:
        clear_run_candidates(client, run_id)

    print(status_msg)
    effective_avg = best_avg if should_promote else prev_avg
    if effective_avg < min_avg_score:
        print(
            f"Evaluation below gate: avg={effective_avg:.2f} < min_gate={min_avg_score}",
            file=sys.stderr,
        )
        return 1
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Select and promote best DQN worker model")
    parser.add_argument("--run-id", default=os.environ.get("RUN_ID", "default"))
    parser.add_argument("--redis-url", default=None)
    parser.add_argument("--model-dir", default=os.environ.get("MODEL_DIR", "/models"))
    parser.add_argument(
        "--min-avg-score",
        type=float,
        default=float(os.environ.get("MIN_AVG_SCORE", "0.0")),
    )
    parser.add_argument("--keep-candidates", action="store_true")
    parser.add_argument("--force-promote", action="store_true")
    return parser.parse_args(argv)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    args = parse_args()
    redis_url = get_redis_url(args.redis_url)
    code = run_select_best(
        run_id=args.run_id,
        redis_url=redis_url,
        model_dir=args.model_dir,
        min_avg_score=args.min_avg_score,
        keep_candidates=args.keep_candidates,
        force_promote=args.force_promote,
    )
    sys.exit(code)


if __name__ == "__main__":
    main()
