import argparse
import json
import os
import sys
import time
from redis_store import (
    clear_run_candidates,
    connect_redis,
    get_redis_url,
    list_worker_candidates,
    promote_best_candidate,
)


def run_select_best(
    run_id: str,
    redis_url: str,
    model_dir: str,
    min_avg_score: float,
    keep_candidates: bool = False,
) -> int:
    """Select the highest-scoring worker candidate from Redis and promote it."""
    client = connect_redis(redis_url)
    candidates = list_worker_candidates(client, run_id)
    if not candidates:
        print(f"No worker candidates found in Redis for run_id={run_id}", file=sys.stderr)
        return 1

    print(f"Found {len(candidates)} candidate(s) for run_id={run_id}:")
    for wid, meta in sorted(candidates.items()):
        print(
            f"  worker={wid}: avg_score={meta.get('avg_score', 0.0):.2f}, "
            f"max_score={meta.get('max_score', 0)}, seed={meta.get('seed')}"
        )

    best_wid, best_meta = max(
        candidates.items(),
        key=lambda item: (float(item[1].get("avg_score", 0.0)), int(item[1].get("max_score", 0))),
    )
    best_avg = float(best_meta.get("avg_score", 0.0))
    best_max = int(best_meta.get("max_score", 0))

    promoted_meta = {
        **best_meta,
        "promoted_at": time.time(),
        "candidate_count": len(candidates),
    }

    os.makedirs(model_dir, exist_ok=True)
    dest_paths = [
        os.path.join(model_dir, "ppo_flappy.zip"),
        os.path.join(model_dir, "flappy_ppo_latest.zip"),
    ]
    if not promote_best_candidate(client, run_id, best_wid, promoted_meta, dest_paths):
        print(
            f"Failed to fetch model bytes for winning worker={best_wid} (run_id={run_id})",
            file=sys.stderr,
        )
        return 1

    report = {
        "run_id": run_id,
        "winning_worker": best_wid,
        "avg_score": best_avg,
        "max_score": best_max,
        "min_gate": min_avg_score,
        "candidates": candidates,
        "promoted_paths": dest_paths,
    }
    report_path = os.path.join(model_dir, "eval_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    if not keep_candidates:
        clear_run_candidates(client, run_id)

    print(
        f"Promoted worker={best_wid} (avg={best_avg:.2f}, max={best_max}) "
        f"to Redis and {', '.join(dest_paths)}"
    )
    if best_avg < min_avg_score:
        print(
            f"Evaluation below gate: avg={best_avg:.2f} < min_gate={min_avg_score}",
            file=sys.stderr,
        )
        return 1
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Select and promote best PPO worker model")
    parser.add_argument("--run-id", default=os.environ.get("RUN_ID", "default"))
    parser.add_argument("--redis-url", default=None)
    parser.add_argument("--model-dir", default=os.environ.get("MODEL_DIR", "/models"))
    parser.add_argument(
        "--min-avg-score",
        type=float,
        default=float(os.environ.get("MIN_AVG_SCORE", "0.0")),
    )
    parser.add_argument("--keep-candidates", action="store_true")
    return parser.parse_args(argv)


def main():
    args = parse_args()
    redis_url = get_redis_url(args.redis_url)
    code = run_select_best(
        run_id=args.run_id,
        redis_url=redis_url,
        model_dir=args.model_dir,
        min_avg_score=args.min_avg_score,
        keep_candidates=args.keep_candidates,
    )
    sys.exit(code)


if __name__ == "__main__":
    main()
