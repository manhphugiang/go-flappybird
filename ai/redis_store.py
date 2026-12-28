import json
import os
import tempfile
import redis

DEFAULT_REDIS_URL = "redis://flappy-bird-redis.flappy-bird.svc.cluster.local:6379/0"
LATEST_MODEL_KEY = "flappy:ppo:latest:model"
LATEST_META_KEY = "flappy:ppo:latest:meta"


def get_redis_url(cli_url: str | None = None) -> str:
    """Resolve Redis URL from CLI flag, REDIS_URL env var, or cluster default."""
    return cli_url or os.environ.get("REDIS_URL") or DEFAULT_REDIS_URL


def connect_redis(redis_url: str) -> redis.Redis:
    """Create a Redis client and verify connectivity."""
    client = redis.from_url(redis_url, socket_connect_timeout=5, socket_timeout=15)
    client.ping()
    return client


def atomic_write_bytes(dest_path: str, data: bytes) -> None:
    """Write bytes to dest_path atomically using a temp file in the same directory."""
    dest_dir = os.path.dirname(os.path.abspath(dest_path))
    os.makedirs(dest_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", dir=dest_dir)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp_path, dest_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def pull_latest_model(client: redis.Redis, dest_path: str) -> tuple[bool, dict | None]:
    """Download the latest promoted model from Redis to dest_path."""
    model_bytes = client.get(LATEST_MODEL_KEY)
    if not model_bytes:
        return False, None
    atomic_write_bytes(dest_path, model_bytes)
    raw_meta = client.get(LATEST_META_KEY)
    if raw_meta:
        meta_str = raw_meta.decode("utf-8") if isinstance(raw_meta, bytes) else str(raw_meta)
        meta = json.loads(meta_str)
    else:
        meta = None
    return True, meta


def _run_workers_key(run_id: str) -> str:
    return f"flappy:ppo:run:{run_id}:workers"


def _worker_model_key(run_id: str, worker_id: str) -> str:
    return f"flappy:ppo:run:{run_id}:worker:{worker_id}:model"


def push_worker_candidate(
    client: redis.Redis,
    run_id: str,
    worker_id: str,
    model_path: str,
    meta: dict,
    ttl_seconds: int = 7 * 86400,
) -> None:
    """Upload a trained worker model zip and its eval metadata to Redis."""
    with open(model_path, "rb") as f:
        model_bytes = f.read()
    model_key = _worker_model_key(run_id, worker_id)
    workers_key = _run_workers_key(run_id)
    pipe = client.pipeline()
    pipe.set(model_key, model_bytes, ex=ttl_seconds)
    pipe.hset(workers_key, worker_id, json.dumps(meta))
    pipe.expire(workers_key, ttl_seconds)
    pipe.execute()


def list_worker_candidates(client: redis.Redis, run_id: str) -> dict[str, dict]:
    """Fetch all worker candidate metadata entries for a given run_id."""
    raw = client.hgetall(_run_workers_key(run_id))
    candidates: dict[str, dict] = {}
    for k, v in raw.items():
        wid = k.decode("utf-8") if isinstance(k, bytes) else str(k)
        val = v.decode("utf-8") if isinstance(v, bytes) else str(v)
        candidates[wid] = json.loads(val)
    return candidates


def promote_best_candidate(
    client: redis.Redis,
    run_id: str,
    worker_id: str,
    meta: dict,
    dest_paths: list[str],
) -> bool:
    """Promote the winning worker model to Redis latest and write to dest_paths."""
    model_bytes = client.get(_worker_model_key(run_id, worker_id))
    if not model_bytes:
        return False

    pipe = client.pipeline()
    pipe.set(LATEST_MODEL_KEY, model_bytes)
    pipe.set(LATEST_META_KEY, json.dumps(meta))
    pipe.execute()

    for path in dest_paths:
        atomic_write_bytes(path, model_bytes)
    return True


def clear_run_candidates(client: redis.Redis, run_id: str) -> None:
    """Remove the run's candidate hash after promotion."""
    client.delete(_run_workers_key(run_id))
