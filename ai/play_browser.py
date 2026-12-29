import os
import sys
import tempfile
import time
import numpy as np
from playwright.sync_api import sync_playwright
from stable_baselines3 import DQN, PPO
from flappy_env import FRAME_SKIP
from redis_store import connect_redis, get_latest_meta, get_redis_url, pull_latest_model


def _load_any_model(path: str):
    try:
        return DQN.load(path, device="cpu"), "dqn"
    except Exception:
        return PPO.load(path, device="cpu"), "ppo"


def resolve_local_model(preferred: str) -> str | None:
    model_dir = os.path.dirname(preferred) or "/models"
    for p in (
        preferred,
        os.path.join(model_dir, "flappy_dqn_latest.zip"),
        os.path.join(model_dir, "dqn_flappy.zip"),
        os.path.join(model_dir, "flappy_ppo_latest.zip"),
    ):
        if os.path.exists(p):
            return p
    return None


class ModelLoader:
    """Hot-reloads the champion RL model from Redis (primary) or PVC (fallback)."""

    def __init__(self, preferred_path: str, redis_url: str):
        self.preferred_path = preferred_path
        self.redis_url = redis_url
        self.tmpdir = tempfile.mkdtemp(prefix="flappy_player_")
        self.redis_cache_path = os.path.join(self.tmpdir, "champion.zip")
        self.model = None
        self.algo = None
        self.frame_skip = FRAME_SKIP
        self.version_key = None
        self.client = None

    def _ensure_redis(self):
        if self.client is None:
            try:
                self.client = connect_redis(self.redis_url)
            except Exception:
                self.client = None
        return self.client

    def refresh(self) -> bool:
        client = self._ensure_redis()
        if client is not None:
            try:
                meta = get_latest_meta(client)
                if meta is not None:
                    vkey = ("redis", meta.get("promoted_at"), meta.get("run_id"))
                    if vkey != self.version_key:
                        pulled, meta = pull_latest_model(client, self.redis_cache_path)
                        if pulled:
                            self.model, self.algo = _load_any_model(self.redis_cache_path)
                            self.frame_skip = int(meta.get("frame_skip", FRAME_SKIP)) if meta else FRAME_SKIP
                            self.version_key = vkey
                            print(
                                f"Loaded Redis champion ({self.algo}, frame_skip={self.frame_skip}, "
                                f"avg={meta.get('avg_score', 0):.2f}, max={meta.get('max_score', 0)})"
                            )
                            return True
                    return False
            except Exception as exc:
                print(f"Redis model check failed ({exc}); falling back to local PVC")
                self.client = None

        local_path = resolve_local_model(self.preferred_path)
        if local_path:
            mtime = os.path.getmtime(local_path)
            vkey = ("file", local_path, mtime)
            if vkey != self.version_key:
                try:
                    self.model, self.algo = _load_any_model(local_path)
                    self.frame_skip = FRAME_SKIP
                    self.version_key = vkey
                    print(f"Loaded local model from {local_path} ({self.algo})")
                    return True
                except Exception as exc:
                    print(f"Local model load error: {exc}")
        return False


PRESERVE_WEBGL_INIT_JS = """
(() => {
  const origGetContext = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function(type, attrs) {
    if (type === 'webgl' || type === 'webgl2' || type === 'experimental-webgl') {
      attrs = Object.assign({}, attrs, { preserveDrawingBuffer: true });
    }
    return origGetContext.call(this, type, attrs);
  };
})();
"""

START_CANVAS_STREAM_JS = """
(fps) => {
  if (window.__aiFrameStreamerStarted) return;
  window.__aiFrameStreamerStarted = true;
  const intervalMs = Math.max(50, Math.round(1000 / Math.max(1, fps)));
  let inFlight = false;
  setInterval(() => {
    if (inFlight) return;
    const c = document.querySelector('canvas');
    if (!c || c.width === 0 || c.height === 0) return;
    inFlight = true;
    c.toBlob((blob) => {
      if (!blob) { inFlight = false; return; }
      fetch('/api/ai-frame', {
        method: 'POST',
        headers: { 'Content-Type': 'image/jpeg' },
        body: blob,
      })
        .catch(() => {})
        .finally(() => { inFlight = false; });
    }, 'image/jpeg', 0.6);
  }, intervalMs);
}
"""


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    target_url = os.environ.get("TARGET_URL", "http://flappy-bird.flappy-bird.svc.cluster.local/")
    username = os.environ.get("BOT_USERNAME", "ai_ppo_bot")
    model_path = os.environ.get("MODEL_PATH", "/models/flappy_dqn_latest.zip")
    redis_url = get_redis_url()
    stream_fps = float(os.environ.get("STREAM_FPS", "12.0"))

    loader = ModelLoader(model_path, redis_url)
    loader.refresh()
    print(
        f"Starting zero-lag Playwright AI player -> {target_url} as {username} "
        f"(model_loaded={loader.model is not None}, frame_skip={loader.frame_skip}, stream_fps={stream_fps})"
    )

    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            args=["--disable-dev-shm-usage", "--no-sandbox"],
        )
        page = browser.new_page(viewport={"width": 900, "height": 700})
        page.add_init_script(PRESERVE_WEBGL_INIT_JS)
        page.goto(target_url, wait_until="domcontentloaded", timeout=60000)

        # Log in with username-only form
        page.fill("#username-input", username)
        page.click("#login-box button[type='submit']")

        # Wait for WASM to start publishing window.flappyState
        page.wait_for_function("() => window.flappyState !== undefined", timeout=60000)
        # Start in-browser canvas-only MJPEG uploader (zero Playwright screenshot latency)
        page.evaluate(START_CANVAS_STREAM_JS, stream_fps)
        print(f"WASM game loaded! Tick-synced control + in-browser {stream_fps:.0f} FPS canvas stream active.")

        last_check = time.time()
        last_score = -1
        best_live_score = 0
        last_action_tick = -999
        last_action_time = 0.0
        last_restart_time = 0.0

        def trigger_flap(has_tick_hook: bool):
            if has_tick_hook:
                page.evaluate("() => { window.flappyBotFlap = true; }")
            else:
                page.keyboard.press("Space")

        while True:
            now = time.time()
            if now - last_check >= 15.0:
                last_check = now
                loader.refresh()

            st = page.evaluate("() => window.flappyState")
            state_code = int(st["state"])
            score = int(st["score"])
            tick = int(st.get("tick", 0))
            has_tick_hook = "tick" in st and tick > 0

            if score != last_score:
                if score > best_live_score:
                    best_live_score = score
                    print(f"[{username}] new live session best score={best_live_score}!")
                elif score > 0 and score % 10 == 0:
                    print(f"[{username}] live score={score}")
                last_score = score

            if state_code == 0:  # stateTitle -> start immediately
                if now - last_restart_time > 0.3:
                    last_restart_time = now
                    last_action_tick = -999
                    trigger_flap(has_tick_hook)
                time.sleep(0.05)
            elif state_code == 2:  # stateGameOver -> restart after brief cooldown
                if now - last_restart_time > 0.45:
                    last_restart_time = now
                    last_action_tick = -999
                    trigger_flap(has_tick_hook)
                time.sleep(0.05)
            else:  # statePlaying -> act strictly every FRAME_SKIP game ticks
                ready = (
                    (tick < last_action_tick or (tick - last_action_tick) >= loader.frame_skip)
                    if has_tick_hook
                    else ((now - last_action_time) >= (loader.frame_skip / 60.0))
                )
                if ready:
                    last_action_tick = tick
                    last_action_time = now
                    obs = np.array(st["obs"], dtype=np.float32)
                    if loader.model is not None:
                        action, _ = loader.model.predict(obs, deterministic=True)
                        should_flap = int(action) == 1
                    else:
                        should_flap = float(obs[3]) < -0.02
                    if should_flap:
                        trigger_flap(has_tick_hook)
                time.sleep(0.01)


if __name__ == "__main__":
    main()
