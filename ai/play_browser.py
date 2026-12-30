import os
import sys
import tempfile
import time
import torch
from playwright.sync_api import sync_playwright
from stable_baselines3 import DQN, PPO
from flappy_env import FRAME_SKIP
from redis_store import connect_redis, get_latest_meta, get_redis_url, pull_latest_model


def _load_any_model(path: str):
    try:
        return DQN.load(path, device="cpu"), "dqn"
    except Exception:
        return PPO.load(path, device="cpu"), "ppo"


def export_mlp_weights(model, algo: str) -> list[dict] | None:
    """Extract linear layer weights/biases from DQN q_net for 0.04ms synchronous JS inference."""
    if algo != "dqn" or not hasattr(model, "q_net") or not hasattr(model.q_net, "q_net"):
        return None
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
    return layers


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
        self.weights = None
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
                            self.weights = export_mlp_weights(self.model, self.algo)
                            self.frame_skip = int(meta.get("frame_skip", FRAME_SKIP)) if meta else FRAME_SKIP
                            self.version_key = vkey
                            print(
                                f"Loaded Redis champion ({self.algo}, frame_skip={self.frame_skip}, "
                                f"js_layers={len(self.weights) if self.weights else 0}, "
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
                    self.weights = export_mlp_weights(self.model, self.algo)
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

INSTALL_SYNC_BOT_JS = """
() => {
  window.__botModel = null;
  window.__botFrameSkip = 4;
  window.__botPlayTicks = 0;
  window.__botDeadTicks = 0;

  window.setFlappyBotModel = (layers, frameSkip) => {
    window.__botModel = layers;
    window.__botFrameSkip = Math.max(1, frameSkip || 4);
    window.__botPlayTicks = 0;
  };

  function dqnForward(obs, layers) {
    let x = obs;
    for (let l = 0; l < layers.length; l++) {
      const w = layers[l].w;
      const b = layers[l].b;
      const useRelu = layers[l].relu;
      const out = new Float32Array(b.length);
      for (let i = 0; i < b.length; i++) {
        let sum = b[i];
        const row = w[i];
        for (let j = 0; j < row.length; j++) {
          sum += row[j] * x[j];
        }
        out[i] = (useRelu && sum < 0) ? 0 : sum;
      }
      x = out;
    }
    return x[1] > x[0];
  }

  // Called synchronously inside Go WASM Game.Update() BEFORE g.Step() -> 0ms lag!
  window.flappyBotDecide = (obs, state, score, tick) => {
    if (state === 0) {
      window.__botPlayTicks = 0;
      window.__botDeadTicks = 0;
      return true;
    }
    if (state === 2) {
      window.__botPlayTicks = 0;
      window.__botDeadTicks++;
      if (window.__botDeadTicks > 25) {
        window.__botDeadTicks = 0;
        return true;
      }
      return false;
    }
    // state === 1 (statePlaying): exact frame_skip phase parity with gym_cli.go
    window.__botDeadTicks = 0;
    const t = window.__botPlayTicks;
    window.__botPlayTicks = t + 1;
    if (t % window.__botFrameSkip !== 0) {
      return false;
    }
    if (window.__botModel && window.__botModel.length > 0) {
      return dqnForward(obs, window.__botModel);
    }
    return obs[3] < -0.02;
  };
}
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
        f"Starting synchronous-JS Playwright AI player -> {target_url} as {username} "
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

        # Install synchronous in-browser DQN evaluator before logging in / starting WASM
        page.evaluate(INSTALL_SYNC_BOT_JS)
        if loader.weights:
            page.evaluate("([w, fs]) => window.setFlappyBotModel(w, fs)", [loader.weights, loader.frame_skip])

        # Log in with username-only form
        page.fill("#username-input", username)
        page.click("#login-box button[type='submit']")

        # Wait for WASM to start publishing window.flappyState
        page.wait_for_function("() => window.flappyState !== undefined", timeout=60000)
        page.evaluate(START_CANVAS_STREAM_JS, stream_fps)
        print(f"WASM game loaded! Synchronous in-tick DQN active + {stream_fps:.0f} FPS canvas stream.")

        last_check = time.time()
        last_score = -1
        best_live_score = 0

        while True:
            now = time.time()
            if now - last_check >= 15.0:
                last_check = now
                if loader.refresh() and loader.weights:
                    page.evaluate(
                        "([w, fs]) => window.setFlappyBotModel(w, fs)",
                        [loader.weights, loader.frame_skip],
                    )
                    print("Pushed updated DQN weights into live browser session!")

            st = page.evaluate("() => window.flappyState")
            score = int(st.get("score", 0))
            if score != last_score:
                if score > best_live_score:
                    best_live_score = score
                    print(f"[{username}] new live session best score={best_live_score}!")
                elif score > 0 and score % 25 == 0:
                    print(f"[{username}] live score={score}")
                last_score = score

            time.sleep(0.5)


if __name__ == "__main__":
    main()
