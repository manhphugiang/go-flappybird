import json
import os
import sys
import tempfile
import time
import urllib.request
import torch
from playwright.sync_api import sync_playwright
from stable_baselines3 import DQN, PPO
from flappy_env import FRAME_SKIP
from redis_store import (
    LATEST_WEIGHTS_KEY,
    connect_redis,
    get_latest_meta,
    get_redis_url,
    pull_latest_model,
)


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


class ModelLoader:
    """Hot-reloads the champion DQN weights directly from Redis (no PVC required)."""

    def __init__(self, redis_url: str):
        self.redis_url = redis_url
        self.tmpdir = tempfile.mkdtemp(prefix="flappy_player_")
        self.redis_cache_path = os.path.join(self.tmpdir, "champion.zip")
        self.weights = None
        self.frame_skip = FRAME_SKIP
        self.avg_score = 0.0
        self.max_score = 0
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
        if client is None:
            return False
        try:
            # Fast path: pre-exported compact JSON weights
            raw_weights = client.get(LATEST_WEIGHTS_KEY)
            if raw_weights:
                payload = json.loads(raw_weights.decode("utf-8") if isinstance(raw_weights, bytes) else str(raw_weights))
                vkey = ("weights", payload.get("promoted_at"), payload.get("run_id"))
                if vkey != self.version_key and payload.get("layers"):
                    self.weights = payload["layers"]
                    self.frame_skip = int(payload.get("frame_skip", FRAME_SKIP))
                    self.avg_score = float(payload.get("avg_score", 0.0))
                    self.max_score = int(payload.get("max_score", 0))
                    self.version_key = vkey
                    print(
                        f"Loaded Redis DQN weights (layers={len(self.weights)}, frame_skip={self.frame_skip}, "
                        f"avg={self.avg_score:.2f}, max={self.max_score})"
                    )
                    return True
                return False

            # Fallback: extract directly from champion model zip in Redis
            meta = get_latest_meta(client)
            if meta is not None:
                vkey = ("model", meta.get("promoted_at"), meta.get("run_id"))
                if vkey != self.version_key:
                    pulled, meta = pull_latest_model(client, self.redis_cache_path)
                    if pulled:
                        model, algo = _load_any_model(self.redis_cache_path)
                        weights = export_mlp_weights(model, algo)
                        if weights:
                            self.weights = weights
                            self.frame_skip = int(meta.get("frame_skip", FRAME_SKIP)) if meta else FRAME_SKIP
                            self.avg_score = float(meta.get("avg_score", 0.0)) if meta else 0.0
                            self.max_score = int(meta.get("max_score", 0)) if meta else 0
                            self.version_key = vkey
                            print(
                                f"Loaded Redis champion zip ({algo}, frame_skip={self.frame_skip}, "
                                f"avg={self.avg_score:.2f}, max={self.max_score})"
                            )
                            return True
        except Exception as exc:
            print(f"Redis model refresh failed ({exc})")
            self.client = None
        return False


def fetch_wasm_version(target_url: str) -> str | None:
    """Check /flappy.wasm metadata so Chromium auto-reloads whenever the game pods update."""
    url = target_url.rstrip("/") + "/flappy.wasm"
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            return f"{resp.headers.get('Content-Length')}:{resp.headers.get('Last-Modified')}:{resp.headers.get('ETag')}"
    except Exception:
        return None


INSTALL_BOT_AND_STREAM_JS = """
() => {
  window.__botModel = null;
  window.__botFrameSkip = 4;
  window.__botAvgScore = 0;
  window.__botPlayTicks = 0;
  window.__botDeadTicks = 0;

  window.setFlappyBotModel = (layers, frameSkip, avgScore) => {
    window.__botModel = layers;
    window.__botFrameSkip = Math.max(1, frameSkip || 4);
    window.__botAvgScore = avgScore || 0;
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

  // Native WebSocket broadcaster: sends 200-byte vector frames straight to flappy-bird /api/ai-ws
  let ws = null;
  function connectWS() {
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    ws = new WebSocket(`${proto}//${location.host}/api/ai-ws`);
    ws.onclose = () => { setTimeout(connectWS, 1000); };
    ws.onerror = () => { try { ws.close(); } catch (e) {} };
  }
  connectWS();

  window.flappyOnFrame = (frameJson) => {
    if (!ws || ws.readyState !== 1) return;
    if (ws.bufferedAmount > 16384) return;
    if (window.__botAvgScore > 0 && frameJson.endsWith('}')) {
      ws.send(frameJson.slice(0, -1) + ',"avg":' + window.__botAvgScore.toFixed(1) + '}');
    } else {
      ws.send(frameJson);
    }
  };
}
"""


def boot_game_session(page, target_url: str, username: str, loader: ModelLoader):
    page.goto(target_url, wait_until="domcontentloaded", timeout=60000)
    page.evaluate(INSTALL_BOT_AND_STREAM_JS)
    if loader.weights:
        page.evaluate(
            "([w, fs, avg]) => window.setFlappyBotModel(w, fs, avg)",
            [loader.weights, loader.frame_skip, loader.avg_score],
        )
    page.fill("#username-input", username)
    page.click("#login-box button[type='submit']")
    page.wait_for_function("() => window.flappyState !== undefined", timeout=60000)
    print(f"Chromium user logged in as {username} -> WASM loaded with synchronous DQN + 60Hz WS stream!")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    target_url = os.environ.get("TARGET_URL", "http://flappy-bird.flappy-bird.svc.cluster.local/")
    username = os.environ.get("BOT_USERNAME", "ai_ppo_bot")
    redis_url = get_redis_url()

    loader = ModelLoader(redis_url)
    loader.refresh()
    wasm_ver = fetch_wasm_version(target_url)
    print(
        f"Starting real Chromium AI user -> {target_url} as {username} "
        f"(weights_loaded={loader.weights is not None}, frame_skip={loader.frame_skip}, wasm_ver={wasm_ver})"
    )

    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            args=[
                "--disable-dev-shm-usage",
                "--no-sandbox",
                "--disable-gpu-vsync",
                "--disable-background-timer-throttling",
                "--disable-renderer-backgrounding",
            ],
        )
        page = browser.new_page(viewport={"width": 440, "height": 640})
        boot_game_session(page, target_url, username, loader)

        last_model_check = time.time()
        last_wasm_check = time.time()
        last_score = -1
        best_live_score = 0

        while True:
            now = time.time()
            if now - last_model_check >= 15.0:
                last_model_check = now
                if loader.refresh() and loader.weights:
                    page.evaluate(
                        "([w, fs, avg]) => window.setFlappyBotModel(w, fs, avg)",
                        [loader.weights, loader.frame_skip, loader.avg_score],
                    )
                    print("Hot-pushed updated DQN weights into live Chromium session!")

            if now - last_wasm_check >= 30.0:
                last_wasm_check = now
                new_ver = fetch_wasm_version(target_url)
                if new_ver and wasm_ver and new_ver != wasm_ver:
                    print(f"Detected updated flappy.wasm ({wasm_ver} -> {new_ver}); reloading Chromium!")
                    wasm_ver = new_ver
                    boot_game_session(page, target_url, username, loader)
                    last_score = -1
                    continue
                elif new_ver and not wasm_ver:
                    wasm_ver = new_ver

            try:
                st = page.evaluate("() => window.flappyState")
                score = int(st.get("score", 0))
                if score != last_score:
                    if score > best_live_score:
                        best_live_score = score
                        if score == 1 or score % 25 == 0 or score <= 5:
                            print(f"[{username}] new live Chromium best score={best_live_score}!")
                    elif score > 0 and score % 50 == 0:
                        print(f"[{username}] live Chromium score={score}")
                    last_score = score
            except Exception as exc:
                print(f"Page eval error ({exc}); reloading Chromium session...")
                boot_game_session(page, target_url, username, loader)

            time.sleep(1.0)


if __name__ == "__main__":
    main()
