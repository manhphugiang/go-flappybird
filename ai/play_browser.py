import json
import os
import sys
import tempfile
import time
import urllib.request
import torch
from playwright.sync_api import sync_playwright
from stable_baselines3 import DQN, PPO
from flappy_env import FRAME_SKIP, OBS_DIM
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
    """Hot-reloads the live DQN weights directly from Redis (no PVC required)."""

    def __init__(self, redis_url: str, default_frame_skip: int = FRAME_SKIP):
        self.redis_url = redis_url
        self.tmpdir = tempfile.mkdtemp(prefix="flappy_player_")
        self.redis_cache_path = os.path.join(self.tmpdir, "champion.zip")
        self.weights = None
        self.frame_skip = default_frame_skip
        self.avg_score = 0.0
        self.max_score = 0
        self.updates = 0
        self.weight_ver = 0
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
            raw_weights = client.get(LATEST_WEIGHTS_KEY)
            if raw_weights:
                payload = json.loads(raw_weights.decode("utf-8") if isinstance(raw_weights, bytes) else str(raw_weights))
                layers = payload.get("layers")
                obs_dim = int(payload.get("obs_dim", len(layers[0]["w"][0]) if layers else 0))
                if obs_dim != OBS_DIM:
                    return False
                vkey = ("weights", payload.get("promoted_at"), payload.get("run_id"), payload.get("updates"))
                if vkey != self.version_key and layers:
                    self.weights = layers
                    self.frame_skip = int(payload.get("frame_skip", self.frame_skip))
                    self.avg_score = float(payload.get("avg_score", 0.0))
                    self.max_score = int(payload.get("max_score", 0))
                    self.updates = int(payload.get("updates", 0))
                    self.weight_ver = int(payload.get("weight_ver", 0))
                    self.version_key = vkey
                    print(
                        f"Loaded live {payload.get('mode', 'dqn')} weights v{self.weight_ver} "
                        f"(obs_dim={obs_dim}, frame_skip={self.frame_skip}, "
                        f"updates={self.updates}, avg={self.avg_score:.2f}, champ={payload.get('champ_avg', 0):.2f})"
                    )
                    return True
                return False

            meta = get_latest_meta(client)
            if meta is not None:
                vkey = ("model", meta.get("promoted_at"), meta.get("run_id"))
                if vkey != self.version_key:
                    pulled, meta = pull_latest_model(client, self.redis_cache_path)
                    if pulled:
                        model, algo = _load_any_model(self.redis_cache_path)
                        weights = export_mlp_weights(model, algo)
                        if weights and len(weights[0]["w"][0]) == OBS_DIM:
                            self.weights = weights
                            self.frame_skip = int(meta.get("frame_skip", self.frame_skip)) if meta else self.frame_skip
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
    """Check /flappy.wasm content ETag (or size fallback) so identical rebuilds never ping-pong."""
    url = target_url.rstrip("/") + "/flappy.wasm"
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            cl = resp.headers.get("Content-Length") or "0"
            etag = (resp.headers.get("ETag") or "").strip().strip('"')
            if etag:
                return f"{cl}:{etag}"
            return f"len:{cl}"
    except Exception:
        return None


INSTALL_ONLINE_ACTOR_JS = """
(cfg) => {
  window.__botModel = null;
  window.__botFrameSkip = cfg.frameSkip || 3;
  window.__botAvgScore = 0;
  window.__botModelUpdates = 0;
  window.__botWeightVer = 0;
  window.__botEpsilon = Number(cfg.epsilon || 0);
  window.__botAdaptiveEps = Boolean(cfg.adaptiveEps);
  window.__botFlapExploreProb = Number(cfg.flapExploreProb || 0.16);
  window.__botIsGreedy = (window.__botEpsilon <= 0 && !window.__botAdaptiveEps) ? 1 : 0;
  window.__botWasmVer = cfg.wasmVer || "unknown";
  window.__botActorId = cfg.actorId || "actor";
  window.__botStreamLive = Boolean(cfg.streamLive);

  window.__botPlayTicks = 0;
  window.__botDeadTicks = 0;
  window.__botRecentScores = [];

  // Online RL transition state: tracks (s, a) -> (r, s', done) directly from live WASM gameplay!
  let prevObs = null;
  let prevAction = 0;
  let prevScore = 0;
  let hitCeilingInWindow = false;
  let pendingExp = [];

  window.setFlappyBotModel = (layers, frameSkip, avgScore, updates, weightVer) => {
    window.__botModel = layers;
    window.__botFrameSkip = Math.max(1, frameSkip || 3);
    window.__botAvgScore = avgScore || 0;
    window.__botModelUpdates = updates || 0;
    window.__botWeightVer = weightVer || 0;
  };

  function computeOnlineReward(nextObs, scoreDelta, hitCeiling, done) {
    if (done) return -5.0;
    const gapAlign = 1.0 - Math.min(1.0, Math.abs(nextObs[3]) * 3.0);
    let r = 0.08 + 0.12 * gapAlign;
    if (hitCeiling) r -= 0.15;
    if (scoreDelta > 0) r += 5.0 * scoreDelta;
    return Math.round(r * 10000) / 10000;
  }

  function pushTransition(obs, act, rew, nextObs, done, epScore) {
    pendingExp.push({
      s: obs,
      a: act,
      r: rew,
      ns: nextObs,
      d: done ? 1 : 0,
      sc: epScore,
      g: window.__botIsGreedy,
      wv: window.__botWeightVer,
      v: window.__botWasmVer,
      id: window.__botActorId,
    });
    if (pendingExp.length >= 256) {
      pendingExp = pendingExp.slice(-128);
    }
  }

  // Flush live experience batch to flappy-bird /api/ai-exp once per second
  setInterval(() => {
    if (pendingExp.length === 0) return;
    const batch = pendingExp;
    pendingExp = [];
    fetch('/api/ai-exp', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(batch),
    }).catch(() => {});
  }, 1000);

  function dqnForward(obs, layers) {
    let x = obs;
    for (let l = 0; l < layers.length; l++) {
      const layer = layers[l];
      const w = layer.w;
      const b = layer.b;
      const n = b.length;
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        let sum = b[i];
        const row = w[i];
        for (let j = 0; j < row.length; j++) {
          sum += row[j] * x[j];
        }
        out[i] = sum;
      }
      if (layer.ln_w && layer.ln_b) {
        let mean = 0.0;
        for (let i = 0; i < n; i++) mean += out[i];
        mean /= n;
        let vr = 0.0;
        for (let i = 0; i < n; i++) {
          const d = out[i] - mean;
          vr += d * d;
        }
        const invStd = 1.0 / Math.sqrt(vr / n + 1e-5);
        const lnW = layer.ln_w;
        const lnB = layer.ln_b;
        for (let i = 0; i < n; i++) {
          out[i] = lnW[i] * ((out[i] - mean) * invStd) + lnB[i];
        }
      }
      if (layer.act === 'leaky_relu') {
        const slope = layer.slope || 0.01;
        for (let i = 0; i < n; i++) {
          if (out[i] < 0) out[i] *= slope;
        }
      } else if (layer.relu || layer.act === 'relu') {
        for (let i = 0; i < n; i++) {
          if (out[i] < 0) out[i] = 0;
        }
      }
      x = out;
    }
    return x[1] > x[0];
  }

  function effectiveEpsilon() {
    let eps = window.__botEpsilon;
    // Before the online learner has trained its first ~100 steps, let explorers seed diverse data
    if (!window.__botIsGreedy && window.__botModelUpdates < 100) {
      eps = Math.max(eps, 0.35);
    }
    return eps;
  }

  // Called synchronously inside Go WASM Game.Update() BEFORE g.Step() -> 0ms lag!
  window.flappyBotDecide = (obs, state, score, tick) => {
    const curObs = [obs[0], obs[1], obs[2], obs[3], obs.length >= 5 ? obs[4] : 0.0];

    if (state === 0) {
      prevObs = null;
      window.__botPlayTicks = 0;
      window.__botDeadTicks = 0;
      return true;
    }

    if (state === 2) {
      if (prevObs !== null) {
        const rew = computeOnlineReward(curObs, 0, hitCeilingInWindow, true);
        pushTransition(prevObs, prevAction, rew, curObs, true, score);
        prevObs = null;
        window.__botRecentScores.push(score);
        if (window.__botRecentScores.length > 8) window.__botRecentScores.shift();
      }
      window.__botPlayTicks = 0;
      window.__botDeadTicks++;
      if (window.__botDeadTicks > 25) {
        window.__botDeadTicks = 0;
        return true;
      }
      return false;
    }

    // state === 1 (statePlaying)
    window.__botDeadTicks = 0;
    if (curObs[0] <= 0.032) {
      hitCeilingInWindow = true;
    }
    const t = window.__botPlayTicks;
    window.__botPlayTicks = t + 1;
    if (t % window.__botFrameSkip !== 0) {
      return false;
    }

    // Close previous frame_skip transition now that we observed the resulting state
    if (prevObs !== null) {
      const rew = computeOnlineReward(curObs, Math.max(0, score - prevScore), hitCeilingInWindow, false);
      pushTransition(prevObs, prevAction, rew, curObs, false, score);
    }
    hitCeilingInWindow = false;

    const eps = effectiveEpsilon();
    let doFlap = false;
    const modelCompatible = (
      window.__botModel &&
      window.__botModel.length > 0 &&
      window.__botModel[0].w &&
      window.__botModel[0].w[0] &&
      window.__botModel[0].w[0].length === curObs.length
    );

    if (eps > 0 && Math.random() < eps) {
      // Biased random exploration scaled for frame_skip=3 (~16% flap matches natural hover rate)
      doFlap = Math.random() < window.__botFlapExploreProb;
    } else if (modelCompatible) {
      doFlap = dqnForward(curObs, window.__botModel);
    } else {
      doFlap = curObs[3] < -0.04;
    }

    prevObs = curObs;
    prevAction = doFlap ? 1 : 0;
    prevScore = score;
    return doFlap;
  };

  if (window.__botStreamLive) {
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
}
"""


def boot_game_session(page, target_url: str, username: str, loader: ModelLoader, actor_cfg: dict):
    page.goto(target_url, wait_until="domcontentloaded", timeout=60000)
    page.evaluate(INSTALL_ONLINE_ACTOR_JS, actor_cfg)
    if loader.weights:
        page.evaluate(
            "([w, fs, avg, upd, wv]) => window.setFlappyBotModel(w, fs, avg, upd, wv)",
            [loader.weights, loader.frame_skip, loader.avg_score, loader.updates, loader.weight_ver],
        )
    # On /flappy.wasm hot-reload, localStorage may already have flappy_user saved so login overlay is hidden.
    if page.locator("#login-overlay").is_visible():
        page.fill("#username-input", username)
        page.click("#login-box button[type='submit']")
    page.wait_for_function("() => window.flappyState !== undefined", timeout=60000)
    print(
        f"Chromium actor '{actor_cfg['actorId']}' logged in as {username} "
        f"(eps={actor_cfg['epsilon']}, fs={actor_cfg['frameSkip']}, "
        f"flap_p={actor_cfg['flapExploreProb']}, stream={actor_cfg['streamLive']})"
    )


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    target_url = os.environ.get("TARGET_URL", "http://flappy-bird.flappy-bird.svc.cluster.local/")
    username = os.environ.get("BOT_USERNAME", "ai_dqn_bot")
    actor_id = os.environ.get("ACTOR_ID", os.environ.get("HOSTNAME", username))
    epsilon = float(os.environ.get("EPSILON", "0.0"))
    adaptive_eps = os.environ.get("ADAPTIVE_EPSILON", "false").lower() in ("1", "true", "yes")
    frame_skip = int(os.environ.get("FRAME_SKIP", str(FRAME_SKIP)))
    flap_explore_prob = float(os.environ.get("FLAP_EXPLORE_PROB", "0.16"))
    stream_live = os.environ.get("ENABLE_STREAM", "true").lower() in ("1", "true", "yes")
    redis_url = get_redis_url()

    loader = ModelLoader(redis_url, default_frame_skip=frame_skip)
    loader.refresh()
    wasm_ver = fetch_wasm_version(target_url) or "unknown"
    actor_cfg = {
        "frameSkip": loader.frame_skip,
        "epsilon": epsilon,
        "adaptiveEps": adaptive_eps,
        "flapExploreProb": flap_explore_prob,
        "wasmVer": wasm_ver,
        "actorId": actor_id,
        "streamLive": stream_live,
    }
    print(
        f"Starting Online RL Chromium actor -> {target_url} as {username} "
        f"(weights_loaded={loader.weights is not None}, eps={epsilon}, fs={frame_skip}, wasm_ver={wasm_ver})"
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
        boot_game_session(page, target_url, username, loader, actor_cfg)

        last_model_check = time.time()
        last_wasm_check = time.time()
        last_score = -1
        best_live_score = 0

        while True:
            now = time.time()
            if now - last_model_check >= 10.0:
                last_model_check = now
                if loader.refresh() and loader.weights:
                    page.evaluate(
                        "([w, fs, avg, upd, wv]) => window.setFlappyBotModel(w, fs, avg, upd, wv)",
                        [loader.weights, loader.frame_skip, loader.avg_score, loader.updates, loader.weight_ver],
                    )
                    print("Hot-pushed live online-learner DQN weights into Chromium!")

            if now - last_wasm_check >= 25.0:
                last_wasm_check = now
                new_ver = fetch_wasm_version(target_url)
                if new_ver and new_ver != wasm_ver:
                    print(f"Detected updated flappy.wasm ({wasm_ver} -> {new_ver}); reloading Chromium!")
                    wasm_ver = new_ver
                    actor_cfg["wasmVer"] = wasm_ver
                    boot_game_session(page, target_url, username, loader, actor_cfg)
                    last_score = -1
                    best_live_score = 0
                    continue

            try:
                st = page.evaluate("() => window.flappyState")
                score = int(st.get("score", 0))
                if score != last_score:
                    if score > best_live_score:
                        best_live_score = score
                        if score <= 5 or score % 25 == 0:
                            print(f"[{username}] new live Chromium best score={best_live_score}!")
                    elif score > 0 and score % 50 == 0:
                        print(f"[{username}] live Chromium score={score}")
                    last_score = score
            except Exception as exc:
                print(f"Page eval error ({exc}); reloading Chromium session...")
                boot_game_session(page, target_url, username, loader, actor_cfg)

            time.sleep(1.0)


if __name__ == "__main__":
    main()
