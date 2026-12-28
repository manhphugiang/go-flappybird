import os
import time
import urllib.request
import numpy as np
from playwright.sync_api import sync_playwright
from stable_baselines3 import PPO


def resolve_model_path(preferred: str) -> str:
    if os.path.exists(preferred):
        return preferred
    fallback = os.path.join(os.path.dirname(preferred), "flappy_ppo_latest.zip")
    return fallback if os.path.exists(fallback) else preferred


def load_model(path: str):
    resolved = resolve_model_path(path)
    if not os.path.exists(resolved):
        return None, 0.0
    mtime = os.path.getmtime(resolved)
    return PPO.load(resolved, device="cpu"), mtime


def post_frame(frame_url: str, jpeg_bytes: bytes):
    try:
        req = urllib.request.Request(
            frame_url,
            data=jpeg_bytes,
            headers={"Content-Type": "image/jpeg"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=1.0):
            pass
    except Exception:
        pass


def main():
    target_url = os.environ.get("TARGET_URL", "http://flappy-bird.flappy-bird.svc.cluster.local/")
    frame_url = target_url.rstrip("/") + "/api/ai-frame"
    username = os.environ.get("BOT_USERNAME", "ai_ppo_bot")
    model_path = os.environ.get("MODEL_PATH", "/models/ppo_flappy.zip")

    model, model_mtime = load_model(model_path)
    print(f"Starting Playwright AI player -> {target_url} as {username} (model loaded={model is not None})")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 900, "height": 700})
        page.goto(target_url, wait_until="domcontentloaded", timeout=60000)

        # Log in with username-only form
        page.fill("#username-input", username)
        page.click("#login-box button[type='submit']")

        # Wait for WASM to start publishing window.flappyState
        page.wait_for_function("() => window.flappyState !== undefined", timeout=60000)
        canvas = page.locator("canvas")
        print("WASM game loaded! AI taking control of Spacebar + streaming canvas...")

        last_check = time.time()
        last_frame = 0.0
        last_score = -1
        while True:
            now = time.time()
            # Hot-reload model every 30s if Argo Workflows produced a new checkpoint
            if now - last_check > 30:
                last_check = now
                resolved_path = resolve_model_path(model_path)
                if os.path.exists(resolved_path) and os.path.getmtime(resolved_path) > model_mtime:
                    try:
                        model, model_mtime = load_model(model_path)
                        print("Reloaded updated PPO model!")
                    except Exception as e:
                        print(f"Model reload error: {e}")

            # Stream canvas frame at ~10 FPS for live spectating
            if now - last_frame >= 0.1:
                last_frame = now
                try:
                    jpeg = canvas.screenshot(type="jpeg", quality=60, timeout=1000)
                    post_frame(frame_url, jpeg)
                except Exception:
                    pass

            st = page.evaluate("() => window.flappyState")
            state_code = st["state"]
            score = st["score"]
            if score != last_score:
                last_score = score
                if score > 0 and score % 5 == 0:
                    print(f"[{username}] live score={score}")

            if state_code == 0:  # stateTitle -> start game
                page.keyboard.press("Space")
                time.sleep(0.25)
            elif state_code == 2:  # stateGameOver -> restart after cooldown
                time.sleep(0.6)
                page.keyboard.press("Space")
                time.sleep(0.25)
            else:  # statePlaying
                if model is not None:
                    obs = np.array(st["obs"], dtype=np.float32)
                    action, _ = model.predict(obs, deterministic=True)
                    if int(action) == 1:
                        page.keyboard.press("Space")
                else:
                    obs = st["obs"]
                    if obs[3] < -0.02:
                        page.keyboard.press("Space")
                time.sleep(0.03)


if __name__ == "__main__":
    main()
