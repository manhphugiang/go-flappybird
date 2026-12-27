import os
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from flappy_env import FlappyGymEnv


def main():
    model_dir = os.environ.get("MODEL_DIR", "/models")
    os.makedirs(model_dir, exist_ok=True)
    latest_path = os.path.join(model_dir, "flappy_ppo_latest.zip")
    timesteps = int(os.environ.get("TOTAL_TIMESTEPS", "150000"))
    bin_path = os.environ.get("GYM_BIN", "/app/flappy-gym")

    env = FlappyGymEnv(bin_path=bin_path)
    if os.path.exists(latest_path):
        print(f"Resuming training from {latest_path} for {timesteps} steps...")
        model = PPO.load(latest_path, env=env, device="cpu")
    else:
        print(f"Starting fresh PPO model for {timesteps} steps...")
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            gamma=0.99,
            device="cpu",
        )

    ckpt_cb = CheckpointCallback(
        save_freq=25000,
        save_path=model_dir,
        name_prefix="flappy_ppo_ckpt",
    )
    model.learn(total_timesteps=timesteps, callback=ckpt_cb, reset_num_timesteps=False)
    model.save(latest_path)
    print(f"Saved trained model to {latest_path}")
    env.close()


if __name__ == "__main__":
    main()
