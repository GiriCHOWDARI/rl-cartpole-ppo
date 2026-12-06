"""
Train a PPO agent on CartPole-v1 with Stable-Baselines3, evaluate it before
and after training, and save the artifacts needed to reproduce the numbers
in results/metrics.json and README.md.

Usage:
    python src/train.py
"""
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

ENV_ID = "CartPole-v1"
SEED = 42
TOTAL_TIMESTEPS = 100_000
N_EVAL_EPISODES = 50


def evaluate_random_baseline(env_id: str, n_episodes: int, seed: int) -> tuple[float, float]:
    env = gym.make(env_id)
    rewards = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        total = 0.0
        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
            done = terminated or truncated
        rewards.append(total)
    env.close()
    return float(np.mean(rewards)), float(np.std(rewards))


def main() -> None:
    train_env = make_vec_env(ENV_ID, n_envs=4, seed=SEED)

    model = PPO(
        "MlpPolicy",
        train_env,
        seed=SEED,
        verbose=0,
        n_steps=256,
        batch_size=64,
        learning_rate=3e-4,
    )

    print(f"Training PPO on {ENV_ID} for {TOTAL_TIMESTEPS} timesteps...")
    start = time.time()
    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    elapsed = time.time() - start
    print(f"Training finished in {elapsed:.1f}s")

    model.save(str(RESULTS / "ppo_cartpole"))

    eval_env = gym.make(ENV_ID)
    trained_mean, trained_std = evaluate_policy(
        model, eval_env, n_eval_episodes=N_EVAL_EPISODES, deterministic=True
    )
    eval_env.close()

    random_mean, random_std = evaluate_random_baseline(ENV_ID, N_EVAL_EPISODES, SEED)

    metrics = {
        "env_id": ENV_ID,
        "algorithm": "PPO",
        "library_versions": {
            "gymnasium": gym.__version__,
            "stable_baselines3": __import__("stable_baselines3").__version__,
        },
        "total_timesteps": TOTAL_TIMESTEPS,
        "training_seconds": round(elapsed, 1),
        "n_eval_episodes": N_EVAL_EPISODES,
        "random_policy_mean_reward": round(random_mean, 2),
        "random_policy_std_reward": round(random_std, 2),
        "trained_policy_mean_reward": round(float(trained_mean), 2),
        "trained_policy_std_reward": round(float(trained_std), 2),
        "max_possible_reward": 500.0,
    }

    with open(RESULTS / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
