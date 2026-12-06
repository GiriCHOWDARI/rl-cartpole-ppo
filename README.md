# PPO on CartPole-v1 (Gymnasium + Stable-Baselines3)

A small, from-scratch reinforcement-learning demo: train a PPO agent on
`CartPole-v1` with Stable-Baselines3, evaluate it against a random-policy
baseline, and record the numbers.

Built as a quick, honest reference point after being asked directly whether
I'd done RL/simulation work in Python — I hadn't, so I built this rather
than answer from guesswork.

## What it does

- Trains `PPO` (`MlpPolicy`) on `CartPole-v1` for 100,000 timesteps across
  4 parallel vectorized environments.
- Evaluates the trained policy over 50 deterministic episodes.
- Evaluates a random-action baseline over 50 episodes for comparison.
- Saves the trained model and a `results/metrics.json` with the numbers.

## Results

| Policy        | Mean episode reward | Std dev |
|---------------|---------------------|---------|
| Random        | 21.4                | 10.33   |
| PPO (trained) | 500.0               | 0.0     |

`CartPole-v1` caps episodes at 500 steps/reward, so 500.0 with zero
variance means the trained policy solved the environment every single
evaluation episode. Training took 43.6s on a single CPU core.

Full metrics (library versions, timesteps, seeds): `results/metrics.json`.

## Running it

```bash
pip install gymnasium stable-baselines3
python src/train.py
```

## Notes / assumptions

- `CartPole-v1` rather than a harder environment (e.g. `LunarLander-v3`) —
  chosen so the whole loop (env, policy, training, eval, writeup) could be
  done end-to-end quickly and honestly in one sitting, not to oversell
  scope. Happy to extend to a continuous-control or harder discrete env
  if that's useful to see.
- Seeded (`seed=42`) for reproducibility of the reported numbers; exact
  reward curves will vary slightly run-to-run due to environment
  stochasticity even with a fixed seed across library versions.
- No reward shaping or custom wrappers — this uses the environment and
  PPO defaults from Stable-Baselines3 as-is.
