from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from drone_env import DroneEnv

env = DroneEnv()

check_env(env)

model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=0.0003,
    n_steps=1024,
    batch_size=64
)

model.learn(total_timesteps=150000)

model.save("uav_model")

print("Training Complete")