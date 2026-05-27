from stable_baselines3 import PPO

from drone_env import DroneEnv

import time

env = DroneEnv()

model = PPO.load("uav_model")

obs, _ = env.reset()

while True:

    action, _ = model.predict(obs, deterministic=True)

    obs, reward, done, _, _ = env.step(action)

    if done:

        print("Collision!")

        time.sleep(1)

        obs, _ = env.reset()