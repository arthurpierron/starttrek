import gymnasium as gym

env = gym.make("LunarLander-v3", render_mode="human")

SEED = 42
obs, info = env.reset(seed=SEED)

episode_reward = 0
episode_length = 0

while True:
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    episode_reward += reward
    episode_length += 1
    if terminated or truncated:
        print(f"Score total : {episode_reward:.2f}")
        print(f"Durée de l'épisode : {episode_length} étapes")
        break

env.close()