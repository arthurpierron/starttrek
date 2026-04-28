import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import csv
import sys
import utils
import torch
from agent import Agent

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python train.py <chemin_du_config.yaml>")
        sys.exit(1)
    
    yaml_path = sys.argv[1]
    config = utils.load_yaml_config(yaml_path)
   
    env_name = config['env']['name']
    seed_val = config['seeds']['env_seed']
    max_ep   = config['env']['max_episodes']
    nom_algo = config['algo']['name']

    fichier_log = f"outputs/logs/train_{nom_algo}_{env_name}_s{seed_val}.csv"
    utils.init_csv(fichier_log)
    
    env = gym.make(env_name, render_mode="rgb_array")
    
    dossier_videos = f"outputs/videos/train_{nom_algo}_s{seed_val}"
    def quand_filmer(episode_id):
        return episode_id % 50 == 0 
    env = RecordVideo(env, video_folder=dossier_videos, episode_trigger=quand_filmer, disable_logger=True)

    if nom_algo == "DQN":
        lr = config['hypers']['learning_rate']
        buf_cap = config['hypers']['buffer_size']
        b_size = config['hypers']['batch_size']
        gamma = config['hypers']['gamma']
        tau = config['hypers']['tau']
        hid_size = config['hypers']['hidden_size']
        agent = Agent(state_size=8, action_size=4, hidden_size=hid_size, learning_rate=lr, buffer_capacity=buf_cap,
                      batch_size=b_size, gamma=gamma, tau=tau)
        epsilon = config['hypers']['epsilon_start']
        epsilon_min = config['hypers']['epsilon_min']
        epsilon_decay = config['hypers']['epsilon_decay']
    else:
        epsilon = 1.0

    for episode in range(1, max_ep + 1):
        obs, info = env.reset(seed=seed_val + episode)
        episode_reward = 0
        episode_length = 0

        while True:
            if nom_algo == "Baseline_Random":
                action = env.action_space.sample()
            elif nom_algo == "DQN":
                action = agent.act(obs, epsilon, env)
            
            next_obs, reward, terminated, truncated, info = env.step(action)
            
            if nom_algo == "DQN":
                agent.step(obs, action, reward, next_obs, terminated)
                agent.learn()
                
            obs = next_obs
            episode_reward += reward
            episode_length += 1

            if terminated or truncated:
                reason = utils.get_termination_reason(obs, reward, terminated, truncated)
                print(f"Épisode {episode} | Score: {episode_reward:.2f} | Durée: {episode_length} | Epsilon: {epsilon:.2f} | Fin: {reason}")
                utils.log_episode(fichier_log, episode, episode_reward, episode_length, reason)
                break

        if nom_algo == "DQN":
            epsilon = max(epsilon_min, epsilon * epsilon_decay)

    env.close()

    if nom_algo == "DQN":
        nom_modele = f"models/modele_{env_name}_s{seed_val}.pth"
        torch.save(agent.qnetwork_local.state_dict(), nom_modele)