import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import csv
import sys
import utils
import torch
from agent import Agent

def init_csv(filename):
    """Crée le fichier CSV et prépare les colonnes."""
    with open(filename, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Episode', 'Reward', 'Length', 'Termination_Reason'])

def log_episode(filename, ep_num, reward, length, reason):
    """Ajoute les statistiques de l'épisode à la fin du fichier."""
    with open(filename, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([ep_num, reward, length, reason])

def get_termination_reason(obs, final_reward, terminated, truncated):
    """Analyse les données pour comprendre pourquoi le vaisseau s'est arrêté."""
    if truncated:
        if abs(obs[0]) >= 1.0:
            return "Out-of-view"
        return "Timeout"
    
    if terminated:
        if final_reward <= -90:
            return "Crash"
        return "Sleep"
    
    return "Unknown"

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python train.py <chemin_du_config.yaml>")
        sys.exit(1)
    
    yaml_path = sys.argv[1]
    config = utils.load_yaml_config(yaml_path)
    
    env_name = config['env']['name']
    seed_val = config['seeds']['env_seed']
    max_ep   = config['env']['max_episodes']

    fichier_log = f"logs_{env_name}_s{seed_val}.csv"
    
    init_csv(fichier_log)
    
    env = gym.make("LunarLander-v3", render_mode="rgb_array")
    def quand_filmer(episode_id):
        return episode_id % 50 == 0 
    env = RecordVideo(env, video_folder="videos", episode_trigger=quand_filmer)

    agent = Agent(state_size=8, action_size=4)
    epsilon = 1.0
    epsilon_min = 0.01
    epsilon_decay = 0.995

    for episode in range(1, max_ep + 1):
        obs, info = env.reset(seed=seed_val + episode)
        
        episode_reward = 0
        episode_length = 0

        while True:
            action = agent.act(obs, epsilon, env)
            next_obs, reward, terminated, truncated, info = env.step(action)
            agent.step(obs, action, reward, next_obs, terminated)
            agent.learn()
            obs = next_obs
            
            episode_reward += reward
            episode_length += 1

            if terminated or truncated:
                reason = get_termination_reason(obs, reward, terminated, truncated)
                print(f"Épisode {episode} | Score: {episode_reward:.2f} | Durée: {episode_length} | Epsilon: {epsilon:.2f} | Fin: {reason}")
                
                log_episode(fichier_log, episode, episode_reward, episode_length, reason)
                break
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

    env.close()

    print("\nEntraînement terminé ! Sauvegarde du cerveau de l'IA...")
    torch.save(agent.qnetwork_local.state_dict(), f"modele_{env_name}_s{seed_val}.pth")
    print("Sauvegarde réussie. La fusée est prête pour l'évaluation !")