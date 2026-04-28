import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import sys
import torch
import statistics
import utils
from agent import Agent

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python eval.py <config.yaml> <modele.pth>")
        sys.exit(1)
    
    yaml_path = sys.argv[1]
    model_path = sys.argv[2]
 
    config = utils.load_yaml_config(yaml_path)
    env_name = config['env']['name']
    
    num_eval_episodes = config['env']['max_episodes']
    env_seed = config['seeds']['env_seed']
    nom_algo = config['algo']['name']
    seed_val = config['seeds']['env_seed']
    
    fichier_log = f"outputs/logs/eval_{nom_algo}_{env_name}_s{seed_val}.csv"
    utils.init_csv(fichier_log)
    
    env = gym.make(env_name, render_mode="rgb_array")
    
    env = RecordVideo(env, video_folder=f"outputs/videos/Eval_{nom_algo}_s{seed_val}", episode_trigger=lambda x: True, disable_logger=True)

    if nom_algo == "DQN":
        hid_size = config['hypers']['hidden_size']
        agent = Agent(state_size=8, action_size=4, hidden_size=hid_size)
    else:
        agent = Agent(state_size=8, action_size=4)
    agent.qnetwork_local.load_state_dict(torch.load(model_path))
    agent.qnetwork_local.eval()

    all_rewards = []
    print(f"Lancement de l'évaluation du modèle : {model_path}")

    for episode in range(1, num_eval_episodes + 1):
        obs, info = env.reset(seed=env_seed + episode)
        episode_reward = 0
        episode_length = 0

        while True:
            with torch.no_grad():
                action = agent.act(obs, epsilon=0.0, env=env)
            
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            episode_length += 1

            if terminated or truncated:
                reason = utils.get_termination_reason(obs, reward, terminated, truncated)
                all_rewards.append(episode_reward)
                
                print(f"Éval {episode}/{num_eval_episodes} | Score: {episode_reward:.2f} | Fin: {reason}")
                utils.log_episode(fichier_log, episode, episode_reward, episode_length, reason)
                break

    env.close()

    mean_score = statistics.mean(all_rewards)
    std_score = statistics.stdev(all_rewards)
    variance = statistics.variance(all_rewards)
    
    print("\n" + "="*30)
    print("BILAN DE L'ÉVALUATION")
    print(f"Moyenne des scores : {mean_score:.2f}")
    print(f"Écart-type : {std_score:.2f}")
    print(f"Variance : {variance:.2f}")
    print(f"Résultats sauvegardés dans : {fichier_log}")
    print("="*30)