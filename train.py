"""
Script principal d'entraînement (Train).
Orchestre l'apprentissage d'un agent (Baseline Aléatoire ou DQN) sur un environnement Gymnasium.
Ce script est "data-driven" : il tire toute sa configuration d'un fichier YAML externe
pour garantir la reproductibilité.
"""

import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import sys
import utils
from agent_factory import create_agent

import random
import numpy as np
import torch

def set_global_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

if __name__ == "__main__":
    # Vérification des arguments en ligne de commande
    if len(sys.argv) < 2:
        print("Usage: python train.py <chemin_du_config.yaml>")
        sys.exit(1)
    
    # ==========================================
    # 1. CHARGEMENT DE LA CONFIGURATION
    # ==========================================
    yaml_path = sys.argv[1]
    config = utils.load_yaml_config(yaml_path)
   
    env_name = config['env']['name']
    seed_val = config['seeds']['env_seed']
    max_ep   = config['env']['max_episodes']
    nom_algo = config['algo']['name']

    set_global_seeds(seed_val)
    # Initialisation de l'historique (CSV)
    fichier_log = f"outputs/logs/train_{nom_algo}_{env_name}_s{seed_val}.csv"
    utils.init_csv(fichier_log)
    
    # ==========================================
    # 2. PRÉPARATION DE L'ENVIRONNEMENT ET VIDÉOS
    # ==========================================
    env = gym.make(env_name, render_mode="rgb_array")
    env.action_space.seed(seed_val)
    
    dossier_videos = f"outputs/videos/train_{nom_algo}_s{seed_val}"
    
    def quand_filmer(episode_id):
        return episode_id % 50 == 0 
        
    # disable_logger=True évite de polluer le terminal avec les messages de RecordVideo
    env = RecordVideo(env, video_folder=dossier_videos, episode_trigger=quand_filmer, disable_logger=True)

    # ==========================================
    # 3. INITIALISATION DE L'AGENT VIA LA FACTORY
    # ==========================================
    # Toute la logique complexe (if DQN, if PPO) est maintenant cachée dans la Factory
    agent = create_agent(config)

    # Variables par défaut (qui s'adapteront selon l'algorithme)
    epsilon = 0.0
    epsilon_min = 0.0
    epsilon_decay = 1.0
    update_timestep = 2000
    
    if nom_algo == "DQN":
        epsilon = config['hypers_dqn']['epsilon_start']
        epsilon_min = config['hypers_dqn']['epsilon_min']
        epsilon_decay = config['hypers_dqn']['epsilon_decay']
    elif nom_algo == "PPO":
        update_timestep = config['hypers_ppo']['update_timestep']

    time_step = 0

    # ==========================================
    # 4. BOUCLE D'ENTRAÎNEMENT PRINCIPALE
    # ==========================================
    for episode in range(1, max_ep + 1):
        # On ajoute l'épisode à la seed pour diversifier le point de départ à chaque vol,
        # tout en restant 100% reproductible d'un run à l'autre.
        obs, info = env.reset(seed=seed_val + episode)
        episode_reward = 0
        episode_length = 0
        episode_losses = []
        while True:
            time_step += 1
            action = agent.act(obs, env=env, epsilon=epsilon)
            next_obs, reward, terminated, truncated, info = env.step(action)

            agent.step(obs, action, reward, next_obs, terminated or truncated)

            loss_val = None
            if nom_algo == "PPO":
                if time_step % update_timestep == 0:
                    loss_val = agent.learn()
            elif nom_algo == "DQN":
                loss_val = agent.learn()
            elif nom_algo == "BASELINE_RANDOM":
                pass
            else:
                raise ValueError(f"Algorithme inconnu : {nom_algo}")


            if loss_val is not None:
                episode_losses.append(loss_val)
                
            obs = next_obs
            episode_reward += reward
            episode_length += 1

            if terminated or truncated:
                reason = utils.get_termination_reason(obs, reward, terminated, truncated)
                
                avg_loss = sum(episode_losses) / len(episode_losses) if len(episode_losses) > 0 else 0.0
                
                print(f"Épisode {episode} | Score: {episode_reward:.2f} | Durée: {episode_length} | Epsilon: {epsilon:.2f} | Loss: {avg_loss:.4f} | Fin: {reason}")
                
                try:
                    utils.log_episode(fichier_log, episode, episode_reward, episode_length, reason, epsilon, avg_loss)
                except TypeError:
                    utils.log_episode(fichier_log, episode, episode_reward, episode_length, reason)
                break
        if nom_algo == "DQN":
            epsilon = max(epsilon_min, epsilon * epsilon_decay)

    # ==========================================
    # 5. NETTOYAGE ET SAUVEGARDE FINALE
    # ==========================================
    env.close()
    nom_modele = f"models/modele_{nom_algo}_{env_name}_s{seed_val}.pth"
    utils.log_experiment_summary(config, fichier_log, nom_modele)
    agent.save(nom_modele)