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
import torch
from dqn_agent import DQNAgent
from ppo_agent import PPOAgent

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

    # Initialisation de l'historique (CSV)
    fichier_log = f"outputs/logs/train_{nom_algo}_{env_name}_s{seed_val}.csv"
    utils.init_csv(fichier_log)
    
    # ==========================================
    # 2. PRÉPARATION DE L'ENVIRONNEMENT ET VIDÉOS
    # ==========================================
    env = gym.make(env_name, render_mode="rgb_array")
    
    dossier_videos = f"outputs/videos/train_{nom_algo}_s{seed_val}"
    
    def quand_filmer(episode_id):
        return episode_id % 50 == 0 
        
    # disable_logger=True évite de polluer le terminal avec les messages de RecordVideo
    env = RecordVideo(env, video_folder=dossier_videos, episode_trigger=quand_filmer, disable_logger=True)

    # ==========================================
    # 3. INITIALISATION DE L'AGENT
    # ==========================================
    time_step = 0 # Compteur global pour PPO

    if nom_algo == "DQN":
        h = config['hypers_dqn']
        agent = DQNAgent(state_size=8, action_size=4, hidden_size=h['hidden_size'],
                        learning_rate=h['learning_rate'], buffer_capacity=h['buffer_capacity'],
                        batch_size=h['batch_size'], gamma=h['gamma'], tau=h['tau'])
        # parametres epsilon
        epsilon = h['epsilon_start']
        epsilon_min = h['epsilon_min']
        epsilon_decay = h['epsilon_decay']
    elif nom_algo == "PPO":
        h = config['hypers_ppo']
        agent = PPOAgent(state_size=8, action_size=4, hidden_size=h['hidden_size'],
                        learning_rate=h['learning_rate'], gamma=h['gamma'], 
                        clip_epsilon=h['clip_epsilon'])
        update_timestep = h['update_timestep']
        epsilon = 0.0 #
    else:
        # Pour la baseline, l'Epislon est totale et constante
        epsilon = 1.0

    # ==========================================
    # 4. BOUCLE D'ENTRAÎNEMENT PRINCIPALE
    # ==========================================
    for episode in range(1, max_ep + 1):
        # On ajoute l'épisode à la seed pour diversifier le point de départ à chaque vol,
        # tout en restant 100% reproductible d'un run à l'autre.
        obs, info = env.reset(seed=seed_val + episode)
        episode_reward = 0
        episode_length = 0

        while True:
            # --- Prise de décision ---
            if nom_algo == "Baseline_Random":
                action = env.action_space.sample()
            elif nom_algo == "DQN":
                action = agent.act(obs, epsilon, env)
            elif nom_algo == "PPO":
                action = agent.act(obs, env)

            # --- Exécution de l'action ---
            next_obs, reward, terminated, truncated, info = env.step(action)
            
            # --- Phase d'apprentissage ---
            if nom_algo == "DQN":
                agent.step(obs, action, reward, next_obs, terminated) # Sauvegarde en mémoire
                agent.learn() # Mise à jour du réseau de neurones
            elif nom_algo == "PPO":
                agent.step(obs, action, reward, next_obs, terminated) # Sauvegarde en mémoire
                if time_step % update_timestep == 0:
                    agent.learn()

                
            obs = next_obs
            episode_reward += reward
            episode_length += 1

            # --- Fin de l'épisode ---
            if terminated or truncated:
                reason = utils.get_termination_reason(obs, reward, terminated, truncated)
                print(f"Épisode {episode} | Score: {episode_reward:.2f} | Durée: {episode_length} | Epsilon: {epsilon:.2f} | Fin: {reason}")
                utils.log_episode(fichier_log, episode, episode_reward, episode_length, reason)
                break

        # Mise à jour de l'epsilon à la fin de chaque épisode complet
        if nom_algo == "DQN":
            epsilon = max(epsilon_min, epsilon * epsilon_decay)

    # ==========================================
    # 5. NETTOYAGE ET SAUVEGARDE FINALE
    # ==========================================
    env.close()
    nom_modele = f"models/modele_{nom_algo}_{env_name}_s{seed_val}.pth"
    if nom_algo == "DQN":
        torch.save(agent.qnetwork_local.state_dict(), nom_modele)
    elif nom_algo == "PPO" :
        torch.save(agent.policy.state_dict(), nom_modele)