import csv
import datetime as datetime
import os as os

def load_yaml_config(filepath):
    """
    Parse un fichier YAML simple.
    Convertit la structure hiérarchique en un dictionnaire Python classique.
    
    Args:
        filepath (str): Le chemin vers le fichier .yaml à lire.
    Returns:
        config: Un dictionnaire contenant les paramètres typés (int, float, str).
    """
    config = {}
    current_section = None

    with open(filepath, 'r', encoding='utf-8') as file:
        for line in file:
            # 1. NETTOYAGE DE LA LIGNE
            line = line.split('#')[0]

            if not line.strip():
                continue
                
            # 2. ANALYSE DE LA STRUCTURE (Hiérarchie YAML)
            indent_level = len(line) - len(line.lstrip())
            clean_line = line.strip()
            
            if clean_line.endswith(':') and indent_level == 0:
                current_section = clean_line[:-1]
                config[current_section] = {}
                
            elif ':' in clean_line:
                key, value = clean_line.split(':', 1)
                key = key.strip()
                value = value.strip()
                
                # 3. TYPAGE AUTOMATIQUE (Casting)
                # L'ordinateur lit du texte, on doit le retransformer en chiffres
                if value.isdigit():
                    value = int(value)
                else:
                    try:
                        value = float(value)
                    except ValueError:
                        value = value.strip("'\"")
                        
                # 4. RANGEMENT EN MÉMOIRE
                # Si on est dans une section (ex: hypers), on range dans le sous-dictionnaire
                if current_section and indent_level > 0:
                    config[current_section][key] = value
                else:
                    config[key] = value
    return config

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

def log_experiment_summary(config, csv_episodes_path, model_path):
    """
    Lit le fichier CSV de l'entraînement sans utiliser pandas,
    calcule le score moyen des 100 derniers épisodes,
    et enregistre le résumé dans un registre global.
    """
    master_log = "outputs/master_experiments_log.csv"
    os.makedirs("outputs", exist_ok=True)
    file_exists = os.path.isfile(master_log)

    # 1. Calcul du score final avec le module csv de base
    final_mean_score = 0.0
    try:
        with open(csv_episodes_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            header = next(reader)
            
            reward_idx = 1
            if 'Reward' in header:
                reward_idx = header.index('Reward')
            
            rewards = []
            for row in reader:
                if len(row) > reward_idx:
                    try:
                        rewards.append(float(row[reward_idx]))
                    except ValueError:
                        pass
            last_100 = rewards[-100:] if len(rewards) > 0 else []
            if last_100:
                final_mean_score = sum(last_100) / len(last_100)
    except Exception as e:
        final_mean_score = 0.0

    # 2. Extraction des informations du test
    nom_algo = config['algo']['name'].upper()
    seed = config['seeds']['env_seed']
    date_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Résumé des hyperparamètres clés
    if nom_algo == "DQN":
        h = config['hypers_dqn']
        hypers = f"lr={h['learning_rate']} | batch={h['batch_size']} | gamma={h['gamma']}"
    elif nom_algo == "PPO":
        h = config['hypers_ppo']
        hypers = f"lr={h['learning_rate']} | batch={h['batch_size']} | clip={h['clip_epsilon']} | update={h['update_timestep']}"
    else:
        hypers = "N/A"

    # 3. Écriture dans le registre maître
    with open(master_log, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Date", "Algorithm", "Seed", "Hyperparameters", "Mean_Score_Last_100", "Model_Path"])
        
        writer.writerow([date_time, nom_algo, seed, hypers, f"{final_mean_score:.2f}", model_path])
        
    print(f"\nRésumé de l'expérience ajouté au registre : {master_log}")
    print(f"   Score final moyen (100 derniers ep) : {final_mean_score:.2f}")