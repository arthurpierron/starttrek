import csv

def load_yaml_config(filepath):
    """
    Parse un fichier YAML simple sans utiliser de bibliothèque externe.
    Retourne un dictionnaire Python classique.
    """
    config = {}
    current_section = None

    with open(filepath, 'r') as file:
        for line in file:
            line = line.split('#')[0]
            if not line.strip():
                continue
            indent_level = len(line) - len(line.lstrip())
            clean_line = line.strip()
            if clean_line.endswith(':') and indent_level == 0:
                current_section = clean_line[:-1]
                config[current_section] = {}
            elif ':' in clean_line:
                key, value = clean_line.split(':', 1)
                key = key.strip()
                value = value.strip()
                if value.isdigit():
                    value = int(value)
                else:
                    try:
                        value = float(value)
                    except ValueError:
                        value = value.strip("'\"")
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