import csv

def load_yaml_config(filepath):
    """
    Parse un fichier YAML simple sans utiliser de bibliothèque externe.
    Convertit la structure hiérarchique en un dictionnaire Python classique.
    
    Args:
        filepath (str): Le chemin vers le fichier .yaml à lire.
    Returns:
        config: Un dictionnaire contenant les paramètres typés (int, float, str).
    """
    config = {}
    current_section = None

    with open(filepath, 'r') as file:
        for line in file:
            # 1. NETTOYAGE DE LA LIGNE
            # On coupe la ligne au premier '#' pour ignorer les commentaires
            line = line.split('#')[0]
            
            # Si la ligne est vide (ou ne contenait qu'un commentaire), on passe
            if not line.strip():
                continue
                
            # 2. ANALYSE DE LA STRUCTURE (Hiérarchie YAML)
            # L'indentation (les espaces au début) définit si c'est un parent ou un enfant
            indent_level = len(line) - len(line.lstrip())
            clean_line = line.strip()
            
            # Cas A : C'est une section principale (ex: "hypers:" ou "env:")
            if clean_line.endswith(':') and indent_level == 0:
                current_section = clean_line[:-1] # On enlève les deux-points
                config[current_section] = {}      # On prépare le sous-dictionnaire
                
            # Cas B : C'est une ligne avec une valeur (ex: "learning_rate: 0.001")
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
                        # Essaie de le convertir en nombre à virgule
                        value = float(value)
                    except ValueError:
                        # Si ça échoue, c'est du texte pur. On enlève les guillemets.
                        value = value.strip("'\"")
                        
                # 4. RANGEMENT EN MÉMOIRE
                # Si on est dans une section (ex: hypers), on range dans le sous-dictionnaire
                if current_section and indent_level > 0:
                    config[current_section][key] = value
                # Sinon, on range à la racine principale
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