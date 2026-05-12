"""
Script d'automatisation des entraînements.
Lance la même configuration d'apprentissage sur plusieurs seeds différentes
pour évaluer la reproductibilité et la stabilité de l'agent.
"""

import subprocess
import sys
import os

def update_yaml_seed(yaml_path, new_seed):
    """
    Lit un fichier YAML, modifie la valeur de la seed,
    et sauvegarde les modifications de manière propre.
    """
    with open(yaml_path, 'r') as file:
        lines = file.readlines()
        
    with open(yaml_path, 'w') as file:
        for line in lines:
            if line.strip().startswith('env_seed:'):
                indentation = line[:len(line) - len(line.lstrip())]
                file.write(f"{indentation}env_seed: {new_seed}\n")
            else:
                file.write(line)

def run_multiple_seeds(yaml_path, seeds_to_test):
    """
    Orchestre le lancement séquentiel de train.py pour chaque seed.
    """
    print("="*50)
    print(f"Démarrage de l'automatisation : {len(seeds_to_test)} seeds à tester.")
    print("="*50)
    
    with open(yaml_path, 'r') as file:
        original_config = file.read()

    try:
        for index, seed in enumerate(seeds_to_test):
            print(f"\n[{index + 1}/{len(seeds_to_test)}] Préparation du run avec la Seed: {seed}")
            
            update_yaml_seed(yaml_path, seed)
            
            print(f"Lancement de : python3 train.py {yaml_path}")
            
            # subprocess.run met le script actuel en pause jusqu'à ce que train.py finisse
            result = subprocess.run(["python3", "train.py", yaml_path])
            
            # Vérification des erreurs
            if result.returncode != 0:
                print(f" Erreur lors de l'entraînement avec la seed {seed}.")
                break
            else:
                print(f" Entraînement avec la seed {seed} terminé avec succès.")
                
    finally:
        # 3. Restauration du fichier YAML original (même s'il y a eu un crash)
        with open(yaml_path, 'w') as file:
            file.write(original_config)
        print("\n" + "="*50)
        print("Automatisation terminée. Fichier YAML restauré.")
        print("Consultez outputs/master_experiments_log.csv pour voir les résultats globaux.")
        print("="*50)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 run_seeds.py <chemin_du_config.yaml>")
        sys.exit(1)
        
    yaml_config_path = sys.argv[1]
    
    if not os.path.exists(yaml_config_path):
        print(f"Erreur : Le fichier {yaml_config_path} n'existe pas.")
        sys.exit(1)

    seeds_list = [0, 1, 2, 3, 4]
    
    run_multiple_seeds(yaml_config_path, seeds_list)