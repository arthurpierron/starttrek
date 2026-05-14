import sys
import subprocess
import re
import statistics
import math 

NUM_SEEDS = 5

if len(sys.argv) > 1:
    ALGO = sys.argv[1].upper() 
else:
    ALGO = "DQN" 
    print(" Aucun algorithme spécifié. Utilisation de DQN par défaut.")

if len(sys.argv) > 2:
    CONFIG_PATH = sys.argv[2]
else:
    CONFIG_PATH = r".\configs\test.yaml"
    print(f" Aucun fichier de config spécifié. Utilisation de {CONFIG_PATH} par défaut.")

MODEL_TEMPLATE = fr".\models\modele_{ALGO}_LunarLander-v3_s{{}}.pth"

print(f" Algorithme : {ALGO}")
print(f" Fichier de configuration : {CONFIG_PATH}")

SCORE_REGEX = re.compile(r"(?:Mean reward|Score moyen|Average score|Mean Return|Moyenne des scores)[\s:=]+([+-]?\d+(?:\.\d+)?)", re.IGNORECASE)

def run_evaluation():
    print("="*60)
    print(" Démarrage de l'évaluation automatisée des modèles...")
    print("="*60)
    
    scores = []

    for seed in range(NUM_SEEDS):
        model_path = MODEL_TEMPLATE.format(seed)
        print(f"\n[Seed {seed}] Évaluation du modèle : {model_path}")
        
        cmd = [sys.executable, "eval.py", CONFIG_PATH, model_path]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, errors='ignore')
            
            if result.returncode != 0:
                print(f" Erreur lors de l'exécution de la seed {seed}.")
                print(result.stderr)
                continue
                
            output = result.stdout
            
            match = SCORE_REGEX.search(output)
            if match:
                score = float(match.group(1))
                scores.append(score)
                print(f" Score détecté : {score}")
            else:
                print(f" Impossible de trouver le score dans l'affichage pour la seed {seed}.")
                print("Sortie brute de eval.py :\n", output)
                
        except Exception as e:
            print(f"Erreur : {e}")

    print("\n" + "="*60)
    print(" BILAN DES ÉVALUATIONS")
    print("="*60)
    
    if not scores:
        print("Aucun score n'a pu être récupéré. Vérifie ta Regex !")
        return

    mean_global = sum(scores) / len(scores)
    median_score = statistics.median(scores)
    min_score = min(scores)
    max_score = max(scores)
    
    if len(scores) > 1:
        variance = statistics.variance(scores)
        stdev = statistics.stdev(scores)
    else:
        variance = 0.0
        stdev = 0.0

    if len(scores) > 0:
        ci_95 = 1.96 * (stdev / math.sqrt(len(scores)))
    else:
        ci_95 = 0.0

    ci_lower = mean_global - ci_95
    ci_upper = mean_global + ci_95
    
    if mean_global != 0:
        ci_percentage = (ci_95 / abs(mean_global)) * 100
    else:
        ci_percentage = 0.0

    print("--- DISTRIBUTION STATISTIQUE ---")
    print(f"Moyenne globale    : {mean_global:.2f} points")
    print(f"Médiane            : {median_score:.2f} points")
    print(f"Minimum / Maximum  : {min_score:.2f} / {max_score:.2f} (Étendue: {max_score - min_score:.2f})")
    print(f"Variance           : {variance:.2f}")
    print(f"Écart-type         : ±{stdev:.2f} points")
    print("-" * 60)

    print("--- VALIDATION DU PROJET (Rapport Epitech) ---")
    print(f"Objectif : Mean score >= 200 over 100 episodes")
    print(f"Résultat officiel : {mean_global:.2f} ± {ci_95:.2f} (CI 95%)")
    print(f"Marge d'erreur    : ± {ci_percentage:.2f} %")
    print(f"Intervalle garanti : [{ci_lower:.2f}  <--->  {ci_upper:.2f}]")
    print("-" * 60)


if __name__ == "__main__":
    run_evaluation()