import os
import csv
import math
import matplotlib.pyplot as plt

def calculate_moving_average(data, window_size):
    """Calcule d'une moyenne glissante."""
    moving_averages = []
    for i in range(len(data)):
        start_idx = max(0, i - window_size + 1)
        window_data = data[start_idx:i+1]
        moving_averages.append(sum(window_data) / len(window_data))
    return moving_averages

def add_learning_curve_to_axis(ax, algo_name, env_name="LunarLander-v3", window=50):
    """Génère la courbe d'apprentissage (Partie GAUCHE ou DROITE)."""
    seeds = [0, 1, 2, 3, 4]
    all_rewards = []
    
    for s in seeds:
        file_path = f"outputs/logs/train_{algo_name}_{env_name}_s{s}.csv"
        if not os.path.exists(file_path):
            continue
            
        rewards = []
        with open(file_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            header = next(reader)
            reward_idx = 1 if 'Reward' not in header else header.index('Reward')
                
            for row in reader:
                if len(row) > reward_idx:
                    try:
                        rewards.append(float(row[reward_idx]))
                    except ValueError:
                        pass
        if rewards: 
            smoothed = calculate_moving_average(rewards, window)
            all_rewards.append(smoothed)

    if not all_rewards:
        ax.text(0.5, 0.5, f"Aucune donnée pour {algo_name}", ha='center', va='center')
        return
    max_length = max(len(r) for r in all_rewards)
    episodes = list(range(max_length))
    
    mean_rewards, ci_95_upper, ci_95_lower = [], [], []

    for i in range(max_length):
        vals = [seed_data[i] for seed_data in all_rewards if i < len(seed_data)]
        
        step_mean = sum(vals) / len(vals)
        mean_rewards.append(step_mean)
        if len(vals) > 1:
            variance = sum((x - step_mean) ** 2 for x in vals) / len(vals)
            std_dev = math.sqrt(variance)
            ci = 1.96 * (std_dev / math.sqrt(len(vals)))
        else:
            ci = 0.0
            
        ci_95_upper.append(step_mean + ci)
        ci_95_lower.append(step_mean - ci)

    ax.plot(episodes, mean_rewards, label='Moyenne', color='#1f77b4', linewidth=2)
    ax.fill_between(episodes, ci_95_lower, ci_95_upper, color='#1f77b4', alpha=0.2, label='CI (95%)')
    ax.axhline(y=200, color='red', linestyle='--', linewidth=1.5, label='Succès (200)')

    ax.set_title(f"Apprentissage {algo_name}", fontsize=13, pad=10)
    ax.set_xlabel("Épisodes", fontsize=11)
    ax.set_ylabel(f"Score (Lissé sur {window})", fontsize=11)
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, linestyle=':', alpha=0.7)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    ax.plot(episodes, mean_rewards, label=f'Moyenne', color='#1f77b4', linewidth=2)
    ax.fill_between(episodes, ci_95_lower, ci_95_upper, color='#1f77b4', alpha=0.2, label='Confiance (95%)')
    ax.axhline(y=200, color='red', linestyle='--', linewidth=1.5, label='Succès (200)')

    ax.set_title(f"Apprentissage {algo_name} ({len(all_rewards)} seeds)", fontsize=13, pad=10)
    ax.set_xlabel("Épisodes", fontsize=11)
    ax.set_ylabel(f"Score (Lissé sur {window})", fontsize=11)
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, linestyle=':', alpha=0.7)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

def add_ablation_study_to_axis(ax):
    """Génère le diagramme en bâtons du milieu"""
    log_file = "outputs/master_experiments_log.csv"
    
    if not os.path.exists(log_file):
        ax.text(0.5, 0.5, "Fichier master_experiments_log.csv introuvable", ha='center', va='center')
        return

    configs_scores = {}
    with open(log_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            algo = row.get("Algorithm", "Unknown")
            hypers = row.get("Hyperparameters", "N/A")
            score_str = row.get("Mean_Score_Last_100", "0")

            try:
                score = float(score_str)
            except ValueError:
                continue

            clean_hypers = hypers.replace(" | ", "\n")
            label = f"{algo}\n{clean_hypers}"

            if label not in configs_scores:
                configs_scores[label] = []
            configs_scores[label].append(score)

    if not configs_scores:
        ax.text(0.5, 0.5, "Aucune donnée dans le CSV", ha='center', va='center')
        return

    labels = []
    means = []
    for label, scores in configs_scores.items():
        labels.append(label)
        means.append(sum(scores) / len(scores))

    colors = ['#4CAF50' if score >= 200 else '#FF9800' if score > 0 else '#F44336' for score in means]
    
    bars = ax.bar(labels, means, color=colors, edgecolor='black', alpha=0.8)
    ax.axhline(y=200, color='red', linestyle='--', linewidth=2, label='Succès (200)')
    ax.axhline(y=0, color='black', linewidth=1)

    for bar in bars:
        yval = bar.get_height()
        offset = 5 if yval >= 0 else -15
        ax.text(bar.get_x() + bar.get_width()/2, yval + offset, 
                 f"{yval:.1f}", ha='center', va='bottom', fontweight='bold', fontsize=9)

    ax.set_title("Ablation Study : Impact des Paramètres", fontsize=13, pad=10)
    ax.set_ylabel("Score Moyen Final", fontsize=11)
    ax.tick_params(axis='x', labelsize=8)
    ax.grid(axis='y', linestyle=':', alpha=0.7)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

def add_distribution_to_axis(ax, algo_name, env_name="LunarLander-v3"):
    """Génère un Boxplot pour la variance et la distribution à droite."""
    seeds = [0, 1, 2, 3, 4]
    final_scores_per_seed = []
    labels = []

    for s in seeds:
        file_path = f"outputs/logs/train_{algo_name}_{env_name}_s{s}.csv"
        if not os.path.exists(file_path):
            continue

        rewards = []
        with open(file_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            header = next(reader)
            reward_idx = 1
            if 'Reward' in header:
                reward_idx = header.index('Reward')

            for row in reader:
                if len(row) > reward_idx:
                    try:
                        rewards.append(float(row[reward_idx]))
                    except ValueError:
                        pass

        if len(rewards) >= 100:
            final_scores_per_seed.append(rewards[-100:])
            labels.append(f"Seed {s}")
        elif rewards:
            final_scores_per_seed.append(rewards)
            labels.append(f"Seed {s}")

    if not final_scores_per_seed:
        ax.text(0.5, 0.5, f"Aucune donnée pour {algo_name}", ha='center', va='center')
        return

    bplot = ax.boxplot(final_scores_per_seed, labels=labels, patch_artist=True)

    colors = ['#FF9999', '#66B2FF', '#99FF99', '#FFCC99', '#D199FF']
    for patch, color in zip(bplot['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.axhline(y=200, color='red', linestyle='--', linewidth=1.5, label='Succès (200)')

    ax.set_title(f"Distribution des scores finaux ({algo_name})", fontsize=13, pad=10)
    ax.set_ylabel("Scores (100 derniers épisodes)", fontsize=11)
    ax.grid(axis='y', linestyle=':', alpha=0.7)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

def generate_full_dashboard():
    """Crée la fenêtre globale et orchestre les trois graphiques."""
    
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 6))
    
    add_learning_curve_to_axis(ax1, algo_name="PPO")
    add_ablation_study_to_axis(ax2)
    add_learning_curve_to_axis(ax3, algo_name="DQN")
    
    plt.tight_layout()
    os.makedirs("outputs/plots", exist_ok=True)
    output_img = "outputs/plots/final_defense_dashboard.png"
    plt.savefig(output_img, dpi=300)
    
    print(f" Tableau de bord sauvegardé sous : {output_img}")

if __name__ == "__main__":
    generate_full_dashboard()