# Reinforcement Learning < START TREK />

## Description

This project is part of the first missions exploring our solar system. The goal is to set up a relay base on the Moon before heading to Mars. To achieve this without risking human pilots, we need to train a lunar module to land autonomously.

This repository implements a **Reinforcement Learning (RL)** agent to solve the **LunarLander-v3** environment from **Gymnasium**. The agent learns by trial and error from sparse rewards to safely land the module.

## Objectives and Deliverables

*   **Goal:** Achieve a mean score $\ge$ 200 over 100 consecutive episodes.
*   **Deliverables:**
    *   Codebase for training (`train.py`) and evaluation (`eval.py`).
    *   YAML configurations for each run (in `configs/`).
    *   Tracking & Assets: Plots for returns/episode lengths, termination cause statistics, and videos of the agent (in `outputs/`).
    *   One-click reproduction scripts (`scripts/`).
    *   A short report detailing the setup, results, ablation studies, limits, and next steps.

## Project Structure

```text
├── agents/               # Contains RL agents implementations (DQN, PPO, Random, etc.)
├── configs/              # YAML configuration files for experiments (Baseline, DQN, PPO)
├── models/               # Saved trained models
├── outputs/              # Logs, plots, and videos generated during training/evaluation
├── scripts/              # Reproduction and visualization scripts (train_seeds.py, eval_seeds.py, plot_dashboard.py)
├── train.py              # Main script to train an agent
├── eval.py               # Main script to evaluate a trained agent
└── README.md             # This file
```

## Prerequisites

*   Python 3.x
*   [Gymnasium](https://gymnasium.farama.org/) (with `box2d` dependencies for LunarLander)
*   [PyTorch](https://pytorch.org/)

You can install the required packages (assuming a standard setup, you might want to create a `requirements.txt`):
```bash
pip install gymnasium[box2d] torch numpy pyyaml pandas matplotlib
```

## Usage

### 1. Training

To train an agent, run `train.py`. It takes the path to the YAML configuration file as the first argument.

```bash
python train.py configs/DQN.yaml
```

### 2. Evaluation

To evaluate a trained model, run `eval.py`. It takes the path to the YAML configuration file as the first argument and the path to the trained model as the second argument.

```bash
python eval.py configs/DQN.yaml models/DQN/best_model_DQN.pth
```

### 3. Reproducibility

To ensure reproducibility (training across $\ge$ 5 seeds) and generate aggregated plots, use the scripts provided in the `scripts/` folder.

```bash
# Train across multiple seeds using a specific config
python3 scripts/train_seeds.py configs/DQN.yaml

# Evaluate and aggregate results for a specific algorithm and config
python3 scripts/eval_seeds.py DQN configs/DQN.yaml

# Generate final dashboard / plots (automatically uses data from all seeds)
python scripts/plot_dashboard.py
```

### 4. Configuration Examples

The hyperparameters, environment settings, and seeds are managed via YAML files located in the `configs/` directory.

**Example for DQN (`configs/DQN.yaml`):**

```yaml
env:
  name: "LunarLander-v3"
  max_episodes: 800

algo:
  name: "DQN"

seeds:
  env_seed: 4

hypers_dqn:
  epsilon_start: 1.0
  epsilon_min: 0.01
  epsilon_decay: 0.996
  learning_rate: 0.00025
  buffer_capacity: 100000 
  batch_size: 128
  gamma: 0.99
  tau: 0.0005
  hidden_size: 64
```

**Example for PPO (`configs/PPO.yaml`):**

```yaml
env:
  name: "LunarLander-v3"
  max_episodes: 3000

algo:
  name: "PPO"

seeds:
  env_seed: 4

hypers_ppo:
  learning_rate: 0.00015
  gamma: 0.99
  clip_epsilon: 0.15
  update_timestep: 2000
  hidden_size: 256
  k_epochs: 10
  batch_size: 128
```

## Acceptance Criteria Met

*   **Performance:** Mean score $\ge$ 200 over 100 consecutive episodes.
*   **Logging:** Correctly handles and logs `terminated` vs `truncated` states and termination reasons (crash, out-of-view, sleep).
*   **Reproducibility:** One-click script regenerates plots and CSVs within $\pm$ 5% across multiple seeds.

## Authors

*   Arthur Pierron
*   Thomas Berroyer
