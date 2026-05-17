from agents.dqn_agent import DQNAgent
from agents.ppo_agent import PPOAgent  
from agents.random_agent import RandomAgent

def create_agent(config):
    nom_algo = config['algo']['name'].upper()
    

    if nom_algo == "BASELINE_RANDOM":
        return RandomAgent()
    elif nom_algo == "DQN":
        h = config['hypers_dqn']
        return DQNAgent(
            state_size=8, action_size=4, 
            hidden_size=h['hidden_size'],
            learning_rate=h['learning_rate'], 
            buffer_capacity=h['buffer_capacity'],
            batch_size=h['batch_size'], 
            gamma=h['gamma'], 
            tau=h['tau']
        )
    elif nom_algo == "PPO":
        h = config['hypers_ppo']
        return PPOAgent(
            state_size=8, action_size=4, 
            hidden_size=h['hidden_size'],
            learning_rate=h['learning_rate'], 
            gamma=h['gamma'], 
            clip_epsilon=h['clip_epsilon'],
            k_epochs=h['k_epochs'],
            batch_size=h['batch_size']
        )
        
    else:
        raise ValueError(f"Algorithme inconnu : {nom_algo}")