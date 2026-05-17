from agents.base_agent import BaseAgent

class RandomAgent(BaseAgent):
    """
    Agent de base (Baseline) qui prend des décisions 100% aléatoires.
    Ne possède pas de mémoire et n'apprend rien.
    """
    def __init__(self):
        pass

    def act(self, state, env, **kwargs):
        return env.action_space.sample()

    def step(self, state, action, reward, next_state, done):
        pass

    def learn(self):
        return None

    def save(self, filepath):
        pass

    def load(self, filepath):
        pass