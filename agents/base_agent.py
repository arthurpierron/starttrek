from abc import ABC, abstractmethod

class BaseAgent(ABC):
    """
    Interface de base pour tous les agents RL.
    Force l'implémentation des méthodes standards.
    """
    
    @abstractmethod
    def act(self, state, env, **kwargs):
        """Prend une décision basée sur l'état."""
        pass

    @abstractmethod
    def step(self, state, action, reward, next_state, done):
        """Enregistre la transition en mémoire."""
        pass

    @abstractmethod
    def learn(self):
        """Met à jour le réseau de neurones."""
        pass

    @abstractmethod
    def save(self, filepath):
        """Sauvegarde les poids du modèle."""
        pass

    @abstractmethod
    def load(self, filepath):
        """Charge les poids du modèle."""
        pass