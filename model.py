import torch
import torch.nn as nn
import torch.nn.functional as F

class QNetwork(nn.Module):
    def __init__(self, state_size=8, action_size=4, hidden_size=64):
        """
        Initialise les couches du réseau de neurones.
        state_size: 8 (les infos du vaisseau)
        action_size: 4 (les boutons de la manette)
        hidden_size: le nombre de neurones dans les couches cachées
        """
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, action_size)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.fc3(x)