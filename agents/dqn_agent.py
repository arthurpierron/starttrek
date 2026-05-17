from agents.base_agent import BaseAgent
import torch
import torch.optim as optim
import random
from agents.buffer import ReplayBuffer
import torch.nn as nn
import torch.nn.functional as F

class QNetwork(nn.Module):
    def __init__(self, state_size=8, action_size=4, hidden_size=64):
        """
        Initialise les couches du réseau de neurones.
        state_size: 8 (les infos du vaisseau)
        action_size: 4 (les actions possibles)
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

class DQNAgent(BaseAgent):
    def __init__(self, state_size=8, action_size=4, hidden_size=64, learning_rate=0.0005, buffer_capacity=100000, 
                 batch_size=64, gamma=0.99, tau=0.001):
        
        self.state_size = state_size
        self.action_size = action_size
        self.batch_size = batch_size
        self.gamma = gamma
        self.tau = tau
        self.qnetwork_local = QNetwork(state_size, action_size, hidden_size)
        self.qnetwork_target = QNetwork(state_size, action_size, hidden_size)
        
        self.qnetwork_target.load_state_dict(self.qnetwork_local.state_dict())
        self.qnetwork_target.eval()

        self.optimizer = optim.Adam(self.qnetwork_local.parameters(), lr=learning_rate)

        self.memory = ReplayBuffer(capacity=buffer_capacity)

    def act(self, state, env=None, epsilon=0.0, **kwargs):
        if random.random() < epsilon:
            return env.action_space.sample()
        else:
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            self.qnetwork_local.eval()
            with torch.no_grad():
                q_values = self.qnetwork_local(state_tensor)
            self.qnetwork_local.train()
            return q_values.argmax().item()

    def step(self, state, action, reward, next_state, done):
        self.memory.push(state, action, reward, next_state, done)

    def learn(self):
        if len(self.memory) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        rewards = rewards.squeeze()
        dones = dones.squeeze()
        with torch.no_grad():
            next_q_values = self.qnetwork_target(next_states).max(1)[0]
            q_targets = rewards + (self.gamma * next_q_values * (1 - dones))
        
        q_expected = self.qnetwork_local(states).gather(1, actions).squeeze()
        loss = F.mse_loss(q_expected, q_targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.qnetwork_local.parameters(), max_norm=1.0)
        
        self.optimizer.step()
        for target_param, local_param in zip(self.qnetwork_target.parameters(), self.qnetwork_local.parameters()):
            target_param.data.copy_(self.tau * local_param.data + (1.0 - self.tau) * target_param.data)
        return loss.item()
        
    def save(self, filepath):
        torch.save(self.qnetwork_local.state_dict(), filepath)

    def load(self, filepath):
        self.qnetwork_local.load_state_dict(torch.load(filepath))