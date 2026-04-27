import torch
import torch.optim as optim
import random

from model import QNetwork
from buffer import ReplayBuffer

class Agent:
    def __init__(self, state_size=8, action_size=4, learning_rate=5e-4):
        self.state_size = state_size
        self.action_size = action_size

        self.qnetwork_local = QNetwork(state_size, action_size)
        self.qnetwork_target = QNetwork(state_size, action_size)
        
        self.qnetwork_target.load_state_dict(self.qnetwork_local.state_dict())
        self.qnetwork_target.eval()

        self.optimizer = optim.Adam(self.qnetwork_local.parameters(), lr=learning_rate)
        self.memory = ReplayBuffer(capacity=100000)

    def act(self, state, epsilon, env):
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

    def learn(self, batch_size=64, gamma=0.99, tau=1e-3):
        if len(self.memory) < batch_size:
            return
        states, actions, rewards, next_states, dones = self.memory.sample(batch_size)

        with torch.no_grad():
            next_q_values = self.qnetwork_target(next_states).max(1)[0]
            q_targets = rewards + (gamma * next_q_values * (1 - dones))

        q_expected = self.qnetwork_local(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        loss = torch.nn.MSELoss()(q_expected, q_targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        for target_param, local_param in zip(self.qnetwork_target.parameters(), self.qnetwork_local.parameters()):
            target_param.data.copy_(tau * local_param.data + (1.0 - tau) * target_param.data)