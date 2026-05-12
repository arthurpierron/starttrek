import random
from collections import deque
import torch
import numpy as np

class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.memory = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        experiences = random.sample(self.memory, k=batch_size)
        states = torch.FloatTensor(np.array([e[0] for e in experiences]))
        actions = torch.LongTensor(np.array([e[1] for e in experiences])).unsqueeze(1)
        rewards = torch.FloatTensor(np.array([e[2] for e in experiences])).unsqueeze(1)
        next_states = torch.FloatTensor(np.array([e[3] for e in experiences]))
        dones = torch.FloatTensor(np.array([e[4] for e in experiences], dtype=np.uint8)).unsqueeze(1)
        
        return (states, actions, rewards, next_states, dones)

    def __len__(self):
        return len(self.memory)