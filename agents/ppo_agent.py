import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np

class ActorCritic(nn.Module):
    def __init__(self, state_size, action_size, hidden_size):
        super(ActorCritic, self).__init__()
        
        self.actor = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_size),
            #nn.Softmax(dim=-1)
        )
        
        self.critic = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)
        )

    def act(self, state):
        # Le réseau crache des 'logits' (des scores bruts)
        action_logits = self.actor(state) 
        # On dit à PyTorch que ce sont des logits, il fait le Softmax lui-même de façon sécurisée
        dist = Categorical(logits=action_logits) 
        action = dist.sample()
        return action.item(), dist.log_prob(action)

    def evaluate(self, state, action):
        action_logits = self.actor(state)
        # Pareil ici, on utilise logits=...
        dist = Categorical(logits=action_logits)
        
        action_logprobs = dist.log_prob(action)
        dist_entropy = dist.entropy()
        state_value = self.critic(state)
        
        return action_logprobs, torch.squeeze(state_value, dim=-1), dist_entropy


class PPOAgent:
    def __init__(self, state_size=8, action_size=4, hidden_size=64, 
                 learning_rate=0.0003, gamma=0.99, clip_epsilon=0.2, k_epochs=4, batch_size=64):
        
        self.gamma = gamma
        self.clip_epsilon = clip_epsilon
        self.K_epochs = k_epochs
        self.batch_size = batch_size

        self.policy = ActorCritic(state_size, action_size, hidden_size)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)

        self.policy_old = ActorCritic(state_size, action_size, hidden_size)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.memory = []

    def act(self, state, env=None, **kwargs):
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            action, log_prob = self.policy_old.act(state_tensor)
        self.last_log_prob = log_prob.item() 
        return action

    def step(self, state, action, reward, next_state, done):
        self.memory.append((state, action, self.last_log_prob, reward, done))

    def learn(self):
        if len(self.memory) < 2:
            return
            
        states = torch.FloatTensor(np.array([m[0] for m in self.memory]))
        actions = torch.LongTensor([m[1] for m in self.memory])
        old_logprobs = torch.FloatTensor([m[2] for m in self.memory])
        rewards = [m[3] / 100.0 for m in self.memory] 
        dones = [m[4] for m in self.memory]

        returns = []
        discounted_reward = 0
        for reward, done in zip(reversed(rewards), reversed(dones)):
            if done:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            returns.insert(0, discounted_reward)
        returns = torch.FloatTensor(returns)

        for _ in range(self.K_epochs):            
            indices = np.arange(len(states))
            np.random.shuffle(indices)
            
            for start in range(0, len(states), self.batch_size):
                end = start + self.batch_size
                batch_idx = indices[start:end]
                
                b_states = states[batch_idx]
                b_actions = actions[batch_idx]
                b_old_logprobs = old_logprobs[batch_idx]
                b_returns = returns[batch_idx]

                logprobs, state_values, dist_entropy = self.policy.evaluate(b_states, b_actions)
                
                advantages = b_returns - state_values.detach()
                
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                ratios = torch.exp(logprobs - b_old_logprobs)
                surr1 = ratios * advantages
                surr2 = torch.clamp(ratios, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages
                
                loss_actor = -torch.min(surr1, surr2)
                loss_critic = nn.MSELoss()(state_values, b_returns)
                loss = loss_actor + 0.5 * loss_critic - 0.01 * dist_entropy
                
                self.optimizer.zero_grad()
                loss.mean().backward()
                self.optimizer.step()
                
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.memory.clear()

    def save(self, filepath):
        torch.save(self.policy.state_dict(), filepath)

    def load(self, filepath):
        self.policy.load_state_dict(torch.load(filepath))
        self.policy_old.load_state_dict(self.policy.state_dict())