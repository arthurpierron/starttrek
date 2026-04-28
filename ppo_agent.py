import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

class ActorCritic(nn.Module):
    def __init__(self, state_size, action_size, hidden_size):
        super(ActorCritic, self).__init__()
        
        self.actor = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_size),
            nn.Softmax(dim=-1)
        )
        
        self.critic = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)
        )

    def act(self, state):
        action_probs = self.actor(state)
        dist = Categorical(action_probs)
        action = dist.sample()
        return action.item(), dist.log_prob(action)

    def evaluate(self, state, action):
        action_probs = self.actor(state)
        dist = Categorical(action_probs)
        
        action_logprobs = dist.log_prob(action)
        dist_entropy = dist.entropy()
        state_value = self.critic(state)
        return action_logprobs, torch.squeeze(state_value, dim=-1), dist_entropy


class PPOAgent:
    def __init__(self, state_size=8, action_size=4, hidden_size=64, 
                 learning_rate=0.0003, gamma=0.99, clip_epsilon=0.2, k_epochs=4):
        
        self.gamma = gamma
        self.clip_epsilon = clip_epsilon
        self.K_epochs = k_epochs

        self.policy = ActorCritic(state_size, action_size, hidden_size)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)

        self.policy_old = ActorCritic(state_size, action_size, hidden_size)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.memory = []

    def act(self, state, env):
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
        states = torch.FloatTensor([m[0] for m in self.memory])
        actions = torch.LongTensor([m[1] for m in self.memory])
        old_logprobs = torch.FloatTensor([m[2] for m in self.memory])
        rewards = [m[3] for m in self.memory]
        dones = [m[4] for m in self.memory]

        returns = []
        discounted_reward = 0
        for reward, done in zip(reversed(rewards), reversed(dones)):
            if done:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            returns.insert(0, discounted_reward)
        returns = torch.FloatTensor(returns)
        returns = (returns - returns.mean()) / (returns.std() + 1e-5)

        for _ in range(self.K_epochs):
            logprobs, state_values, dist_entropy = self.policy.evaluate(states, actions)
            ratios = torch.exp(logprobs - old_logprobs)
            advantages = returns - state_values.detach()

            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages
            
            loss_actor = -torch.min(surr1, surr2)
            loss_critic = nn.MSELoss()(state_values, returns)
            loss = loss_actor + 0.5 * loss_critic - 0.01 * dist_entropy
            self.optimizer.zero_grad()
            loss.mean().backward()
            self.optimizer.step()
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.memory.clear()