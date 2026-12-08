import torch
from torch import nn


def mlp(in_dim, out_dim, hidden=(128, 128)):
    layers, d = [], in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class QNet(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=(128, 128)):
        super().__init__()
        self.f = mlp(obs_dim, n_actions, hidden)

    def forward(self, x):
        return self.f(x)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=(128, 128)):
        super().__init__()
        self.pi = mlp(obs_dim, n_actions, hidden)
        self.v = mlp(obs_dim, 1, hidden)
        # small init on policy head -> near-uniform initial policy
        nn.init.orthogonal_(self.pi[-1].weight, gain=0.01)
        nn.init.zeros_(self.pi[-1].bias)

    def forward(self, x):
        return torch.distributions.Categorical(logits=self.pi(x)), self.v(x).squeeze(-1)
