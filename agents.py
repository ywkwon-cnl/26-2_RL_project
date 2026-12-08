import torch

from config import TrainConfig
from dqn import DQNAgent, LagrangianDQNAgent
from pg import PGAgent

ALGOS = ("dqn", "ddqn", "lagdqn", "a2c", "ppo")
OFF_POLICY = ("dqn", "ddqn", "lagdqn")


def build_agent(algo, obs_dim, n_actions, tc, seed=0):
    if algo == "dqn":
        return DQNAgent(obs_dim, n_actions, tc, double=False, seed=seed)
    if algo == "ddqn":
        return DQNAgent(obs_dim, n_actions, tc, double=True, seed=seed)
    if algo == "lagdqn":
        return LagrangianDQNAgent(obs_dim, n_actions, tc, seed=seed)
    if algo in ("a2c", "ppo"):
        return PGAgent(obs_dim, n_actions, tc, algo=algo, seed=seed)
    raise ValueError(algo)


def save_agent(path, agent, meta):
    torch.save(dict(state_dict=agent.state_dict(), meta=meta), path)


def load_agent(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    meta = ckpt["meta"]
    tc = TrainConfig(**meta["train"])
    agent = build_agent(meta["algo"], meta["obs_dim"], meta["n_actions"], tc)
    agent.load_state_dict(ckpt["state_dict"])
    return agent, meta
