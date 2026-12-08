"""On-policy actor-critic: A2C and PPO (shared rollout / GAE)."""
import numpy as np
import torch

from nets import ActorCritic


def gae(rew, val, last_val, gamma, lam):
    """rew, val: [T, n_env]. Continuing task -> no done mask, bootstrap with V(s_T)."""
    T = rew.shape[0]
    adv = torch.zeros_like(rew)
    nxt_adv = torch.zeros_like(last_val)
    nxt_val = last_val
    for t in reversed(range(T)):
        delta = rew[t] + gamma * nxt_val - val[t]
        nxt_adv = delta + gamma * lam * nxt_adv
        adv[t] = nxt_adv
        nxt_val = val[t]
    return adv, adv + val


class PGAgent:
    def __init__(self, obs_dim, n_actions, tc, algo="ppo", seed=0):
        assert algo in ("a2c", "ppo")
        self.algo = algo
        self.tc = tc
        self.net = ActorCritic(obs_dim, n_actions, tc.hidden)
        lr = tc.lr_pg if algo == "ppo" else tc.a2c_lr
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr, eps=1e-5)
        self.n_steps = tc.ppo_n_steps if algo == "ppo" else tc.a2c_n_steps
        self.rng = np.random.default_rng(seed)

    @torch.no_grad()
    def act(self, s_batch):
        dist, v = self.net(torch.as_tensor(s_batch))
        a = dist.sample()
        return a.numpy(), dist.log_prob(a), v

    @torch.no_grad()
    def value(self, s_batch):
        return self.net(torch.as_tensor(s_batch))[1]

    @torch.no_grad()
    def act_greedy(self, s_batch):
        dist, _ = self.net(torch.as_tensor(s_batch, dtype=torch.float32))
        return dist.probs.argmax(1).numpy()

    def update(self, ro):
        """ro: dict of tensors obs[T,n,d], act[T,n], logp[T,n], val[T,n], rew[T,n], last_val[n]"""
        tc = self.tc
        adv, ret = gae(ro["rew"], ro["val"], ro["last_val"], tc.gamma, tc.gae_lambda)
        obs = ro["obs"].reshape(-1, ro["obs"].shape[-1])
        act, logp0 = ro["act"].reshape(-1), ro["logp"].reshape(-1)
        adv, ret = adv.reshape(-1), ret.reshape(-1)

        if self.algo == "a2c":
            return self._step(obs, act, logp0, adv, ret, clip=None)

        n = obs.shape[0]
        for _ in range(tc.ppo_epochs):
            perm = torch.from_numpy(self.rng.permutation(n))
            for i in range(0, n, tc.ppo_minibatch):
                j = perm[i:i + tc.ppo_minibatch]
                info = self._step(obs[j], act[j], logp0[j], adv[j], ret[j], clip=tc.ppo_clip)
        return info

    def _step(self, obs, act, logp0, adv, ret, clip):
        tc = self.tc
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        dist, v = self.net(obs)
        logp = dist.log_prob(act)
        if clip is None:
            pi_loss = -(logp * adv).mean()
        else:
            ratio = torch.exp(logp - logp0)
            pi_loss = -torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
        v_loss = 0.5 * (ret - v).pow(2).mean()
        ent = dist.entropy().mean()
        loss = pi_loss + tc.vf_coef * v_loss - tc.ent_coef * ent
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), tc.max_grad_norm)
        self.opt.step()
        return dict(pi_loss=pi_loss.item(), v_loss=v_loss.item(), entropy=ent.item())

    def state_dict(self):
        return self.net.state_dict()

    def load_state_dict(self, sd):
        self.net.load_state_dict(sd)
