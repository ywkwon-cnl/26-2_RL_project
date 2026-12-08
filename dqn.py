"""DQN family: DQN, Double DQN, Lagrangian (Double) DQN."""
import numpy as np
import torch
import torch.nn.functional as F

from config import LOSS_TARGET
from nets import QNet


class ReplayBuffer:
    """stores r and a per-step cost c; the training reward is r - lam * c at sampling time"""

    def __init__(self, obs_dim, size, rng):
        self.s = np.zeros((size, obs_dim), dtype=np.float32)
        self.s2 = np.zeros((size, obs_dim), dtype=np.float32)
        self.a = np.zeros(size, dtype=np.int64)
        self.r = np.zeros(size, dtype=np.float32)
        self.c = np.zeros(size, dtype=np.float32)
        self.size, self.ptr, self.full = size, 0, False
        self.rng = rng

    def add(self, s, a, r, s2, c=0.0):
        self.s[self.ptr], self.a[self.ptr], self.r[self.ptr], self.s2[self.ptr], self.c[self.ptr] = s, a, r, s2, c
        self.ptr = (self.ptr + 1) % self.size
        self.full = self.full or self.ptr == 0

    def __len__(self):
        return self.size if self.full else self.ptr

    def sample(self, n):
        idx = self.rng.integers(0, len(self), n)
        return (torch.from_numpy(self.s[idx]), torch.from_numpy(self.a[idx]), torch.from_numpy(self.r[idx]),
                torch.from_numpy(self.c[idx]), torch.from_numpy(self.s2[idx]))


class DQNAgent:
    """
    double=False : y = r + gamma * max_a' Q_tgt(s', a')
    double=True  : y = r + gamma * Q_tgt(s', argmax_a' Q(s', a'))
    Continuing task: no terminal mask.
    """
    constrained = False

    def __init__(self, obs_dim, n_actions, tc, double=False, seed=0):
        self.n_actions = n_actions
        self.gamma = tc.gamma
        self.td_loss = tc.td_loss
        self.double = double
        self.lam = 0.0
        self.q = QNet(obs_dim, n_actions, tc.hidden)
        self.q_tgt = QNet(obs_dim, n_actions, tc.hidden)
        self.q_tgt.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=tc.lr_q)
        self.rng = np.random.default_rng(seed)
        self.buf = ReplayBuffer(obs_dim, tc.buffer_size, self.rng)

    @torch.no_grad()
    def act(self, s, eps):
        if self.rng.random() < eps:
            return int(self.rng.integers(self.n_actions))
        return int(self.q(torch.from_numpy(s[None])).argmax(1).item())

    @torch.no_grad()
    def act_greedy(self, s_batch):
        return self.q(torch.as_tensor(s_batch, dtype=torch.float32)).argmax(1).numpy()

    def update(self, batch_size):
        s, a, r, c, s2 = self.buf.sample(batch_size)
        with torch.no_grad():
            if self.double:
                a2 = self.q(s2).argmax(1, keepdim=True)
                q2 = self.q_tgt(s2).gather(1, a2).squeeze(1)
            else:
                q2 = self.q_tgt(s2).max(1).values
            y = r - self.lam * c + self.gamma * q2
        q = self.q(s).gather(1, a[:, None]).squeeze(1)
        loss = F.mse_loss(q, y) if self.td_loss == "mse" else F.smooth_l1_loss(q, y)
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        return loss.item()

    def sync_target(self):
        self.q_tgt.load_state_dict(self.q.state_dict())

    def state_dict(self):
        return self.q.state_dict()

    def load_state_dict(self, sd):
        self.q.load_state_dict(sd)


class LagrangianDQNAgent(DQNAgent):
    """
    Double DQN on r_t = -P_t/P_ref - lam * N_lost,t with dual ascent on lam:
        lam <- max(0, lam + eta * clip((loss_rate - eps_loss) / eps_loss, -1, 1))
    loss_rate is measured on the behavior policy over the last lag_interval slots,
    and lam is updated only after the epsilon-greedy schedule has finished.
    """
    constrained = True

    def __init__(self, obs_dim, n_actions, tc, seed=0):
        super().__init__(obs_dim, n_actions, tc, double=True, seed=seed)
        self.lam = tc.lam_loss
        self.lag_lr = tc.lag_lr
        self.lag_interval = tc.lag_interval
        self.n_lost = self.n_arr = 0

    def observe(self, n_lost, n_arr, t, t_start):
        if t < t_start:
            return
        self.n_lost += n_lost
        self.n_arr += n_arr
        if t % self.lag_interval == 0 and self.n_arr > 0:
            err = (self.n_lost / self.n_arr - LOSS_TARGET) / LOSS_TARGET
            self.lam = max(0.0, self.lam + self.lag_lr * float(np.clip(err, -1.0, 1.0)))
            self.n_lost = self.n_arr = 0

    def state_dict(self):
        return dict(q=self.q.state_dict(), lam=self.lam)

    def load_state_dict(self, sd):
        self.q.load_state_dict(sd["q"])
        self.lam = sd["lam"]
