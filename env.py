"""
Single-UE uplink with configured grant, delayed CSI and per-packet deadlines.

Slot t (1 ms):
  1) UE observes o_t = (|h_{t-d}|^2, deadline-sorted queue [, options])
  2) action a_t = sleep | (m, Delta)
       m_tx = min(m, queue length)
       P_tx = clip( N0 (2^(m_tx L / BT) - 1) / (G_pl |h_{t-d}|^2) * 10^(Delta/10), [P_min, P_max] )
  3) success iff  m_tx L <= B T log2(1 + P_tx G_pl |h_t|^2 / N0)
  4) aging; packets with no remaining slot are dropped
  5) h_{t+1} = rho h_t + sqrt(1 - rho^2) w_t,  arrivals ~ Poisson(lambda)
"""
from collections import deque

import numpy as np

from config import SysConfig, dbm2mw, db2lin

OBS_MODES = ("base", "hist", "ack")
HIST_LEN = 4


class UplinkPCEnv:
    def __init__(self, cfg: SysConfig, delay=0, obs_mode="base", lam_loss=10.0, seed=None):
        assert obs_mode in OBS_MODES
        self.cfg = cfg
        self.delay = int(delay)
        self.obs_mode = obs_mode
        self.lam_loss = lam_loss
        self.rng = np.random.default_rng(seed)

        self.g_pl = db2lin(-cfg.pl_db)
        self.n0_mw = dbm2mw(cfg.n0_dbm)
        self.p_max_mw = dbm2mw(cfg.p_max_dbm)
        self.p_min_mw = dbm2mw(cfg.p_min_dbm)

        n_mg = len(cfg.p_margin_db)
        self.act_m = np.zeros(cfg.n_actions, dtype=int)
        self.act_margin = np.zeros(cfg.n_actions)
        for m in range(1, cfg.m_max + 1):
            for j, mg in enumerate(cfg.p_margin_db):
                k = 1 + (m - 1) * n_mg + j
                self.act_m[k], self.act_margin[k] = m, db2lin(mg)

        se_pkt = cfg.pkt_bits / (cfg.bw_hz * cfg.t_slot)
        self.snr_req = 2.0 ** (se_pkt * np.arange(cfg.m_max + 1)) - 1.0

        self.n_actions = cfg.n_actions
        self.obs_dim = len(self.reset())

    def x_th(self, m, p_mw):
        """|h|^2 threshold for delivering m packets at p_mw"""
        return self.snr_req[m] * self.n0_mw / (p_mw * self.g_pl)

    def tx_power(self, m, margin_lin):
        p = self.snr_req[m] * self.n0_mw / (self.g_pl * self.h2_delayed()) * margin_lin
        return np.clip(p, self.p_min_mw, self.p_max_mw)

    def decode(self, a, n_q):
        """a: action index, or (m, p_mw) from a reference policy -> (m_tx, p_tx)"""
        if isinstance(a, tuple):
            m, p = a
            return min(m, n_q), p
        m = min(int(self.act_m[a]), n_q)
        return m, (self.tx_power(m, self.act_margin[a]) if m > 0 else 0.0)

    def _fading(self):
        return (self.rng.standard_normal() + 1j * self.rng.standard_normal()) / np.sqrt(2.0)

    def _arrive(self):
        n_arr = self.rng.poisson(self.cfg.arrival_rate)
        n_adm = min(n_arr, self.cfg.buf_size - self.q.sum())
        self.q[self.cfg.deadline] += n_adm
        return n_arr, n_arr - n_adm

    def reset(self):
        cfg = self.cfg
        self.h = self._fading()
        self.h2_hist = deque([np.abs(self.h) ** 2] * (self.delay + HIST_LEN), maxlen=self.delay + HIST_LEN)
        self.q = np.zeros(cfg.deadline + 1, dtype=int)     # q[r]: packets with r slots left, r = 1..deadline
        self.last_fb = 0.0                                 # +1 ACK, -1 NACK, 0 no Tx
        self.last_xth_db = 0.0
        self._arrive()
        return self._obs()

    def h2_delayed(self, k=0):
        """|h_{t-d-k}|^2"""
        return self.h2_hist[-1 - self.delay - k]

    def _obs(self):
        cfg = self.cfg
        o = [np.log10(self.h2_delayed() + 1e-12)]
        o += list(self.q[1:] / 4.0) + [self.q.sum() / cfg.buf_size]
        if self.obs_mode == "hist":
            o += [np.log10(self.h2_delayed(k) + 1e-12) for k in range(1, HIST_LEN)]
        elif self.obs_mode == "ack":
            o += [self.last_fb, self.last_xth_db / 10.0]
        return np.asarray(o, dtype=np.float32)

    def _pop_oldest(self, m):
        for r in range(1, self.cfg.deadline + 1):
            k = min(m, self.q[r])
            self.q[r] -= k
            m -= k
            if m == 0:
                break

    def step(self, a):
        cfg = self.cfg
        n_q = int(self.q.sum())
        m, p = self.decode(a, n_q)
        h2 = np.abs(self.h) ** 2

        tx, ok = m > 0, False
        if tx:
            xth = self.x_th(m, p)
            ok = h2 >= xth
            if ok:
                self._pop_oldest(m)
            p_tot = p / cfg.pa_eff + cfg.p_circuit_mw
            self.last_fb = 1.0 if ok else -1.0
            self.last_xth_db = 10.0 * np.log10(xth)
        else:
            p_tot = cfg.p_sleep_mw
            self.last_fb, self.last_xth_db = 0.0, 0.0

        n_exp = int(self.q[1])
        self.q[1:-1] = self.q[2:]
        self.q[-1] = 0

        self.h = cfg.rho * self.h + np.sqrt(1.0 - cfg.rho ** 2) * self._fading()
        self.h2_hist.append(np.abs(self.h) ** 2)
        n_arr, n_ovf = self._arrive()

        n_lost = n_exp + n_ovf
        r = -p_tot / cfg.p_ref_mw - self.lam_loss * n_lost
        info = dict(p_mw=p_tot, p_tx_mw=p if tx else 0.0, tx=tx, ok=ok, delivered=m if ok else 0,
                    arrived=n_arr, expired=n_exp, overflow=n_ovf, m=m,
                    action=a if not isinstance(a, tuple) else -1)
        return self._obs(), r, info


class VecEnv:
    """synchronous vector env, continuing task (no resets)"""

    def __init__(self, make_fns):
        self.envs = [f() for f in make_fns]
        self.n = len(self.envs)
        self.obs_dim = self.envs[0].obs_dim
        self.n_actions = self.envs[0].n_actions

    def reset(self):
        return np.stack([e.reset() for e in self.envs])

    def step(self, actions):
        obs, rew, infos = zip(*[e.step(int(a)) for e, a in zip(self.envs, actions)])
        return np.stack(obs), np.asarray(rew, dtype=np.float32), list(infos)


def make_env(cfg, delay, obs_mode, lam_loss, seed):
    return lambda: UplinkPCEnv(cfg, delay=delay, obs_mode=obs_mode, lam_loss=lam_loss, seed=seed)
