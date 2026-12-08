"""
Non-learning reference policies.

FullPower : P = P_max, m chosen from the outdated CSI as if it were current.
Myopic    : chance-constrained per-slot optimum using the exact conditional
            distribution of the current channel given the delayed sample,
                h_t | h_{t-d} ~ CN(rho^d h_{t-d}, 1 - rho^{2d}),
            i.e. 2|h_t|^2/(1-rho^{2d}) ~ noncentral chi^2(2, 2 rho^{2d}|h_{t-d}|^2/(1-rho^{2d})).
            Among (m, P) with Pr{success} >= 1 - eps, pick the minimum energy per packet.
            No feasible action -> wait, unless the head-of-line packet has <= u slots left,
            in which case send it at P_max. (eps, u) are tuned on validation seeds.
"""
import numpy as np
from scipy.stats import ncx2


def success_prob(env, x_th):
    """Pr{|h_t|^2 >= x_th | |h_{t-d}|^2}, vectorized over x_th."""
    h2_d = env.h2_delayed()
    if env.delay == 0:
        return (h2_d >= x_th).astype(float)
    a = env.cfg.rho ** (2 * env.delay)
    s2 = 1.0 - a
    return ncx2.sf(2.0 * x_th / s2, 2, 2.0 * a * h2_d / s2)


class FullPower:
    name = "FullPower"

    def __init__(self, env):
        pass

    def act(self, env):
        n_q = int(env.q.sum())
        if n_q == 0:
            return 0
        p = env.p_max_mw
        h2_hat = env.h2_delayed()
        m = 1
        for mm in range(env.cfg.m_max, 0, -1):
            if env.x_th(mm, p) <= h2_hat:
                m = mm
                break
        return (min(m, n_q), p)


class Myopic:
    name = "Myopic"

    def __init__(self, env, eps=0.05, u=1):
        self.eps = eps
        self.u = u
        cfg = env.cfg
        self.cfg = cfg
        self.acts = np.arange(1, cfg.n_actions)         # same action set as the agents
        self.m = env.act_m[1:]
        self.margin = env.act_margin[1:]

    def act(self, env):
        n_q = int(env.q.sum())
        if n_q == 0:
            return 0
        p = env.tx_power(self.m, self.margin)
        x_th = env.snr_req[self.m] * env.n0_mw / (p * env.g_pl)
        ps = success_prob(env, x_th)
        feas = (self.m <= n_q) & (ps >= 1.0 - self.eps)
        if feas.any():
            cost = np.where(feas, (p / self.cfg.pa_eff + self.cfg.p_circuit_mw) / self.m, np.inf)
            return int(self.acts[np.argmin(cost)])
        if env.q[1:self.u + 1].sum() > 0:
            return (1, env.p_max_mw)                 # urgent HOL packet
        return 0


MYOPIC_GRID = dict(eps=[0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6], u=[1, 2, 3, 5, 10])
