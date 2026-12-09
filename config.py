from dataclasses import dataclass, asdict

import numpy as np


def dbm2mw(x_dbm):
    return 10.0 ** (np.asarray(x_dbm) / 10.0)


def db2lin(x_db):
    return 10.0 ** (np.asarray(x_db) / 10.0)


@dataclass
class SysConfig:
    fc_ghz: float = 2.0
    bw_hz: float = 1e6
    t_slot: float = 1e-3
    noise_figure_db: float = 7.0
    dist_m: float = 200.0
    rho: float = 0.9                     # AR(1), ~55 km/h at 2 GHz with 1 ms slots

    pkt_bits: int = 1000
    arrival_rate: float = 0.5            # Poisson, packets/slot
    deadline: int = 10                   # slots, arrival slot included
    buf_size: int = 20

    p_margin_db: tuple = (0.0, 2.0, 4.0, 7.0, 10.0)
    p_max_dbm: float = 23.0
    p_min_dbm: float = 0.0
    m_max: int = 4
    pa_eff: float = 0.35
    p_circuit_mw: float = 100.0
    p_sleep_mw: float = 10.0

    @property
    def n0_dbm(self):
        return -174.0 + 10.0 * np.log10(self.bw_hz) + self.noise_figure_db

    @property
    def pl_db(self):
        return 38.5 + 35.0 * np.log10(self.dist_m)

    @property
    def n_actions(self):
        return 1 + self.m_max * len(self.p_margin_db)

    @property
    def p_ref_mw(self):
        return dbm2mw(self.p_max_dbm) / self.pa_eff + self.p_circuit_mw

    def to_dict(self):
        return asdict(self)


@dataclass
class TrainConfig:
    total_steps: int = 1_000_000
    gamma: float = 0.97
    lam_loss: float = 10.0               # weight per lost packet (initial value for lagdqn)
    hidden: tuple = (128, 128)
    log_interval: int = 5_000

    lr_q: float = 5e-4
    buffer_size: int = 100_000
    batch_size: int = 128
    learning_starts: int = 5_000
    train_freq: int = 2
    target_update: int = 2_000
    td_loss: str = "mse"                 # 'mse' | 'huber'
    eps_start: float = 1.0
    eps_end: float = 0.02
    eps_frac: float = 0.3
    lag_lr: float = 0.5                  # dual step size of lagdqn
    lag_interval: int = 2_000            # slots per dual update

    n_envs: int = 8
    lr_pg: float = 3e-4
    gae_lambda: float = 0.95
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    a2c_n_steps: int = 16
    a2c_lr: float = 7e-4
    ppo_n_steps: int = 256
    ppo_epochs: int = 10
    ppo_minibatch: int = 256
    ppo_clip: float = 0.2

    def to_dict(self):
        return asdict(self)


TRAIN_SEEDS = [0, 1, 2, 3, 4]
VAL_SEEDS = [100, 101, 102]
TEST_SEEDS = [1000, 1001, 1002, 1003, 1004]
EVAL_SLOTS = 20_000
VAL_SLOTS = 10_000
EVAL_WARMUP = 500
LOSS_TARGET = 0.01
LAM_MAIN = 10.0
MAIN_ALGO = "ppo"
SENS_SEEDS = [0, 1, 2]
SENS_GRID = {"lr_pg": (1e-4, 1e-3), "ppo_clip": (0.1, 0.3), "ent_coef": (0.0, 0.05),
             "ppo_n_steps": (64, 1024), "gamma": (0.9, 0.99)}
