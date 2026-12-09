"""
Train one agent and evaluate it on validation / test seeds.

  python train.py --algo ddqn --delay 2 --obs base --lam 10 --seed 0
"""
import argparse
import json
import os
import time

import torch

from agents import ALGOS, OFF_POLICY, build_agent, save_agent
from config import SysConfig, TrainConfig, VAL_SEEDS, TEST_SEEDS, VAL_SLOTS, MAIN_ALGO
from env import UplinkPCEnv, VecEnv, make_env, OBS_MODES
from evaluate import rollout, summarize, agent_policy

TRAIN_ENV_SEED_OFFSET = 10_000


class WindowLog:
    def __init__(self):
        self.curve = dict(step=[], reward=[], power_mw=[], loss_rate=[], tx_ratio=[], lam=[])
        self._reset()

    def _reset(self):
        self.r = self.p = self.arr = self.lost = self.tx = 0.0
        self.n = 0

    def add(self, r, info):
        self.r += r
        self.p += info["p_mw"]
        self.arr += info["arrived"]
        self.lost += info["expired"] + info["overflow"]
        self.tx += info["tx"]
        self.n += 1

    def flush(self, step, lam=0.0):
        c = self.curve
        c["step"].append(step)
        c["lam"].append(lam)
        c["reward"].append(self.r / self.n)
        c["power_mw"].append(self.p / self.n)
        c["loss_rate"].append(self.lost / max(self.arr, 1))
        c["tx_ratio"].append(self.tx / self.n)
        self._reset()
        return c["reward"][-1], c["power_mw"][-1], c["loss_rate"][-1]


def train_off_policy(agent, env, tc, verbose):
    log = WindowLog()
    s = env.reset()
    eps_steps = int(tc.eps_frac * tc.total_steps)
    for t in range(1, tc.total_steps + 1):
        eps = max(tc.eps_end, tc.eps_start - (tc.eps_start - tc.eps_end) * t / eps_steps)
        a = agent.act(s, eps)
        s2, r, info = env.step(a)
        if agent.constrained:
            n_lost = info["expired"] + info["overflow"]
            agent.buf.add(s, a, -info["p_mw"] / env.cfg.p_ref_mw, s2, c=n_lost)
            agent.observe(n_lost, info["arrived"], t, eps_steps)
        else:
            agent.buf.add(s, a, r, s2)
        s = s2
        log.add(r, info)
        if t >= tc.learning_starts and t % tc.train_freq == 0:
            agent.update(tc.batch_size)
        if t % tc.target_update == 0:
            agent.sync_target()
        if t % tc.log_interval == 0:
            rr, pp, ll = log.flush(t, agent.lam)
            if verbose:
                print(f"[{t:7d}] eps={eps:.2f} r={rr:.3f} P={pp:.1f}mW loss={100*ll:.2f}% lam={agent.lam:.2f}",
                      flush=True)
    return log.curve


def train_on_policy(agent, venv, tc, verbose):
    log = WindowLog()
    s = venv.reset()
    T, n = agent.n_steps, venv.n
    t = 0
    next_log = tc.log_interval
    while t < tc.total_steps:
        buf = {k: [] for k in ("obs", "act", "logp", "val", "rew")}
        for _ in range(T):
            a, logp, v = agent.act(s)
            s2, r, infos = venv.step(a)
            buf["obs"].append(torch.from_numpy(s))
            buf["act"].append(torch.from_numpy(a))
            buf["logp"].append(logp)
            buf["val"].append(v)
            buf["rew"].append(torch.from_numpy(r))
            for ri, info in zip(r, infos):
                log.add(float(ri), info)
            s = s2
            t += n
            if t >= next_log:
                rr, pp, ll = log.flush(next_log)
                if verbose:
                    print(f"[{next_log:7d}] r={rr:.3f} P={pp:.1f}mW loss={100*ll:.2f}%", flush=True)
                next_log += tc.log_interval
        ro = {k: torch.stack(v) for k, v in buf.items()}
        ro["last_val"] = agent.value(s)
        agent.update(ro)
    return log.curve


def run(algo, delay, obs_mode, lam, seed, steps=None, out_dir=".", verbose=False, tag="", **tc_overrides):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    cfg = SysConfig()
    tc = TrainConfig(lam_loss=lam)
    if steps is not None:
        tc.total_steps = steps
    for k, v in tc_overrides.items():
        setattr(tc, k, v)
    name = f"{algo}_d{delay}_{obs_mode}_lam{lam:g}_s{seed}{tag}"
    env_seed = TRAIN_ENV_SEED_OFFSET + seed

    t0 = time.time()
    if algo in OFF_POLICY:
        env = UplinkPCEnv(cfg, delay=delay, obs_mode=obs_mode, lam_loss=lam, seed=env_seed)
        agent = build_agent(algo, env.obs_dim, env.n_actions, tc, seed=seed)
        curve = train_off_policy(agent, env, tc, verbose)
        obs_dim, n_act = env.obs_dim, env.n_actions
    else:
        venv = VecEnv([make_env(cfg, delay, obs_mode, lam, env_seed * 100 + i) for i in range(tc.n_envs)])
        agent = build_agent(algo, venv.obs_dim, venv.n_actions, tc, seed=seed)
        curve = train_on_policy(agent, venv, tc, verbose)
        obs_dim, n_act = venv.obs_dim, venv.n_actions
    train_time = time.time() - t0

    pol = agent_policy(agent)
    val = rollout(pol, cfg, delay, obs_mode, VAL_SEEDS, slots=VAL_SLOTS)
    test = rollout(pol, cfg, delay, obs_mode, TEST_SEEDS)

    meta = dict(algo=algo, delay=delay, obs_mode=obs_mode, lam=lam, seed=seed, tag=tag,
                obs_dim=obs_dim, n_actions=n_act, sys=cfg.to_dict(), train=tc.to_dict())
    os.makedirs(f"{out_dir}/models", exist_ok=True)
    os.makedirs(f"{out_dir}/results", exist_ok=True)
    save_agent(f"{out_dir}/models/{name}.pt", agent, meta)
    res = dict(meta=meta, curve=curve, val=val, test=test, train_time_sec=train_time,
               final_lam=float(agent.lam) if hasattr(agent, "lam") else None)
    with open(f"{out_dir}/results/{name}.json", "w") as f:
        json.dump(res, f)
    if verbose:
        sv, st = summarize(val), summarize(test)
        print(f"{name}: {train_time:.0f}s | val P={sv['power_mw']:.1f} loss={100*sv['loss_rate']:.2f}% "
              f"| test P={st['power_mw']:.1f} loss={100*st['loss_rate']:.2f}%")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=ALGOS, default=MAIN_ALGO)
    ap.add_argument("--delay", type=int, default=2)
    ap.add_argument("--obs", choices=OBS_MODES, default="base")
    ap.add_argument("--lam", type=float, default=TrainConfig.lam_loss)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None)
    args = ap.parse_args()
    run(args.algo, args.delay, args.obs, args.lam, args.seed, args.steps, verbose=True)


if __name__ == "__main__":
    main()
