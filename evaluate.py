"""Policy evaluation on held-out RNG seeds; also usable as a CLI for saved models."""
import argparse
import json

import numpy as np

from config import SysConfig, TEST_SEEDS, EVAL_SLOTS, EVAL_WARMUP
from env import UplinkPCEnv


def rollout(policy, cfg, delay, obs_mode, seeds, slots=EVAL_SLOTS, warmup=EVAL_WARMUP):
    """
    policy: callable(obs_batch [n, obs_dim], envs) -> actions [n]
    Returns per-seed metrics (lists) and pooled action histogram.
    """
    envs = [UplinkPCEnv(cfg, delay=delay, obs_mode=obs_mode, seed=s) for s in seeds]
    obs = np.stack([e.reset() for e in envs])
    n = len(envs)
    acc = {k: np.zeros(n) for k in ("p_mw", "arrived", "delivered", "expired", "overflow", "tx", "nack")}
    act_hist = np.zeros(cfg.n_actions)
    m_hist = np.zeros(cfg.m_max + 1)
    ptx_edges = np.arange(cfg.p_min_dbm, cfg.p_max_dbm + 3.01, 3.0)
    ptx_hist = np.zeros(len(ptx_edges) - 1)
    for t in range(warmup + slots):
        a = policy(obs, envs)
        nxt = []
        for i, e in enumerate(envs):
            o, _, info = e.step(a[i] if isinstance(a[i], tuple) else int(a[i]))
            nxt.append(o)
            if t >= warmup:
                acc["p_mw"][i] += info["p_mw"]
                acc["arrived"][i] += info["arrived"]
                acc["delivered"][i] += info["delivered"]
                acc["expired"][i] += info["expired"]
                acc["overflow"][i] += info["overflow"]
                acc["tx"][i] += info["tx"]
                acc["nack"][i] += info["tx"] and not info["ok"]
                m_hist[info["m"] if info["tx"] else 0] += 1
                if info["action"] >= 0:
                    act_hist[info["action"] if info["tx"] else 0] += 1
                if info["tx"]:
                    ptx_hist[np.clip(np.searchsorted(ptx_edges, 10 * np.log10(info["p_tx_mw"]) + 1e-9) - 1,
                                     0, len(ptx_hist) - 1)] += 1
        obs = np.stack(nxt)

    lost = acc["expired"] + acc["overflow"]
    out = dict(
        power_mw=(acc["p_mw"] / slots).tolist(),
        loss_rate=(lost / np.maximum(acc["arrived"], 1)).tolist(),
        expired_rate=(acc["expired"] / np.maximum(acc["arrived"], 1)).tolist(),
        overflow_rate=(acc["overflow"] / np.maximum(acc["arrived"], 1)).tolist(),
        # energy per delivered bit [nJ/bit]: (mW * 1 ms) / bits
        e_per_bit_nj=(acc["p_mw"] * cfg.t_slot * 1e6 / np.maximum(acc["delivered"] * cfg.pkt_bits, 1)).tolist(),
        tx_ratio=(acc["tx"] / slots).tolist(),
        nack_ratio=(acc["nack"] / np.maximum(acc["tx"], 1)).tolist(),
        action_hist=(act_hist / max(act_hist.sum(), 1)).tolist(),
        m_hist=(m_hist / m_hist.sum()).tolist(),
        ptx_hist=(ptx_hist / max(ptx_hist.sum(), 1)).tolist(),
        ptx_edges_dbm=ptx_edges.tolist(),
    )
    return out


def summarize(m):
    return {k: float(np.mean(v)) for k, v in m.items() if not k.endswith(("hist", "edges_dbm"))}


def baseline_policy(cls, env0, **kw):
    pol = cls(env0, **kw)
    return lambda obs, envs: [pol.act(e) for e in envs]


def agent_policy(agent):
    return lambda obs, envs: agent.act_greedy(obs)


def main():
    from agents import load_agent

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="models/<run>.pt")
    ap.add_argument("--dist", type=float, default=None)
    ap.add_argument("--load", type=float, default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=TEST_SEEDS)
    args = ap.parse_args()

    agent, meta = load_agent(args.model)
    cfg = SysConfig(**meta["sys"])
    if args.dist is not None:
        cfg.dist_m = args.dist
    if args.load is not None:
        cfg.arrival_rate = args.load
    m = rollout(agent_policy(agent), cfg, meta["delay"], meta["obs_mode"], args.seeds)
    print(json.dumps(summarize(m), indent=2))


if __name__ == "__main__":
    main()
