"""
Experiment driver (multiprocessing, resumable: finished runs are skipped).

  python run_experiments.py --exp all                # everything below, in order
  python run_experiments.py --exp baseline           # tune Myopic (eps, u) on VAL, eval baselines on TEST
  python run_experiments.py --exp main               # E1/E2: 5 algorithms x d in {0, 2} x 5 seeds
  python run_experiments.py --exp delay              # E3: d in {1, 2, 3} x obs in {base, hist, ack} x 5 seeds
  python run_experiments.py --exp lambda             # E4: lambda sweep x 5 seeds (lambda=10 reuses main)
  python run_experiments.py --exp general            # E5: load / distance mismatch (no retraining)
  python run_experiments.py --exp sensitivity        # E6: PPO hyperparameters (one at a time) x 3 seeds, d = 2
"""
import argparse
import json
import os
from multiprocessing import Pool

import torch

from agents import ALGOS, load_agent
from baselines import FullPower, Myopic, MYOPIC_GRID
from config import (SysConfig, TrainConfig, TRAIN_SEEDS, VAL_SEEDS, TEST_SEEDS, VAL_SLOTS, LOSS_TARGET, LAM_MAIN,
                    MAIN_ALGO, SENS_SEEDS, SENS_GRID)
from env import UplinkPCEnv
from evaluate import rollout, summarize, baseline_policy, agent_policy
from train import run

ROOT = os.path.dirname(os.path.abspath(__file__))
DELAYS_ALL = (0, 1, 2, 3)
GEN_LOADS = (0.3, 0.4, 0.5, 0.6, 0.7)
GEN_DISTS = (150.0, 175.0, 200.0, 225.0, 250.0)


def run_name(algo, d, obs, lam, seed, tag=""):
    return f"{algo}_d{d}_{obs}_lam{lam:g}_s{seed}{tag}"


def _train_job(job):
    algo, d, obs, lam, seed, steps, tag, *over = job
    if os.path.exists(f"{ROOT}/results/{run_name(algo, d, obs, lam, seed, tag)}.json"):
        return job, "skip"
    run(algo, d, obs, lam, seed, steps=steps, out_dir=ROOT, tag=tag, **(over[0] if over else {}))
    return job, "done"


def sens_tag(key, val):
    return f"_{key}{val:g}"


def train_many(jobs, workers):
    with Pool(workers) as p:
        for job, st in p.imap_unordered(_train_job, jobs):
            print(st, run_name(*job[:5], job[6]), flush=True)


def _myopic_val(args):
    d, eps, u = args
    cfg = SysConfig()
    env0 = UplinkPCEnv(cfg, delay=d)
    s = summarize(rollout(baseline_policy(Myopic, env0, eps=eps, u=u), cfg, d, "base", VAL_SEEDS, slots=VAL_SLOTS))
    return d, eps, u, s["power_mw"], s["loss_rate"]


def _baseline_test(args):
    d, name, kw = args
    cfg = SysConfig()
    env0 = UplinkPCEnv(cfg, delay=d)
    cls = FullPower if name == "FullPower" else Myopic
    return d, name, kw, rollout(baseline_policy(cls, env0, **kw), cfg, d, "base", TEST_SEEDS)


def exp_baseline(workers):
    grid = [(d, e, u) for d in DELAYS_ALL for e in MYOPIC_GRID["eps"] for u in MYOPIC_GRID["u"]]
    with Pool(workers) as p:
        val = p.map(_myopic_val, grid)
    best = {}
    for d in DELAYS_ALL:
        rows = [r for r in val if r[0] == d]
        ok = [r for r in rows if r[4] <= LOSS_TARGET]
        pick = min(ok, key=lambda r: r[3]) if ok else min(rows, key=lambda r: r[4])
        best[d] = dict(eps=pick[1], u=pick[2])
        print(f"d={d}: Myopic eps={pick[1]} u={pick[2]} val P={pick[3]:.1f} loss={100*pick[4]:.2f}%")

    jobs = [(d, "FullPower", {}) for d in DELAYS_ALL] + [(d, "Myopic", best[d]) for d in DELAYS_ALL]
    with Pool(workers) as p:
        test = p.map(_baseline_test, jobs)
    out = dict(myopic_grid=[dict(delay=r[0], eps=r[1], u=r[2], power_mw=r[3], loss_rate=r[4]) for r in val],
               myopic_best=best, test={})
    for d, name, kw, m in test:
        out["test"][f"{name}_d{d}"] = dict(delay=d, policy=name, params=kw, metrics=m)
        s = summarize(m)
        print(f"{name:9s} d={d}: P={s['power_mw']:.1f} mW loss={100*s['loss_rate']:.2f}%")
    with open(f"{ROOT}/results/baselines.json", "w") as f:
        json.dump(out, f)


GEN_SEEDS = TEST_SEEDS[:3]
GEN_SLOTS = 10_000


def _gen_cfgs():
    for ld in GEN_LOADS:
        yield "load", ld, SysConfig(arrival_rate=ld)
    for dist in GEN_DISTS:
        yield "dist", dist, SysConfig(dist_m=dist)


def _gen_model(path):
    torch.set_num_threads(1)
    agent, meta = load_agent(path)
    rows = []
    for axis, x, cfg in _gen_cfgs():
        s = summarize(rollout(agent_policy(agent), cfg, meta["delay"], meta["obs_mode"], GEN_SEEDS, slots=GEN_SLOTS))
        rows.append(dict(policy=meta["algo"], seed=meta["seed"], axis=axis, x=x, **s))
    return rows


def _gen_baseline(args):
    name, kw, d = args
    rows = []
    for axis, x, cfg in _gen_cfgs():
        env0 = UplinkPCEnv(cfg, delay=d)
        cls = FullPower if name == "FullPower" else Myopic
        s = summarize(rollout(baseline_policy(cls, env0, **kw), cfg, d, "base", GEN_SEEDS, slots=GEN_SLOTS))
        rows.append(dict(policy=name, seed=-1, axis=axis, x=x, **s))
    return rows


def exp_general(workers, d=2):
    with open(f"{ROOT}/results/baselines.json") as f:
        best = json.load(f)["myopic_best"][str(d)]
    paths = [f"{ROOT}/models/{run_name(a, d, 'base', LAM_MAIN, s)}.pt" for a in ALGOS for s in TRAIN_SEEDS]
    paths = [p for p in paths if os.path.exists(p)]
    with Pool(workers) as p:
        rows = sum(p.map(_gen_model, paths), [])
        rows += sum(p.map(_gen_baseline, [("FullPower", {}, d), ("Myopic", best, d)]), [])
    with open(f"{ROOT}/results/generalization_d{d}.json", "w") as f:
        json.dump(rows, f)
    print(f"{len(rows)} rows saved")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["all", "baseline", "main", "delay", "lambda", "general", "sensitivity"])
    ap.add_argument("--algo", default=MAIN_ALGO, choices=ALGOS)
    ap.add_argument("--steps", type=int, default=TrainConfig.total_steps)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    args = ap.parse_args()
    os.makedirs(f"{ROOT}/results", exist_ok=True)
    os.makedirs(f"{ROOT}/models", exist_ok=True)

    seeds = args.seeds or TRAIN_SEEDS
    exps = ["baseline", "main", "delay", "lambda", "general", "sensitivity"] if args.exp == "all" else [args.exp]
    for exp in exps:
        print(f"== {exp} ==", flush=True)
        if exp == "baseline":
            exp_baseline(args.workers)
        elif exp == "main":
            train_many([(a, d, "base", LAM_MAIN, s, args.steps, "") for d in (0, 2) for s in seeds for a in ALGOS],
                       args.workers)
        elif exp == "delay":
            train_many([(args.algo, d, o, LAM_MAIN, s, args.steps, "")
                        for s in seeds for d in (1, 2, 3) for o in ("base", "hist", "ack")], args.workers)
        elif exp == "lambda":
            train_many([(args.algo, 2, "base", lam, s, args.steps, "")
                        for s in seeds for lam in (1.0, 3.0, 10.0, 30.0, 100.0)], args.workers)
        elif exp == "general":
            exp_general(args.workers)
        elif exp == "sensitivity":
            train_many([(args.algo, 2, "base", LAM_MAIN, s, args.steps, sens_tag(k, v), {k: v})
                        for s in SENS_SEEDS for k, vals in SENS_GRID.items() for v in vals], args.workers)

if __name__ == "__main__":
    main()
