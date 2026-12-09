"""
Figures and summary tables from results/*.json.

  python plot_results.py            # figures -> figures/, tables -> results/summary.md, results/table_significance.csv
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy import stats

from config import SysConfig, TrainConfig, LOSS_TARGET, LAM_MAIN, MAIN_ALGO, SENS_GRID

ROOT = os.path.dirname(os.path.abspath(__file__))
RES, FIG = f"{ROOT}/results", f"{ROOT}/figures"
SMOOTH_WIN = 10                      # learning-curve moving average, in log points (5k slots each)

ALGO_LABEL = {"dqn": "DQN", "ddqn": "Double DQN", "lagdqn": "Lagrangian DQN", "a2c": "A2C", "ppo": "PPO"}
ALGO_COLOR = {"dqn": "#1f77b4", "ddqn": "#9467bd", "lagdqn": "#2ca02c", "a2c": "#ff7f0e", "ppo": "#d62728"}
ALGO_MARK = {"dqn": "o", "ddqn": "s", "lagdqn": "D", "a2c": "^", "ppo": "v"}
OBS_LABEL = {"base": "Base state", "hist": "+ CSI history", "ack": "+ ACK/NACK feedback"}
OBS_COLOR = {"base": "#d62728", "hist": "#1f77b4", "ack": "#2ca02c"}
OBS_MARK = {"base": "s", "hist": "o", "ack": "D"}
BL_STYLE = {"FullPower": dict(color="#7f7f7f", ls="--", marker="x", label="Full power"),
            "Myopic": dict(color="k", ls=":", marker="*", label="Myopic (chance-constrained)")}
POWER_LABEL = "Average power consumption (mW)"
LOSS_LABEL = "Packet loss rate (%)"
STEP_LABEL = r"Environment steps ($\times 10^3$)"
LIMIT_LABEL = r"Loss target ($1\%$)"


def style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 13, "axes.labelsize": 15, "legend.fontsize": 12,
        "xtick.labelsize": 12, "ytick.labelsize": 12,
        "axes.linewidth": 1.0, "axes.grid": True, "grid.linestyle": ":", "grid.color": "#b0b0b0", "grid.linewidth": 0.8,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "legend.frameon": True, "legend.fancybox": False, "legend.edgecolor": "#555555", "legend.framealpha": 1.0,
        "lines.linewidth": 1.8, "savefig.dpi": 300, "savefig.bbox": "tight",
    })


def caption(ax, text, y=-0.22):
    ax.text(0.5, y, text, transform=ax.transAxes, ha="center", va="top", fontsize=15)


def limit_line(ax):
    ax.axhline(100 * LOSS_TARGET, color="k", ls="--", lw=1.3)


def ci95(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float(np.mean(x)), 0.0
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def load_runs():
    runs = []
    for p in glob.glob(f"{RES}/*_s*.json"):
        with open(p) as f:
            runs.append(json.load(f))
    return runs


def select(runs, **kw):
    kw.setdefault("tag", "")
    return [r for r in runs if all(r["meta"].get(k, "") == v for k, v in kw.items())]


def run_score(r, split="test"):
    m = r[split]
    return np.mean(m["power_mw"]), np.mean(m["loss_rate"])


def load_baselines():
    p = f"{RES}/baselines.json"
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def bl_metric(bl, name, d, key):
    return float(np.mean(bl["test"][f"{name}_d{d}"]["metrics"][key]))


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(f"{FIG}/{name}.png")
    plt.close(fig)
    print("saved", name)


def bl_handles():
    return [Line2D([], [], color=st["color"], ls=st["ls"], lw=1.5, label=st["label"]) for st in BL_STYLE.values()]


def moving_avg(y, win=SMOOTH_WIN):
    y = np.asarray(y, float)
    k = np.ones(win)
    return np.convolve(y, k, "same") / np.convolve(np.ones_like(y), k, "same")


def fig_learning_curves(runs, bl, lam, d):
    algos = [a for a in ALGO_LABEL if select(runs, algo=a, delay=d, obs_mode="base", lam=lam)]
    if not algos:
        return
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.0))
    for a in algos:
        rs = select(runs, algo=a, delay=d, obs_mode="base", lam=lam)
        step = np.array(rs[0]["curve"]["step"]) / 1e3
        for ax, key, scale in ((axs[0], "power_mw", 1), (axs[1], "loss_rate", 100)):
            y = np.array([moving_avg(r["curve"][key]) for r in rs]) * scale
            mu = y.mean(0)
            hw = stats.t.ppf(0.975, len(rs) - 1) * y.std(0, ddof=1) / np.sqrt(len(rs)) if len(rs) > 1 else 0
            ax.plot(step, mu, color=ALGO_COLOR[a], lw=2.2 if a == MAIN_ALGO else 1.6)
            ax.fill_between(step, np.maximum(mu - hw, 0), mu + hw, color=ALGO_COLOR[a], alpha=0.15, lw=0)
    if bl:
        for name, st in BL_STYLE.items():
            axs[0].axhline(bl_metric(bl, name, d, "power_mw"), color=st["color"], ls=st["ls"], lw=1.5)
            axs[1].axhline(100 * bl_metric(bl, name, d, "loss_rate"), color=st["color"], ls=st["ls"], lw=1.5)
    limit_line(axs[1])
    axs[0].set(xlabel=STEP_LABEL, ylabel=POWER_LABEL)
    axs[1].set(xlabel=STEP_LABEL, ylabel=LOSS_LABEL, ylim=(0, 4))
    caption(axs[0], "(a) Power consumption", y=-0.2)
    caption(axs[1], "(b) Packet loss rate", y=-0.2)
    handles = [Line2D([], [], color=ALGO_COLOR[a], lw=2.2 if a == MAIN_ALGO else 1.6,
                      label=f"{ALGO_LABEL[a]} (n = {len(select(runs, algo=a, delay=d, obs_mode='base', lam=lam))})")
               for a in algos]
    handles += (bl_handles() if bl else []) + [Line2D([], [], color="k", ls="--", lw=1.3, label=LIMIT_LABEL)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    fig.tight_layout(w_pad=2.0)
    save(fig, f"fig1_learning_curves_d{d}")


def fig_algo_compare(runs, bl, lam, delays=(0, 2)):
    fig, axs = plt.subplots(2, len(delays), figsize=(13, 8.5), squeeze=False)
    rows = []
    for j, d in enumerate(delays):
        names, colors, hatches, stats_ = [], [], [], []
        entries = [(ALGO_LABEL[a], ALGO_COLOR[a], "", dict(algo=a)) for a in ALGO_LABEL]
        for label, color, hatch, sel in entries:
            rs = select(runs, delay=d, obs_mode="base", lam=lam, **sel)
            if not rs:
                continue
            p, l = zip(*[run_score(r) for r in rs])
            e = ci95([np.mean(r["test"]["e_per_bit_nj"]) for r in rs])
            (pm, ph), (lm, lh) = ci95(p), ci95(np.array(l) * 100)
            names.append(label); colors.append(color); hatches.append(hatch)
            stats_.append((pm, ph, lm, lh))
            rows.append((d, label, len(rs), pm, ph, lm, lh, e))
        if bl:
            for name, st in BL_STYLE.items():
                pm, lm = bl_metric(bl, name, d, "power_mw"), 100 * bl_metric(bl, name, d, "loss_rate")
                names.append(st["label"].split(" (")[0]); colors.append("white")
                hatches.append("//" if name == "FullPower" else "..")
                stats_.append((pm, 0, lm, 0))
                rows.append((d, st["label"], "-", pm, 0, lm, 0, (bl_metric(bl, name, d, "e_per_bit_nj"), 0)))
        if not names:
            continue
        x = np.arange(len(names))
        pm, ph, lm, lh = np.array(stats_).T
        for i, (key_m, key_h) in enumerate(((pm, ph), (lm, lh))):
            ax = axs[i, j]
            ax.set_axisbelow(True)
            ax.bar(x, key_m, 0.65, yerr=[np.minimum(key_h, key_m), key_h], color=colors, hatch=hatches,
                   edgecolor="k", lw=0.8, capsize=4, error_kw=dict(lw=1.2, ecolor="k"))
            ax.grid(axis="x", visible=False)
        for xi, v, e in zip(x, pm, ph):
            axs[0, j].text(xi, v + e + 4, f"{v:.0f}", ha="center", va="bottom", fontsize=11)
        limit_line(axs[1, j])
        axs[0, j].set_xticks(x, [""] * len(x))
        axs[1, j].set_xticks(x, names, rotation=35, ha="right")
        axs[0, j].set_ylim(0, max(pm + ph) * 1.15)
        caption(axs[1, j], f"({'ab'[j]}) CSI delay $d$ = {d}", y=-0.36)
    axs[0, 0].set_ylabel(POWER_LABEL)
    axs[1, 0].set_ylabel(LOSS_LABEL)
    fig.legend(handles=[Line2D([], [], color="k", ls="--", lw=1.3, label=LIMIT_LABEL)],
               loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(w_pad=2.0, h_pad=0.8)
    save(fig, "fig2_algorithm_comparison")
    return rows


def fig_action_dist(runs, bl, lam, d=2):
    algos = [a for a in ALGO_LABEL if select(runs, algo=a, delay=d, obs_mode="base", lam=lam)]
    if not algos:
        return
    cfg = SysConfig()
    pols = algos + (["Myopic"] if bl else [])
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.0))
    w = 0.8 / len(pols)
    edges = None
    handles = []
    for i, a in enumerate(pols):
        if a == "Myopic":
            m = bl["test"][f"Myopic_d{d}"]["metrics"]
            mh, ph, edges = np.array(m["m_hist"]), np.array(m["ptx_hist"]), m["ptx_edges_dbm"]
            color, hatch, label = "white", "..", "Myopic"
        else:
            rs = select(runs, algo=a, delay=d, obs_mode="base", lam=lam)
            mh = np.mean([r["test"]["m_hist"] for r in rs], 0)
            ph = np.mean([r["test"]["ptx_hist"] for r in rs], 0)
            edges = rs[0]["test"]["ptx_edges_dbm"]
            color, hatch, label = ALGO_COLOR[a], "", ALGO_LABEL[a]
        off = (i - len(pols) / 2 + 0.5) * w
        kw = dict(facecolor=color, hatch=hatch, edgecolor="k", lw=0.6)
        axs[0].bar(np.arange(cfg.m_max + 1) + off, 100 * mh, w * 0.9, **kw)
        axs[1].bar(np.arange(len(ph)) + off, 100 * ph, w * 0.9, **kw)
        handles.append(matplotlib.patches.Patch(label=label, **kw))
    axs[0].set_xticks(np.arange(cfg.m_max + 1), ["Sleep"] + [f"$m$ = {k}" for k in range(1, cfg.m_max + 1)])
    axs[0].set(xlabel="Slot decision", ylabel="Share of slots (%)")
    axs[1].set_xticks(np.arange(len(edges) - 1), [f"{edges[k]:g}–{min(edges[k + 1], cfg.p_max_dbm):g}"
                                                  for k in range(len(edges) - 1)], rotation=35, ha="right")
    axs[1].set(xlabel="Transmit power (dBm)", ylabel="Share of transmissions (%)")
    for ax in axs:
        ax.grid(axis="x", visible=False)
    caption(axs[0], "(a) Packets per slot", y=-0.3)
    caption(axs[1], "(b) Transmit power", y=-0.3)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles))
    fig.tight_layout(w_pad=2.0)
    save(fig, f"fig3_action_distribution_d{d}")


def fig_delay(runs, bl, algo, lam):
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.0))
    rows = []
    for o in OBS_LABEL:
        xs, pm, ph, lm, lh = [], [], [], [], []
        for d in (0, 1, 2, 3):
            rs = select(runs, algo=algo, delay=d, obs_mode=("base" if d == 0 else o), lam=lam)
            if not rs:
                continue
            p, l = zip(*[run_score(r) for r in rs])
            a, b = ci95(p)
            c, e = ci95(np.array(l) * 100)
            xs.append(d); pm.append(a); ph.append(b); lm.append(c); lh.append(e)
            if d > 0 or o == "base":
                rows.append((d, OBS_LABEL[o] if d > 0 else "-", len(rs), a, b, c, e))
        if not xs:
            continue
        xs = np.array(xs) + {"base": -0.06, "hist": 0, "ack": 0.06}[o]
        kw = dict(marker=OBS_MARK[o], ms=8, mfc="white", mew=1.6, capsize=4, color=OBS_COLOR[o])
        axs[0].errorbar(xs, pm, yerr=ph, **kw)
        axs[1].errorbar(xs, lm, yerr=[np.minimum(lh, lm), lh], **kw)
    if bl:
        ds = [0, 1, 2, 3]
        for name, st in BL_STYLE.items():
            kw = dict(color=st["color"], ls=st["ls"], marker=st["marker"], ms=9, lw=1.5)
            axs[0].plot(ds, [bl_metric(bl, name, d, "power_mw") for d in ds], **kw)
            axs[1].plot(ds, [100 * bl_metric(bl, name, d, "loss_rate") for d in ds], **kw)
    limit_line(axs[1])
    for ax in axs:
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xlabel("CSI delay $d$ (slots)")
    axs[0].set_ylabel(POWER_LABEL)
    axs[1].set(ylabel=LOSS_LABEL, ylim=(0, None))
    caption(axs[0], "(a) Power consumption", y=-0.2)
    caption(axs[1], "(b) Packet loss rate", y=-0.2)
    handles = [Line2D([], [], color=OBS_COLOR[o], marker=OBS_MARK[o], ms=8, mfc="white", mew=1.6,
                      label=f"{ALGO_LABEL[algo]}, {OBS_LABEL[o].lower() if o == 'base' else OBS_LABEL[o]}")
               for o in OBS_LABEL]
    if bl:
        handles += [Line2D([], [], color=st["color"], ls=st["ls"], marker=st["marker"], ms=9, lw=1.5,
                           label=st["label"]) for st in BL_STYLE.values()]
    handles.append(Line2D([], [], color="k", ls="--", lw=1.3, label=LIMIT_LABEL))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig4_csi_delay_state")
    return rows


def fig_lambda(runs, bl, algo, d=2):
    """validation split for both RL and Myopic (Myopic eps is tuned on validation)"""
    rs_all = select(runs, algo=algo, delay=d, obs_mode="base")
    lams = sorted({r["meta"]["lam"] for r in rs_all})
    if len(lams) < 3:
        return []
    fig, ax = plt.subplots(figsize=(7.5, 5.4))
    means, rows = [], []
    offsets = {1.0: (8, 4), 3.0: (8, 4), 10.0: (8, 6), 30.0: (-10, -16), 100.0: (8, 4)}
    for lam in lams:
        rs = select(rs_all, lam=lam)
        pv, lv = np.array([run_score(r, "val") for r in rs]).T
        pt, lt = np.array([run_score(r, "test") for r in rs]).T
        ax.plot(100 * lv, pv, "o", color=ALGO_COLOR[algo], alpha=0.3, ms=5, mec="none")
        means.append((100 * lv.mean(), pv.mean()))
        off = offsets.get(lam, (8, 4))
        ax.annotate(rf"$\lambda$ = {lam:g}", means[-1], textcoords="offset points", xytext=off,
                    ha="right" if off[0] < 0 else "left", fontsize=12, color=ALGO_COLOR[algo],
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
        rows.append((lam, len(rs), *ci95(pt), *ci95(100 * lt)))
    means = np.array(means)
    ax.plot(means[:, 0], means[:, 1], "-s", color=ALGO_COLOR[algo], ms=8, mfc="white", mew=1.6,
            label=rf"{ALGO_LABEL[algo]}, varying $\lambda$")
    if bl:
        g = [r for r in bl["myopic_grid"] if r["delay"] == d]
        u = bl["myopic_best"][str(d)]["u"]
        g = sorted([r for r in g if r["u"] == u], key=lambda r: r["loss_rate"])
        ax.plot([100 * r["loss_rate"] for r in g], [r["power_mw"] for r in g], color="k", ls=":", marker="*",
                ms=11, label=rf"Myopic, varying $\epsilon_\mathrm{{M}}$ ($u$ = {u})")
    ax.axvline(100 * LOSS_TARGET, color="k", ls="--", lw=1.3, label=LIMIT_LABEL)
    ax.set(xlabel=LOSS_LABEL, ylabel=POWER_LABEL, xscale="log")
    ax.legend(loc="lower left")
    save(fig, "fig5_lambda_tradeoff")
    return rows


def fig_general(d=2):
    p = f"{RES}/generalization_d{d}.json"
    if not os.path.exists(p):
        return
    with open(p) as f:
        rows = json.load(f)
    fig, axs = plt.subplots(2, 2, figsize=(13, 9.0), sharex="col")
    handles = []
    for j, (axis, xl, x0) in enumerate((("load", "Arrival rate (packets/slot)", 0.5), ("dist", "UE distance (m)", 200))):
        for pol in list(ALGO_LABEL) + list(BL_STYLE):
            rr = [r for r in rows if r["policy"] == pol and r["axis"] == axis]
            if not rr:
                continue
            xs = sorted({r["x"] for r in rr})
            for i, (key, sc) in enumerate((("power_mw", 1), ("loss_rate", 100))):
                stat = [ci95([r[key] * sc for r in rr if r["x"] == x]) for x in xs]
                mu, hw = np.array(stat).T
                if pol in BL_STYLE:
                    st = BL_STYLE[pol]
                    h, = axs[i, j].plot(xs, mu, color=st["color"], ls=st["ls"], marker=st["marker"], ms=9, lw=1.5,
                                        label=st["label"])
                else:
                    h = axs[i, j].errorbar(xs, mu, yerr=[np.minimum(hw, mu), hw], marker=ALGO_MARK[pol], ms=7,
                                           mfc="white", mew=1.4, capsize=3, color=ALGO_COLOR[pol],
                                           label=ALGO_LABEL[pol])
                if (i, j) == (0, 0):
                    handles.append(h)
        for i in range(2):
            axs[i, j].axvline(x0, color="#7f7f7f", lw=1.0)
        limit_line(axs[1, j])
        axs[1, j].set(xlabel=xl)
        axs[1, j].set_ylim(0, 6)
        caption(axs[1, j], f"({'ab'[j]}) {'Traffic load' if axis == 'load' else 'UE distance'} "
                           f"(trained at {x0:g}{' packets/slot' if axis == 'load' else ' m'})", y=-0.2)
    axs[0, 0].set_ylabel(POWER_LABEL)
    axs[1, 0].set_ylabel(LOSS_LABEL)
    handles.append(Line2D([], [], color="k", ls="--", lw=1.3, label=LIMIT_LABEL))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    fig.tight_layout(w_pad=2.0, h_pad=0.8)
    save(fig, f"fig6_generalization_d{d}")


def fig_policy_map(algo, lam, delay, seed=0, n_q=2):
    """greedy action over (delayed CSI, HOL remaining slots) for a fixed queue of n_q packets"""
    path = f"{ROOT}/models/{algo}_d{delay}_base_lam{lam:g}_s{seed}.pt"
    if not os.path.exists(path):
        return
    from agents import load_agent
    agent, meta = load_agent(path)
    cfg = SysConfig(**meta["sys"])
    csi_db = np.linspace(-15, 8, 47)
    hol = np.arange(1, cfg.deadline + 1)
    obs = []
    for r in hol:
        for c in csi_db:
            q = np.zeros(cfg.deadline)
            q[r - 1] = 1
            q[cfg.deadline - 1] += n_q - 1
            obs.append(np.r_[c / 10.0, q / 4.0, n_q / cfg.buf_size])
    a = agent.act_greedy(np.array(obs, dtype=np.float32)).reshape(len(hol), len(csi_db))
    n_p = len(cfg.p_margin_db)
    p_idx = np.where(a == 0, -1, (a - 1) % n_p)
    m = np.where(a == 0, 0, np.minimum((a - 1) // n_p + 1, n_q))
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.0))
    im = axs[0].pcolormesh(csi_db, hol, p_idx, cmap=plt.get_cmap("Blues", n_p + 1), vmin=-1.5, vmax=n_p - 0.5,
                           shading="nearest")
    cb = fig.colorbar(im, ax=axs[0], ticks=np.arange(-1, n_p))
    cb.ax.set_yticklabels(["Sleep"] + [rf"$\Delta$ = {g:g} dB" for g in cfg.p_margin_db])
    im2 = axs[1].pcolormesh(csi_db, hol, m, cmap=plt.get_cmap("Oranges", n_q + 1), vmin=-0.5, vmax=n_q + 0.5,
                            shading="nearest")
    cb2 = fig.colorbar(im2, ax=axs[1], ticks=np.arange(n_q + 1))
    cb2.ax.set_yticklabels(["Sleep"] + [f"{k} packet{'s' if k > 1 else ''}" for k in range(1, n_q + 1)])
    for ax in axs:
        ax.set(xlabel=r"Delayed channel gain $10\log_{10}|h_{t-d}|^2$ (dB)", ylabel="HOL remaining slots")
        ax.grid(False)
        ax.tick_params(top=False, right=False)
    caption(axs[0], f"(a) Power margin ({ALGO_LABEL[algo]}, $d$ = {delay}, queue = {n_q})", y=-0.2)
    caption(axs[1], "(b) Packets sent", y=-0.2)
    fig.tight_layout(w_pad=2.0)
    save(fig, f"fig7_policy_map_{algo}_d{delay}")


def fig_lagrangian(runs, lam):
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.0))
    handles = []
    for d, ls in ((0, "-"), (2, "--")):
        rs = select(runs, algo="lagdqn", delay=d, obs_mode="base", lam=lam)
        if not rs:
            continue
        step = np.array(rs[0]["curve"]["step"]) / 1e3
        for ax, key, sc in ((axs[0], "lam", 1), (axs[1], "loss_rate", 100)):
            y = np.array([r["curve"][key] for r in rs]) * sc
            mu = y.mean(0)
            hw = stats.t.ppf(0.975, len(rs) - 1) * y.std(0, ddof=1) / np.sqrt(len(rs)) if len(rs) > 1 else 0
            ax.plot(step, mu, color=ALGO_COLOR["lagdqn"], ls=ls)
            ax.fill_between(step, np.maximum(mu - hw, 0), mu + hw, color=ALGO_COLOR["lagdqn"], alpha=0.15, lw=0)
        handles.append(Line2D([], [], color=ALGO_COLOR["lagdqn"], ls=ls, label=f"Lagrangian DQN, $d$ = {d} (n = {len(rs)})"))
    if not handles:
        plt.close(fig)
        return
    eps_end = TrainConfig().eps_frac * TrainConfig().total_steps / 1e3
    for ax in axs:
        ax.axvline(eps_end, color="#7f7f7f", lw=1.0)
    axs[0].text(eps_end, axs[0].get_ylim()[1], r" end of $\epsilon$-greedy decay", va="top", fontsize=11, color="#555555")
    limit_line(axs[1])
    axs[0].set(xlabel=STEP_LABEL, ylabel=r"Lagrange multiplier $\lambda$")
    axs[1].set(xlabel=STEP_LABEL, ylabel=LOSS_LABEL, ylim=(0, 4))
    caption(axs[0], r"(a) Multiplier $\lambda$", y=-0.2)
    caption(axs[1], "(b) Packet loss rate (behavior policy)", y=-0.2)
    handles.append(Line2D([], [], color="k", ls="--", lw=1.3, label=LIMIT_LABEL))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig8_lagrangian_dqn")


SENS_LABEL = {"lr_pg": "Learning rate", "ppo_clip": r"Clipping range $\epsilon_\mathrm{CLIP}$", "ent_coef": "Entropy coef.",
              "ppo_n_steps": "Rollout length", "gamma": r"Discount $\gamma$"}


def fig_sensitivity(runs, bl, algo, lam, d=2):
    ref = select(runs, algo=algo, delay=d, obs_mode="base", lam=lam)
    if not ref:
        return []
    tc = TrainConfig()
    rows, groups = [], []
    for key, vals in SENS_GRID.items():
        cells = []
        for v in (vals[0], getattr(tc, key), vals[1]):
            rs = ref if v == getattr(tc, key) else select(runs, algo=algo, delay=d, obs_mode="base", lam=lam,
                                                            tag=f"_{key}{v:g}")
            cells.append((v, rs))
        if all(rs for _, rs in cells):
            groups.append((key, cells))
    if not groups:
        return []
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.2))
    styles = (("Lower value", "#1f77b4", "v"), ("Default", "k", "o"), ("Higher value", ALGO_COLOR["ppo"], "^"))
    for i, (key, cells) in enumerate(groups):
        p_ref, l_ref = np.array([run_score(r) for r in cells[1][1]]).T
        for j, ((v, rs), (_, c, mk)) in enumerate(zip(cells, styles)):
            pw, ls = np.array([run_score(r) for r in rs]).T
            for ax, x in ((axs[0], pw), (axs[1], 100 * ls)):
                m, h = ci95(x)
                ax.errorbar(i + (j - 1) * 0.22, m, yerr=[[min(h, m)], [h]], marker=mk, ms=8, mfc="white" if j == 1 else c,
                            mec=c, mew=1.5, color=c, capsize=4, ls="none")
            if j != 1:
                rows.append(dict(param=key, value=v, n=len(rs), power=ci95(pw), loss=ci95(100 * ls),
                                 p_power=float(stats.ttest_ind(pw, p_ref, equal_var=False).pvalue),
                                 p_loss=float(stats.ttest_ind(ls, l_ref, equal_var=False).pvalue)))
    fmt = lambda k, v: f"{v:.0e}".replace("e-0", "e-") if k == "lr_pg" else f"{v:g}"
    ticks = [f"{SENS_LABEL[k]}\n({' / '.join(fmt(k, v) for v, _ in cells)})" for k, cells in groups]
    for ax in axs:
        ax.set_xticks(range(len(groups)), ticks, fontsize=11)
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-0.5, len(groups) - 0.5)
    if bl:
        st = BL_STYLE["Myopic"]
        axs[0].axhline(bl_metric(bl, "Myopic", d, "power_mw"), color=st["color"], ls=st["ls"], lw=1.5)
        axs[1].axhline(100 * bl_metric(bl, "Myopic", d, "loss_rate"), color=st["color"], ls=st["ls"], lw=1.5)
    limit_line(axs[1])
    axs[0].set_ylabel(POWER_LABEL)
    axs[1].set(ylabel=LOSS_LABEL, ylim=(0, None))
    caption(axs[0], "(a) Power consumption", y=-0.22)
    caption(axs[1], "(b) Packet loss rate", y=-0.22)
    handles = [Line2D([], [], color=c, marker=mk, ls="none", ms=8, mfc="white" if lb == "Default" else c, mec=c,
                      mew=1.5, label=f"{lb} ({'n = 5' if lb == 'Default' else 'n = 3'})") for lb, c, mk in styles]
    if bl:
        handles.append(Line2D([], [], color="k", ls=":", lw=1.5, label=BL_STYLE["Myopic"]["label"]))
    handles.append(Line2D([], [], color="k", ls="--", lw=1.3, label=LIMIT_LABEL))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5)
    fig.tight_layout(w_pad=2.0)
    save(fig, f"fig9_{algo}_sensitivity_d{d}")
    return rows


def seed_metrics(rs):
    p, l = np.array([run_score(r) for r in rs]).T
    return dict(power_mw=p, loss_pct=100 * l)


def significance(runs, bl, best, lam):
    rows = []

    def welch(group, a, b, ra, rb):
        if len(ra) < 2 or len(rb) < 2:
            return
        xa, xb = seed_metrics(ra), seed_metrics(rb)
        for k in xa:
            rows.append(dict(group=group, a=a, b=b, metric=k, n_a=len(ra), n_b=len(rb), mean_a=xa[k].mean(),
                             mean_b=xb[k].mean(), p=float(stats.ttest_ind(xa[k], xb[k], equal_var=False).pvalue)))

    policies = {ALGO_LABEL[a]: dict(algo=a) for a in ALGO_LABEL}
    pairs = (("DQN", "Double DQN"), ("Double DQN", "Lagrangian DQN"), ("DQN", "PPO"), ("Double DQN", "PPO"),
             ("A2C", "PPO"))
    for d in (0, 2):
        sel = {k: select(runs, delay=d, obs_mode="base", lam=lam, **v) for k, v in policies.items()}
        if bl:
            ref = dict(power_mw=bl_metric(bl, "Myopic", d, "power_mw"),
                       loss_pct=100 * bl_metric(bl, "Myopic", d, "loss_rate"))
            for k, rs in sel.items():
                if len(rs) < 2:
                    continue
                x = seed_metrics(rs)
                for m in x:
                    rows.append(dict(group=f"E1/E2 d={d}", a=k, b="Myopic", metric=m, n_a=len(rs), n_b=1,
                                     mean_a=x[m].mean(), mean_b=ref[m], p=float(stats.ttest_1samp(x[m], ref[m]).pvalue)))
        for a, b in pairs:
            welch(f"E1/E2 d={d}", a, b, sel[a], sel[b])
    for d in (1, 2, 3):
        base = select(runs, algo=best, delay=d, obs_mode="base", lam=lam)
        for o in ("hist", "ack"):
            welch(f"E3 d={d}", OBS_LABEL[o], OBS_LABEL["base"],
                  select(runs, algo=best, delay=d, obs_mode=o, lam=lam), base)
    lams = sorted({r["meta"]["lam"] for r in select(runs, algo=best, delay=2, obs_mode="base")})
    for l0, l1 in zip(lams[:-1], lams[1:]):
        welch("E4 d=2", f"λ={l0:g}", f"λ={l1:g}", select(runs, algo=best, delay=2, obs_mode="base", lam=l0),
              select(runs, algo=best, delay=2, obs_mode="base", lam=l1))
    if rows:
        import csv
        with open(f"{RES}/table_significance.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return rows


def write_summary(rows_main, rows_delay, rows_lam, rows_sig, lam, rows_sens=None):
    L = ["# Results summary", "", "Mean ± 95% CI over training seeds; each run is evaluated on "
         "5 test seeds × 20,000 slots.", ""]
    if rows_main:
        L += [f"## Algorithm comparison (λ = {lam:g})", "",
              "| d | Policy | n | Power (mW) | Loss (%) | Energy/bit (nJ) |", "|---|---|---|---|---|---|"]
        for d, name, n, pm, ph, lm, lh, (em, eh) in rows_main:
            L.append(f"| {d} | {name} | {n} | {pm:.1f} ± {ph:.1f} | {lm:.2f} ± {lh:.2f} | {em:.0f} ± {eh:.0f} |")
        L.append("")
    if rows_delay:
        L += ["## CSI delay and state design", "", "| d | State | n | Power (mW) | Loss (%) |", "|---|---|---|---|---|"]
        for d, o, n, pm, ph, lm, lh in sorted(rows_delay):
            L.append(f"| {d} | {o} | {n} | {pm:.1f} ± {ph:.1f} | {lm:.2f} ± {lh:.2f} |")
        L.append("")
    if rows_lam:
        L += ["## λ sweep (d = 2, test)", "", "| λ | n | Power (mW) | Loss (%) |", "|---|---|---|---|"]
        for lam_, n, pm, ph, lm, lh in rows_lam:
            L.append(f"| {lam_:g} | {n} | {pm:.1f} ± {ph:.1f} | {lm:.2f} ± {lh:.2f} |")
        L.append("")
    if rows_sens:
        L += ["## Hyperparameter sensitivity (d = 2, test; one parameter changed at a time)", "",
              "| Parameter | Value | n | Power (mW) | Loss (%) | p (power) | p (loss) |", "|---|---|---|---|---|---|---|"]
        for s in rows_sens:
            L.append(f"| {s['param']} | {s['value']:g} | {s['n']} | {s['power'][0]:.1f} ± {s['power'][1]:.1f} | "
                     f"{s['loss'][0]:.2f} ± {s['loss'][1]:.2f} | {s['p_power']:.3f} | {s['p_loss']:.3f} |")
        L.append("")
    if rows_sig:
        L += ["## Significance tests (test split)", "",
              "Welch t-test between two sets of training seeds; one-sample t-test against the deterministic "
              "Myopic value.", "",
              "| Group | A | B | Metric | n_A | n_B | mean A | mean B | p |", "|---|---|---|---|---|---|---|---|---|"]
        for s in rows_sig:
            L.append(f"| {s['group']} | {s['a']} | {s['b']} | {s['metric']} | {s['n_a']} | {s['n_b']} | "
                     f"{s['mean_a']:.2f} | {s['mean_b']:.2f} | {s['p']:.3f} |")
        L.append("")
    with open(f"{RES}/summary.md", "w") as f:
        f.write("\n".join(L))
    print("\n".join(L))


def main(lam=None, best=MAIN_ALGO):
    lam = lam or LAM_MAIN
    style()
    runs = load_runs()
    bl = load_baselines()
    for d in (0, 2):
        fig_learning_curves(runs, bl, lam, d)
    rows_main = fig_algo_compare(runs, bl, lam)
    fig_action_dist(runs, bl, lam, d=2)
    rows_delay = fig_delay(runs, bl, best, lam)
    rows_lam = fig_lambda(runs, bl, best)
    fig_general()
    for d in (0, 2):
        fig_policy_map(best, lam, d)
    fig_lagrangian(runs, lam)
    rows_sens = fig_sensitivity(runs, bl, best, lam)
    write_summary(rows_main, rows_delay, rows_lam, significance(runs, bl, best, lam), lam, rows_sens)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--best", default=MAIN_ALGO)
    ap.add_argument("--lam", type=float, default=None)
    a = ap.parse_args()
    main(a.lam, a.best)
