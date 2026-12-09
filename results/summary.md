# Results summary

Mean ¡¾ 95% CI over training seeds; each run is evaluated on 5 test seeds ¡¿ 20,000 slots.

## Algorithm comparison (¥ë = 10)

| d | Policy | n | Power (mW) | Loss (%) | Energy/bit (nJ) |
|---|---|---|---|---|---|
| 0 | DQN | 5 | 101.9 ¡¾ 2.1 | 0.40 ¡¾ 0.17 | 203 ¡¾ 4 |
| 0 | Double DQN | 5 | 102.1 ¡¾ 1.3 | 0.38 ¡¾ 0.12 | 203 ¡¾ 3 |
| 0 | Lagrangian DQN | 5 | 96.5 ¡¾ 1.7 | 0.93 ¡¾ 0.08 | 193 ¡¾ 3 |
| 0 | A2C | 5 | 117.0 ¡¾ 39.0 | 0.93 ¡¾ 1.13 | 234 ¡¾ 76 |
| 0 | PPO | 5 | 97.9 ¡¾ 1.0 | 0.25 ¡¾ 0.10 | 195 ¡¾ 2 |
| 0 | Full power | - | 302.2 ¡¾ 0.0 | 0.00 ¡¾ 0.00 | 600 ¡¾ 0 |
| 0 | Myopic (chance-constrained) | - | 106.9 ¡¾ 0.0 | 0.01 ¡¾ 0.00 | 212 ¡¾ 0 |
| 2 | DQN | 5 | 199.0 ¡¾ 2.1 | 0.77 ¡¾ 0.18 | 398 ¡¾ 4 |
| 2 | Double DQN | 5 | 210.3 ¡¾ 11.0 | 0.57 ¡¾ 0.24 | 420 ¡¾ 21 |
| 2 | Lagrangian DQN | 5 | 197.4 ¡¾ 5.9 | 0.82 ¡¾ 0.17 | 395 ¡¾ 12 |
| 2 | A2C | 5 | 189.5 ¡¾ 14.8 | 1.51 ¡¾ 1.28 | 382 ¡¾ 25 |
| 2 | PPO | 5 | 192.0 ¡¾ 5.4 | 0.64 ¡¾ 0.20 | 384 ¡¾ 11 |
| 2 | Full power | - | 324.4 ¡¾ 0.0 | 0.10 ¡¾ 0.00 | 645 ¡¾ 0 |
| 2 | Myopic (chance-constrained) | - | 207.0 ¡¾ 0.0 | 0.91 ¡¾ 0.00 | 415 ¡¾ 0 |

## CSI delay and state design

| d | State | n | Power (mW) | Loss (%) |
|---|---|---|---|---|
| 0 | - | 5 | 97.9 ¡¾ 1.0 | 0.25 ¡¾ 0.10 |
| 1 | + ACK/NACK feedback | 5 | 169.1 ¡¾ 2.1 | 0.46 ¡¾ 0.10 |
| 1 | + CSI history | 5 | 170.6 ¡¾ 3.3 | 0.54 ¡¾ 0.15 |
| 1 | Base state | 5 | 168.4 ¡¾ 3.4 | 0.48 ¡¾ 0.08 |
| 2 | + ACK/NACK feedback | 5 | 188.8 ¡¾ 6.4 | 0.61 ¡¾ 0.26 |
| 2 | + CSI history | 5 | 194.3 ¡¾ 5.4 | 0.72 ¡¾ 0.13 |
| 2 | Base state | 5 | 192.0 ¡¾ 5.4 | 0.64 ¡¾ 0.20 |
| 3 | + ACK/NACK feedback | 5 | 197.9 ¡¾ 7.8 | 0.48 ¡¾ 0.12 |
| 3 | + CSI history | 5 | 208.9 ¡¾ 6.1 | 0.64 ¡¾ 0.26 |
| 3 | Base state | 5 | 206.7 ¡¾ 4.0 | 0.56 ¡¾ 0.23 |

## ¥ë sweep (d = 2, test)

| ¥ë | n | Power (mW) | Loss (%) |
|---|---|---|---|
| 1 | 5 | 131.3 ¡¾ 10.3 | 12.21 ¡¾ 3.29 |
| 3 | 5 | 176.4 ¡¾ 2.6 | 2.05 ¡¾ 0.59 |
| 10 | 5 | 192.0 ¡¾ 5.4 | 0.64 ¡¾ 0.20 |
| 30 | 5 | 204.4 ¡¾ 6.5 | 0.35 ¡¾ 0.07 |
| 100 | 5 | 220.1 ¡¾ 6.4 | 0.15 ¡¾ 0.05 |

## Hyperparameter sensitivity (d = 2, test; one parameter changed at a time)

| Parameter | Value | n | Power (mW) | Loss (%) | p (power) | p (loss) |
|---|---|---|---|---|---|---|
| lr_pg | 0.0001 | 3 | 210.5 ¡¾ 22.8 | 0.50 ¡¾ 0.62 | 0.059 | 0.459 |
| lr_pg | 0.001 | 3 | 203.0 ¡¾ 4.6 | 0.48 ¡¾ 0.30 | 0.003 | 0.182 |
| ppo_clip | 0.1 | 3 | 193.0 ¡¾ 2.7 | 0.57 ¡¾ 0.07 | 0.659 | 0.398 |
| ppo_clip | 0.3 | 3 | 194.8 ¡¾ 5.5 | 0.82 ¡¾ 0.62 | 0.274 | 0.343 |
| ent_coef | 0 | 3 | 189.3 ¡¾ 6.0 | 0.62 ¡¾ 0.18 | 0.301 | 0.821 |
| ent_coef | 0.05 | 3 | 204.9 ¡¾ 9.4 | 0.53 ¡¾ 0.39 | 0.007 | 0.414 |
| ppo_n_steps | 64 | 3 | 192.4 ¡¾ 8.7 | 0.77 ¡¾ 0.26 | 0.882 | 0.203 |
| ppo_n_steps | 1024 | 3 | 187.7 ¡¾ 8.8 | 0.69 ¡¾ 0.32 | 0.185 | 0.623 |
| gamma | 0.9 | 3 | 189.5 ¡¾ 12.2 | 1.44 ¡¾ 1.04 | 0.499 | 0.068 |
| gamma | 0.99 | 3 | 200.8 ¡¾ 12.1 | 0.44 ¡¾ 0.18 | 0.063 | 0.061 |

## Significance tests (test split)

Welch t-test between two sets of training seeds; one-sample t-test against the deterministic Myopic value.

| Group | A | B | Metric | n_A | n_B | mean A | mean B | p |
|---|---|---|---|---|---|---|---|---|
| E1/E2 d=0 | DQN | Myopic | power_mw | 5 | 1 | 101.93 | 106.91 | 0.003 |
| E1/E2 d=0 | DQN | Myopic | loss_pct | 5 | 1 | 0.40 | 0.01 | 0.003 |
| E1/E2 d=0 | Double DQN | Myopic | power_mw | 5 | 1 | 102.06 | 106.91 | 0.001 |
| E1/E2 d=0 | Double DQN | Myopic | loss_pct | 5 | 1 | 0.38 | 0.01 | 0.001 |
| E1/E2 d=0 | Lagrangian DQN | Myopic | power_mw | 5 | 1 | 96.47 | 106.91 | 0.000 |
| E1/E2 d=0 | Lagrangian DQN | Myopic | loss_pct | 5 | 1 | 0.93 | 0.01 | 0.000 |
| E1/E2 d=0 | A2C | Myopic | power_mw | 5 | 1 | 117.00 | 106.91 | 0.512 |
| E1/E2 d=0 | A2C | Myopic | loss_pct | 5 | 1 | 0.93 | 0.01 | 0.087 |
| E1/E2 d=0 | PPO | Myopic | power_mw | 5 | 1 | 97.87 | 106.91 | 0.000 |
| E1/E2 d=0 | PPO | Myopic | loss_pct | 5 | 1 | 0.25 | 0.01 | 0.003 |
| E1/E2 d=0 | DQN | Double DQN | power_mw | 5 | 5 | 101.93 | 102.06 | 0.889 |
| E1/E2 d=0 | DQN | Double DQN | loss_pct | 5 | 5 | 0.40 | 0.38 | 0.780 |
| E1/E2 d=0 | Double DQN | Lagrangian DQN | power_mw | 5 | 5 | 102.06 | 96.47 | 0.000 |
| E1/E2 d=0 | Double DQN | Lagrangian DQN | loss_pct | 5 | 5 | 0.38 | 0.93 | 0.000 |
| E1/E2 d=0 | DQN | PPO | power_mw | 5 | 5 | 101.93 | 97.87 | 0.003 |
| E1/E2 d=0 | DQN | PPO | loss_pct | 5 | 5 | 0.40 | 0.25 | 0.077 |
| E1/E2 d=0 | Double DQN | PPO | power_mw | 5 | 5 | 102.06 | 97.87 | 0.000 |
| E1/E2 d=0 | Double DQN | PPO | loss_pct | 5 | 5 | 0.38 | 0.25 | 0.055 |
| E1/E2 d=0 | A2C | PPO | power_mw | 5 | 5 | 117.00 | 97.87 | 0.245 |
| E1/E2 d=0 | A2C | PPO | loss_pct | 5 | 5 | 0.93 | 0.25 | 0.172 |
| E1/E2 d=2 | DQN | Myopic | power_mw | 5 | 1 | 198.99 | 206.97 | 0.000 |
| E1/E2 d=2 | DQN | Myopic | loss_pct | 5 | 1 | 0.77 | 0.91 | 0.099 |
| E1/E2 d=2 | Double DQN | Myopic | power_mw | 5 | 1 | 210.33 | 206.97 | 0.442 |
| E1/E2 d=2 | Double DQN | Myopic | loss_pct | 5 | 1 | 0.57 | 0.91 | 0.016 |
| E1/E2 d=2 | Lagrangian DQN | Myopic | power_mw | 5 | 1 | 197.37 | 206.97 | 0.011 |
| E1/E2 d=2 | Lagrangian DQN | Myopic | loss_pct | 5 | 1 | 0.82 | 0.91 | 0.210 |
| E1/E2 d=2 | A2C | Myopic | power_mw | 5 | 1 | 189.54 | 206.97 | 0.031 |
| E1/E2 d=2 | A2C | Myopic | loss_pct | 5 | 1 | 1.51 | 0.91 | 0.268 |
| E1/E2 d=2 | PPO | Myopic | power_mw | 5 | 1 | 192.01 | 206.97 | 0.001 |
| E1/E2 d=2 | PPO | Myopic | loss_pct | 5 | 1 | 0.64 | 0.91 | 0.017 |
| E1/E2 d=2 | DQN | Double DQN | power_mw | 5 | 5 | 198.99 | 210.33 | 0.044 |
| E1/E2 d=2 | DQN | Double DQN | loss_pct | 5 | 5 | 0.77 | 0.57 | 0.095 |
| E1/E2 d=2 | Double DQN | Lagrangian DQN | power_mw | 5 | 5 | 210.33 | 197.37 | 0.027 |
| E1/E2 d=2 | Double DQN | Lagrangian DQN | loss_pct | 5 | 5 | 0.57 | 0.82 | 0.047 |
| E1/E2 d=2 | DQN | PPO | power_mw | 5 | 5 | 198.99 | 192.01 | 0.019 |
| E1/E2 d=2 | DQN | PPO | loss_pct | 5 | 5 | 0.77 | 0.64 | 0.187 |
| E1/E2 d=2 | Double DQN | PPO | power_mw | 5 | 5 | 210.33 | 192.01 | 0.006 |
| E1/E2 d=2 | Double DQN | PPO | loss_pct | 5 | 5 | 0.57 | 0.64 | 0.567 |
| E1/E2 d=2 | A2C | PPO | power_mw | 5 | 5 | 189.54 | 192.01 | 0.681 |
| E1/E2 d=2 | A2C | PPO | loss_pct | 5 | 5 | 1.51 | 0.64 | 0.132 |
| E3 d=1 | + CSI history | Base state | power_mw | 5 | 5 | 170.60 | 168.37 | 0.227 |
| E3 d=1 | + CSI history | Base state | loss_pct | 5 | 5 | 0.54 | 0.48 | 0.392 |
| E3 d=1 | + ACK/NACK feedback | Base state | power_mw | 5 | 5 | 169.07 | 168.37 | 0.642 |
| E3 d=1 | + ACK/NACK feedback | Base state | loss_pct | 5 | 5 | 0.46 | 0.48 | 0.642 |
| E3 d=2 | + CSI history | Base state | power_mw | 5 | 5 | 194.32 | 192.01 | 0.424 |
| E3 d=2 | + CSI history | Base state | loss_pct | 5 | 5 | 0.72 | 0.64 | 0.376 |
| E3 d=2 | + ACK/NACK feedback | Base state | power_mw | 5 | 5 | 188.81 | 192.01 | 0.320 |
| E3 d=2 | + ACK/NACK feedback | Base state | loss_pct | 5 | 5 | 0.61 | 0.64 | 0.849 |
| E3 d=3 | + CSI history | Base state | power_mw | 5 | 5 | 208.89 | 206.72 | 0.440 |
| E3 d=3 | + CSI history | Base state | loss_pct | 5 | 5 | 0.64 | 0.56 | 0.511 |
| E3 d=3 | + ACK/NACK feedback | Base state | power_mw | 5 | 5 | 197.90 | 206.72 | 0.032 |
| E3 d=3 | + ACK/NACK feedback | Base state | loss_pct | 5 | 5 | 0.48 | 0.56 | 0.467 |
| E4 d=2 | ¥ë=1 | ¥ë=3 | power_mw | 5 | 5 | 131.33 | 176.37 | 0.000 |
| E4 d=2 | ¥ë=1 | ¥ë=3 | loss_pct | 5 | 5 | 12.21 | 2.05 | 0.001 |
| E4 d=2 | ¥ë=3 | ¥ë=10 | power_mw | 5 | 5 | 176.37 | 192.01 | 0.000 |
| E4 d=2 | ¥ë=3 | ¥ë=10 | loss_pct | 5 | 5 | 2.05 | 0.64 | 0.002 |
| E4 d=2 | ¥ë=10 | ¥ë=30 | power_mw | 5 | 5 | 192.01 | 204.41 | 0.004 |
| E4 d=2 | ¥ë=10 | ¥ë=30 | loss_pct | 5 | 5 | 0.64 | 0.35 | 0.012 |
| E4 d=2 | ¥ë=30 | ¥ë=100 | power_mw | 5 | 5 | 204.41 | 220.13 | 0.001 |
| E4 d=2 | ¥ë=30 | ¥ë=100 | loss_pct | 5 | 5 | 0.35 | 0.15 | 0.000 |
