# Results summary

Mean ± 95% CI over training seeds; each run is evaluated on 5 test seeds × 20,000 slots.

## Algorithm comparison (λ = 10)

| d | Policy | n | Power (mW) | Loss (%) | Energy/bit (nJ) |
|---|---|---|---|---|---|
| 0 | DQN | 5 | 109.4 ± 5.7 | 0.39 ± 0.23 | 218 ± 11 |
| 0 | Double DQN | 5 | 107.1 ± 8.6 | 0.37 ± 0.21 | 213 ± 18 |
| 0 | Lagrangian DQN | 5 | 98.1 ± 3.1 | 1.03 ± 0.65 | 197 ± 7 |
| 0 | A2C | 5 | 152.8 ± 45.0 | 0.91 ± 1.86 | 305 ± 86 |
| 0 | PPO | 5 | 104.3 ± 1.9 | 0.18 ± 0.05 | 208 ± 4 |
| 0 | PPO (1M steps) | 5 | 97.9 ± 1.0 | 0.25 ± 0.10 | 195 ± 2 |
| 0 | Full power | - | 302.2 ± 0.0 | 0.00 ± 0.00 | 600 ± 0 |
| 0 | Myopic (chance-constrained) | - | 106.9 ± 0.0 | 0.01 ± 0.00 | 212 ± 0 |
| 2 | DQN | 5 | 205.4 ± 11.9 | 0.57 ± 0.25 | 410 ± 23 |
| 2 | Double DQN | 5 | 221.7 ± 24.8 | 0.41 ± 0.33 | 442 ± 48 |
| 2 | Lagrangian DQN | 5 | 214.4 ± 7.0 | 0.67 ± 0.38 | 429 ± 13 |
| 2 | A2C | 5 | 220.8 ± 12.5 | 1.53 ± 3.21 | 445 ± 12 |
| 2 | PPO | 5 | 215.5 ± 8.3 | 0.43 ± 0.28 | 430 ± 16 |
| 2 | PPO (1M steps) | 5 | 192.0 ± 5.4 | 0.64 ± 0.20 | 384 ± 11 |
| 2 | Full power | - | 324.4 ± 0.0 | 0.10 ± 0.00 | 645 ± 0 |
| 2 | Myopic (chance-constrained) | - | 207.0 ± 0.0 | 0.91 ± 0.00 | 415 ± 0 |

## CSI delay and state design

| d | State | n | Power (mW) | Loss (%) |
|---|---|---|---|---|
| 0 | - | 5 | 107.1 ± 8.6 | 0.37 ± 0.21 |
| 1 | + ACK/NACK feedback | 5 | 186.4 ± 11.8 | 0.76 ± 0.45 |
| 1 | + CSI history (k = 4) | 5 | 173.3 ± 6.0 | 1.28 ± 0.50 |
| 1 | Base state | 5 | 183.1 ± 26.2 | 0.92 ± 0.81 |
| 2 | + ACK/NACK feedback | 5 | 202.1 ± 4.5 | 0.96 ± 0.68 |
| 2 | + CSI history (k = 4) | 5 | 212.6 ± 7.6 | 0.58 ± 0.49 |
| 2 | Base state | 5 | 221.7 ± 24.8 | 0.41 ± 0.33 |
| 3 | + ACK/NACK feedback | 5 | 210.9 ± 8.7 | 0.79 ± 0.45 |
| 3 | + CSI history (k = 4) | 5 | 223.4 ± 6.9 | 0.45 ± 0.22 |
| 3 | Base state | 5 | 228.4 ± 8.0 | 0.47 ± 0.37 |

## λ sweep (d = 2, test)

| λ | n | Power (mW) | Loss (%) |
|---|---|---|---|
| 1 | 5 | 166.2 ± 5.0 | 6.47 ± 0.96 |
| 3 | 5 | 194.5 ± 5.6 | 1.34 ± 0.58 |
| 10 | 5 | 221.7 ± 24.8 | 0.41 ± 0.33 |
| 30 | 5 | 216.7 ± 7.4 | 0.29 ± 0.14 |
| 100 | 5 | 228.7 ± 9.9 | 0.22 ± 0.09 |

## Significance tests (test split)

Welch t-test between two sets of training seeds; one-sample t-test against the deterministic Myopic value.

| Group | A | B | Metric | n_A | n_B | mean A | mean B | p |
|---|---|---|---|---|---|---|---|---|
| E1/E2 d=0 | DQN | Myopic | power_mw | 5 | 1 | 109.36 | 106.91 | 0.297 |
| E1/E2 d=0 | DQN | Myopic | loss_pct | 5 | 1 | 0.39 | 0.01 | 0.009 |
| E1/E2 d=0 | Double DQN | Myopic | power_mw | 5 | 1 | 107.10 | 106.91 | 0.953 |
| E1/E2 d=0 | Double DQN | Myopic | loss_pct | 5 | 1 | 0.37 | 0.01 | 0.008 |
| E1/E2 d=0 | Lagrangian DQN | Myopic | power_mw | 5 | 1 | 98.05 | 106.91 | 0.001 |
| E1/E2 d=0 | Lagrangian DQN | Myopic | loss_pct | 5 | 1 | 1.03 | 0.01 | 0.012 |
| E1/E2 d=0 | A2C | Myopic | power_mw | 5 | 1 | 152.80 | 106.91 | 0.047 |
| E1/E2 d=0 | A2C | Myopic | loss_pct | 5 | 1 | 0.91 | 0.01 | 0.247 |
| E1/E2 d=0 | PPO | Myopic | power_mw | 5 | 1 | 104.33 | 106.91 | 0.020 |
| E1/E2 d=0 | PPO | Myopic | loss_pct | 5 | 1 | 0.18 | 0.01 | 0.001 |
| E1/E2 d=0 | PPO (1M steps) | Myopic | power_mw | 5 | 1 | 97.87 | 106.91 | 0.000 |
| E1/E2 d=0 | PPO (1M steps) | Myopic | loss_pct | 5 | 1 | 0.25 | 0.01 | 0.003 |
| E1/E2 d=0 | DQN | Double DQN | power_mw | 5 | 5 | 109.36 | 107.10 | 0.564 |
| E1/E2 d=0 | DQN | Double DQN | loss_pct | 5 | 5 | 0.39 | 0.37 | 0.869 |
| E1/E2 d=0 | Double DQN | Lagrangian DQN | power_mw | 5 | 5 | 107.10 | 98.05 | 0.041 |
| E1/E2 d=0 | Double DQN | Lagrangian DQN | loss_pct | 5 | 5 | 0.37 | 1.03 | 0.046 |
| E1/E2 d=0 | Double DQN | PPO | power_mw | 5 | 5 | 107.10 | 104.33 | 0.429 |
| E1/E2 d=0 | Double DQN | PPO | loss_pct | 5 | 5 | 0.37 | 0.18 | 0.061 |
| E1/E2 d=0 | A2C | PPO | power_mw | 5 | 5 | 152.80 | 104.33 | 0.040 |
| E1/E2 d=0 | A2C | PPO | loss_pct | 5 | 5 | 0.91 | 0.18 | 0.334 |
| E1/E2 d=0 | PPO | PPO (1M steps) | power_mw | 5 | 5 | 104.33 | 97.87 | 0.000 |
| E1/E2 d=0 | PPO | PPO (1M steps) | loss_pct | 5 | 5 | 0.18 | 0.25 | 0.131 |
| E1/E2 d=0 | Double DQN | PPO (1M steps) | power_mw | 5 | 5 | 107.10 | 97.87 | 0.041 |
| E1/E2 d=0 | Double DQN | PPO (1M steps) | loss_pct | 5 | 5 | 0.37 | 0.25 | 0.196 |
| E1/E2 d=2 | DQN | Myopic | power_mw | 5 | 1 | 205.36 | 206.97 | 0.727 |
| E1/E2 d=2 | DQN | Myopic | loss_pct | 5 | 1 | 0.57 | 0.91 | 0.020 |
| E1/E2 d=2 | Double DQN | Myopic | power_mw | 5 | 1 | 221.73 | 206.97 | 0.174 |
| E1/E2 d=2 | Double DQN | Myopic | loss_pct | 5 | 1 | 0.41 | 0.91 | 0.013 |
| E1/E2 d=2 | Lagrangian DQN | Myopic | power_mw | 5 | 1 | 214.43 | 206.97 | 0.042 |
| E1/E2 d=2 | Lagrangian DQN | Myopic | loss_pct | 5 | 1 | 0.67 | 0.91 | 0.154 |
| E1/E2 d=2 | A2C | Myopic | power_mw | 5 | 1 | 220.80 | 206.97 | 0.037 |
| E1/E2 d=2 | A2C | Myopic | loss_pct | 5 | 1 | 1.53 | 0.91 | 0.623 |
| E1/E2 d=2 | PPO | Myopic | power_mw | 5 | 1 | 215.54 | 206.97 | 0.046 |
| E1/E2 d=2 | PPO | Myopic | loss_pct | 5 | 1 | 0.43 | 0.91 | 0.008 |
| E1/E2 d=2 | PPO (1M steps) | Myopic | power_mw | 5 | 1 | 192.01 | 206.97 | 0.001 |
| E1/E2 d=2 | PPO (1M steps) | Myopic | loss_pct | 5 | 1 | 0.64 | 0.91 | 0.017 |
| E1/E2 d=2 | DQN | Double DQN | power_mw | 5 | 5 | 205.36 | 221.73 | 0.152 |
| E1/E2 d=2 | DQN | Double DQN | loss_pct | 5 | 5 | 0.57 | 0.41 | 0.294 |
| E1/E2 d=2 | Double DQN | Lagrangian DQN | power_mw | 5 | 5 | 221.73 | 214.43 | 0.471 |
| E1/E2 d=2 | Double DQN | Lagrangian DQN | loss_pct | 5 | 5 | 0.41 | 0.67 | 0.180 |
| E1/E2 d=2 | Double DQN | PPO | power_mw | 5 | 5 | 221.73 | 215.54 | 0.541 |
| E1/E2 d=2 | Double DQN | PPO | loss_pct | 5 | 5 | 0.41 | 0.43 | 0.890 |
| E1/E2 d=2 | A2C | PPO | power_mw | 5 | 5 | 220.80 | 215.54 | 0.363 |
| E1/E2 d=2 | A2C | PPO | loss_pct | 5 | 5 | 1.53 | 0.43 | 0.396 |
| E1/E2 d=2 | PPO | PPO (1M steps) | power_mw | 5 | 5 | 215.54 | 192.01 | 0.000 |
| E1/E2 d=2 | PPO | PPO (1M steps) | loss_pct | 5 | 5 | 0.43 | 0.64 | 0.134 |
| E1/E2 d=2 | Double DQN | PPO (1M steps) | power_mw | 5 | 5 | 221.73 | 192.01 | 0.028 |
| E1/E2 d=2 | Double DQN | PPO (1M steps) | loss_pct | 5 | 5 | 0.41 | 0.64 | 0.145 |
| E3 d=1 | + CSI history (k = 4) | Base state | power_mw | 5 | 5 | 173.26 | 183.07 | 0.364 |
| E3 d=1 | + CSI history (k = 4) | Base state | loss_pct | 5 | 5 | 1.28 | 0.92 | 0.328 |
| E3 d=1 | + ACK/NACK feedback | Base state | power_mw | 5 | 5 | 186.36 | 183.07 | 0.762 |
| E3 d=1 | + ACK/NACK feedback | Base state | loss_pct | 5 | 5 | 0.76 | 0.92 | 0.649 |
| E3 d=2 | + CSI history (k = 4) | Base state | power_mw | 5 | 5 | 212.59 | 221.73 | 0.376 |
| E3 d=2 | + CSI history (k = 4) | Base state | loss_pct | 5 | 5 | 0.58 | 0.41 | 0.449 |
| E3 d=2 | + ACK/NACK feedback | Base state | power_mw | 5 | 5 | 202.07 | 221.73 | 0.092 |
| E3 d=2 | + ACK/NACK feedback | Base state | loss_pct | 5 | 5 | 0.96 | 0.41 | 0.093 |
| E3 d=3 | + CSI history (k = 4) | Base state | power_mw | 5 | 5 | 223.40 | 228.38 | 0.228 |
| E3 d=3 | + CSI history (k = 4) | Base state | loss_pct | 5 | 5 | 0.45 | 0.47 | 0.922 |
| E3 d=3 | + ACK/NACK feedback | Base state | power_mw | 5 | 5 | 210.94 | 228.38 | 0.003 |
| E3 d=3 | + ACK/NACK feedback | Base state | loss_pct | 5 | 5 | 0.79 | 0.47 | 0.166 |
| E4 d=2 | λ=1 | λ=3 | power_mw | 5 | 5 | 166.23 | 194.53 | 0.000 |
| E4 d=2 | λ=1 | λ=3 | loss_pct | 5 | 5 | 6.47 | 1.34 | 0.000 |
| E4 d=2 | λ=3 | λ=10 | power_mw | 5 | 5 | 194.53 | 221.73 | 0.037 |
| E4 d=2 | λ=3 | λ=10 | loss_pct | 5 | 5 | 1.34 | 0.41 | 0.007 |
| E4 d=2 | λ=10 | λ=30 | power_mw | 5 | 5 | 221.73 | 216.71 | 0.615 |
| E4 d=2 | λ=10 | λ=30 | loss_pct | 5 | 5 | 0.41 | 0.29 | 0.415 |
| E4 d=2 | λ=30 | λ=100 | power_mw | 5 | 5 | 216.71 | 228.67 | 0.030 |
| E4 d=2 | λ=30 | λ=100 | loss_pct | 5 | 5 | 0.29 | 0.22 | 0.276 |
