# Deadline-Aware Energy-Efficient Uplink Power Control with Delayed CSI using Deep RL
지연된 CSI 환경에서 패킷 마감시간을 고려한 강화학습 기반 UE 상향링크 전력 제어

강화학습개론 텀 프로젝트. 직접 구현한 상향링크 시뮬레이터에서 UE가 **지연된 채널 정보(CSI)** 만으로
**패킷 마감시간(deadline)** 을 지키면서 평균 소비전력을 최소화하는 전송 정책을 학습한다.
가치 기반 2종(DQN, Double DQN), 제약 RL 1종(Lagrangian DQN), actor-critic 2종(A2C, PPO)을 PyTorch로 직접 구현하여 비교했다.

- 결과 표: `results/summary.md`, 유의성 검정: `results/table_significance.csv`

---

## 1. 시스템 모델

| 항목 | 값 |
|---|---|
| 시나리오 | TDD 상향링크, 단일 UE, configured grant (1 ms 슬롯) |
| 대역폭 / 잡음 전력 | 1 MHz / −107 dBm (NF 7 dB) |
| 경로 손실 | PL = 38.5 + 35 log10(d) dB, d = 200 m (평균 SNR @23 dBm ≈ 11 dB) |
| 페이딩 | Rayleigh, AR(1) ρ = 0.9 (2 GHz, 1 ms에서 약 55 km/h) |
| 트래픽 | 1000 bit 패킷, 슬롯당 Poisson(0.5)개 (0.5 Mbps) |
| 마감시간 / 버퍼 | 10 슬롯 / 20 패킷 |
| 전력 모델 | P_tot = P_tx/η + P_c (η = 0.35, P_c = 100 mW), Sleep 10 mW, P_tx ∈ [0, 23] dBm |
| CSI 지연 | d ∈ {0, 1, 2, 3} 슬롯 (UE는 \|h_{t−d}\|² 만 관측) |

$$h_{t+1}=\rho h_t+\sqrt{1-\rho^2}\,w_t,\quad w_t\sim\mathcal{CN}(0,1)$$

$$\text{success} \iff m_{tx}L \le BT\log_2\!\left(1+\frac{P_{tx} G_{PL} |h_t|^2}{N_0}\right),\qquad
P_{tx}=\mathrm{clip}\!\left(\frac{N_0(2^{m_{tx}L/BT}-1)}{G_{PL}|h_{t-d}|^2}\,10^{\Delta/10},\ [P_{min}, P_{max}]\right)$$

전송 전력은 지연 CSI에 대한 채널 역전에 마진 Δ를 곱해 정한다(NR open-loop PC의 $P_0+\alpha PL+\Delta$와 같은 구조).
$m_{tx}=\min(m,\ \text{큐 길이})$는 실제 전송 개수이며, 전력도 이 개수 기준으로 계산한다.
실패 시 패킷은 큐에 남고 에너지는 소모된다(HARQ combining 없음). 손실 = 마감 초과 + 버퍼 넘침.

$$\min_\pi \lim_{T\to\infty}\frac{1}{T}\sum_t \mathbb{E}[P^{tot}_t]\quad \text{s.t.}\quad \frac{\text{lost packets}}{\text{arrived packets}}\le 1\%,
\qquad r_t=-\frac{P^{tot}_t}{P_{ref}}-\lambda\,N^{lost}_t$$

## 2. MDP 설계

| 구성 | 정의 |
|---|---|
| State (base, 12차원) | 지연 CSI log10\|h_{t−d}\|², 남은 슬롯별 패킷 수 q_1…q_10 /4, 큐 길이 /20 |
| State (hist) | base + 과거 지연 CSI 3개 |
| State (ack) | base + 직전 전송 결과 (ACK +1 / NACK −1 / 미전송 0), 직전 전송의 성공 임계값 (dB) |
| Action (21개) | Sleep, 또는 (m ∈ {1,2,3,4} 패킷) × (Δ ∈ {0, 2, 4, 7, 10} dB) |
| Reward | 위 Lagrangian 보상, 주 실험 λ = 10 |
| Task | continuing task (종료 상태 없음), γ = 0.97 |

## 3. 비교 대상

| 정책 | 설명 |
|---|---|
| DQN | target network, replay buffer, MSE TD loss |
| Double DQN | online net으로 action 선택, target net으로 평가 |
| Lagrangian DQN | Double DQN + λ 자동 조정(dual ascent): 행동 정책의 손실률이 1%에 맞도록 λ를 갱신 |
| A2C | 8 env 동기 rollout(16 step), GAE(0.95) |
| PPO | 8 env × 256 step, clip 0.2, 10 epoch (200k step, 추가로 1M step) |
| Full power | 큐가 있으면 23 dBm 고정 |
| Myopic | AR(1) 조건부 분포(비중심 χ²)로 성공 확률을 계산해 Pr{success} ≥ 1−ε인 action 중 패킷당 에너지 최소를 선택. (ε, u)는 validation seed에서 튜닝 |

공통: MLP 128-128 (ReLU), Adam, 총 200k environment step. 전체 값은 `config.py`.

- **분석용 알고리즘은 Double DQN**이다(E3–E5). 같은 sample 수에서 가장 빨리 수렴해 여러 설정을 비교하기에 적합하다.
- **최종 성능이 가장 좋은 것은 PPO(1M step)**이다. 학습 시간은 Double DQN 200k step과 같다.
- Lagrangian DQN을 제외한 모든 알고리즘은 λ = 10 고정 보상으로 학습한다(PPO도 PPO-Lagrangian이 아닌 일반 PPO).

## 4. 실험 설정

- RNG seed 분리: 학습 env 10000+s, validation {100,101,102}, test {1000,…,1004}
- 모든 정책이 같은 test seed에서 같은 채널·트래픽 궤적을 겪는다
- 각 학습 run은 test seed 5개 × 20,000 슬롯으로 평가. 보고 값은 **학습 seed 5개 평균 ± 95% 신뢰구간**
- 유의성: RL 간 Welch t-검정, RL vs Myopic은 one-sample t-검정

| 실험 | 내용 |
|---|---|
| E1/E2 알고리즘 비교 | 5개 알고리즘, d ∈ {0, 2}, PPO는 1M step 추가 |
| E3 CSI 지연·state 설계 | Double DQN, d ∈ {1,2,3} × {base, hist, ack} |
| E4 λ trade-off | Double DQN, λ ∈ {1, 3, 10, 30, 100}, d = 2 |
| E5 일반화 | d = 2 모델을 재학습 없이 부하 0.3–0.7, 거리 150–250 m에서 평가 |

## 5. 주요 결과

### 알고리즘 비교 (E1/E2): 모두 200k step(같은 sample 수), PPO 1M step은 같은 학습 시간 비교

| d | 정책 | 전력 (mW) | 손실률 (%) |
|---|---|---|---|
| 0 | DQN | 109.4 ± 5.7 | 0.39 ± 0.23 |
| 0 | Double DQN | 107.1 ± 8.6 | 0.37 ± 0.21 |
| 0 | Lagrangian DQN | 98.1 ± 3.1 | 1.03 ± 0.65 |
| 0 | A2C | 152.8 ± 45.0 | 0.91 ± 1.86 |
| 0 | PPO | 104.3 ± 1.9 | 0.18 ± 0.05 |
| 0 | PPO (1M steps) | 97.9 ± 1.0 | 0.25 ± 0.10 |
| 0 | Full power | 302.2 | 0.00 |
| 0 | Myopic | 106.9 | 0.01 |
| 2 | DQN | 205.4 ± 11.9 | 0.57 ± 0.25 |
| 2 | Double DQN | 221.7 ± 24.8 | 0.41 ± 0.33 |
| 2 | Lagrangian DQN | 214.4 ± 7.0 | 0.67 ± 0.38 |
| 2 | A2C | 220.8 ± 12.5 | 1.53 ± 3.21 |
| 2 | PPO | 215.5 ± 8.3 | 0.43 ± 0.28 |
| 2 | **PPO (1M steps)** | **192.0 ± 5.4** | **0.64 ± 0.20** |
| 2 | Full power | 324.4 | 0.10 |
| 2 | Myopic | 207.0 | 0.91 |

![](figures/fig2_algorithm_comparison.png)

- RL(A2C 제외)은 Full power 대비 전력을 d = 0에서 64–68%, d = 2에서 32–41% 줄였다.
- **1M step으로 학습한 PPO는 d = 2에서 Myopic보다 전력과 손실이 모두 낮다**(192.0 vs 207.0 mW, p = 0.001 / 0.64% vs 0.91%, p = 0.017). 학습 시간(약 175 s)은 Double DQN 200k step과 같다.
- 200k step 기준으로는 d = 2에서 DQN이 Myopic과 전력이 같으면서(p = 0.73) 손실률은 유의하게 낮다(0.57% vs 0.91%).
- d = 0에서는 Myopic이 강하다. DQN과 Double DQN은 Myopic과 전력이 같고(p ≥ 0.30) 약간의 손실이 남는다.
- DQN과 Double DQN은 통계적으로 구분되지 않는다(p ≥ 0.15). 같은 sample 수에서는 DQN 계열이, 같은 학습 시간에서는 PPO가 유리하다.
- A2C는 d = 0에서 5개 seed 중 4개가 채널을 무시하는 고정 정책으로 수렴했다.

![](figures/fig1_learning_curves_d2.png)

### PPO 학습량 확대

![](figures/fig9_ppo_training_length_d2.png)

PPO는 200k step에서 아직 학습 중이었다. 1M step으로 늘리자 전력이 d = 0에서 6%, d = 2에서 11% 줄었고(p < 0.001), 손실은 유의하게 변하지 않았다(p = 0.13).

### Lagrangian DQN: λ 자동 조정

![](figures/fig8_lagrangian_dqn.png)

- λ는 초기값 10에서 약 2(d = 0), 4(d = 2)로 스스로 내려갔고, 학습 중 행동 정책의 손실률은 0.80–0.94%로 목표 바로 아래에 머물렀다.
- d = 0에서는 Double DQN보다 전력이 8% 낮았지만(p = 0.04) test 손실 평균이 1.03%로 제약 경계에 섰다(만족 seed 3/5). Lagrangian 방법은 평균 제약을 맞추므로 seed별 만족은 보장되지 않는다.
- d = 2에서는 Double DQN과 차이가 없었다(p ≥ 0.18).

### 전력–손실 trade-off (E4)

![](figures/fig5_lambda_tradeoff.png)

| λ | 전력 (mW) | 손실률 (%) |
|---|---|---|
| 1 | 166.2 ± 5.0 | 6.47 ± 0.96 |
| 3 | 194.5 ± 5.6 | 1.34 ± 0.58 |
| 10 | 221.7 ± 24.8 | 0.41 ± 0.33 |
| 30 | 216.7 ± 7.4 | 0.29 ± 0.14 |
| 100 | 228.7 ± 9.9 | 0.22 ± 0.09 |

- 손실 1% 이하에서 Double DQN 곡선은 Myopic의 ε 곡선과 겹친다. RL은 채널 모델(AR(1), ρ)을 모르고도 모델 기반 정책 수준에 도달했다.
- 손실 1% 이상에서는 Myopic의 전력이 오히려 늘지만(실패·재전송 증가), RL은 손실을 허용하면 전력을 더 줄인다.

### CSI 지연과 state 설계 (E3)

![](figures/fig4_csi_delay_state.png)

| d | Base | + CSI history | + ACK/NACK |
|---|---|---|---|
| 1 | 183.1 ± 26.2 mW / 0.92% | 173.3 ± 6.0 / 1.28% | 186.4 ± 11.8 / 0.76% |
| 2 | 221.7 ± 24.8 / 0.41% | 212.6 ± 7.6 / 0.58% | 202.1 ± 4.5 / 0.96% |
| 3 | 228.4 ± 8.0 / 0.47% | 223.4 ± 6.9 / 0.45% | 210.9 ± 8.7 / 0.79% |

- 전력은 d = 0→1에서 가장 크게 증가한다(107 → 173–186 mW).
- CSI history는 모든 d에서 효과가 없다(p ≥ 0.23). AR(1)에서 예상되는 결과다.
- ACK/NACK은 d = 1에서 효과가 없고(p = 0.76), d = 3에서 전력을 유의하게 8% 줄인다(p = 0.003). ACK가 지연 CSI보다 새로운 정보가 되는 d ≥ 2에서만 쓸모 있다는 이론적 예측과 맞는다.

![](figures/fig7_policy_map_ddqn_d0.png)

### 일반화 (E5)

![](figures/fig6_generalization_d2.png)

- 부하 증가에 RL이 더 강건하다. 0.6 pkt/slot에서 Myopic 손실률 1.68%(제약 위반) vs RL(A2C 제외) 0.62–0.95%.
- 거리가 멀어지면 모든 정책의 손실률이 급증한다(225 m에서 Full power 외 전부 1% 초과).

## 6. 실행 방법

Python 3.10–3.12 권장. GPU는 필요 없다(작은 MLP와 CPU 시뮬레이터).

### 6.1 환경 구성

**Windows (PowerShell)**
```powershell
cd delayed_csi_ul_pc
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
스크립트 실행이 막혀 있으면 `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`를 한 번 실행한 뒤 다시 활성화한다.

**macOS / Linux**
```bash
cd delayed_csi_ul_pc
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 6.2 포함된 결과로 그래프·표 다시 만들기 (수 초)
```bash
python plot_results.py
```
`figures/`에 그래프, `results/summary.md`와 `results/table_significance.csv`에 표가 저장된다.

### 6.3 저장된 모델 평가
```bash
python evaluate.py --model models/ddqn_d2_base_lam10_s0.pt
python evaluate.py --model models/ddqn_d2_base_lam10_s0.pt --dist 250 --load 0.6
```

### 6.4 단일 학습
```bash
python train.py --algo ddqn --delay 2 --obs base --lam 10 --seed 0
```
`--algo`: `dqn`, `ddqn`, `lagdqn`, `a2c`, `ppo` / `--obs`: `base`, `hist`, `ack` / `--steps`: 학습 step 수 (기본 200k)

### 6.5 전체 실험 재현
```bash
python run_experiments.py --exp all        # baseline → main → ppo_long → delay → lambda → general (2코어 약 3.5시간)
python plot_results.py
```
실험별로 나눠 실행할 수도 있다. 완료된 run은 건너뛰므로 중간에 멈춰도 이어서 실행된다.
```bash
python run_experiments.py --exp baseline   # Myopic (ε, u) 튜닝(validation) + 기준선 test 평가
python run_experiments.py --exp main       # E1/E2: 5개 알고리즘 × d ∈ {0, 2} × seed 5개
python run_experiments.py --exp ppo_long   # E1/E2: PPO 1M step × d ∈ {0, 2} × seed 5개
python run_experiments.py --exp delay      # E3: Double DQN × d ∈ {1,2,3} × state 3종 × seed 5개
python run_experiments.py --exp lambda     # E4: Double DQN × λ 5개 × seed 5개
python run_experiments.py --exp general    # E5: 저장 모델을 다른 부하·거리에서 평가
```
`--workers N`으로 병렬 프로세스 수를 정한다(기본: CPU 코어 수). 처음부터 다시 학습하려면 `results/`의 run별 JSON과 `models/`를 비운 뒤 실행한다.

## 7. 파일 구조

```
config.py           시스템 파라미터, 하이퍼파라미터, seed 분리
env.py              상향링크 환경 (AR(1) 채널, 지연 CSI, deadline 큐, 전력 모델)
baselines.py        Full power, Myopic chance-constrained 정책
nets.py             Q-network, Actor-Critic
dqn.py              DQN / Double DQN / Lagrangian DQN
pg.py               A2C / PPO (GAE)
agents.py           알고리즘 생성, 모델 저장/로드
train.py            단일 run 학습 + validation/test 평가
evaluate.py         정책 평가 (저장 모델 CLI 포함)
run_experiments.py  실험 E1–E5 실행 (multiprocessing, 완료된 run은 건너뜀)
plot_results.py     그래프, 요약표, t-검정
results/            run별 결과 JSON, baselines.json, generalization_d2.json, summary.md, table_significance.csv
models/             학습된 모델 (run별 .pt)
figures/            결과 그래프
```

`results/{algo}_d{d}_{obs}_lam{λ}_s{seed}[_1M].json`에는 학습 곡선(5000 step 단위 평균 보상·전력·손실률), validation/test 지표, 하이퍼파라미터가 저장되고, `models/`에 같은 이름의 `.pt`가 저장된다.

## 8. 학습된 모델

학습된 모델 120개가 모두 `models/`에 포함되어 있다(run당 약 0.1 MB, 별도 다운로드 불필요).
`agents.load_agent(path)`로 불러오면 학습 당시 설정(meta)도 함께 반환된다.
