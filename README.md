# Deep Reinforcement Learning-Based Energy-Efficient Uplink Power Control with Delayed CSI and Packet Deadlines
26-2_RL_project: 지연된 CSI와 패킷 마감시간을 고려한 심층 강화학습 기반 에너지 효율적 상향링크 전력 제어

UE가 지연된 채널 정보(CSI)만으로 패킷 마감시간을 지키면서(손실률 ≤ 1%) 평균 소비전력을 최소화하는 전송 정책(전송 여부, 전송 패킷 수, 전력 마진)을 학습한다.
DQN, Double DQN, Lagrangian DQN, A2C, PPO를 PyTorch로 직접 구현해 같은 학습량(1M 슬롯)에서 비교했으며, 메인 알고리즘은 PPO이다.



**보고서**

RL_project_박상윤_이시언_권용우.pdf : 발표 보고서 (PDF)

RL_project_박상윤_이시언_권용우.pptx : 발표 보고서 (PPT)



**파일 설명**

config.py : 시스템 파라미터, 학습 hyperparameter, 학습/검증/평가 seed, 민감도 실험 범위

env.py : 상향링크 환경 코드 (AR(1) 채널, 지연 CSI, 마감시간 queue, 소비전력 모델)

baselines.py : 비교 기준 정책 코드 (Full power, Myopic)

nets.py : 신경망 코드 (Q-network, Actor-Critic)

dqn.py : DQN, Double DQN, Lagrangian DQN 에이전트 코드

pg.py : A2C, PPO 에이전트 코드 (GAE 포함)

agents.py : 에이전트 생성 및 모델 저장/불러오기

train.py : 단일 학습 실행 코드 (학습 후 검증/평가까지 수행)

evaluate.py : 저장된 모델 평가 코드

run_experiments.py : 전체 실험 실행 코드 (병렬 실행, 완료된 학습은 건너뜀)

plot_results.py : 결과 그래프, 요약 표, t-test 생성 코드

\results : 학습별 결과(.json), 기준 정책 결과, 일반화 평가 결과, 요약 표

\models : 학습된 모델(.pt) 140개

\figures : 결과 그래프



**필요 라이브러리**

numpy

scipy

matplotlib

torch

Python 3.10–3.12 권장, GPU 불필요 (CPU 학습). 설치는 아래 "가상환경 구성" 참고.



**가상환경 구성**

Windows (PowerShell)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
스크립트 실행이 막혀 있으면 `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`를 한 번 실행한 뒤 다시 활성화한다.

macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```



**강화학습 모델 훈련 코드 실행**

1. 파라미터(학습 step 수, learning rate, discount factor 등)는 config.py에서 조정
2. 학습할 알고리즘, CSI 지연, state 종류, 손실 가중치, seed를 인자로 지정해 train.py 실행

```bash
python train.py --algo ppo --delay 2 --obs base --lam 10 --seed 0
```

`--algo` : dqn, ddqn, lagdqn, a2c, ppo (기본 ppo)

`--delay` : CSI 지연 d (0, 1, 2, 3 슬롯)

`--obs` : state 종류 (base, hist: + CSI history, ack: + ACK/NACK)

`--lam` : 손실 가중치 λ (기본 10)

`--steps` : 학습 슬롯 수 (기본 1,000,000)

예시) PPO를 CSI 지연 2 슬롯에서 학습하고 싶다 -> 위 명령어 그대로 실행

cf) 보고서의 전체 실험을 재현하고 싶다 -> 아래 명령어 실행 (CPU 2코어 기준 약 7–8시간, 중간에 멈춰도 이어서 실행)
```bash
python run_experiments.py --exp all
python plot_results.py
```
실험별 실행: `--exp baseline` (기준 정책), `main` (알고리즘 비교), `delay` (CSI 지연·state 설계), `lambda` (λ trade-off), `general` (일반화), `sensitivity` (PPO hyperparameter 민감도)



**저장된 모델 평가 및 그래프 생성**

저장된 모델 평가 (학습 조건 또는 다른 거리·부하에서)
```bash
python evaluate.py --model models/ppo_d2_base_lam10_s0.pt
python evaluate.py --model models/ppo_d2_base_lam10_s0.pt --dist 250 --load 0.6
```

포함된 결과로 그래프와 표 다시 만들기 (재학습 불필요, 약 1분)
```bash
python plot_results.py
```



**코드 실행 시 저장 파일**

\results 폴더에 {algo}\_d{d}\_{obs}\_lam{λ}\_s{seed}.json 파일 저장 (hyperparameter 민감도 실험은 파일명 끝에 \_{hyperparameter}{값} 추가)

json : 학습 곡선(5,000 슬롯마다 평균 보상, 평균 소비전력, 패킷 손실률), 검증/평가 결과(평균 소비전력, 패킷 손실률), 학습에 사용한 hyperparameter 포함

\models 폴더에 같은 이름의 .pt 파일 저장 : 학습된 신경망 가중치와 학습 당시 설정

\figures 폴더 : plot_results.py 실행 시 결과 그래프(fig1–fig9) 저장

\results\summary.md, \results\table_significance.csv : 결과 요약 표와 t-test 결과



**학습한 모델 (다운로드)**

학습된 모델 140개를 모두 저장소에 포함하였습니다 (모델당 약 0.1 MB, 총 약 20 MB).

[models 폴더](models/)

예시) 메인 결과 모델 (PPO, CSI 지연 2 슬롯, seed 0) : [models/ppo_d2_base_lam10_s0.pt](models/ppo_d2_base_lam10_s0.pt)

`agents.load_agent(path)`로 불러오면 학습 당시 설정도 함께 반환됩니다.
