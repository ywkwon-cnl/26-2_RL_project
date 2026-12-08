# Deadline-Aware Energy-Efficient Uplink Power Control with Delayed CSI using Deep RL
26-2_RL_project: 지연된 CSI 환경에서 패킷 마감시간을 고려한 강화학습 기반 UE 상향링크 전력 제어


**파일 설명**

- config.py : 시스템 파라미터 및 하이퍼파라미터
- env.py : 상향링크 환경 코드
- dqn.py : DQN, Double DQN, Lagrangian DQN 에이전트 코드
- pg.py : A2C, PPO 에이전트 코드
- nets.py : 신경망 구조
- agents.py : 에이전트 생성, 모델 저장/불러오기
- baselines.py : 비교 기준 정책 (Full power, Myopic)
- train.py : 단일 모델 학습 코드
- evaluate.py : 모델 평가 코드
- run_experiments.py : 전체 실험 실행 코드
- plot_results.py : 그래프 및 결과표 생성 코드
- models/ : 학습된 모델
- results/ : 실험 결과
- figures/ : 결과 그래프


**필요 라이브러리**

numpy, scipy, torch, matplotlib

```bash
pip install -r requirements.txt
```


**실행 방법**

아래 명령어는 프로젝트 폴더에서 실행한다.

모델 학습

```bash
python train.py --algo ddqn --delay 2 --obs base --lam 10 --seed 0
```

- --algo : dqn, ddqn, lagdqn, a2c, ppo
- --delay : CSI 지연 (슬롯)
- --obs : base, hist, ack

저장된 모델 평가

```bash
python evaluate.py --model models/ddqn_d2_base_lam10_s0.pt
```

전체 실험 재현 (2코어 약 3.5시간, 이미 결과가 있는 학습은 건너뜀) 및 그래프 생성

```bash
python run_experiments.py --exp all
python plot_results.py
```


**코드 실행 시 저장 파일**

- models/ : 학습된 모델 (.pt)
- results/ : 학습 곡선과 평가 지표 (.json), 결과표
- figures/ : 결과 그래프 (.png)

train.py를 같은 설정으로 실행하면 기존 파일을 덮어쓴다.


**학습한 모델 (다운로드)**

학습된 모델은 이미 이 GitHub 저장소의 models 폴더에 포함되어 있다. 저장소를 clone하면 함께 내려받아지며, 아래 링크에서도 받을 수 있다.

[models 폴더](https://github.com/ywkwon-cnl/26-2_RL_project/tree/main/models) / [전체 ZIP 다운로드](https://github.com/ywkwon-cnl/26-2_RL_project/archive/refs/heads/main.zip)
