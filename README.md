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

명령어는 프로젝트 폴더에서 실행한다. 학습된 모델과 결과가 포함되어 있어 1, 2번은 학습 없이 실행할 수 있다.

1. 저장된 모델 평가 (결과를 화면에 출력)

```bash
python evaluate.py --model models/ddqn_d2_base_lam10_s0.pt
```

- --dist, --load : UE 거리(m), 패킷 도착률(개/슬롯)을 바꿔 평가
- --seeds : 평가에 사용할 seed (기본 1000~1004)

2. 그래프 및 결과표 생성 (figures/, results/summary.md, results/table_significance.csv를 덮어씀)

```bash
python plot_results.py
```

3. 모델 하나 새로 학습

포함된 파일을 보존하려면 별도 폴더에서 실행한다. 결과는 현재 폴더의 models/, results/에 저장된다.

```bash
mkdir myrun
cd myrun
python ../train.py --algo ddqn --delay 2 --obs base --lam 10 --seed 0
python ../evaluate.py --model models/ddqn_d2_base_lam10_s0.pt
cd ..
```

- --algo : dqn, ddqn, lagdqn, a2c, ppo
- --delay : CSI 지연 (슬롯)
- --obs : base, hist, ack
- --lam : 패킷 손실 가중치
- --seed : 학습 seed
- --steps : 학습 step 수 (기본 200,000)

주의: 프로젝트 폴더에서 바로 학습하면 같은 이름의 파일을 덮어쓴다. --steps를 바꾼 결과가 results/에 섞이면 plot_results.py에서 오류가 날 수 있다.

4. 전체 실험

```bash
python run_experiments.py --exp all
python plot_results.py
```

- --exp : all, baseline, main, ppo_long, delay, lambda, general
- --workers : 병렬 프로세스 수 (기본 CPU 코어 수)
- results/에 결과가 있는 학습은 건너뛴다. 기준 정책 평가(baseline)와 일반화 평가(general)는 다시 실행된다.

처음부터 다시 학습하려면 위 명령 전에 학습 결과를 삭제한다. 기존 모델은 새 모델로 덮어써진다. 포함된 기록 기준 학습 시간의 합은 약 4.8시간(순차 실행)이다.

```bash
rm results/*_s*.json
```


**코드 실행 시 저장 파일**

- models/ : 학습된 모델 (.pt)
- results/ : 학습 곡선과 평가 지표 (.json), 결과표
- figures/ : 결과 그래프 (.png)


**학습한 모델 (다운로드)**

학습된 모델은 이미 이 GitHub 저장소의 models 폴더에 포함되어 있다. 저장소를 clone하면 함께 내려받아지며, 아래 링크에서도 받을 수 있다.

[models 폴더](https://github.com/ywkwon-cnl/26-2_RL_project/tree/main/models) / [전체 ZIP 다운로드](https://github.com/ywkwon-cnl/26-2_RL_project/archive/refs/heads/main.zip)
