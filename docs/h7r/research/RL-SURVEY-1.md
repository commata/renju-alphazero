# RL-SURVEY-1: AlphaZero 계열 강화학습 자료 조사 및 Track B 적용 검토

- 작성일: 2026-12-01
- 브랜치: `claude/upbeat-bell-8qncr7` (기준 커밋: `feat/h7-c1` `8461bdc`, `claude/upbeat-bell-8qncr7` `3dfa513`)
- 동결 검사: 작업 전 `PYTHONPATH="$PWD/src" python scripts/check_track_b_frozen.py` 실행 — 전 항목 `PASS` (TB-V3 Resolve `d0ef0da6b8b9`, fast5 CUDA `7c727150922d`, CPU cert `669c79992529`)
- 목적: Track B(B1-Champion, 최강 기력)에서 연구 champion(`H3 policy efee483284df` + `c5 value 4e28a62a4a31`)을 넘는 자가대국 학습법을 설계하기 위해, AlphaZero 계열 원전·공개 구현·오목/렌주 엔진·승급 통계 문헌을 조사하고 이 저장소의 동결 제약과 기존 실패 기록에 대조한다.
- 해석 원칙:
  - 이 문서는 **조사·분석 보고서**이며, 어떤 측정·학습·대국도 실행하지 않았다.
  - 외부 자료의 효과 수치는 원 출처의 조건(게임, 하드웨어, 기준선)을 함께 적으며, 이 저장소(렌주 15×15, TB-V3 하이브리드 엔진, 단일 데스크톱 RTX 5070)에서 같은 효과가 재현된다고 단정하지 않는다.
  - 기존 실패와의 연결은 모두 **설명 후보(가설)**이며, 확정된 원인이 아니다.
  - 웹·유튜브 자료는 참고 문헌으로만 취급하며, 기법의 기술적 근거는 1차 논문·공식 문서·공개 코드로 확인했다.

---

## 1. 출처 목록

실제 확인 수준은 세 단계로 구분한다.
- **읽음**: 원문 텍스트(공식 문서·README·블로그 본문·arXiv 공식 초록)를 직접 내려받아 읽음.
- **요약만**: 검색 요약과 메타데이터(제목·저자·발행일·URL)를 확인했으나 전문을 직접 읽지 않음.
- **미확인**: 제목·채널·URL만 확인했고 본문/자막 내용을 확인하지 못함.

| ID | 종류 | 제목 / 저자 | 날짜 | URL | 확인 수준 |
|---|---|---|---|---|---|
| S1 | 논문 | *Mastering the game of Go without human knowledge* (Silver et al., Nature 550) | 2017-10-18 | https://www.nature.com/articles/nature24270 | 요약만 |
| S2 | 논문 | *Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm* (Silver et al., arXiv:1712.01815; Science 2018) | 2017-12-05 | https://arxiv.org/abs/1712.01815 | 읽음(초록) |
| S3 | 논문 | *Thinking Fast and Slow with Deep Learning and Tree Search* (Anthony, Tian, Barber, NeurIPS 2017, arXiv:1705.08439) | 2017-05-23 | https://arxiv.org/abs/1705.08439 | 요약만 |
| S4 | 논문 | *Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model* (Schrittwieser et al., Nature 2020, arXiv:1911.08265) | 2019-11-19 | https://arxiv.org/abs/1911.08265 | 요약만 |
| S5 | 논문 | *Online and Offline Reinforcement Learning by Planning with a Learned Model* (MuZero Reanalyze / Unplugged, Schrittwieser et al., arXiv:2104.06294) | 2021-04-13 | https://arxiv.org/abs/2104.06294 | 요약만 |
| S6 | 논문 | *Policy improvement by planning with Gumbel* (Danihelka, Guez, Schrittwieser, Silver, ICLR 2022 Spotlight) | 2022-01 | https://openreview.net/forum?id=bERaNdoegnO | 요약만 |
| S7 | 코드 | *DeepMind MCTX: Monte Carlo tree search in JAX* (`google-deepmind/mctx`) | 2022– | https://github.com/google-deepmind/mctx | 요약만 |
| S8 | 논문 | *Monte-Carlo Tree Search as Regularized Policy Optimization* (Grill et al., ICML 2020, arXiv:2007.12509) | 2020-07-24 | https://arxiv.org/abs/2007.12509 | 읽음(초록) |
| S9 | 논문 | *Accelerating Self-Play Learning in Go* (David J. Wu, arXiv:1902.10565 v5) | 2019-02-27 (개정 2020-11-09) | https://arxiv.org/abs/1902.10565 | 읽음(초록) |
| S10 | 문서 | *Other Methods Implemented in KataGo* (`KataGoMethods.md`, lightvector) | 2020–2023 | https://github.com/lightvector/KataGo/blob/master/docs/KataGoMethods.md | 읽음 |
| S11 | 블로그 | *What's going on with training!* (Leela Chess Zero, crem) | 2019-06-16 | https://lczero.org/blog/2019/06/whats-going-on-with-training/ | 읽음 |
| S12 | 문서 | *Project History — Leela Chess Zero* (T40–T80 학습 변경 기록) | 2018–2024 | https://lczero.org/dev/wiki/project-history/ | 읽음 |
| S13 | 논문 | *Monte-Carlo Graph Search for AlphaZero* (Czech et al., CrazyAra, arXiv:2012.11045) | 2020-12-20 | https://arxiv.org/abs/2012.11045 | 읽음(초록) |
| S14 | 논문 | *Rapfi: Distilling Efficient Neural Network for the Game of Gomoku* (Jin, Duan, Hang, arXiv:2503.13178) | 2025-03-17 | https://arxiv.org/abs/2503.13178 | 읽음(초록) |
| S15 | 코드 | *Rapfi: One of the strongest Gomoku/Renju playing engine* (`dotb1ue/rapfi`, 구 `dhbloo/rapfi`) | 2022–2025 | https://github.com/dotb1ue/rapfi | 요약만 |
| S16 | 코드/문서 | *KataGomo* (`hzyhhzy/KataGomo`, `README.md`, `training.md`, `Gom2024`) | 2025-01–05 | https://github.com/hzyhhzy/KataGomo | 읽음 |
| S17 | 코드 | *AlphaGomoku* (`MaciejKozarzewski/AlphaGomoku`) | 2021–2024 | https://github.com/MaciejKozarzewski/AlphaGomoku | 요약만 |
| S18 | 문서 | *Statistical Methods and Algorithms in Fishtest* (Stockfish Docs — Pentanomial, GSPRT, SPSA) | 2020–2025 | https://official-stockfish.github.io/docs/fishtest-wiki/Fishtest-Mathematics.html | 읽음 |
| V1 | 영상 | *Keynote David Silver NIPS 2017 Deep Reinforcement Learning Symposium AlphaZero* (채널: Aske Plaat) | 2017-12 | https://www.youtube.com/watch?v=A3ekFcZ3KNw | 미확인(제목·채널만 확인, 내용 미확인) |
| V2 | 영상 | *Deepmind AlphaZero - Mastering Games Without Human Knowledge* (채널: The Artificial Intelligence Channel) | 2017-12 | https://www.youtube.com/watch?v=Wujy7OzvdJk | 미확인(제목·채널만 확인, 내용 미확인) |
| V3 | 영상 | *AlphaZero Explained: Full Interactive Crash Course with Connect 4 & Marimo Python Notebooks* (채널: Prof Mihai Nica) | 2024–2025 | https://www.youtube.com/watch?v=feBGcmTozak | 미확인(제목·채널만 확인, 내용 미확인) |
| V4 | 영상 | *What is AlphaZero Self-Play?* (채널: Standarity) | 미확인 | https://www.youtube.com/watch?v=QjQXVzz4Fa8 | 미확인(제목·채널만 확인, 내용 미확인) |
| V5 | 영상 | *AlphaZero from Scratch – Machine Learning Tutorial* (채널: freeCodeCamp.org) | 2023 | https://www.youtube.com/watch?v=wuSQpLinRB4 | 미확인(제목·채널만 확인, 내용 미확인) |
| V6 | 영상 | *DeepRL3.2 - Monte Carlo Tree Search and Alpha Zero* (채널: Gerstner Lab) | 미확인 | https://www.youtube.com/watch?v=8xQh2UaS2Dc | 미확인(제목·채널만 확인, 내용 미확인) |

---

## 2. 조사 내용 핵심 정리

### 2.1 AlphaZero 계열 원전과 이론적 토대

1. **AlphaGo Zero(S1) vs AlphaZero(S2)**:
   - 공통 구조: 단일 잔차망(policy + value), PUCT 탐색, 루트 Dirichlet 노이즈(`Dir(α)` 25% 혼합), 초반 수 온도 $\tau = 1$ 샘플링 후 후반 $\tau \to 0$, policy 타깃은 루트 방문 비율 $\pi_a \propto N_a^{1/\tau}$, value 타깃은 최종 대국 결과 $z \in \{-1, 0, +1\}$.
   - **승급 gating 차이**: AlphaGo Zero는 후보가 현 최강 망을 400판 대결에서 55% 이상 이길 때만 교체하는 gating을 썼으나, AlphaZero는 gating을 제거하고 **단일 최신 망을 연속 갱신**하며 대량 자가대국(수천 TPU, 수백만 판)으로 분산을 흡수했다. 단, 소규모 단일 GPU 환경(사이클당 1,000판)에서는 gating 없이 퇴보한 정책을 다음 자가대국에 투입할 경우(본 저장소 `R3-POLICY-LOOP-1`) 3사이클 동안 회복되지 않았다(인접 사이클 변화 −0.08%p, −0.17%p 구간은 모두 0을 포함하므로 열화가 고정·심화됐다고 단정하지 않는다).
2. **Expert Iteration (ExIt, S3)**:
   - 트리 탐색(expert, System 2)이 만든 개선된 정책을 신경망(apprentice, System 1)으로 증류하고, 개선된 신경망이 다시 탐색을 강화하는 부트스트랩 구조다(Hex에서 MoHex 1.0 격파).
   - 핵심 전제는 **탐색(expert)이 실제로 망(apprentice)보다 강한 정책 분포를 생성하고, 증류된 망이 다시 같은 탐색 예산에서 탐색 품질을 끌어올려야 한다**는 점이다.
3. **MCTS as Regularized Policy Optimization (S8) 및 Gumbel AlphaZero / MuZero (S6, S7)**:
   - Grill 등(S8)은 PUCT 방문 분포가 KL-정규화 정책 최적화 문제의 **근사해**일 뿐이며, 시뮬레이션 수 $N$이 적을수록 방문 분포가 이상적 정책 개선해와 괴리된다고 보였다.
   - Danihelka 등(S6, ICLR 2022)은 적은 시뮬레이션 예산(예: 2–16회)에서는 표준 PUCT + Dirichlet 노이즈가 루트 후보를 고르게 방문하지 못해 **정책 개선이 보장되지 않는다**고 지적했다. 대신 **Gumbel-Top-k 비복원 샘플링 + Sequential Halving**과 **미방문 수에 $v_{\text{mix}}$를 채우는 completed Q-values** 기반의 개선 정책 타깃을 제안해, 극소 예산에서도 단조 정책 개선을 보였다(바둑·체스·Atari, DeepMind MCTX S7).
4. **MuZero Reanalyze (S4, S5)**:
   - 과거에 수집한 궤적에 **최신 망으로 MCTS를 다시 돌려** 정책·가치 타깃을 갱신한다. 오프라인 RL과 온라인 RL 모두에서 표본 효율을 높였다(Atari 200M / RL Unplugged).
   - 단, 재탐색 시점의 탐색 예산과 실제 대국 예산이 크게 다를 때의 부작용은 별도로 관리해야 한다.

### 2.2 실전 공개 구현의 핵심 기법 (KataGo, Leela Chess Zero, CrazyAra)

1. **KataGo (S9, S10)** — 바둑 19×19, <30 GPU 19일 학습으로 ELF OpenGo(수천 GPU 2주) 추월, 약 50배 연산 절감 보고(조건: 바둑 자가대국 from scratch, 여러 기법 복합 적용):
   - **Playout Cap Randomization (S9)**: 대부분 수에는 빠른 탐색($n$), 일부 수($p$)에만 깊은 전체 탐색($N$)을 수행하고, **전체 탐색 수만 policy 타깃 학습에 기록**한다. value 학습에 필요한 대국 수(다양성)와 policy 학습에 필요한 깊은 탐색 품질을 분리한다.
   - **Forced Playouts & Policy Target Pruning (S9, S10)**: 루트 탐색 시 노이즈로 선택된 후보에 최소 강제 방문을 보장해 탐색 맹점을 줄이되, 학습 타깃 생성 단계에서는 PUCT 기준상 자연히 유지되지 못했을 강제 방문을 깎아내어(pruning) 노이즈로 인한 정책 오염을 막는다.
   - **Root Policy Softmax Temperature (S10)**: `g170` 실행에서 루트 prior에 $T = 1.25 \to 1.1$의 온도 평탄화를 적용했다. `KataGoMethods.md`는 **표준 PUCT의 분모 `+1`과 이산화 때문에 두 수의 가치가 같아도 방문 분포가 prior보다 체계적으로 날카로워지는(sharpening) 현상**이 발생하며, 이 때문에 초기·중반의 비슷한 후보들이 조기에 0으로 붕괴할 수 있다고 명시한다.
   - **Policy Surprise Weighting (S10)**: 루트 prior와 MCTS 타깃 간 KL 발산이 큰 "놀라운 수"의 학습 빈도를 높인다(전체 가중치의 절반은 균일 0.5, 절반은 KL 비례). `g170`에서 큰 개선 요인 중 하나로 보고됐다.
   - **Short-term Value Targets (S10)**: 최종 승패 $z$ 외에 향후 수 턴(19×19 기준 ~6, 16, 50수 지수이동평균)의 MCTS 루트 가치를 보조 타깃으로 학습한다. 단기 전술 변화의 분산을 줄이고, 이후 Uncertainty-Weighted Playouts와 Optimistic Policy의 기반이 된다.
   - **Auxiliary Soft Policy Target (S10)**: 정책 타깃에 $p^{1/T}$ ($T=4$, 명목 가중치 8배) 보조 헤드를 두어, 상위 1–2수뿐 아니라 3–5위 후보 간 서열까지 학습하게 한다.
   - **Optimistic Policy (S10)**: 단기 가치 예측보다 MCTS가 예상 밖의 이득을 찾은 국면에 가중치를 둔 보조 정책 헤드를 추론 시에만 사용한다(바둑 KataGo v1.13.0 기준 +40–90 Elo 보고; **자가대국 피드백에는 수렴 불확실성 때문에 미사용**).
   - **Subtree Value Bias Correction & Dynamic Variance-Scaled cPUCT + Uncertainty-Weighted Playouts (S10)**: 탐색 중 국소 패턴의 가치 편향을 온라인 보정(+30–60 Elo, 바둑)하고, 노드별 가치 분산과 불확실도에 따라 `cPUCT`와 playout 가중치를 동적 조정(+50–75 Elo, KataGo v1.9.0, 바둑).
   - **Rolling Data Window & Sample Reuse (S10, S16)**: 단일 세대 데이터만 반복 학습하지 않고, 성장하는 이동 창(rolling window)에서 표본 재사용률을 제한해 파국적 망각과 과적합을 막는다.
2. **Leela Chess Zero (LC0, S11, S12)** — 분산 체스 자가대국:
   - **`q_ratio` 타깃 혼합 (S11, S12, `test52`)**: value 타깃을 $q_{\text{ratio}} \cdot Q + (1 - q_{\text{ratio}}) \cdot z$로 혼합해, 종반 단 한 번의 실수로 중반의 좋은 국면 평가가 오염되는 고분산 문제를 완화했다(체스 128×10 소형망 `test52`에서는 `test51`과 유사 기력; 이후 후속 대형 실행들에서도 활용).
   - **WDL Value Head & KLD 적응형 탐색 (`test50`, S11, S12)**: 승/무/패 3분포 학습과 국면 난이도별 탐색량 배분(명백한 수 적게, 복잡한 수 많게)으로 `test35` 대비 기력 향상 확인.
   - **Policy Softmax Temperature 상향 (S12)**: `T60`에서 `1.0 → 1.2 → 1.4`, `T79`에서 `1.40 → 1.45`로 점진 상향해 정책 과집중(sharpening)과 탐색 다양성 저하를 억제했다.
   - **온도 0의 퇴보 사례 (`test53`, S11)**: 종반 무작위성 제거(`temperature = 0`)는 `test52` 대비 **명백히 약화**되었다.
   - **오프닝 다양화와 세대 간 대국 (S11)**: `startpos` 반복의 한계를 넘기 위해 고정/자가 오프닝 북(`test49.9`) 및 서로 다른 세대 망 간 자가대국을 검토했다.
3. **CrazyAra / MCGS (S13)**:
   - 체스·크레이지하우스처럼 전술적 분기와 전치(transposition)가 많은 게임에서 트리를 방향 비순환 그래프(DAG)로 일반화하고, 단말 solver 및 제약 조건을 결합해 AlphaZero 대비 유의한 개선을 보고했다.

### 2.3 오목·렌주 공개 엔진과 금수 처리 (Rapfi, KataGomo, AlphaGomoku)

1. **Rapfi (`dotb1ue/rapfi`, S14, S15)**:
   - Gomocup 2024 우승 및 Botzone 520개 에이전트 중 1위(CPU 전용 제한 자원 조건).
   - 대형 CNN에서 증류한 **패턴 기반 코드북(`MixNet`) + 증분 갱신(incremental update)**을 깊이 우선 알파-베타 탐색 및 VCF/VCT 탐색과 결합했다.
   - [참고 의견 — 판독 아님] 오목·렌주에서는 깊은 수읽기(VCF/VCT + 탐색 깊이)가 CNN 1회 평가의 정밀도보다 큰 기력 레버로 작동하는 사례가 보고돼 있으며, 본 저장소에서 S400이 S50보다 `+7.0%p` 강하게 나온 실측과 방향상 유사한 참고 사례로 볼 수 있다(단, 엔진 구조가 달라 직접 인과 근거로 삼지 않는다).
2. **KataGomo (`hzyhhzy/KataGomo`, S16)**:
   - KataGo(v1.12+)를 오목(Freestyle/Standard)·렌주(`Gom2024` 브랜치)·Hex 등으로 확장한 오픈소스 프로젝트.
   - **렌주 금수 처리**: 규칙 엔진(`board.cpp`/`boardhistory.cpp`)과 신경망 입력(`nninput.cpp`)에서 흑의 금수(삼삼·사사·장목)를 불법 수로 마스킹해 자가대국·탐색·평가 전반에서 금지한다.
   - **자가대국 규모와 value 과적합 경고(`training.md`, S16)**:
     - 새 게임 학습 시 세대당 **자가대국 10,000판** (`-max-games-total 10000`), 학습 표본 1,000,000개(`-samples-per-epoch 1000000`) 비율을 권장한다.
     - 특히 **"value loss(`vloss`)는 한 수가 아니라 한 판 전체가 하나의 상관된 데이터 표본이므로 가장 과적합되기 쉽다. `vloss_val - vloss_train < 0.05`를 유지하고, 넘으면 자가대국 판수를 늘리거나 세대당 학습 표본 수를 줄이라"**고 명시한다.
3. **AlphaGomoku (`MaciejKozarzewski/AlphaGomoku`, S17)**:
   - AlphaZero MCTS + 알파-베타 전술 solver + LCB(Lower Confidence Bound) 착수 선택을 결합한 오목·렌주 엔진. 본 저장소의 TB-V3(PUCT + VCF/VCT/VCT2 solver 하이브리드)와 구조적 친화성이 높다.

### 2.4 승급 Gating과 통계 설계 (Fishtest, S18)

- **Pentanomial 모델 (S18)**: 단순 승/무/패(trinomial) 대신 같은 오프닝의 흑백 교대 쌍 결과 5범주(`LL, LD, DD/WL, WD, WW`)로 분석하면 오프닝 편향 분산을 제거해 동일 검정력에 필요한 대국 수를 크게 줄인다. 본 저장소의 `O1` 쌍 단위 stratified pair bootstrap은 이미 이 원리를 공유한다.
- **GSPRT (Generalized SPRT, S18)**: 고정 표본 대신 축차 우도비 검정(정규화 Elo 경계)으로 명백한 퇴보·우위를 조기 종료해 평균 대국 비용을 절감한다. 단, 본 저장소의 현 계약 체계는 고정 표본(300쌍×2, 단측 $\alpha = 0.025$)과 사전 고정 계약 패턴(`h7r_budget.py`, `h7r_r3_loop.py`)을 쓰므로, GSPRT 도입은 별도 평가 계약 개정이 필요하다.

---

## 3. 기법별 적용 가능성 및 동결 제약 비교표

- **적용 가능성 기준**: `가능`(현재 동결 제약·후보 factory 안에서 스크립트/학습 설정만으로 즉시 적용) / `조건부`(후보 factory 확장, 예산 계수 조정, 또는 새 엔진 버전 단계 필요) / `불가`(현재 TB-V3/fast5 동결 계약이나 단일 GPU 자원 범위와 직접 충돌).
- **동결 확인 대상**: `TB-V3 엔진`(`src/analysis/tb_v3.py`, `tb_v2_value.py`, `puct_value_v1.py`, `mcts_v8.py` 등 63파일), `fast5`(`tb_v3_fast5.py`, `rt30/fast5.py`, `rt30/vcfcore/`), `canonical`(`analysis/canonical.py`).
- **비용 기준**: 본 저장소 데스크톱(RTX 5070, WSL2, 6 worker) 실측값 기준 — `c5` S50 자가대국 1,000판 = `62.8분`(평균 45.1수, `R3` 51–69분), `TB-V3-BUDGET-1 confirm` S400 vs S50 300쌍(600판, 평균 35.1수) = `83.1분`(S400 평균 `2.3083초/수`, S50 평균 `0.5190초/수`, 수당 시간비 `4.448배`; `timing` `4.809배`). 양쪽 S400 전환 배율은 `(2×2.3083)/(2.3083+0.5190) = 1.633배`이므로 S400 vs S400 300쌍 ≈ `135.7분(2.26h)`, 600쌍 ≈ `4.5h`; S400 자가대국 1,000판 ≈ `4.7–5.0h`(c5 62.8분 × 4.45–4.81배 및 confirm 길이 보정 4.85h 일치). value 학습 1 seed ≈ 4–5분, policy 학습 1 seed ≈ 1.5–2분, S50 Arena 300쌍 ≈ 0.5h.

| 기법 | 출처 | 주장된 효과와 근거 수준 | 이 저장소 적용 가능성 | 필요한 변경 | 동결 제약과의 충돌 | 예상 비용 (GPU 시간) |
|---|---|---|---|---|---|---|
| **Actor 탐색 예산 상향 (S50 → S400) + 동일 예산 평가** | S2, S8, S14, 본 저장소 `TB-V3-BUDGET-1` | 본 저장소에서 S400 vs S50 `+7.0%p` `[+4.0, +10.0]`(렌주, RTX 5070, 300쌍, 확정 실측). 깊은 탐색이 더 정확한 대국 궤적·결과를 생성한다는 원리(S2, S8) | **가능** | `h7c_budget.make_budget_agent(factor=8)`로 자가대국·Arena 실행; 별도 S400 재탐색 단계 제거 | **충돌 없음** (TB-V3 코드·fast5·canonical 미수정; 측정/후보 예산 설정만 변경) | 사이클당 약 9.5–10.5h (자가대국 1,000판 ~4.8h + S400 Arena 600쌍 ~4.5h + labels/학습 ~0.5h), 3사이클 ~29–32h |
| **Rolling Data Window + 세대당 대국 수 확대** | S9, S10, S16 (`training.md`) | KataGomo(오목/렌주, RTX 4090)에서 세대당 10,000판 + `vloss_val - vloss_train < 0.05` 관리로 value 과적합 방지; KataGo(바둑)에서 망각 억제(실전 경험·문서) | **가능** | `h7c_labels`·`h7c_train_value` 입력에 최근 $W$사이클 누적 캐시 구성 및 train/val 갭 로깅 추가 | **충돌 없음** (TB-V3·fast5·canonical·`tb_v3_net` 무관) | 자가대국 비례(S50 3,000판 ~3h, S400 3,000판 ~15h); 누적 학습 자체는 ~0.2h |
| **Value 타깃에 탐색 $Q$ 혼합 (`q_ratio · Q + (1-q_ratio) · z`)** | S11, S12 (`test52`), S10(short-term value) | 체스 LC0 `test52`(128×10)에서 outcome 분산 완화(기력은 `test51`과 유사); KataGo 바둑 단기 MCTS 평균은 value 수렴 가속(비통제/부분 대조) | **가능** | `h7c_selfplay.py`가 기록하는 자식 `raw_visits`에서 root $Q$ 정의(가중 평균·부호 관점)와 트리 밖 수 처리 규칙을 사전 고정한 뒤 `h7c_labels` outcome 행 타깃에 혼합(proof 우선 유지) | **충돌 없음** (TB-V3·fast5·canonical·`tb_v3_net` 무관; 라벨 파이프라인만 변경) | 기존 자가대국 재사용 시 학습 ~0.2h + S400 Arena 600쌍 ~4.5h |
| **Policy Surprise Weighting (KL 기반 가중 학습)** | S10 (`KataGoMethods.md`) | KataGo 바둑 `g170`에서 주요 학습 가속 요인 중 하나로 보고(정량 단독 ablation 수치 미공개) | **가능** | `h7r_p1_train.py`에서 `KL(prior \|\| target)` 비례 표본 가중치(0.5 균일 + 0.5 KL 비례) 적용 | **충돌 없음** (학습 스크립트만 변경; 단, policy 학습 재개는 `R3-S400-REARENA-1` 선행 필요) | 기존 자료 재사용 시 학습 ~0.1h + Arena ~1–6.5h |
| **오프닝 다양화 및 초반 샘플링 온도/수수 조정** | S1, S2, S11 (`test49.9`, `test53`) | AlphaZero(체스·바둑·쇼기) 30수 $\tau=1$ 탐색; LC0 `test53`에서 종반 $\tau=0$ 적용 시 명백한 약화 확인(체스 128×10) | **가능** | `h7c_selfplay.py`의 opening 생성기(`O1` 5수 등 확장) 또는 `SAMPLE_PLIES`(현 4수) 조정 | **충돌 없음** (TB-V3·fast5·canonical 무관; `h7c_targets.py`는 신규 버전 함수로 분리) | S400 1,000판 기준 ~5h + Arena ~6.5h |
| **Gating 완화 / 세대 간 대국 / GSPRT 평가** | S2(무gating), S11(세대 간 대국), S18(Fishtest GSPRT) | Fishtest(체스 Stockfish)에서 Pentanomial + GSPRT로 고정 표본 대비 대국 수 대폭 절감(이론·시뮬레이션 검증) | **조건부** | 새 평가 계약에서 축차 검정(GSPRT) 또는 다중 후보 토너먼트 도입(현 계약 패턴은 고정 표본) | **충돌 없음** (TB-V3·fast5·canonical 무관; 평가 통계 계약만 신규 제정) | 평가 비용 30–50% 절감 기대(단, 계약·검증 도구 신규 개발 필요) |
| **Playout Cap Randomization (빠른 수 + 깊은 수 혼합)** | S9 (`arXiv:1902.10565`) | KataGo 바둑에서 타 기법과 결합해 ~50배 연산 절감의 핵심 구성요소(바둑 19×19, <30 GPU) | **조건부** | 자가대국 생성기에서 수마다 S50(fast)/S400(full) budget을 무작위 전환하고 full 수만 policy 타깃 기록 | **부분 주의**: TB-V3 코드는 불변이나 `make_budget_agent`를 수 단위 동적 전환해야 하며, E4-v2 cooldown 상태 보존 검증 필요. canonical 무관 | S400 25% + S50 75% 가정 시 1,000판 ~2.0–2.3h (순수 S400 대비 ~2.5배 절감) |
| **Root Policy Softmax Temperature ($T > 1$)** | S10 (`g170`), S12 (`T60`/`T79`) | KataGo 바둑 `g170`($T=1.25\to1.1$) 및 LC0 체스 `T60`/`T79`($1.0\to1.45$)에서 정책 과집중·탐색 붕괴 억제 | **조건부** | `RootPolicy` 래퍼에서 루트 logits를 $1/T$ 스케일링(자체 자가대국·평가 전용) 또는 엔진 옵션 추가 | **충돌 있음(엔진)**: TB-V3의 `puct_value_v1.py`는 동결. `RootPolicy` 추론 래퍼로 우회 시 `tb_v3_net` 모델·identity 계약과 분리 필요; canonical 변경 불가 | 자가대국 ~5h + Arena ~6.5h |
| **Forced Playouts + Policy Target Pruning** | S9, S10 | KataGo 바둑에서 노이즈 탐색과 정책 타깃 오염 분리; 50배 가속의 핵심 기법 중 하나 | **불가(현 동결 내)** | `puct_value_v1.py`의 PUCT 선택 루프에 Dirichlet 노이즈 + 강제 방문 로직 추가 및 후처리 pruning 구현 | **직접 충돌**: `src/analysis/puct_value_v1.py`가 `tests/tb_v3_frozen.sha256`에 동결됨. **새 엔진 버전 단계(TB-V4/MCTS-v9)** 없이는 불가 | 엔진 버전 검증 + 자가대국/평가 수십 시간 |
| **Gumbel AlphaZero (Sequential Halving + Completed Q)** | S6 (ICLR 2022), S7 (`mctx`) | 바둑·체스·Atari에서 2–16 시뮬레이션 극소 예산에서도 단조 정책 개선 입증(DeepMind) | **불가(현 동결 내)** | `puct_value_v1.py`의 루트 탐색을 Gumbel-Top-k + Sequential Halving으로 전면 교체하고 completed Q 타깃 저장 | **직접 충돌**: 동결된 `puct_value_v1.py` 및 `mcts_v8.py` 탐색기 교체 필요(새 엔진 버전 단계 필수). fast5 자체와는 무관 | 새 엔진 버전 인증 + 학습/평가 수십 시간 |
| **보조 헤드(Soft Policy, Short-term Value, WDL, Optimistic Policy) 및 Trunk 학습** | S10, S11, S12 | KataGo 바둑 Optimistic Policy +40–90 Elo(추론 전용), Soft Policy + Nested Bottleneck으로 `b18c384` 효율 대폭 개선; LC0 `test50` WDL 우위 | **불가(현 `tb_v3_net` 내)** | 네트워크 구조(`ARCHITECTURE`: 64ch 4block, value 1ch/64) 및 trunk 동결 조건 해제, `tb_v3_net` v2 승격 필요 | **직접 충돌**: `tb_v3_net.py`가 동결 아키텍처와 H3 trunk 동결을 강제(`check_models`). canonical 변경 시 별도 승격·CPU 인증 필수 | 아키텍처 검증 + 대규모 자가대국 수십–수백 시간 |
| **Subtree Value Bias / Dynamic cPUCT / MCGS(DAG)** | S10, S13 | KataGo 바둑에서 Bias Correction +30–60 Elo, Dynamic cPUCT + Uncertainty +50–75 Elo; CrazyAra 체스/크레이지하우스에서 MCGS 유의 개선 | **불가(현 동결 내)** | MCTS 탐색 트리 구조와 백업·선택식을 근본 수정 | **직접 충돌**: `puct_value_v1.py`, `mcts_v8.py` 동결 위반(MCTS-v9/TB-V4 엔진 단계 필요) | 엔진 개발 + 동등성/승격 평가 수십 시간 |
| **Rapfi형 NNUE/MixNet + Alpha-Beta 전환** | S14 (`arXiv:2503.13178`), S15 | Gomocup 2024 우승, CPU 제한 환경에서 KataGomo 추월(오목/렌주) | **불가(Track B 범위 외)** | PUCT+CNN 기반 Track B 엔진을 알파-베타+코드북 증류 엔진으로 전면 교체 | **직접 충돌**: Track B(Hybrid PUCT + solver) 아키텍처 및 TB-V3/fast5/canonical 전체와 별개 트랙 | 별도 프로젝트 수준 |

---

## 4. 기존 실패(§2)와의 대조 — 설명 후보 (확정 아님)

> **주의:** 아래 항목들은 외부 문헌과 본 저장소의 기존 기록을 대조해 도출한 **설명 후보(가설)**일 뿐이며, 아직 인과적으로 확정된 원인이 아니다. 각 후보는 별도 단일 변수 진단 계약으로 검증해야 한다.

### 4.1 `R3-POLICY-LOOP-1` (및 `R2-S400-TRAIN`, `R2-S400-PRESERVE-1`)의 반복 `WEAKER`

- **관측 사실**: S50 자가대국 1,000판 → S400 재탐색 목표 → H3 KL/replay 보존 하에 policy 학습 → S50 Arena 평가에서 `R2-S400-TRAIN`(`-2.00%p`), `PRESERVE μ=2.0`(`-3.75%p`), `R3-POLICY-LOOP-1` 3사이클(`-3.33`, `-3.42`, `-3.58%p`) 모두 champion 대비 `WEAKER`.
- **문헌 기반 설명 후보**:
  1. **탐색 예산 불일치 (주 작업 가설 — S8, S10, S12)**: S400(400/800 sims)의 방문 분포는 깊은 수읽기로 특정 한두 수에 확률 질량이 집중된다. 이 분포로 날카로워진(sharpened) policy prior를 다시 **S50(50/100 sims)** 탐색에 넣으면, 얕은 트리에서 2·3순위 후보를 탐색할 기회가 줄어들어 오히려 기력이 떨어질 수 있다. `KataGoMethods.md`(S10)는 PUCT 자체가 prior보다 더 날카로운 방문 분포를 만든다고 지적하며, LC0(S12)도 `T60`–`T79`에서 policy softmax temperature를 `1.0 → 1.45`까지 높여 과집중을 억제했다. → **`R3-S400-REARENA-1`(양쪽 S400 재평가)로 직접 검증 가능.**
  2. **루트 탐색 노이즈 부재 + PUCT sharpening 누적 (S1, S10)**: TB-V3의 PUCT 트리에는 Dirichlet 노이즈나 루트 softmax temperature 평탄화가 없다(`puct_value_v1.py`). 이 상태에서 방문 분포를 반복 증류하면 prior가 소수 수로 쏠려 탐색 폭이 좁아질 수 있다.
  3. **오프폴리시 궤적 분포와 고정 H3 teacher의 제약 (S5, S16)**: 자가대국을 S50으로 두고 S400으로만 재탐색했기 때문에, S400이 실제로 도달하는 정밀한 중반 국면 분포가 아니라 S50의 실수가 섞인 궤적 위에서 policy가 갱신됐다. 또한 H3 KL teacher·guard를 매 사이클 원본에 고정했기 때문에(guard 하락 0.72–0.80%p), H3와 다른 새로운 강수를 학습하는 방향 자체가 제약됐을 가능성도 배제할 수 없다(`R3-POLICY-LOOP-1-draft.md` §14.3에도 미확정 사항으로 기록).

### 4.2 `H7-c c6–c8` 및 `R2`의 Value-Only 학습 정체

- **관측 사실**: `c3→c4→c5` 연속 승급 후 `c6–c8` 3연속 `KEEP_CHAMPION`(`NO_PROMOTION_STREAK`), `NMASK` `INCONCLUSIVE`, `R2-D3`(`NOT_ESTABLISHED`), `R2-D1`(넓은 head가 H-dev 오차는 줄였으나 D4 수 선택 `NOT_ESTABLISHED`), `R2-S400-VT-MEASURE` `INCONCLUSIVE`.
- **문헌 기반 설명 후보**:
  1. **게임 단위 유효 표본 부족 및 value 과적합 (S16 `KataGomo/training.md`, S9)**: `KataGomo`는 "한 판 전체가 사실상 하나의 상관된 value 표본"이라며 세대당 10,000판과 `vloss_val - vloss_train < 0.05` 관리를 권고한다. 본 저장소는 매 사이클 **1,000판**(val split 39–51게임)만 단독 학습했고 이전 세대 자료를 rolling window로 누적하지 않았다.
  2. **자가대국 다양성 부족과 결정론적 탐색 (S1, S2, S11, 본 저장소 `h7-rl-plan.md` §1.1)**: TB-V3 트리는 결정론적이고, `h7c_selfplay.py`는 75개 대칭 동치류 opening 뒤 처음 4수만 샘플링한다. c6–c8은 모두 같은 `c5` actor로 유사한 국면 분포를 반복 생성해, 새 학습 신호가 포화됐을 가능성이 있다.
  3. **S50 actor의 대국 품질 한계 (S2, S9, 본 저장소 `TB-V3-BUDGET-1`)**: S50은 S400보다 `-7.0%p` 약하다. 약한 actor가 둔 대국의 최종 결과 $z$에는 중반 이후 얕은 탐색 실수가 섞여 있어, `c5` 수준 이상의 미세한 형세 차이를 구분하는 신호대잡음비(SNR)가 부족할 수 있다.
  4. **H3 trunk 동결 및 결과 $z$의 고분산 (S10, S11, 본 저장소 `R2-D1`)**: trunk가 H3에 동결된 상태에서 value head만 미세 조정하면(D1에서 head를 넓혀도 D4 선택 개선 미입증), trunk 표현 한계 또는 outcome 행(가중치 0.1)의 높은 분산 때문에 실제 수 선택(tree route의 3–7% 분기) 개선으로 이어지지 못할 수 있다.

### 4.3 `TB-V3-BUDGET-1`의 E1 전술 Gate 실패 및 판정 예산 문제

- **관측 사실**: `TB-V3-BUDGET-1`에서 S400은 강도(`+7.0%p`), 시간, 반칙을 모두 통과했으나 E1 rescue rate가 `12/15` 대 `15/15`로 `END` 종료. 후속 `DIAG-1`과 `DIAG-FAST5-1`에서 실패 3회 모두 `8411-p8-white/11`의 `[8,9]` 착수였고, B0(10M 노드/100k 호출)에서는 `UNKNOWN`이었으나 fast5 B2(22.6M 노드/264k 호출, 54.2초)·B3(24.3M 노드/264k 호출, 65.6초)에서는 `VCT2_CLEAR`로 판정됐다.
- **설명 후보**:
  1. **검증기 예산 부족에 의한 미판정(false negative 성격의 `UNKNOWN`)**: S400이 S50과 달리 복잡하지만 실제로는 깊이 2 강제패가 없는 수(`[8,9]`)를 골랐고, 판정기 B0 예산이 이를 증명하기에 부족해 `UNKNOWN`이 발생했을 가능성이 크다(단, 원래 `TB-V3-BUDGET-1` 실행의 3건이 동일 착수였는지는 원 기록에 국면별 로그가 없어 확정 불가).
  2. **실행 경로 비일치**: `DIAG-1`의 `deepen`이 `fast5`를 설치하지 않은 순수 Python 경로로 실행돼 30분 `TIMEOUT`이 발생했다. 재확인 계약(`TB-V3-BUDGET-2`)에서는 **판정 예산(fast5 B2 수준)과 UNKNOWN 처리 규칙(양쪽 동일하게 실패 처리), 새 전술 표본을 사전에 고정**해야 한다.

---

## 5. `R3-S400-ACTOR-1`의 변수 후보 순위 (상위 3개)

단일 변수 원칙("한 실험에서 바꾸는 변수는 하나")과 현 동결 제약(TB-V3 엔진·fast5·canonical·`tb_v3_net` 불변)을 모두 만족하는 후보 중 상위 3개를 선정했다. **조사 결과, 기본 1순위("actor 예산 S50 → S400, value만 학습")를 교체할 만한 더 강한 단일 변수 근거는 발견되지 않았으므로 기본 1순위를 유지한다.**

### 1순위 (추천): Actor 탐색 예산 `S50 → S400` 상향, `VALUE_ONLY` 학습, 양쪽 S400 Arena 평가

- **근거**:
  1. 본 저장소에서 통계적으로 확정된 가장 큰 기력 레버는 S400(`+7.0%p`, `[+4.0, +10.0]%p`)이다. 지금까지 모든 자가대국은 S50으로만 수행됐고, S400 actor로 생성한 대국에서 학습해 S400으로 평가하는 조합은 아직 검증되지 않았다.
  2. `H7-c`에서 `c3→c4→c5` 연속 승급을 통과한 경로는 `VALUE_ONLY`였다. 다만 당시 공식 Arena 50쌍의 승급 규칙은 `score > 0.50` 및 단측 하한 `≥ −0.05`의 **비열등 기준**이었고(`c5`: 0.515, `improvement_lower = −0.03`), 우위가 통계적으로 확정된 것은 아니었다. 반면 policy 학습은 `R3-S400-REARENA-1`로 예산 불일치 가설을 먼저 확인하기 전까지 도입하지 않는 것이 안전하다.
  3. 별도의 S400 재탐색 단계(사이클당 3.2–4.7시간)가 사라지며, `scripts/h7c_budget.py` 경로를 재사용하므로 동결 파일과 충돌이 없다.
- **판정 방법**:
  - 출발점: `H3 policy` + `c5 value`. 최대 3사이클(사이클당 S400 자가대국 1,000판 → `h7c_labels` → `VALUE_ONLY` 학습 → 새 개발 suite 두 묶음에서 양쪽 S400 300쌍×2 Arena).
  - 통계: 50:50 고정 가중 stratified pair bootstrap(20,000회, 단측 $\alpha = 0.025$), `STOP_REGRESSION`($\delta = 2\%\text{p}$), `END_STRONGER` 시 별도 독립 확인 계약을 거쳐 R4 진입 근거로 사용.
- **예상 비용**: 사이클당 약 9.5–10.5 GPU 시간(자가대국 1,000판 ~4.7–5.0h + S400 Arena 600쌍 ~4.5h + labels/학습 ~0.5h; `TB-V3-BUDGET-1 confirm` 83.1분 실측 기준), 최대 3사이클 약 29–32시간.

### 2순위 (후속 변수 1): Rolling Data Window 누적 학습 및 세대당 대국 다양성 확대 (`VALUE_ONLY`)

- **근거**:
  1. `KataGomo`(`training.md`, S16)와 `KataGo`(S9, S10)는 value 학습이 게임당 1표본 상관 구조 때문에 가장 쉽게 과적합된다고 강조한다. 본 저장소의 `c6–c8`은 매 사이클 1,000판(val 39–51게임)만 단독 사용해 지표 해상도와 표본 다양성이 모두 부족했다.
  2. 동결 엔진 변경 없이 학습 데이터 구성 단계(`h7c_labels` / `h7c_train_value`)에서 최근 $W$사이클(예: 3,000판) 누적 window와 `vloss_val - vloss_train` 감시를 단일 변수로 시험할 수 있다.
  3. 1순위(S400 actor)가 먼저 S400 대국 데이터를 생성한 뒤, 1순위 결과가 정체되거나 과적합 신호를 보이면 그 자료를 누적해 바로 대조 실험을 열 수 있다.
- **판정 방법**: 동일 S400 actor 자료에서 단일 사이클(1,000판) 대 누적 window(예: 3,000판)를 동일 S400 Arena(새 개발 suite 300쌍×2, 단측 $\alpha = 0.025$)로 비교하고 `vloss_val - vloss_train` 갭을 병행 기록한다.

### 3순위 (후속 변수 2): Value 타깃에 탐색 $Q$값 혼합 (`q_ratio · Q + (1 - q_ratio) · z`)

- **근거**:
  1. LC0 `test52`(S11, S12)의 `q_ratio`와 KataGo(S10)의 short-term MCTS value 타깃은 최종 결과 $z$의 고분산(종반 실수가 중반 국면 라벨을 오염시키는 문제)을 줄이는 검증된 접근이다.
  2. `h7c_selfplay.py`는 이미 모든 tree 수의 `raw_visits`에 `(visits, mean_value)`를 저장하고 있어, TB-V3/fast5/canonical을 건드리지 않고 `h7c_labels`의 outcome 행 타깃만 교체해 단일 변수 실험이 가능하다(증명된 WIN/LOSS 라벨 우선 규칙은 유지).
  3. 단, 탐색 $Q$값의 신뢰도는 탐색 깊이에 비례하므로 S50보다 **S400 actor 자가대국 데이터(1순위 산출물) 위에서 적용**하는 것이 합리적이다.
- **판정 방법**: S400 자가대국 자료에서 `q_ratio = 0`(기존 proof + $z$) 대 `q_ratio = 0.25` 또는 `0.5`(proof 우선 유지, outcome 행만 $Q$ 혼합)를 H-dev 및 동일 S400 Arena 계약(단측 $\alpha = 0.025$)으로 대조한다.
- **후속 계약 시 사전 정의 필수 항목 (이번 초안 범위 밖)**:
  1. `raw_visits`에는 자식 노드별 `(visits, mean_value)`만 있고 root $Q$ 자체가 없으므로, root $Q$ 계산식(예: 자식 방문 수 가중 평균 여부)을 명시해야 한다.
  2. `mean_value`가 `to_play`(현재 차례) 관점인지 직전 착수자 관점인지 부호 규약을 코드(`puct_value_v1.py` / `mcts_v8.py`) 기준으로 확정해야 한다.
  3. 트리를 거치지 않은 수(`stage1`–`stage5`, `own_vcf`, `own_vct`, `own_vct2` 등 `raw_visits`가 빈 수)를 기존 $z$ 유지로 둘지 제외할지 처리 규칙을 계약에 고정해야 한다.

### 상위 3순위에서 제외한 기법과 사유

- **Gumbel AlphaZero (S6), Forced Playouts + Pruning (S9), Dynamic cPUCT / Subtree Bias (S10), MCGS (S13)**: 모두 동결된 `puct_value_v1.py` 또는 `mcts_v8.py` 수정이 필요해 **새 엔진 버전 단계(TB-V4 / MCTS-v9)** 대상이다.
- **Policy 학습 기법(Policy Surprise Weighting, Root Policy Softmax Temperature, Soft Policy 보조 헤드)**: 먼저 `R3-S400-REARENA-1`로 기존 R3 `WEAKER`가 예산 불일치 때문인지 확인한 뒤, 긍정적일 때만 policy 학습 후속 계약으로 연다.
- **Playout Cap Randomization (S9)**: 자가대국 비용을 크게 줄일 수 있는 유망한 2차 최적화이지만, 수 단위 예산 전환과 E4-v2 cooldown 상호작용 검증이 필요하고, 먼저 순수 S400 actor의 기력 효과를 단일 변수로 확정한 뒤 비용 최적화 단계에서 도입하는 것이 인과 해석에 안전하다.
