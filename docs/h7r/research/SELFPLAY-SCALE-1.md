# SELFPLAY-SCALE-1: 세대당 자가대국 규모, 조기 중단 문턱, GPU 배치 추론의 정확 일치성 조사

- 작성일: 2026-12-07
- 작업 ID: `T-002` (`docs/agents/tasks/T-002-selfplay-scale-research.md`)
- 브랜치: `agent/antigravity/T-002-selfplay-scale-research` (기준 커밋: `origin/feat/v9` `89df67c`)
- 목적: `docs/h7r/v9/V9-POST-LEARN-PLAN.md`의 5절(판수 곡선 실험 `LEARN-SCALE-1` 후보 설계)과 6.3절(자가대국 시간 단축안, 특히 D4 GPU 배치 추론)을 뒷받침하기 위해 세 가지 핵심 질문을 외부 문헌·공개 엔진 자료·공식 기술 문서로 조사하고, 이 저장소의 동결·하드웨어 제약에 연결한다.
- 해석 원칙:
  - 이 문서는 **조사·분석 노트**이며, 코드 수정·GPU 실행·대국·학습을 수행하지 않았다.
  - **원 출처의 서술**과 **이 저장소에 주는 시사점(6절)**을 분리한다. 외부 엔진(바둑·체스·오목·Atari)의 수치는 원 출처의 조건을 함께 적으며, 이 저장소(렌주 15×15, 동결 TB-V3/v9 하이브리드 엔진, 단일 데스크톱 RTX 5070)에서 동일하게 재현된다고 단정하지 않는다.
  - `docs/h7r/research/RL-SURVEY-1.md`의 기존 출처 번호(`S1`–`S18`)와 겹치는 자료는 같은 번호를 유지하고, 신규 자료는 `S19`부터 부여한다.
  - 직접 원문을 확인하지 못했거나 출처에 수치가 기재되지 않은 항목은 **미확인**으로 명시한다(5절에 일괄 정리).

---

## 0. 세 질문 한 줄 결론

| 질문 | 한 줄 결론 |
|---|---|
| **Q1. 세대당 판수(국면 수)와 소규모 value 과적합** | 주요 AlphaZero 계열 엔진(AlphaGo Zero `S1`, ELF OpenGo `S21`, KataGo `S9`/`S19`, LC0 `S12`/`S20`)은 세대당 **수만 판** 이상과 대형 이동 창을 쓰고 표본 재사용률을 제한(예: KataGo 4–20배, D4 증강 포함; LC0 T60–T80 재사용률은 `미확인`)하며, 오목/렌주 포크인 `KataGomo`(`S16`)는 소규모에서 한 판 전체가 상관 표본인 value head의 과적합을 경고하며 세대당 **10,000판**과 `vloss_val - vloss_train < 0.05` 관리를 권고한다. |
| **Q2. 데이터 크기 곡선의 조기 중단(futility) 문턱 사전 설정** | 단순 구간 개선 비율(예: `1/4`)은 `1,000→3,000`(3배) 대 `3,000→5,000`(1.67배)의 로그 간격 비대칭 때문에 정상 멱법칙($\alpha=1.0$에서 0.20, $\alpha=0.75$에서 0.249)조차 조기 중단시키는 함정이 있으므로, 문헌(`S27`–`S31`)에 따라 **비용 대비 최소 실질 개선폭(MDE)**을 먼저 정하고 **대국 단위 paired bootstrap 상한(조건부 무용성)** 및 **로그-간격 정규화 기울기(또는 등비 구간)**를 결합해 결과 전 사전 고정해야 한다. |
| **Q3. GPU 다중 대국 배치 추론의 비트 단위 일치 여부** | PyTorch의 `use_deterministic_algorithms(True)`·`cudnn.deterministic=True`·`CUBLAS_WORKSPACE_CONFIG`는 **동일 배치 크기의 실행 간 반복성**만 보장할 뿐 **`batch size = 1` 대 `batch size = N` 간 배치 불변성(비트 동일)은 보장하지 않으며**(`S32`–`S34`), KataGo(`S19`)·LC0(`S20`)도 일반 대국에서는 동적 배치에 따른 미세 부동소수 차이를 수용하고 결정론 디버깅 시에만 `minibatch-size=1`이나 단일 스레드로 강등한다. |

---

## 1. 출처 목록

확인 수준은 `RL-SURVEY-1.md`와 동일한 3단계를 따른다.
- **읽음**: 원문 텍스트(공식 문서·저장소 코드·기존 `RL-SURVEY-1`에서 원문 확인된 항목)를 직접 확인함.
- **요약만**: 검색 요약과 메타데이터(제목·저자·발행 연도·URL/DOI)를 통해 핵심 수치·구조를 확인했으나 원문 전문·전체 표를 직접 열람하지 못함.
- **미확인**: 출처 존재는 확인했으나 요청된 구체 수치·원문 내용을 확인하지 못함.

### 1.1 `RL-SURVEY-1.md`와 공유하는 출처 (`S1`–`S18`)

| ID | 종류 | 제목 / 저자 | 날짜 | URL | 본 조사 활용 범위 |
|---|---|---|---|---|---|
| `S1` | 논문 | *Mastering the game of Go without human knowledge* (Silver et al., Nature 550) | 2017-10-18 | https://www.nature.com/articles/nature24270 | AlphaGo Zero 버퍼(50만 판), 체크포인트당 25,000판·1,000스텝 (`요약만`) |
| `S2` | 논문 | *Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm* (Silver et al., arXiv:1712.01815; Science 2018) | 2017-12-05 | https://arxiv.org/abs/1712.01815 | AlphaZero 연속 업데이트, 700,000스텝·배치 4,096, 버퍼 크기 미기재 (`요약만`) |
| `S5` | 논문 | *Online and Offline Reinforcement Learning by Planning with a Learned Model* (MuZero Reanalyze, Schrittwieser et al., arXiv:2104.06294) | 2021-04-13 | https://arxiv.org/abs/2104.06294 | 재탐색을 통한 표본 효율·재사용 원리 (`요약만`) |
| `S9` | 논문 | *Accelerating Self-Play Learning in Go* (David J. Wu, arXiv:1902.10565 v5) | 2019-02-27 (개정 2020-11-09) | https://arxiv.org/abs/1902.10565 | KataGo 성장 이동 창(25만→약 2,200만 행), playout cap 및 고정 $N=600$ 과적합 (`요약만`) |
| `S10` | 문서 | *Other Methods Implemented in KataGo* (`KataGoMethods.md`, lightvector) | 2020–2023 | https://github.com/lightvector/KataGo/blob/master/docs/KataGoMethods.md | 이동 창, 표본 재사용 제한, 단기 가치 타깃 (`읽음`, `RL-SURVEY-1` 경유) |
| `S11` | 블로그 | *What's going on with training!* (Leela Chess Zero, crem) | 2019-06-16 | https://lczero.org/blog/2019/06/whats-going-on-with-training/ | LC0 학습 동학, 오프닝·온도·가치 타깃 (`읽음`, `RL-SURVEY-1` 경유) |
| `S12` | 문서 | *Project History — Leela Chess Zero* | 2018–2024 | https://lczero.org/dev/wiki/project-history/ | LC0 Test 10, T40, T60, T79, T80 스텝/넷 변경 이력 (T60 창 크기·표본 재사용률 서술 없음, `요약만`) |
| `S14` | 논문 | *Rapfi: Distilling Efficient Neural Network for the Game of Gomoku* (Jin, Duan, Hang, arXiv:2503.13178) | 2025-03-17 | https://arxiv.org/abs/2503.13178 | Rapfi 증류 구조, 397,488 경계 패턴 임베딩 과적합 위험과 $3\times 3$ 매핑 (`요약만`) |
| `S15` | 코드 | *Rapfi* (`dotb1ue/rapfi`) | 2022–2025 | https://github.com/dotb1ue/rapfi | 오목/렌주 증류+알파베타 엔진 맥락 (`요약만`) |
| `S16` | 코드/문서 | *KataGomo* (`hzyhhzy/KataGomo`, `README.md`, `training.md`, `Gom2024`) | 2025-01–05 | https://github.com/hzyhhzy/KataGomo | 세대당 10,000판, 1,000,000표본/에폭, `vloss_val - vloss_train < 0.05` (`읽음`, `RL-SURVEY-1` 경유; 세부 곡선은 `미확인`) |
| `S17` | 코드 | *AlphaGomoku* (`MaciejKozarzewski/AlphaGomoku`) | 2021–2024 | https://github.com/MaciejKozarzewski/AlphaGomoku | 오목/렌주 MCTS+솔버 하이브리드 구조(세대당 판수·버퍼 실측값은 `미확인`) |
| `S18` | 문서 | *Statistical Methods and Algorithms in Fishtest* (Stockfish Docs) | 2020–2025 | https://official-stockfish.github.io/docs/fishtest-wiki/Fishtest-Mathematics.html | Pentanomial 쌍 분산 축소·축차 검정 참고 (`읽음`, `RL-SURVEY-1` 경유) |

### 1.2 신규 출처 (`S19`–`S34`)

| ID | 종류 | 제목 / 저자 | 날짜 | URL / DOI | 확인 수준 |
|---|---|---|---|---|---|
| `S19` | 코드/문서 | *KataGo Repository* (`docs/SelfplayTraining.md`, `python/shuffle.py`, `python/train.py`, `cpp/neuralnet/nneval.cpp`, `cpp/configs/gtp_example.cfg`, v1.13.0 릴리스 노트, lightvector) | 2019–2025 | https://github.com/lightvector/KataGo , https://github.com/lightvector/KataGo/blob/master/python/train.py , https://github.com/lightvector/KataGo/releases/tag/v1.13.0 | 요약만 |
| `S20` | 위키/문서 | *Dubslow's analysis of Test 10 problems* & LC0 Engine Options (`--minibatch-size`, `--backend-opts`) | 2018–2025 | https://github.com/LeelaChessZero/lc0/wiki/Dubslow%27s-analysis-of-Test-10-problems , https://lczero.org | 요약만 |
| `S21` | 논문 | *ELF OpenGo: An Analysis and Open Reimplementation of AlphaZero* (Tian et al., ICML 2019, arXiv:1902.04522) | 2019-02-12 | https://arxiv.org/abs/1902.04522 | 요약만 |
| `S22` | 논문 | *AlphaGomoku: An AlphaGo-based Gomoku Artificial Intelligence using Curriculum Learning* (Zhao et al., arXiv:1809.10595) | 2018-09-27 | https://arxiv.org/abs/1809.10595 | 요약만 |
| `S23` | 논문 | *The Primacy Bias in Deep Reinforcement Learning* (Nikishin et al., ICML 2022, arXiv:2205.07802) | 2022-05-16 | https://arxiv.org/abs/2205.07802 | 요약만 |
| `S24` | 논문 | *Sample-Efficient Reinforcement Learning by Breaking the Replay Ratio Barrier* (D'Oro et al., ICLR 2023 Notable-Top-5%) | 2023-02 | https://openreview.net/forum?id=WPv-Drg5ys | 요약만 |
| `S25` | 논문 | *Scaling Scaling Laws with Board Games* (Andy L. Jones, arXiv:2104.03113) | 2021-04-07 | https://arxiv.org/abs/2104.03113 | 요약만 |
| `S26` | 논문 | *Scaling Laws for a Multi-Agent Reinforcement Learning Model* (Neumann & Gros, ICLR 2023, arXiv:2210.00849) | 2022-10-03 | https://arxiv.org/abs/2210.00849 | 요약만 |
| `S27` | 논문 | *The Shape of Learning Curves: A Review* (Tom Viering & Marco Loog, IEEE TPAMI 2023, arXiv:2103.10948) | 2021-03-19 (개정 2022) | https://arxiv.org/abs/2103.10948 | 요약만 |
| `S28` | 논문 | *Learning Curves for Decision Making in Supervised Machine Learning: A Survey* (Felix Mohr & Jan N. van Rijn, arXiv:2201.12150) | 2022-01-28 | https://arxiv.org/abs/2201.12150 | 요약만 |
| `S29` | 논문 | *Predicting sample size required for classification performance* (Figueroa et al., *BMC Medical Informatics and Decision Making* 12:8) | 2012-02-15 | https://doi.org/10.1186/1472-6947-12-8 (PMC3293816) | 요약만 |
| `S30` | 지침 | *Adaptive Designs for Clinical Trials of Drugs and Biologics: Guidance for Industry* (U.S. FDA) | 2019-12 | https://www.fda.gov/regulatory-information/search-fda-guidance-documents/adaptive-design-clinical-trials-drugs-and-biologics-guidance-industry | 요약만 |
| `S31` | 논문/도서 | *A review of methods for futility stopping based on conditional power* (John M. Lachin, *Statistics in Medicine* 24(18):2747–2764, 2005) & *Group Sequential Methods with Applications to Clinical Trials* (Jennison & Turnbull, 2000) | 2005 / 2000 | https://doi.org/10.1002/sim.2151 (PMID 16155921) | 요약만 |
| `S32` | 공식 문서 | *PyTorch Documentation — Reproducibility* (`notes/randomness.html`) | 2024–2026 | https://pytorch.org/docs/stable/notes/randomness.html | 요약만 |
| `S33` | 공식 문서 | *NVIDIA cuBLAS Results Reproducibility* (`CUBLAS_WORKSPACE_CONFIG`) & *cuDNN Determinism* | 2024–2026 | https://docs.nvidia.com/cuda/cublas/ , https://docs.nvidia.com/deeplearning/cudnn/ | 요약만 |
| `S34` | 기술 보고 | *Defeating Nondeterminism in LLM Inference* (Horace He & Thinking Machines Lab) | 2025-09 | https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/ | 요약만 |

---

## 2. 질문 1: 세대당 판수(국면 수), 데이터 재사용, 소규모 value head 과적합

### 2.1 공개 엔진·논문 정량 비교표

| 엔진 / 논문 | 게임 | 세대(체크포인트)당 판수 또는 스텝 | 리플레이 창(buffer / window) 규모 | 표본 재사용률(reuse / RR) | value 과적합 관련 보고 | 출처 |
|---|---|---|---|---|---|---|
| **AlphaGo Zero** | 바둑 19×19 | **25,000판/반복**, 체크포인트당 **1,000스텝** (미니배치 2,048), 총 약 2,900만 판(40일) | 최근 **500,000판** (판당 평균 약 200수 ≈ 약 1억 국면) | 연속 샘플링(구체 배수 원전 환산 미기재) | 대형 50만 판 창 + L2 정규화로 완화 | `S1` |
| **AlphaZero** | 체스·쇼기·바둑 | 이산 세대/gating 없음(연속 업데이트), 총 **700,000스텝** (미니배치 4,096) | **미확인** (원 논문 미기재; 후속 구현은 50만 판 차용) | **미확인** (연속 생성/학습 비율 미기재) | 대량 병렬 자가대국으로 분산·과적합 흡수 | `S2`, `S21` |
| **ELF OpenGo** | 바둑 19×19 | 비동기 연속 생성, 총 약 **2,000만 판** / **500,000스텝**(배치 2,048, 2,000 GPU **약 16일**, 초인간 수준 도달 약 9일, 3절) | **500,000판** (50개 큐 × 10,000판) | 연속 비동기 샘플링 | **초기 value 과적합 → 백 승률 과대추정 → 흑 조기 기권 → 편향 버퍼 피드백 루프** 보고; 균형 버퍼로 완화 | `S21` |
| **KataGo** | 바둑 19×19 | 비동기 연속 루프(고정 세대 판수 없음; 수천만 판 누적) | **성장 이동 창**: 최소 **250,000행**에서 시작해 권장 멱법칙 지수 $0.65\text{–}0.675$(`shuffle.py` 코드 기본값은 $1.0$)로 최대 약 **2,200만 행**까지 확장 | 생성 표본당 학습 소비 **4–20배**(D4 대칭 증강 포함) | 좁은 창은 단일 직전 모델 편향에 과적합; 고정 큰 탐색($N=600$) ablation에서 창을 키우지 않으면 데이터 희소 과적합 발생(정량 수치 **미확인**) | `S9`, `S10`, `S19` |
| **KataGomo** | 오목·렌주 등 | 권장 **10,000판/세대** (`-max-games-total 10000`), **1,000,000표본/에폭** (`-samples-per-epoch 1000000`) | KataGo 이동 창 파이프라인 계승(세부 창 지수·`Gom2024` 실측 **미확인**) | 에폭당 100만 표본 기준(판당 40수 가정 시 약 40만 행 기준 ~2.5배; 세부 설정 **미확인**) | **"value loss(`vloss`)는 한 수가 아니라 한 판 전체가 하나의 상관 표본이라 가장 과적합되기 쉽다. `vloss_val - vloss_train < 0.05` 유지, 초과 시 판수 증가 또는 에폭당 표본 축소"** 명시 | `S16` |
| **Leela Chess Zero (LC0)** | 체스 | Test 10: 약 **40,000판/넷**; T40: 약 **200,000판** 블록; T80: **1,000→2,000→1,000→500스텝/넷**(약 **64,000판** 단위) | Test 10은 1,500만~6,700만 판 누적 풀; **T60 창 크기 및 T40/T79/T80 정확한 게임 창 상한 미확인** | **표본 재사용률(reuse ratio) 수치 미확인** (`S12`에 서술 없음; T80은 스텝/넷 축소로 신선도 우선) | **Test 10**(step 120K/net 10010 부근)에서 새 창 전환마다 train loss 급등·급락 및 test-train 괴리(value 과적합) 보고; LR 하향(`0.0002`)이 과적합 악화 | `S11`, `S12`, `S20` |
| **Rapfi** | 오목·렌주 | 순수 AlphaZero 자가대국 루프가 아닌 **증류(KataGomoku 등 교사 데이터) + $\alpha$-$\beta$** | 전체 증류 데이터셋 규모 **미확인** | 지도 증류(자가대국 리플레이 아님) | 경계 선형 패턴 $N=397,488$의 직접 임베딩은 희소 패턴 **과적합 위험** 보고 → $3\times 3$ 방향 매핑으로 정규화 | `S14`, `S15` |
| **AlphaGomoku** | 오목·렌주 | `MaciejKozarzewski/AlphaGomoku`(`S17`): **미확인** / 소규모 오픈소스·논문(`S22` 계열): `numEps = 100`판/반복 | `S17`: **미확인** / 소규모 오픈소스(`S22` 계열): **200,000국면** 큐 | 소규모 구현은 낮은 에폭 수 권장 | 초기 자가대국 편향·오목 비대칭성으로 과적합 → 커리큘럼 학습·이중 망·승리 가치 감쇠 도입(`S22`) | `S17`, `S22` |

### 2.2 엔진별 세부 근거

1. **KataGo (`S9`, `S10`, `S19`) — 성장 이동 창과 표본 재사용 상한**
   - `python/shuffle.py`(`S19`)의 코드 기본값은 `taper_window_exponent = 1.0`, `expand_window_per_row = 1.0`이다. 파일의 docstring은 KataGo 주요 런과 비슷한 합리적 인자(**권장값**)로 `min_rows = 250,000`, 멱법칙 지수 `taper_window_exponent = 0.65`–`0.675`, 확장 계수 `expand_window_per_row = 0.4`를 제시하며, 주 런에서는 이동 창이 `250,000`행에서 최대 약 `2,200만` 행까지 성장한다(`S9`, `S19`).
   - KataGo 문서(`S10`, `S19`)는 **창이 너무 좁으면 직전 단일 신경망의 편향·맹점에 과적합**하고, 반대로 **창이 너무 넓고 고정되면 낡은 약한 모델의 데이터에 용량을 낭비**한다고 설명한다.
   - 비동기 루프에서 학습이 소비하는 표본 수는 신규 생성 표본 수의 **4–20배**(8-대칭 증강 포함) 범위로 균형을 맞추며(`S19`), 학습 스크립트 **`python/train.py`**의 `-no-repeat-files` 플래그(`https://github.com/lightvector/KataGo/blob/master/python/train.py`, KataGo v1.13.0 릴리스 노트에서도 확인, `S19`; `shuffle.py` 옵션이 아님)로 동일 학습 파일이 의도치 않게 반복 처리되는 과수렴을 막는다.
   - `arXiv:1902.10565`(`S9`)의 playout cap ablation에서, 모든 수에 고정된 큰 탐색량($N=600$)을 쓰고 이동 창을 키우지 않으면 데이터 희소로 심각한 과적합이 발생한다는 점이 보고됐다(정확한 절 번호와 손실 수치 **미확인**).

2. **KataGomo (`S16`, `hzyhhzy/KataGomo`) — 오목/렌주에서의 소규모 value 과적합 경고**
   - `RL-SURVEY-1.md` §2.3에서 원문을 직접 확인한 `training.md`(`S16`)는 새 게임(오목·렌주 등) 학습 시 세대당 **자가대국 10,000판**(`-max-games-total 10000`)과 에폭당 **1,000,000표본**(`-samples-per-epoch 1000000`) 비율을 권장한다.
   - 핵심 진단은 **상관 구조**다: policy 타깃은 매 수마다 독립적인 MCTS 방문 분포 $\pi_t$를 제공하지만, 최종 승패 $z \in \{-1, 0, +1\}$을 쓰는 **value 타깃은 한 판의 모든 국면이 같은 결과 $z$를 공유하므로 사실상 "한 판 전체가 하나의 상관된 데이터 표본"**이다. 따라서 국면 수(예: 1,000판 × 40수 = 40,000행)가 커 보여도 value의 유효 독립 표본 수는 판수(1,000개) 수준에 불과하다.
   - 이에 대한 실무 기준선으로 **`vloss_val - vloss_train < 0.05`** 유지를 명시하고, 이 격차가 0.05를 넘으면 자가대국 판수를 늘리거나 세대당 학습 표본(스텝) 수를 줄이라고 권고한다(`S16`).

3. **Leela Chess Zero (`S11`, `S12`, `S20`) — Test 10 value 과적합과 T80 스텝/넷 축소**
   - Dubslow의 Test 10 분석(`S20`)은 초기 대형 런(약 40,000판/넷, step 120K / net 10010 부근부터)에서 **새 학습 창으로 넘어갈 때마다 training loss가 크게 치솟았다가 급락하고 test loss와 괴리되는 전형적 value head 암기(과적합)**를 기록했다. 특히 말기에 Elo를 더 짜내기 위해 학습률을 `0.0002`로 낮춘 조치가 train-test 괴리와 과적합을 오히려 심화시켰다(`S20`).
   - 이후 `T80`(512×15 Attention/Mish)에서는 약 `64,000판` 단위의 넷당 스텝을 `1,000 → 2,000 → 1,000 → 500`으로 줄여 과거 표본 과수렴보다 데이터 신선도를 우선시했다(`S12`). 한편 `T60`의 정확한 이동 창 크기(행/게임 수)와 `T60`–`T80`의 표본 재사용률(reuse ratio) 수치는 `lczero.org/dev/wiki/project-history/`(`S12`)에 서술이 없고 1차 출처를 확인하지 못해 **`미확인`**으로 둔다.

4. **ELF OpenGo (`S21`) — value 과적합의 동적 피드백 루프**
   - 2,000 GPU로 전체 **약 16일**(초인간 수준 도달 약 9일, 논문 3절) 동안 약 2,000만 판을 생성했고, AlphaZero 논문에 버퍼 크기가 명시되지 않아 AlphaGo Zero와 같은 **500,000판**(50큐×10,000판)을 채택했다(`S21`).
   - 특히 소수 편향 국면에 value가 과적합되면 **백 승률을 과대평가 → 흑이 조기 기권 → 짧은 백승 대국이 버퍼를 점령 → 과적합 심화**로 이어지는 파괴적 피드백 루프를 보고했고, 흑/백 승 대국 균형 샘플링으로 완화했다(`S21`).

5. **오목·렌주 기타 엔진 (`S14`, `S15`, `S17`, `S22`)**
   - **Rapfi (`S14`, `S15`)**: AlphaZero 자가대국 루프가 아니라 KataGomoku 등 강한 교사 데이터에서 패턴 기반 신경망(`MixNet`)을 증류해 $\alpha$-$\beta$ 탐색에 넣는다. 경계 포함 선형 패턴 수가 $N = 397,488$에 달해 단순 임베딩 테이블은 희소 패턴 과적합 위험이 크다고 명시하고, 제한된 $3\times 3$ 방향 매핑으로 정규화했다(`S14`).
   - **AlphaGomoku (`S17` vs `S22`)**: 강한 공개 C++/CUDA 엔진인 `MaciejKozarzewski/AlphaGomoku`(`S17`)의 정확한 세대당 판수·버퍼 설정은 원문 미확인이다. 반면 별도의 학술 구현(`arXiv:1809.10595`, `S22`) 및 소규모 오픈소스 구현들은 `100판/반복`, `200,000국면` 버퍼 같은 극소 규모를 쓰면서 초기 편향 과적합을 막기 위해 커리큘럼 학습·이중 망·가치 감쇠를 도입했다.

### 2.3 표본 효율·재사용률·스케일링 논문에서 얻는 일반 원리

1. **초기 편향(Primacy Bias, `S23`)과 재사용률 장벽(Replay Ratio Barrier, `S24`)**:
   - Nikishin 등(ICML 2022, `S23`)은 제한된 초기 데이터 위에서 경사 갱신 횟수(replay ratio, RR)를 무리하게 올리면 신경망이 초기 궤적에 과적합하며 이후 새 데이터를 학습할 **가소성(plasticity)을 영구적으로 잃는 Primacy Bias**를 보였다.
   - D'Oro 등(ICLR 2023, `S24`)은 표준 RL에서 RR을 `8, 16, 32` 이상으로 높일 때 발생하는 성능 붕괴("replay ratio barrier")가 과적합으로 인한 가소성 상실 때문임을 보이고, 주기적 파라미터 리셋(SR-SAC/SR-SPR)을 통해서만 높은 RR(예: 32)에서 표본 효율 이득을 얻었다. **파라미터 리셋이나 충분한 신규 데이터 없이 같은 소규모 자가대국을 여러 번 반복 학습(높은 RR)하는 것은 표본 효율을 높이지 못하고 value 과적합만 키운다.**
2. **MuZero Reanalyze (`S5`)**:
   - 과거 궤적을 그대로 반복 학습하는 대신 **최신 모델로 MCTS를 다시 돌려 타깃을 갱신**함으로써 데이터 재사용 시 낡은 타깃 과적합을 줄였다. 다만 본 저장소에서는 과거 `R2`/`R3`에서 S50 궤적 위 S400 재탐색 policy가 S50 아레나에서 반복 `WEAKER`였던 선례(`RL-SURVEY-1.md` §4.1)가 있어, 타깃·탐색 예산 일치가 전제되어야 한다.
3. **보드게임 AlphaZero 스케일링 법칙 (`S25`, `S26`)**:
   - Jones(`arXiv:2104.03113`, `S25`, Hex)는 학습 연산량과 테스트 시점 탐색량(MCTS 노드) 사이의 트레이드오프 프런티어를 정량화했다.
   - Neumann & Gros(ICLR 2023, `S26`, Connect Four·Pentago)는 AlphaZero 기력(Elo)이 모델 파라미터 수와 총 연산량에 대해 **멱법칙(power law)**으로 스케일링하며, **더 큰 신경망이 같은 데이터 수에서 더 높은 표본 효율**을 보인다고 보고했다. 반대로 모델 용량(예: 동결 trunk + 소형 value head)이 작게 고정되어 있으면 데이터만 늘려도 일정 지점 이후 멱법칙 기울기가 급격히 꺾여 천장에 닿을 수 있다.

---

## 3. 질문 2: 데이터 크기 곡선의 조기 중단(futility) 문턱 사전 설정 방법

### 3.1 학습 곡선(Learning Curve) 모델링과 데이터 수집 중단 문헌

1. **역멱법칙(Inverse Power Law)과 비전형 곡선 주의 (`S27`, `S29`)**:
   - Figueroa 등(`S29`, *BMC Med Inform Decis Mak* 2012)은 소량 표본에서 얻은 오차 곡선에 **역멱법칙** $L(n) = L_\infty + c \cdot n^{-\alpha}$를 비선형 가중 최소제곱으로 적합해 목표 성능에 필요한 표본 크기 $n$을 사전 추정하는 절차를 제안했다.
   - 반면 Viering & Loog(`S27`, IEEE TPAMI 2023, `arXiv:2103.10948`)은 수십 년간의 학습 곡선 문헌을 검토한 뒤, **멱법칙은 유용한 근사일 뿐 보편 법칙이 아니며** 정규화·데이터 분포·과매개변수화에 따라 **일시적 평탄화나 비단조(double descent)**가 나타날 수 있다고 경고한다. 특히 **단 3개 점**(예: 1,000 / 3,000 / 5,000)으로 3개 매개변수($L_\infty, c, \alpha$)를 자유 적합하면 **자유도가 0**이 되어 잡음에 극도로 민감하다.
2. **의사결정용 학습 곡선과 한계 비용-효용 중단 (`S28`)**:
   - Mohr & van Rijn(`S28`, `arXiv:2201.12150`)은 데이터 수집·하이퍼파라미터 탐색의 조기 중단 규칙을 분류하며, 단순 상대 비율이 아니라 **"추가 예산 $\Delta C$(GPU 시간)를 투입했을 때 기대되는 성능 개선 $\widehat{\Delta L}$이 사전에 정한 최소 가치 문턱(비용-효용 임계값)에 미달하는가"**로 중단 기준을 공식화할 것을 권고한다.

### 3.2 임상시험 군축차 무용성(Futility) 설계의 사전 고정 원리

임상시험 통계(`S30`, `S31`)는 "중간 결과를 보고 자의적으로 멈추거나 계속하지 않도록" 결과를 보기 전에 무용성(futility) 문턱을 고정하는 가장 성숙한 틀을 제공한다.
1. **사전 고정(Pre-specification, FDA 2019 `S30`)**:
   - 중간 분석 시점(정보 분율 $t$), 통계량 정의, 중단 경계는 데이터 개봉 전 프로토콜(이 저장소에서는 실험 계약)에 완전히 고정해야 한다.
   - 무용성 중단(효과가 없을 때 조기 종료)은 효능 조기 중단과 달리 **1종 오류(거짓 양성, $\alpha$)를 팽창시키지 않으며**(오히려 binding futility는 $\alpha$를 보수적으로 줄이고, non-binding futility는 $\alpha$를 그대로 유지), 대신 **2종 오류(거짓 음성, $\beta$ — 실제로는 효과가 있는데 일찍 멈추는 오류)**를 증가시킨다(`S30`, `S31`).
2. **조건부 검정력(Conditional Power, CP)과 관례적 문턱 (`S31`)**:
   - Lachin(2005, `S31`)과 Jennison & Turnbull(2000, `S31`)은 중간 시점까지의 관측 추세($\hat{\theta}$) 또는 원래 설계 대립가설($H_1$) 하에서 최종 목표를 달성할 확률인 **조건부 검정력(CP)** 또는 **beta-spending(2종 오류 지출 함수)**으로 무용성 경계를 정한다.
   - 실무 관례 문턱은 **$\text{CP} < 0.10\text{–}0.20$ (10–20%)**이다(`S31`):
     - `10%`(보수적): 거짓 무용성(성공할 실험을 너무 빨리 접는 실수)을 강하게 억제.
     - `20%`(공격적): 자원 절감 폭은 크지만, 중간 표본 분산이 큰 초기 시점에 현재 추세($\hat{\theta}$)만으로 적용하면 2종 오류가 커질 위험이 지적된다(`S31`).
   - **ML 데이터 곡선으로의 번역**: 오프라인 검증셋(예: 500판)에서 `3,000 → 5,000` 개선의 점추정치만 보고 자르면 표본 잡음 때문에 2종 오류가 커진다. 대신 **"대국 단위 paired bootstrap으로 구한 개선폭의 단측 상한(예: 90% 또는 95% 상한)조차 최소 실질 개선폭(MDE)보다 작을 때"** 멈추는 규칙이 임상시험의 낮은 조건부 검정력($\text{CP} < 10\%$) 원칙과 구조적으로 대응한다.

### 3.3 `V9-POST-LEARN-PLAN.md` §5.4의 `1/4` 비율 문턱에 대한 수학적 검토

`V9-POST-LEARN-PLAN.md` §5.4는 후보 예시로 *"3,000 → 5,000의 val 개선이 1,000 → 3,000 개선의 1/4 미만이면 10,000판 생성을 중단"*하는 규칙을 적었다. 잡음이 전혀 없는 이상적인 멱법칙 학습 곡선 $L(n) = L_\infty + c \cdot n^{-\alpha}$에서 이 비율이 얼마인지 직접 계산하면 다음과 같다(순수 수학적 항등식: $c, L_\infty$는 소거됨).

| 멱법칙 지수 $\alpha$ | 곡선 성격 | $\dfrac{\Delta(3\text{k}\to 5\text{k})}{\Delta(1\text{k}\to 3\text{k})} = \dfrac{3^{-\alpha}-5^{-\alpha}}{1-3^{-\alpha}}$ | $\dfrac{\Delta(5\text{k}\to 10\text{k})}{\Delta(1\text{k}\to 3\text{k})}$ | $\dfrac{\Delta(5\text{k}\to 10\text{k})}{\Delta(3\text{k}\to 5\text{k})}$ | `1/4 (0.25)` 규칙 적용 시 |
|---:|---|---:|---:|---:|---|
| $\alpha \to 0^+$ | 로그 감쇠 ($-\ln n$) | **0.4650** ($\ln(5/3)/\ln 3$) | 0.6309 | **1.3569** | 계속 |
| $0.25$ | 완만한 멱법칙 | **0.3793** | 0.4430 | **1.1680** | 계속 |
| $0.50$ | 고전 통계 $O(n^{-1/2})$ | **0.3079** | 0.3099 | **1.0065** | 계속 (여유 0.058뿐) |
| $0.75$ | 빠른 멱법칙 | **0.2487** | 0.2160 | **0.8684** | **중단 오발동** |
| $1.00$ | 고전 모수 MSE $O(n^{-1})$ | **0.2000** (= 1/5) | 0.1500 | **0.7500** | **중단 오발동** |

이 표가 드러내는 세 가지 설계 함정:
1. **로그-구간 비대칭성**: `1,000 → 3,000`은 **3배**($\ln 3 = 1.099$) 늘지만 `3,000 → 5,000`은 **1.67배**($\ln(5/3) = 0.511$)에 불과하다. 반면 중단 대상인 `5,000 → 10,000`은 **2배**($\ln 2 = 0.693$)로 직전 구간보다 로그 폭이 **1.36배 더 넓다**. 이 때문에 고전적 MSE 분산 감쇠($\alpha=1.0$)에서는 곡선에 아무 꺾임이 없어도 비율이 정확히 `0.20 < 0.25`가 되어 자동 중단된다.
2. **분모(`1,000 → 3,000`)의 과적합 탈출 왜곡**: 1,000판 조건이 소규모 과적합으로 val loss가 비정상적으로 높았다가 3,000판에서 과적합이 해소되며 크게 떨어지면, 분모 $\Delta(1\text{k}\to 3\text{k})$가 인위적으로 커진다. 그 결과 `3,000 → 5,000`이 실제로는 건강한 개선을 보여도 비율이 `1/4` 아래로 떨어져 **거짓 무용성(false futility)**이 발생한다.
3. **표본 잡음 미반영**: 500판 검증셋에서 두 모델의 val WMSE 차이에는 대국 단위 표준오차($\text{SE}$)가 존재한다. 점추정치 비율은 분모가 작을 때 분산이 폭주하며, 단일 시드 변동에도 쉽게 경계를 넘나든다.

### 3.4 결과를 보기 전에 조기 중단 문턱을 정하는 실무 프레임워크

위 문헌(`S27`–`S31`)과 수학 분석을 종합하면, 데이터 크기 곡선의 사전 고정 무용성 규칙은 다음 **4단계**로 설계하는 것이 표준적이다.
1. **최소 실질 개선폭(MDE, $\delta_{\min}$) 먼저 고정**: "추가 5,000판 생성(약 26 GPU 시간)을 정당화할 최소 오프라인 개선폭"을 과거 기록(예: 본 저장소 `R3-S400-WINDOW-1-draft.md` §2의 아레나 진입 gate인 pooled val WMSE **1% 개선**, 또는 `R3-S400-ACTOR-1/c1/train.json`의 parent 대비 개선 `−1.84%` / `0.0059`)을 근거로 절대량 또는 상대 비율(%)로 사전 고정한다.
2. **구간을 등비로 맞추거나 로그-기울기로 정규화**:
   - 방법 A(권장): 중간 측정점을 등비에 가깝게 배치(예: `1,250 / 2,500 / 5,000 / 10,000`판 — 매 구간 정확히 **2배**, $\Delta \ln n = \ln 2$ 동일). 이 경우 멱법칙 하의 연속 구간 비는 $2^{-\alpha}$로 단순해진다($\alpha=0.5 \Rightarrow 0.707$, $\alpha=1.0 \Rightarrow 0.500$).
   - 방법 B(기존 `1k/3k/5k/10k` 유지 시): 원시 개선폭 $\Delta$ 대신 **배수당(로그 폭당) 개선 기울기** $g_{a\to b} = \frac{L(a)-L(b)}{\ln(b/a)}$를 비교하거나, `3k→5k` 관측치로부터 `5k→10k`의 보수적 외삽 개선폭 $\widehat{\Delta}_{5\text{k}\to 10\text{k}} \approx \kappa \cdot \Delta_{3\text{k}\to 5\text{k}}$($\alpha \in [0.5, 1.0]$에서 $\kappa \in [0.75, 1.01]$)를 직접 $\delta_{\min}$과 비교한다.
3. **대국 단위 paired bootstrap 상한으로 무용성 판정(조건부 검정력 대응)**:
   - 검증셋 500판의 각 대국 $i$에 대해 paired 차이 $d_i = \text{loss}_i(M_{3\text{k}}) - \text{loss}_i(M_{5\text{k}})$를 계산하고, 대국 단위 재표집으로 단측 상한 $U_{1-\gamma}$(예: $\gamma = 0.10$, 90% 단측 상한 — 임상시험 $\text{CP} \approx 10\%$ 대응)를 구한다.
   - **중단 조건(AND 또는 보수적 OR 명시)**: 예를 들어 *"5,000판이 3,000판보다 개선된 폭의 90% 단측 상한 $U_{0.90}(\Delta_{3\text{k}\to 5\text{k}}) < \delta_{\min}$"*이면(즉, 표본 잡음을 낙관적으로 잡아도 추가 5,000판이 최소 실질 이득을 낼 가망이 낮으면) 10,000판 생성을 중단한다.
4. **과적합 보조 안전장치(Guardrail)**:
   - 5,000판에서도 `vloss_val - vloss_train` 격차가 여전히 크다면(예: KataGomo 기준 `≥ 0.05` `S16`, 또는 3,000→5,000 사이에 갭이 뚜렷이 줄어드는 중이라면) 곡선이 천장에 닿은 것이 아니라 **아직 과적합 해소 구간**일 수 있으므로, 계약에 이를 별도 기록하거나 중단 예외 조건을 사전에 명시한다.

---

## 4. 질문 3: GPU 배치 추론의 비트 단위 일치(bit-identical) 여부와 공개 엔진의 대응

### 4.1 핵심 답: `batch size = 1` 대 `batch size = N`은 비트 단위 동일을 보장하지 않는다

PyTorch·CUDA·cuDNN 환경에서 **실행 간 결정론(run-to-run determinism)**과 **배치 불변성(batch invariance)**은 전혀 다른 속성이다(`S32`, `S33`, `S34`).

| 속성 | 정의 | `torch.use_deterministic_algorithms(True)` + `cudnn.deterministic=True` + `CUBLAS_WORKSPACE_CONFIG=:4096:8`로 보장되는가? |
|---|---|---|
| **실행 간 결정론 (Run-to-Run Determinism)** | **동일한 입력, 동일한 배치 크기**, 동일한 GPU·드라이버·라이브러리에서 반복 실행 시 비트 단위 동일 출력 | **예** (지원 연산 범위 내, `cudnn.benchmark=False` 포함, `S32`/`S33`) |
| **배치 불변성 (Batch Invariance)** | 동일한 단일 입력 $x$를 **배치 크기 1**로 평가한 출력과 **배치 크기 $N$**의 일부로 묶어 평가한 출력이 비트 단위 동일 | **아니오** (`S32`, `S33`, `S34`) |

### 4.2 배치 크기에 따라 출력 비트가 달라지는 기술적 원인

1. **부동소수점 덧셈의 비결합성 (`S33`, `S34`)**:
   - IEEE 754 부동소수점 연산은 $(a + b) + c \neq a + (b + c)$이다. 병렬 리덕션(합산) 순서가 한 번만 달라져도 최하위 비트(ULP)가 바뀌며, 잔차 블록(Conv → BN → ReLU) 여러 층을 거치면서 오차가 증폭된다.
2. **cuBLAS / cuDNN의 형상(shape) 의존 커널 선택과 Split-K (`S32`, `S33`, `S34`)**:
   - NVIDIA cuBLAS와 cuDNN은 모든 행렬·합성곱 크기 $(B, C, H, W)$에 단일 커널을 쓰지 않고, 입력 차원에 따라 내부 휴리스틱으로 서로 다른 타일링·알고리즘(예: Winograd, implicit GEMM, direct conv)을 선택한다(`S32`, `S33`).
   - 특히 **배치 크기가 작을 때**(예: `B = 1` 또는 소형 배치)는 GPU의 스트리밍 멀티프로세서(SM)를 채울 병렬성이 부족하므로, cuBLAS는 내적 차원 $K$를 여러 스레드 블록으로 쪼개 부분합을 낸 뒤 합치는 **Split-K** 전략을 자주 선택한다(`S34`). 반면 배치가 커지면($B = N$) 배치 차원만으로 SM이 포화되어 **비-Split-K** 또는 다른 타일 크기의 커널로 전환된다. 이 전환 자체가 누적 트리를 바꾸므로 `B = 1`과 `B = N`의 비트가 달라진다(`S33`, `S34`).
   - PyTorch 공식 문서(`S32`)는 `torch.backends.cudnn.benchmark = False`와 `torch.backends.cudnn.deterministic = True`가 **동일한 크기 매개변수(same set of size parameters)**에서 같은 결정론적 알고리즘을 고르게 해 준다고 명시할 뿐, 배치 크기가 바뀔 때 동일 커널을 보장하지 않는다.
   - NVIDIA cuBLAS 문서(`S33`)의 `CUBLAS_WORKSPACE_CONFIG=:4096:8`(약 24 MiB) 또는 `:16:8` 역시 멀티스트림 환경에서 임시 워크스페이스 부족으로 다른 커널로 폴백하는 비결정성을 막아 **동일 호출의 반복 재현성**을 확보하는 옵션이며, 서로 다른 배치 크기 간 비트 일치를 보장하지 않는다.
3. **배치 불변 커널을 직접 만들 때의 대가 (`S34`)**:
   - Thinking Machines Lab(Horace He 등, 2025-09, `S34`)은 LLM 추론에서 `temperature = 0`인데도 출력이 흔들리는 주원인이 동시성 자체보다 **동적 배칭으로 인한 배치 크기 변동(배치 비불변성)**임을 보였다.
   - 이를 해결하기 위해 Split-K 등 형상 의존 최적화를 끄고 고정 리덕션 청크·단일 커널 구성을 강제하는 **배치 불변 커널**(RMSNorm, MatMul, Attention; vLLM `VLLM_BATCH_INVARIANT=1` 등)을 구현한 벤치마크 표(Qwen-3-8B, 1,000 시퀀스, 출력 90–110토큰, 단일 GPU 서버)는 기본 vLLM **`26초`**, 최적화 전 결정론 버전 **`55초`**, attention 커널 개선 후 **`42초`**를 보고했다(`S34`). 즉, attention 개선 후에도 실행 시간이 **약 1.6배(약 +62%)**로 늘어난다(원문에 "60%"라는 직접 표기는 없으며, 위 표의 `42초 / 26초`에서 계산한 값이다. 또한 이는 LLM 트랜스포머 서빙 기준이며 소형 64ch 4-block CNN에서의 오버헤드는 **미확인**이다).
   - *참고*: 추론(`model.eval()`) 시 Batch Normalization은 미니배치 통계가 아니라 고정된 running mean/variance를 쓰므로 BN 통계 자체가 배치에 의존하는 것은 아니다. 실제 차이는 전적으로 **Conv/GEMM/리덕션 커널의 형상 의존 실행 경로와 부동소수점 누적 순서**에서 발생한다.

### 4.3 배치를 사용하는 공개 보드게임 엔진들의 대응 방식

| 엔진 | GPU 배치 메커니즘 | 배치 크기 차이·부동소수 비결정성 처리 방식 | 출처 |
|---|---|---|---|
| **KataGo** | `cpp/neuralnet/nneval.cpp`가 다수 탐색 스레드(`numSearchThreads`)의 요청을 큐에 모아 `nnMaxBatchSize`(권장: `GPUs × nnMaxBatchSize ≥ 탐색 스레드 수`) 또는 시간 제한까지 묶어 CUDA / TensorRT / OpenCL / Eigen 백엔드에 전달 | **일반 대국·자가대국에서는 비트 단위 일치를 추구하지 않고 미세 부동소수 차이를 수용**한다. 애초에 기본 설정(`nnRandomize = true`)이 8-대칭을 무작위화하며, MCTS 다수 방문 평균과 자가대국 탐색 온도가 미세 변동을 흡수한다. TensorRT 백엔드는 프로파일 범위 내 동적/패딩 배치를 쓰고, 엄격한 재현·디버깅이 필요할 때만 단일 탐색 스레드(`numSearchThreads = 1`)·고정 시드(`nnRandSeed`)·고정 배치 환경으로 제한한다. | `S19` |
| **Leela Chess Zero (LC0)** | 탐색 스레드가 leaf 요청을 모아 `--minibatch-size`(기본 256 수준) 또는 큐 타임아웃에 도달하면 `cuda` / `cudnn` / `cudnn-fp16` / `tensorrt` / `onnx` 백엔드로 일괄 평가 | **일반 대국에서는 동적 배칭에 따른 미세 수치 차이를 수용**하고 MCTS 트리 평균화로 흡수한다. 회귀 테스트나 배치 구성 비결정성을 제거해야 하는 디버깅 상황에서는 **`--minibatch-size=1`**로 강등해 배치 의존 변동을 제거하는 대신 처리량(NPS) 손실을 감수한다. | `S20` |

### 4.4 GPU 배치 전략별 정확 일치성·성능 스펙트럼

| 전략 | 현 기준(`RootPolicy` CPU `B=1`, `ValueLeaf` GPU D4 `B=8`)과 비트 동일? | 자기 자신(동일 설정)의 반복 실행 간 결정론? | 처리량 이득 | 구현 복잡도 |
|---|---|---|---|---|
| **1. 동적 다중 대국 배칭** (`B`가 실시간 변동, KataGo/LC0 방식) | **불가** (GPU 커널 전환 + 누적 순서 변동; `RootPolicy`를 GPU로 옮기면 CPU→GPU 이동만으로도 불일치) | **불가** (스레드 도착 타이밍에 따라 `B` 변동) | 높음 (신경망 병목일 때) | 중간 |
| **2. 고정 크기 패딩 배칭** (항상 고정 `B = B_fixed`로 패딩, 결정론 플래그 ON) | **현 기준(`B=8`/`CPU B=1`)과는 불가** (커널이 `B_fixed`용으로 다르고, 정책 GPU 이동 시 장치 차이 추가) | **가능** (`B_fixed`가 불변이고 입력 순서가 결정적일 때, 실측 검증 필요) | 중~높음 (패딩 낭비 적을 때) | 중간 |
| **3. 배치 불변 커널** (Split-K·동적 휴리스틱 차단, 고정 리덕션 커널) | **이론상 가능** (단, 기존 cuDNN 커널과 동일 비트여야 하므로 사실상 신규 기준선 필요) | **가능** | 낮음~중간 (`S34` 표: 기본 26초 → 최적화 전 55초 / attention 개선 후 42초, 계산 약 1.6배; CNN **미확인**) | 매우 높음 |
| **4. 현행 단일 대국 평가 유지** (`RootPolicy` CPU `B=1`, `ValueLeaf` GPU D4 `B=8`) | **완전 일치 (정의상 기준선)** | **가능** (현 `REPRO_PASS`) | 기준 (1.0배) | 없음 |

---

## 5. 미확인 항목 요약

이 조사에서 1차 원문·실측을 직접 확인하지 못했거나 출처 자체에 수치가 없는 항목은 총 **10건**이다.

1. **`MaciejKozarzewski/AlphaGomoku` (`S17`)의 실제 자가대국 세대당 판수·버퍼 크기·에폭·value 과적합 정량 수치**: 저장소 내부 설정 파일 원문 미열람(`미확인`; `S22` 소규모 논문·구현 수치와 분리 표기).
2. **AlphaZero 원전 (`S2`, `arXiv:1712.01815`)의 리플레이 버퍼 크기 및 이산 세대당 판수**: 원 논문에 버퍼 크기가 미기재되어 있고(`S21`에서 재확인), gating 없는 연속 루프라 이산 세대 판수 미정의(`미확인`).
3. **KataGo (`S9`, `arXiv:1902.10565`) 고정 $N=600$ ablation의 정확한 손실/Elo 수치 및 논문 절·표 번호**: 창 미확장 시 과적합 발생 사실은 확인했으나 원문 PDF 본문 표 미열람(`미확인`).
4. **KataGomo (`S16`) `training.md`의 세부 창 성장 지수 및 `Gom2024` 런의 총 누적 판수·실측 `vloss` 곡선**: `RL-SURVEY-1`에서 원문 확인된 권고치(`10,000판`, `1,000,000표본/에폭`, `vloss_val - vloss_train < 0.05`) 외 세부 수치(`미확인`).
5. **Leela Chess Zero (`S12`, `S20`)의 `T40`/`T79`/`T80` 정확한 슬라이딩 창 게임 수 상한 및 Dubslow Test 10 분석의 절대 손실 수치**: 위키 요약 수준 수치만 확인, 원 그래프·연대기 전체 표 미열람(`미확인`).
6. **Rapfi (`S14`, `arXiv:2503.13178`)의 전체 증류 데이터셋 총 판수·국면 수**: 경계 패턴 $N=397,488$ 과적합 분석은 확인했으나 논문 본문 데이터셋 규모 표 미열람(`미확인`).
7. **본 저장소 S400 tree 시간(95.4%) 내부의 신경망 추론 대 솔버·안전 검사 대 Python 오버헤드 비율**: `T-001` cProfile 측정 전이므로 실측치 부재(`미확인`).
8. **본 저장소 환경(RTX 5070 + PyTorch)에서 `ValueLeaf`(GPU D4 `B=8→8K`) 배치 확장 및 `RootPolicy`(현 CPU `B=1`)의 CPU→GPU 이동·배치 확장(`B=1→K`) 시 실제 최대 부동소수 오차와 S400 착수 불일치율**: 이 작업은 코드·GPU 실행 금지 범위이므로 미실측(`미확인`).
9. **배치 불변 커널(`S34`)을 본 저장소 규모(64ch 4-block CNN)에 적용할 때의 실제 성능 오버헤드**: `S34` 표의 기본 26초 → 최적화 전 55초 / attention 개선 후 42초(계산 약 1.6배)는 LLM 트랜스포머 서빙 기준이며, 소형 CNN 실측치는 부재(`미확인`).
10. **Leela Chess Zero (`S12`, `S20`)의 `T60` 이동 창 크기(행/게임 수) 및 `T60`–`T80` 표본 재사용률(reuse ratio)**: `lczero.org/dev/wiki/project-history/`(`S12`)에 해당 서술이 없고 1차 출처 미확인(`미확인`).

---

## 6. 이 저장소에 주는 시사점

> 이 절은 앞선 외부 조사 결과(`S1`–`S34`)를 **`docs/h7r/v9/V9-POST-LEARN-PLAN.md` 5절·6절**, 본 저장소의 커밋된 기록(`R3-S400-ACTOR-1/c1/selfplay.json`, `train.json`, `configs/h7c/c1_value.json`, `src/hybrid/h6_value_leaf.py`, `src/hybrid/h6_gate.py`, `src/hybrid/h4_policy.py`), 그리고 **`AGENTS.md`의 제약(동결 엔진, 정확 런타임 `same-move` 게이트, 단일 데스크톱 GPU)**에 연결해 해석한 것이다. 최종 계약 수치는 사용자 승인과 v9 동결 뒤 별도 계약에서 확정한다.

### 6.1 `V9-POST-LEARN-PLAN.md` §5 (`LEARN-SCALE-1` 판수 곡선 실험)에 대한 시사점

1. **1,000판은 문헌 기준으로 value 과적합 위험 구간이나, 기존 기록만으로는 과적합 여부를 판단할 수 없다**
   - `R3-S400-ACTOR-1/c1/selfplay.json`에서 1,000판은 `41,505`수(평균 `44.51`수, 흑 594 / 백 363 / 무 43)를 낳았지만, `KataGomo`(`S16`)의 지적대로 승패 $z$ 기준 **독립 상관 단위는 1,000판**(val split 5%는 약 50판, `1,669`국면)에 불과하다. 이는 `KataGomo` 권고치(`10,000판`)의 1/10, `AlphaGo Zero`(`25,000판/체크포인트`)의 1/25, `LC0`(`40,000–64,000판/넷`)의 1/40–1/64 수준이다.
   - 다만 기존 `R3-S400-ACTOR-1/c1/train.json`(`configs/h7c/c1_value.json`: `epochs = 3.0`, `batch_size = 1024`, `augment_d4 = true`, cycle:replay 50:50, 총 `219`스텝)을 보면, `step 110`(`objective 0.44501`, `cycle_wmse 0.31432`, `replay_wmse 0.57571`) 이후 `step 219`까지 `objective`는 `0.44522`로 거의 변동이 없고, `step 197`의 `cycle_wmse`(`0.31384`)는 `step 110`보다 오히려 낮으며, `replay_wmse` 변화도 약 `0.1%` 잡음 수준에 그친다. 즉, 이 val 추이만으로는 value 과적합이 발생했다고 볼 수 없으며, **`train_wmse`가 기록되지 않아 기존 기록으로는 과적합 여부를 판단할 수 없다**.
   - 따라서 `V9-POST-LEARN-PLAN.md` §5.2의 **"1,000 / 3,000 / 5,000 / 10,000판 비교 + 별도 500판 고정 검증셋 + train/val loss 차이 기록"** 설계는 이 공백을 메우는 필수 장치다. `LEARN-SCALE-1`에서 `train_wmse`와 `vloss_val - vloss_train` 갭(`KataGomo` `S16`의 `0.05` 기준 참고)을 함께 남길 것을 권고한다.

2. **학습량 규칙(§7의 2번): `epoch 고정`이 `step 고정`보다 문헌적으로 안전하다**
   - KataGo(`S19`, 표본 소비 4–20배 범위 관리), KataGomo(`S16`, 과적합 시 에폭당 표본 축소 권고), Primacy Bias / Replay Ratio Barrier(`S23`, `S24`)가 공통으로 보여주는 핵심은 **표본당 재사용률(replay ratio)**이 과적합의 직접 레버라는 점이다.
   - 현 설정(`epochs = 3.0`, D4 증강)은 각 자가대국 행이 학습당 3회 노출되는 낮은 재사용률이다. **epoch 고정**을 쓰면 1,000판과 10,000판 모두 표본당 재사용률이 `3회`로 일정하게 통제된다. 반대로 **step 고정**(예: 10,000판 3 epoch 분량의 스텝을 1,000판에 그대로 적용)을 쓰면 1,000판의 재사용률이 **30회**로 폭증해, 데이터 양 효과가 아니라 "소규모 과다 반복(high RR) 과적합"을 측정하게 된다.

3. **§5.4 조기 중단(futility) 규칙은 단순 `1/4` 비율 대신 보정된 사전 고정 규칙으로 바꿔야 한다**
   - 3.3절 계산대로 `1,000 / 3,000 / 5,000 / 10,000` 구간에서 단순 비율 $\Delta(3\text{k}\to 5\text{k}) / \Delta(1\text{k}\to 3\text{k}) < 0.25$를 쓰면, **정상적인 $O(n^{-1})$ 멱법칙 곡선($0.200$)과 $\alpha=0.75$ 곡선($0.249$)조차 자동 중단**되고, 1,000판 과적합이 클수록 분모가 커져 거짓 무용성 위험이 커진다.
   - `LEARN-SCALE-1` 계약 초안 작성 시 다음 두 가지 중 하나를 결과 전 사전 고정하는 방안을 권장한다:
     - **안 A (등비 구간 전환 — 가장 깔끔)**: 조건을 **`1,250 / 2,500 / 5,000 / 10,000`판**(매 단계 정확히 2배, 접두 설계 R2 유지, 5,000판 중간 점검 시점 동일)으로 두고, `2,500 → 5,000`의 대국 단위 paired bootstrap **90% 단측 상한**이 사전 고정한 최소 실질 개선폭 $\delta_{\min}$(예: 500판 고정 검증셋 WMSE 기준 상대 `0.5%` 또는 `1.0%` — `R3-S400-WINDOW-1-draft.md` §2의 1% 아레나 gate와 정합) 미만일 때만 10,000판 생성을 중단한다.
     - **안 B (`1,000 / 3,000 / 5,000 / 10,000` 유지 시)**: 비율 문턱을 쓰더라도 `1/4`이 아니라 로그-폭 비대칭과 멱법칙을 반영한 **로그-기울기 비율** $g_{3\text{k}\to 5\text{k}} / g_{1\text{k}\to 3\text{k}}$ 또는 **절대 MDE + 대국 단위 paired bootstrap 90% 상한** 조건($U_{0.90}(\Delta_{3\text{k}\to 5\text{k}}) < \delta_{\min}$)을 주 중단 규칙으로 삼고, 5,000판 시점의 `vloss_val - vloss_train`이 여전히 크면 과적합 해소 구간으로 해석하도록 보조 지표를 둔다.
   - 주의: `LEARN-SCALE-1`의 최종 주 판정은 오프라인 곡선이 아니라 **1,200쌍 S400 아레나**(10,000판 또는 조기 중단 시 5,000판 대 champion, `V9-POST-LEARN-PLAN.md` §5.3)이므로, 오프라인 무용성 규칙은 아레나 1종 오류($\alpha = 0.025$)를 팽창시키지 않으면서 불필요한 26 GPU 시간 지출만 줄이는 역할을 한다(`S30`).

4. **표현력 상한(모델 용량) 주의**
   - `Neumann & Gros`(`S26`)는 작은 모델일수록 표본 효율이 낮고 더 일찍 천장에 도달함을 보였다. 본 저장소의 현 후보 구조는 `64ch 4-block`, `H3 trunk 동결`, `value head 1채널 → 64 → 1 (약 1.46만 매개변수)`(`V9-POST-LEARN-PLAN.md` §2·§3, `docs/h7-rl-plan.md` §1.3)이므로, 만약 `LEARN-SCALE-1`에서 5,000→10,000판의 `vloss_val - vloss_train`은 작아졌는데도 val loss와 아레나가 함께 평평하다면, 그것은 "자가대국 데이터 자체의 한계"가 아니라 **동결 trunk + 협소 value head의 용량 병목** 신호로 해석해 후속 계약(v9용 신규 factory 단계의 head 확대, `V9-POST-LEARN-PLAN.md` §1 표 4번)으로 연결해야 한다.

### 6.2 `V9-POST-LEARN-PLAN.md` §6 (`자가대국 시간 단축안`, 특히 D4)과 `AGENTS.md` 제약 연결

1. **현 코드의 실제 실행 장치와 추론 배치 크기 확인 (`src/hybrid/h6_value_leaf.py`, `h6_gate.py`, `h4_policy.py`, `src/analysis/tb_v3_net_v2.py`, `scripts/h7c_arena.py`, `scripts/h7c_budget.py`)**
   - **`ValueLeaf` (GPU, `B = 8`)**: 매 uncached leaf마다 `d4_average`(`src/hybrid/h6_gate.py` L237–L245)를 거쳐 1개 국면의 8-대칭을 **`batch size = 8`**로 묶어 GPU(`device='cuda'`, `scripts/h7c_arena.py` L128, `scripts/h7c_budget.py` L88, `src/analysis/tb_v3_net_v2.py` L111)에서 1회 추론한 뒤 평균낸다.
   - **`RootPolicy` (CPU, `B = 1`)**: `RootPolicy`(`src/hybrid/h4_policy.py` L40)의 기본값은 **`device='cpu'`**이며, `scripts/h7c_arena.py` L126(`scripts/h7c_budget.py` L88이 호출)과 `src/analysis/tb_v3_net_v2.py` L111 모두 `device`를 넘기지 않아 **현재 CPU에서 `batch size = 1`**로 실행된다.
   - `puct_value_v1.py`는 단일 대국 안에서 시뮬레이션을 순차 실행(`for _ in range(simulations): ... backup(...)`)하므로 대국 내부 가상 손실(virtual loss) 배칭이 없다. 따라서 `V9-POST-LEARN-PLAN.md` §6.3의 **D4(여러 대국을 GPU 추론 서버로 묶기)**는 단순히 배치 크기만 바꾸는 것이 아니라, `ValueLeaf`의 **GPU 배치 확장(`B = 8 → B = 8K`)**과 (정책까지 서버에 올릴 경우) `RootPolicy`의 **CPU → GPU 장치 이동 + 배치 확장(`B = 1 → B = K`)**이라는 두 가지 이질적 변경을 포함한다.

2. **`AGENTS.md`의 동결 엔진 및 `same-move` 게이트 제약과의 정면 충돌 지점**
   - `AGENTS.md` §1에 따라 `TB-V3 Resolve`(63파일 매니페스트)와 `fast5`(`src/analysis/tb_v3_fast5.py`, `rt30/vcfcore/`)는 **영구 동결**이며, `fast5`가 정확 런타임(exact runtime)으로 인정된 근거는 G0(차분 검사)와 **G1(200판/3,201수 전수 착수·결정 일치)**이다.
   - D4에는 **`same-move` 게이트를 깰 수 있는 두 가지 별도의 위험**이 있다:
     1. **장치 이동 위험 (`RootPolicy` CPU → GPU)**: 정책 평가를 CPU에서 GPU로 옮기는 것 자체가 **배치 크기(`B = 1`)와 무관하게** CPU 대 GPU 연산 구현·반올림 경로 차이로 비트 일치를 깨는 별도의 `same-move` 위험이다.
     2. **배치 크기 확장 위험 (`ValueLeaf` GPU `B = 8 → B = 8K`, 정책 GPU 전환 시 `B = 1 → B = K`)**: 4절 조사 결과(`S32`–`S34`), 같은 GPU 안에서도 배치 크기가 달라지면(특히 동적 $K$) cuDNN/cuBLAS 커널 선택과 부동소수점 누적 순서가 달라져 출력의 비트 단위 일치가 보장되지 않는다.
   - 본 저장소의 PUCT 트리는 결정론적이며(`h7-rl-plan.md` §1.1), S400 탐색에서 자식 노드의 $Q + U$가 극도로 근접한 국면이 하나라도 나오면 `1e-7` 수준의 부동소수점 차이가 방문 선택과 최종 착수를 바꿀 수 있다. 실제로 **동적 배칭 D4가 G1 `same-move` 전수 일치 게이트를 통과할 보장은 없다**(실측 불일치율은 현재 `미확인`).
   - 따라서 D4를 검토할 때는 계약 전에 **정확 런타임 vs 별도 비동일 런타임** 경계를 분명히 나눠야 한다:
     - **경로 1 (엄격한 정확 런타임 — `same-move` 게이트 유지)**: `fast5`처럼 기존 v9 동결 엔진과 100% 같은 수를 두는 런타임을 원한다면, `RootPolicy`는 CPU `B = 1`에 그대로 두고 동적 배칭을 피해야 한다. `ValueLeaf`만 고정 배치 크기(`B = 8K_fixed` 패딩)로 묶더라도 기존 `B = 8` 기준선과는 커널이 달라질 수 있으므로, **G0(동일 입력에 대한 `B=8` 대 `B=8K` 최대 오차 및 비트 일치 검사)**가 첫 관문이다. 여기서 오차가 0이 아니고 G1에서 단 1수라도 갈라지면, `AGENTS.md`의 정확 런타임 조건을 만족하지 못한다.
     - **경로 2 (자가대국 전용 또는 새 엔진/런타임 버전의 통계적 동등성 경로)**: KataGo(`S19`)·LC0(`S20`)처럼 GPU 배칭(및 정책 GPU 이전)에 따른 미세 부동소수 차이를 수용하고, **`same-move` 게이트 대신 통계적 동등성(비열등) 게이트**로 별도 런타임/생성기 계약을 여는 방법이다. 단, 이는 `canonical`이나 동결된 `TB-V3`/`fast5`·v9 검증 엔진의 의미를 바꾸지 않도록 **별도 런타임 ID와 별도 계약(사용자 승인)**으로 엄격히 분리해야 한다. (또한 자가대국 재현성 규칙—동일 seed에서 동일 대국—을 지키려면 동적 타임아웃 배칭이 아니라 **결정적 스케줄 + 고정 배치 크기**가 필요하다.)

3. **단일 데스크톱 GPU(RTX 5070) + CPU 6 P-core(i5-12600K) 제약 하의 실행 우선순위**
   - `V9-POST-LEARN-PLAN.md` §6.2 실측(`2026-12-07`, `V9-D-ARENA-1` §14.2)에서 worker 6 → 10 증설은 P코어 6개 및 다중 CUDA context 경합으로 처리량 **약 1.0배**에 막혔다.
   - 반면 S400 tree 시간(95.4%) 안에서 **신경망 추론(`ValueLeaf` GPU + `RootPolicy` CPU)의 실제 비중**은 아직 `미확인`이다(`T-001` cProfile 대기). Amdahl의 법칙상:
     - 만약 cProfile에서 신경망 비중이 **50% 미만**이고 Python 트리 탐색·노드 확장·안전 검사(`exact_leaf`/솔버 호출)가 지배적이라면, GPU 추론 서버(D4)를 복잡하게 구축하고 `same-move`/통계 게이트를 치러도 전체 단축 상한이 작다. 이 경우 **CPU 측 핫스팟 최적화나 솔버 C 이식(D5)** 쪽이 `same-move` 게이트를 만족할 가능성이 훨씬 높다(`fast5` 선례).
     - 반대로 `ValueLeaf` GPU 추론 비중이 **60% 이상**이고 6개 프로세스의 다중 CUDA context/커널 런치 오버헤드가 지배적이라면, 단일 GPU 추론 서버(D4)가 유력해진다. 이때도 우선 **`RootPolicy`는 CPU `B = 1`에 두고, `ValueLeaf`만 `B = 8`을 유지하는 단일 프로세스/중앙 추론 서버**로 CUDA context 경합만 줄일 수 있는지 먼저 점검하면, CPU→GPU 이동 위험과 `B=8→8K` 커널 변화 위험을 모두 피하면서 `same-move` 게이트를 유지할 여지가 있다.
   - **결론적 우선순위 (`LEARN-SCALE-1` 준비 관점)**:
     1. **즉시 무위험 비용 절감(엔진·런타임 변경 없음)**: `V9-POST-LEARN-PLAN.md` §6.2의 **R2(접두 설계: 19,000판→10,000판)** + **R3(3.4절의 보정된 사전 고정 조기 중단: 평평할 때 5,000판 종료)** + **R4(1세대 자료 재사용)**.
     2. **필수 선행 측정**: `T-001`의 S400 cProfile(tree 내부 비중 분해)과 worker 6/8 스윕.
     3. **측정 결과에 따른 런타임 단계 분기**: 신경망 비중이 크면 D4(먼저 `B=8` 유지 중앙 서버 또는 `B=8K` G0 오차 측정) 검토, Python/솔버 비중이 크면 D5(순수 로직 C 이식 + 기존 `fast5`식 G0/G1 `same-move` 게이트) 우선.
     4. **v9 엔진 동결 + v9용 후보 factory 단계 이후**: `LEARN-SCALE-1` 계약에 `epoch 고정(3 epoch)`, `train/val loss 갭 로깅`, `등비 구간 또는 보정 MDE + 대국 단위 paired bootstrap 무용성 규칙`을 반영해 실행한다.
