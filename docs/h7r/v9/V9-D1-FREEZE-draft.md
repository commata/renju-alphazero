# V9-D1-FREEZE: V9-D1 엔진 버전 동결 (초안)

- 상태: **승인됨 (2026-12-08), 구현·리뷰 PASS, F1_PASS, `feat/v9`에 병합됨 (2026-12-08). V9-D1은 고정 엔진 버전이다.** 사용자가 Antigravity의 권장 피드백("앞선 결정 항목대로 승인·진행")을 전달해 §10의 ①–⑥과 AGENTS.md 문단을 승인했다. 구현 기록은 §11에 있다.
- 근거:
  - `V9-D-ARENA-1` `STRONGER`
  - `V9-D-CONFIRM-1` `CONFIRMED` (`docs/h7r/v9/V9-D-CONFIRM-1-result.md`)
  - `V9-D-CONFIRM-1-draft.md` §11("CONFIRMED 뒤에는 V9-D1 엔진 버전 동결 단계")
- 작업 파일: `docs/agents/tasks/T-006-v9-d1-freeze.md`
- 검토: Antigravity가 2026-12-08 제안을 보냈고, Claude가 보완 5건을 냈다. Antigravity의 덧붙임 2건과 사용자 결정 ①–④를 반영했다.

## 0. 목적과 원칙

- 두 계약이 잰 엔진 **그대로**를 V9-D1이라는 이름의 고정 엔진 버전으로 만든다. 그 뒤에는 코드, 모델, 런타임 중 하나라도 바뀌면 검사가 실패한다.
- **엔진 동작은 바꾸지 않는다.**
  - 새 전술, 기능, 속도 최적화는 넣지 않는다.
  - 개선은 동결된 V9-D1을 기준으로 한 새 후보(V9-D2 등)와 새 계약으로 한다.
- **기존 고정 파일은 1바이트도 바꾸지 않는다.**
  - `src/analysis/v9_d1.py`는 `V9-D-ARENA-1`, `V9-D-CONFIRM-1` 계약에 고정돼 있다.
  - `src/analysis/v9_relevance.py`는 위 둘과 `V9-D0-1` 계약에 고정돼 있다.
  - 이 둘을 바꾸면 끝난 계약의 `verify`가 깨진다. TB-V3가 후보 파일을 감싼 방식처럼 **새 파일만 더한다.**
- **승격이 아니다.**
  - `src/analysis/canonical.py`, 웹(`feat/Web_SER5*`), self-play는 바꾸지 않는다.
  - canonical 승격은 그 뒤의 별도 단계다(§9).

## 1. 동결 대상

| 항목 | 값 |
|---|---|
| 엔진 ID | `V9-D1` (별칭 없음, 결정 ③) |
| 조립 | `E4v2AttackAgent(V9D1Agent(MCTSV8Agent(TB_V2_VALUE, S-budget, root_vct2_check=False)), config=tb_v3.ATTACK)`. `v9_d1.assemble`을 그대로 쓴다 |
| 엔진 해시 | `e0d5cb2ce39f4192d244cd5dcafba3eccb851f9e4233e8dad0687b0a88559a68` (`v9_d1.engine_hash()`, 바뀌지 않음) |
| 기반 | TB-V3 `d0ef0da6b8b922cf3020acf6ff6090424a3f321079b658abd88833dd4ce5f85b` |
| 모델 | canonical 4개만 받는다(`tb_v3.MODELS`): H3 policy `efee483284df…` / metadata `5648b7fbe71d…`, H6 v3 value `a0fcccc401a8…` / metadata `51fd3fa46233…` |
| 인증 범위 | **S400 (factor 8), value 장치 CUDA, fast5 런타임** `runtime_hash_cuda` `7c727150922dc87207e61447e26f9348cec4a19d15a61d16d00e6f209d98ad0e` |
| 인증되지 않은 것 | S50을 포함한 다른 예산, CPU value 장치. 각각 별도 인증 실험이 필요하다 |

**채택 근거 (`ADOPTION`)**

| 계약 | 계약 파일 SHA-256 | judge SHA-256 | 판정 |
|---|---|---|---|
| `V9-D-ARENA-1` | `98b53fd3de7839b2961b3db39af46830d1b9f3b826132c60971b4eac050370d5` | `657ed171094493fb0b72ae682c27169aad55a57d2b623e618c5a63db50d48d1b` | `STRONGER` |
| `V9-D-CONFIRM-1` | `fc3a4109b9c3f9f937387a9c542a18d49b0e20c042c48c756601039ac2043535` | `9af833020dd403101408ed78597a83206f153dcc0c7eef9e0e81053877e39e10` | `CONFIRMED` |

## 2. 새 파일 (TB-V3의 `tb_v3.py` / `tb_v3_runtime.py` 구조를 따른다)

### 2.1 `src/analysis/v9_d1_frozen.py`: 식별

- **상수:**
  - `ENGINE_ID = 'V9-D1'`, `CANONICAL = False`
  - `ENGINE_HASH`: 위 `e0d5cb…`
  - `TB_V3_ENGINE_HASH`, `MODELS = tb_v3.MODELS`의 값을 글자 그대로 적는다
  - `CODE_MANIFEST = 'tests/v9_d1_frozen.sha256'`, `CODE_MANIFEST_SHA256`
  - `CERTIFIED = {'factor': 8, 'device': 'cuda', 'fast5_runtime_hash_cuda': '7c7271…'}`
  - `ADOPTION`: §1 표
- **`freeze_hash()`:** 위 상수 전부의 canonical JSON SHA-256이다. `FREEZE_HASH`로 적는다.
- **`check_identity()`:** 아래 중 하나라도 다르면 예외를 내고 멈춘다(fail-closed).
  - `freeze_hash() == FREEZE_HASH`
  - `v9_d1.engine_hash() == ENGINE_HASH`, `v9_d1.ENGINE_ID`, `v9_d1.CANONICAL is False`
  - `tb_v3.check_identity()`와 `tb_v3.ENGINE_HASH == TB_V3_ENGINE_HASH`
  - `tb_v3.MODELS == MODELS`
  - `ADOPTION`의 네 파일이 있고 SHA-256이 맞으며, 두 judge의 `verdict`가 각각 `STRONGER` / `CONFIRMED`
  - manifest 파일의 SHA-256이 `CODE_MANIFEST_SHA256`과 같고, manifest의 모든 파일이 일치(`track_b_guard.check_code`)
- 이 파일은 manifest의 해시를 품고 있으므로 manifest에 넣지 않는다. 대신 런타임 해시(§2.2)에 이 파일의 SHA-256을 넣어 고정한다(`tb_v3.py`와 같은 방식).

### 2.2 `src/analysis/v9_d1_runtime.py`: 런타임 식별과 유일한 동결 factory

- **`runtime_hash(device)`:** 아래를 묶은 canonical JSON의 SHA-256이다.
  - `ENGINE_HASH`, `FREEZE_HASH`
  - `v9_d1_frozen.py`의 SHA-256
  - `tb_v3_fast5.runtime_hash(device)`
  - value 장치 종류
- **런타임 해시를 따로 두는 이유:** 앞으로 런타임만 바꾸는 속도 개선이 이 해시를 새 기준으로 삼는다. 예를 들어 stage4/5는 지금 TB-V3의 약 2배 시간이 든다(결과 문서 §5). 그런 개선은 엔진 해시를 유지한 채 새 런타임 단계로 하고, 같은 수를 두는지 먼저 확인한다(fast5와 같은 절차).
- **`make_v9_d1_frozen_agent(policy_path, value_path, seed, *, device='cuda', factor=8, allow_uncertified=False)`:**
  - 의미가 절대 바뀌지 않는 버전 factory다.
  - 아래 순서로 검사하고, 하나라도 실패하면 멈춘다.

| 순서 | 검사 | 내용 |
|---|---|---|
| 1 | identity | `v9_d1_frozen.check_identity()` |
| 2 | models | 실제 `RootPolicy` / `ValueLeaf`를 불러서 `tb_v3_net.check_models` 결과가 `MODELS`와 정확히 같아야 한다. **canonical 외 모델은 받지 않는다.** `v9_d1.make_v9_d1_agent`의 `require_canonical_models=False` 경로(G0 전용)는 이 factory에 없다. 후보 모델 경로는 §9의 별도 factory로 만든다 |
| 3 | runtime | fast4 → fast5 설치, `track_b_guard.check_runtime_sources`, `tb_v3_fast5.check_sources`, `check_bound`, `tb_v3_fast5.runtime_hash(device)`. CUDA일 때는 `CERTIFIED`의 값과 같아야 한다 |
| 4 | 인증 (결정 ①) | `factor == 8`이고 value 장치가 CUDA가 아니면 `allow_uncertified=False`(기본)일 때 **거부**한다. `allow_uncertified=True`를 명시해 넘긴 경우에만 실행하고, `agent.certification = {'certified': False, 'factor': …, 'device': …}`를 남긴다. 범위 안이면 `{'certified': True, …}`를 남긴다 |
| 5 | 조립 | `v9_d1.assemble(policy, leaf, seed, factor)`. agent에 `engine_id`, `models`, `runtime_hash`, `certification`을 단다 |

### 2.3 `tests/v9_d1_frozen.sha256`: code manifest

- factory import closure의 모든 `.py`를 담는다. `v9_d1_frozen.py`만 뺀다.
- native C 소스(`vcf_core.c`, `forbidden.c` 등)는 `.py`가 아니므로 manifest에 넣지 않는다. 대신 `tb_v3_fast5.FAST5_SOURCES`가 런타임 해시 안에서 고정한다.
- `tests/*.sha256`이므로 `agents_pinned.py`가 자동으로 `PINNED`로 본다.
- **진입 모듈 (`ENTRY_V9_D1`, §1의 공백 대응):**
  - 기존 closure 계산은 import한 뒤의 `sys.modules`만 모은다. 그래서 함수 안에서 import하는 모듈을 놓친다.
  - 실제로 V9-D1의 stage 규칙이 쓰는 `analysis/e3_arms.py`는 지금 어떤 엔진 해시나 manifest에도 없다. 끝난 계약의 SHA에만 들어 있다.
  - 따라서 `ENTRY_V3`에 다음을 명시해 더한다. 모두 `v9_d1.py`가 함수 안에서 import하는 모듈이다.
    - `analysis.v9_d1`, `analysis.v9_relevance`, `analysis.e3_arms` (`v9_d1.py:193`)
    - `analysis.tb_v3_net` (`:346`, `check_models`)
    - `analysis.tb_v3_fast5`, `rt30.fast5` (`:328–330`)
    - `analysis.tb_v3`, `analysis.v9_d1_runtime`
- **재발 방지 테스트 (Antigravity 덧붙임 1):**
  - manifest의 모든 `.py`를 AST로 읽는다. 최상위와 함수 안의 `import` / `from … import`를 모두 모은다(상대 import 포함).
  - `src/` 아래 파일로 해석되는 모듈이 manifest(또는 명시된 제외 목록)에 모두 있는지 검사한다.
  - 하나라도 빠지면 실패한다.

## 3. 검사기와 보호 규칙

- **`scripts/check_track_b_frozen.py`** (free): 기존 검사는 그대로 두고 아래를 더한다.
  - `v9-d1 code`: closure와 manifest를 대조한다.
  - `v9-d1 identity`: `check_identity()`를 돌린다.
  - `v9-d1 runtime`: `runtime_hash('cuda')`를 계산해 보인다. CUDA가 아니면 계산만 한다.
  - `v9-d1 replay`: §4의 기록을 검사한다. 기록이 없으면 `PENDING`이고, 기록이 있는데 맞지 않으면 `FAIL`이다.
  - `--write-manifest v9-d1`, `--print-closure v9-d1`: 동결 단계에서만 쓴다.
- **`scripts/agents_pinned.py`** (free): `RULE_PATTERNS`에 `src/analysis/v9_d1*.py`와 `src/analysis/v9_relevance.py`를 더한다(이유: "V9-D1 identity (AGENTS.md 1)"). manifest에 자기 해시를 넣을 수 없는 식별 파일까지 자동으로 보호된다.
- **`AGENTS.md` §1** (free, 사용자 승인 필요 §2.12): 한 문단을 더한다.
  - V9-D1은 고정 엔진 버전이다. `v9_d1.py`, `v9_relevance.py`, `v9_d1_frozen.py`, `v9_d1_runtime.py`, `tests/v9_d1_frozen.sha256`은 새 엔진 버전 단계 밖에서 바꾸지 않는다.
  - `CANONICAL = False`다. 웹, 벤치마크, `analysis.canonical`은 TB-V3를 유지한다.
  - 동결 V9-D1을 만드는 통로는 `make_v9_d1_frozen_agent`뿐이고, 인증 범위는 S400 + CUDA다.

## 4. 같은 수 재생 확인 F1 (결정 ②, 데스크톱 GPU)

- **목적:** 해시 검사로는 잡히지 않는 연결 실수(모델 경로, 예산, 런타임 설치 순서, seed)를 실제 수열로 확인한다.
- **입력:** `runs/h7r/V9-D-CONFIRM-1/arena-a.jsonl`, `arena-b.jsonl`.
  - SHA-256이 각 아레나 기록의 `games.sha256`과 같아야 한다.
  - arena-a: `83eaff202132…`
- **표본 (사전 고정):** 각 suite에서 pair 번호가 가장 작은 5쌍(흑백 2판씩)으로, 합계 20판이다. V9-D1 수는 약 430수다.
- **방법:**
  - 대국마다 `make_v9_d1_frozen_agent(…, seed=derive_seed(game seed, 'tested'))`로 agent 하나를 만든다.
  - 기록된 수를 차례로 둔다. V9-D1 차례마다 `select_move`를 불러 기록과 비교한다. 상대 차례에는 기록된 수를 그대로 둔다.
  - agent의 상태(RNG, E4 cooldown)는 자기 호출로만 바뀌므로 아레나와 같은 상태가 된다.
- **판정:** V9-D1의 모든 수에서 **수와 route가 기록과 같고 불일치가 0**이면 `F1_PASS`다. 하나라도 다르면 `F1_FAIL`이다.
- **`F1_FAIL`이면:**
  - 동결하지 않는다.
  - `v9_d1.py`는 고치지 않는다. 새 파일의 연결을 고친 뒤 다시 리뷰받고 재실행한다.
  - **원인 진단 (Codex 리뷰, 2026-12-08):** 아레나에서 V9-D1의 value 캐시(`ValueLeaf`)는 워커마다 비어 있는 상태에서 시작해 대국 사이에 재사용됐다. 아레나는 워커 6개, F1은 1개라서 캐시 이력이 다르다. 그래서 같은 국면을 CUDA로 다시 평가한 값이 처음 값과 조금이라도 다르면(아레나는 결정론 강제 옵션 없이 돌았다), 연결이 맞아도 PUCT 방문 수가 달라져 수나 route가 바뀔 수 있다. 불일치가 나오면 판정은 `F1_FAIL` 그대로 두고, 같은 국면에서 value 값을 두 번 계산해 비교하는 진단으로 연결 실수인지 CUDA 비결정성인지 가린다. 비결정성이면 동결 방식(예: CPU 인증, 결정론 옵션 런타임)은 사용자가 새로 정한다.
- **기록:** `docs/h7r/v9/V9-D1-FREEZE/replay.json`
  - 담는 값: 형식, `ENGINE_HASH`, `FREEZE_HASH`, `runtime_hash('cuda')`, manifest SHA, 입력 두 파일 SHA, 표본 키, 판수와 수 수, 불일치(처음 5건), git commit(clean), 환경 digest, verdict.
  - 커밋하는 것은 집계뿐이다(AGENTS.md 2.7).
- **도구:** `scripts/v9_d1_freeze_replay.py` (새 파일). 사용자가 메인 checkout에서 T-005 측정이 끝난 뒤 돌린다. 약 20–30분 걸린다.
  - 진행 표시는 AGENTS.md §1(stdout, `run_chunks`)을 따른다.
  - worker는 1개, CUDA다.

## 5. 테스트 (CPU, `tests/test_v9_d1_frozen.py`)

- `freeze_hash`, `ENGINE_HASH`, 모델 상수, `ADOPTION` SHA 중 하나를 바꾸면 `check_identity()`가 실패한다(monkeypatch).
- manifest 한 줄을 바꾸거나, 파일을 하나 빼거나 더하면 실패한다(임시 사본).
- AST 기반 지연 import 누락 테스트(§2.3)와, `e3_arms.py` / `tb_v3_net.py` / `rt30/fast5.py`가 manifest에 들어 있는지 확인한다.
- 인증 범위 테스트:
  - `factor != 8` 또는 CPU이면 기본값에서 거부한다.
  - `allow_uncertified=True`일 때만 실행하고 `certified: False`를 기록한다.
  - torch가 필요한 부분은 fake model로 검사 순서만 확인한다.
- `v9_d1_runtime.runtime_hash`는 `v9_d1_frozen.py` 한 바이트 변화에도 바뀐다.
- replay 도구는 fake agent로 확인한다: 표본 선택, 입력 SHA 불일치 거부, 수·route 불일치 검출, 기록 형식.
- 회귀:
  - `tests/test_v9_d1.py`, `tests/test_v9_d_confirm.py`, `test_v9_d_arena.py` 통과
  - 두 끝난 계약의 `load_contract()` 실험 SHA가 그대로임
  - `python scripts/check_track_b_frozen.py`의 기존 항목 PASS

## 6. 순서

1. 사용자가 이 초안을 승인한다(AGENTS.md 수정 포함).
2. Claude가 T-006 브랜치에서 구현한다(§2–§5).
   - `--write-manifest v9-d1`로 manifest를 만들고, `CODE_MANIFEST_SHA256`과 `FREEZE_HASH`를 적는다.
3. Codex가 리뷰한다(결정 ④). 쿼터가 없으면 Antigravity가 대신한다. 리뷰 PASS가 나올 때까지 고친다.
4. 사용자가 데스크톱에서 F1을 돌린다(§4). `check_track_b_frozen.py`의 `v9-d1 replay`가 PASS여야 한다.
5. 사용자 OK와 active-run 확인 뒤 `feat/v9`에 병합한다. 그때부터 V9-D1은 고정 엔진 버전이다.

## 7. 비용

- **구현:** 코드와 문서만이고 CPU 테스트만 돈다.
- **F1:** 데스크톱 GPU 약 20–30분이다. 다른 러너와 동시에 돌리지 않는다.

## 8. 범위 밖

- canonical 승격, 웹, self-play, `canonical.py` 변경
- S50·CPU 인증, stage4/5 속도 개선
- 새 전술이나 기능, H7-c 후보 모델

## 9. 동결 뒤 단계 (참고, 각각 별도 결정과 계약)

- **동결 V9-D1용 후보 모델 factory:** `V9-POST-LEARN-PLAN.md` 2단계다. 모델이 같으면 V9-D1과 같은 수를 두는지 확인(same-move)한다.
- **런타임 속도 개선:** T-005 측정 결과를 반영하고, stage4/5를 우선 본다. 엔진 해시는 그대로 두고 새 런타임 단계로 한다.
- **canonical 승격:** `canonical.py` 변경, 사용자 승인, 승격 재생(TB-V3의 200판 재생과 같은 방식)이 필요하다. 웹(CPU / SER5)에 쓰려면 CPU 인증과 시간 인증도 필요하다.

## 10. 승인 때 정할 것 (권장안 = 사용자 결정 2026-12-08)

| # | 항목 | 결정 |
|---|---|---|
| ① | 인증 범위 밖 호출 | 기본 거부(`allow_uncertified=False`). 명시적으로 opt-in할 때만 `uncertified`로 실행 |
| ② | 같은 수 재생 확인 F1 | 넣는다. 20판, T-005 측정 뒤 |
| ③ | 이름 | `V9-D1`, 별칭 없음 |
| ④ | 구현 리뷰어 | Codex (쿼터가 없으면 Antigravity) |
| ⑤ | F1 표본 | 각 suite에서 pair 번호가 가장 작은 5쌍, 합계 20판 (§4) |
| ⑥ | AGENTS.md §1 문단, `agents_pinned.py` 규칙 추가 | §3 문안대로 |

## 11. 구현 기록 (T-006, 2026-12-08)

| 항목 | 값 |
|---|---|
| manifest | `tests/v9_d1_frozen.sha256`, 73개 파일 (TB-V3 manifest 63개 + `tb_v3.py`, `v9_d1.py`, `v9_relevance.py`, `e3_arms.py`, `tb_v3_net.py`, `tb_v3_fast5.py`, `rt30/fast5.py`, `rt30/vcfcore/__init__.py`, `rt30/vcfcore/build.py`, `v9_d1_runtime.py`) |
| `CODE_MANIFEST_SHA256` | `02e87dc8c697f2eab5184a58e27bacdc5449dd0a0fd579b4fa2185f174543176` |
| `FREEZE_HASH` | `ce528667a651d7b2f0fda86d6b37e951baf615e37a062ba4b3f9b5dc82348f6d` |
| `ENGINE_HASH` | `e0d5cb2ce39f…` (바뀌지 않음) |
| V9-D1 `runtime_hash('cuda')` | `c4af2ef858203e02e1a457924284d08f512da9d3b75e9165f1b75d2fd31e06b2` (식별 파일 SHA `483ac5e382da…`) (`check_track_b_frozen.py`가 전체 값을 보인다) |

- **closure:** `--print-closure v9-d1`은 진입 모듈을 import한 뒤 fast4와 fast5를 설치했다가 되돌리고 `sys.modules`를 모은다.
- **AST 검사:** manifest의 모든 파일이 함수 안까지 import하는 저장소 모듈이 manifest 또는 제외 목록에 있는지 본다. 제외 목록은 `EXCLUDE`와 `v9_d1_frozen.py`다. 지금 남는 것은 제외 목록의 학습용 파일(`h3_cache.py`, `h6_value_cache.py`)과 식별 파일뿐이다.
- **확인 환경:** 컨테이너에 CPU torch를 설치하고 native core를 빌드했다. `check_track_b_frozen.py --no-models`는 기존 항목과 V9-D1 항목이 모두 PASS다. `v9-d1 replay`는 기록이 없어 pending이다. 데스크톱에서 다시 돌려 closure와 manifest가 같은지 확인해야 한다(Python 버전이 달라도 `src/` 파일 목록은 같아야 한다).
- **Codex 리뷰 BLOCK 반영 (2026-12-08):**
  - 동결 factory는 `v9_d1._loaded`(경로만으로 캐시) 대신 자기 캐시(`load_models`)를 쓴다. 불러오기 전과 후에 네 SHA-256이 canonical이어야 하고, 캐시에는 canonical 파일에서 불러온 모델만 들어간다. 같은 경로에 후보를 불러온 적이 있어도 그 객체를 다시 쓰지 않는다.
  - F1 입력 네 파일(arena-a/b 기록과 JSONL)의 SHA-256을 도구에 고정했다(`INPUTS`). 기록이 채택된 confirm 계약의 것인지도 본다. 기록과 JSONL을 함께 바꿔도 통과하지 않는다.
  - 검사기는 판정 문자열만 보지 않는다. 도구의 `check_record`로 모든 조건을 기록에서 다시 확인한다: 20판과 대국별 요약, 불일치 0, 대국별 수 합계, 인증, 고정 입력, 도구 SHA, 런타임, 커밋된 트리.
- **Codex 재리뷰 BLOCK 반영 (Antigravity, `b032ab0`):**
  - F1 입력 파일은 바이트를 한 번만 읽고, 그 바이트로 SHA 검사와 파싱을 모두 한다.
  - 승인된 표본을 상수 `SAMPLE`로 고정했다. 20판의 key와 대국별 V9-D1 착수 수이고, 합계 361수다(arena-a 233, arena-b 128). Codex와 Antigravity가 각각 고정 입력에서 계산해 같은 값을 얻었다. 실행할 때와 검사기 모두 이 값과 비교한다.
  - 검사기는 F1 기록이 없으면 `PENDING`으로 표시한다(실패 아님).
  - `check_identity(root)`는 manifest 파일을 `root` 기준으로 검사한다.
  - `v9_d1_frozen.py`의 검사 코드가 바뀌어 런타임 해시가 위 값으로 바뀌었다. 상수와 `FREEZE_HASH`는 그대로다.
- **F1 비교 범위:** 판정은 수와 route만 본다(§4). D 기록(검사 상태, 노드 수, final tier; 시간 제외)이 다른 수는 `d1_diffs`로 세어 보고하고 판정에는 쓰지 않는다.

## 12. F1 결과 (2026-12-08, 사용자 실행)

- **판정: `F1_PASS`.** 기록은 `docs/h7r/v9/V9-D1-FREEZE/replay.json`이고, 커밋 `345bc5b`에서 사용자가 추가했다.
- **재생:** 20판(각 suite 10판), V9-D1 착수 361수(arena-a 233, arena-b 128). 수와 route 불일치는 0건이다. D 기록 차이(검사 상태, 노드 수, final tier)도 0건이다.
- **route 분포:**

| tree | stage1 | stage2 | stage3 | stage4 | stage5 | own_vcf | own_vct | own_vct2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 131 | 10 | 77 | 10 | 74 | 15 | 30 | 8 | 6 |

  D 패키지가 실제로 개입하는 tree 거부권과 stage4/5 검사가 모두 포함됐다.
- **실행 조건:**
  - 커밋 `aa497c1`, 커밋되지 않은 변경 없음
  - CUDA, S400
  - 런타임 `c4af2ef858203e02…`, 인증 범위 안
  - 환경 digest `d382e7f0…`. 두 아레나 기록의 환경 digest와 같다
  - 소요 시간 800초
- **ValueLeaf 캐시 우려(§4):**
  - 아레나(워커 6개, 상대와 같은 프로세스)와 캐시 이력이 달랐다.
  - 그래도 361수의 수, route, D 기록이 모두 같았다. 이 범위에서는 CUDA value 재계산이 결과를 바꾸지 않았다.
- **검사기:** `python scripts/check_track_b_frozen.py --no-models`는 모두 PASS다(컨테이너 재확인). `v9-d1 replay`는 `F1_PASS, 20 games, 361 V9-D1 moves`다.
