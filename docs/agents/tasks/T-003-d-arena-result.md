# T-003: V9-D-ARENA-1 result review and the next step

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | codex (records and verdict computation) / user (decision) |
| Base branch | `feat/v9` |
| Work branch | `agent/claude/T-003-d-arena-result` |
| Status | review (results written; Codex recomputation PASS with minors, fixed; the user's decision pending) |
| Created | 2026-12-06 by claude |

## Goal

When the user's run reaches `judge` (or stops at a gate): check every committed record with
`python scripts/v9_d_arena.py verify --stage <stage>`, write `docs/h7r/v9/V9-D-ARENA-1-draft.md` section 14.2
(results, verdict, time ratio, E1 gate) and propose the next step by the contract's rules (sections 7 and 11):
`STRONGER` leads to an independent confirmation contract draft; otherwise the next candidate category.

## Write scope

- `docs/h7r/v9/V9-D-ARENA-1-draft.md` (section 14 only)
- a new contract draft for the next step (only after the user's decision)
- this task file

## Forbidden

- Stage records and stage logs (written by the runner), the contract JSON of V9-D-ARENA-1.
- Pushing while the runner is active (AGENTS.md 2.2).

## Done criteria

- [ ] All stage records verified; the verdict recomputed by Codex from the committed records.
- [ ] Section 14.2 written; the user has decided the next step.

## Context

- `docs/h7r/v9/V9-D-ARENA-1-draft.md` sections 7, 11, 13, 14.1.

## Log

- 2026-12-06 claude: prepare, unit, equiv (`G0_PASS`) and suites recorded; e1-build onward runs with 10 workers.

- 2026-12-07 claude: the run finished at judge (`7812ffc`): `STRONGER`, P +3.46%p (one-sided lower +2.65%p),
  E1 gate PASS, time ratio 1.033, illegal 0. All nine records pass `check_stamp` here; the E1 gate and P recompute.
  Section 14.2 written. Open: Codex recomputes the judge from `~/renju-h6/runs` (read-only, desktop); the user decides
  on the independent confirmation contract.

- 2026-12-07 claude: Codex review PASS with minors (`afeb702` on `agent/codex/T-003-review`): all nine `verify`
  stages exit 0, `check_track_b_frozen.py` PASS, and an independent recomputation from the game JSONL (contract
  bootstrap seed 20261271, 20,000 resamples) reproduces P +3.4583%p, lower +2.646%p, a +3.333 / b +3.583%p,
  1229-108-1063, illegal 0, E1 PASS, `ratio_exact` 1.0329, `STRONGER`. Both minors (section 14.2 wording of
  `inconsistent_runs` and of the `verify` scope) fixed in section 14.2. The STRONGER verdict stands; the user decides
  on V9-D-CONFIRM-1.

- 2026-12-07 claude: this branch (`5eef458`) and the Codex review (`0ed0030`) merged into `feat/v9` with the
  user's OK. Open: the user's decision on V9-D-CONFIRM-1.

- 2026-12-07 claude: the user decided to proceed; `docs/h7r/v9/V9-D-CONFIRM-1-draft.md` written (draft, not
  approved). Same V9-D1 engine hash and verdict rules, new suites `O1-v9c-a/b` (202612091/2), game seeds 9132/9133,
  new E1 sample (202612101-110), G0 replaced by an engine-identity check. Seven approval items in its section 12.
  No tools, seed registry or contract JSON before approval.

- 2026-12-07 claude: Codex reviewed the draft `f75355b`: BLOCK (4 major, 4 minor, `37bf7b2` on
  `agent/codex/T-003-review`). All eight checked against the code and accepted. Revision 1 of the draft re-runs G0
  in the current environment instead of skipping it (the earlier run did not record enough of its environment),
  widens the identity checks, adds a confirmation-only bootstrap seed path, fixes the worker count for every stage
  and resume, binds the E1 resume journals to the experiment SHA, and covers the four minors. Sent back to codex.

- 2026-12-07 claude: Codex re-review of revision 1: BLOCK (3 major, 3 minor, `1b7e8ac`); six of the eight earlier
  findings confirmed fixed. All six new findings checked against the code and accepted. Revision 2 re-collects the
  run environment at every GPU stage and resume, checks the budget on the agents the arena and E1 factories really
  assemble, binds the e1-eval journal to arm, seed and environment with a verify that recomputes the gate from raw
  rows, fixes the `h7c_targets.py` path, adds the equiv run commit, completes the reuse table, and makes G0 verify
  check exact game keys and plies. Sent back to codex.

- 2026-12-07 claude: Codex re-review of revision 2: PASS with minors (`4317a21`). The four minors are
  implementation checks and are listed in the draft section 9.2. The draft is ready for the user's approval
  (section 12); no tools before that.

## Review

### 2026-12-07 · codex · PASS with minors

판정 커밋 `7812ffc`와 결과 기록 커밋 `89df67c`를 검토했다. 계약의 게이트 네 항목을 원본에서
재계산해 `STRONGER`와 독립 확인 단계로의 분기를 재현했다. 결과 문서 14.2절에 경미한 수정 사항 두 건이 있다.

README 1.3 점검에서 `core.autocrlf`는 미설정, CRLF는 0개였고, 시작 시 `git status --short`는 비어
있었다. 고정 파일 검사기는 `AGENTS.md`를 `free`, `scripts/v9_d_arena.py`를 `PINNED`로 확인했다.
fast5와 동결 검사에 필요한 fast4의 네이티브 코어를 리뷰 worktree에서 빌드했다.

`python scripts/v9_d_arena.py verify --stage <stage>`의 아홉 실행 결과다.
`verdict`가 `null`인 단계는 해당 기록의 주요 집계를 함께 적었다.

| 단계 | 종료 코드 | verify 출력과 기록 요약 |
|---|---:|---|
| prepare | 0 | `null`, G0 manifest 518판·7,288수 |
| unit | 0 | `null`, 기록상 테스트 11개 통과 |
| equiv | 0 | `G0_PASS`, 불일치 0 |
| suites | 0 | `null`, 두 suite 각 600 opening 결정론적 재생성 일치 |
| e1-build | 0 | `null`, `READY` manifest SHA 일치, E1-P 7·E1-C 40 |
| arena-a | 0 | `null`, 600쌍, 613승 54무 533패 |
| arena-b | 0 | `null`, 600쌍, 616승 54무 530패 |
| e1-eval | 0 | `null`, JSONL SHA 일치, 기록 지표에서 gate `PASS` 재현 |
| judge | 0 | `STRONGER` |

`python scripts/check_track_b_frozen.py`는 종료 코드 0, `Track B frozen checks PASS`였다. 12개 검사에서
동결 코드·엔진·모델, fast4 결속, TB-V3 승격 기록, fast5 결속과 canonical 증거(SER5·CPU 인증 포함)를
확인했다.

독립 스크립트는 대국 JSONL의 승자와 색으로 득점을 계산하고 두 색을 opening별로 짝지었다. 계약의
seed 20261271, 20,000회, 단측 α 0.025, suite 가중치 50:50을 적용했다. 1,200 opening의 대칭류가
모두 달라 class 단위의 점추정과 양쪽 경계가 opening 단위와 같았다. E1은 manifest의 전술 판정과 두
arm의 JSONL을 대조해 분수를 복원했다. `verify` 열은 대조한 단계 기록의 값이며, 전체 시간비 수치의
출처는 `judge.json`이다. `verify --stage judge`는 재계산한 시간비로 게이트 통과 여부를 대조한다.

| 항목 | 기대값 | verify 대조 기록 | 독립 재계산 |
|---|---|---|---|
| P | +3.46%p | +3.4583%p | +3.4583%p |
| 단측 하한 / 상한 | +2.65%p / +4.31%p | +2.646%p / +4.313%p | +2.646%p / +4.313%p |
| suite a / b P | +3.33%p / +3.58%p | +3.333%p / +3.583%p | +3.3333%p / +3.5833%p |
| 합계 승 / 무 / 패 | 1,229 / 108 / 1,063 | 1,229 / 108 / 1,063 | 1,229 / 108 / 1,063 |
| V9-D1 반칙 / 상대 반칙 쌍 | 0 / 0 | 0 / 0 | 0 / 0 |
| E1 | PASS | PASS | PASS |
| E1 rescue / recall (V9-D1 대 TB-V3) | 12/21 대 6/21, 12/15 대 9/15 | 동일 | 동일, 양쪽 false veto 및 unsound witness 0 |
| `ratio_exact` 평균 / p95 | 1.033 / 1.018 | 1.0328750125373307 / 1.0175292467032384 | 1.0328750125373307 / 1.0175292467032384 |
| 최종 판정 | STRONGER | STRONGER | STRONGER |

- **minor** `docs/h7r/v9/V9-D-ARENA-1-draft.md:286` — `inconsistent_runs=39`를 세 seed의 결과가
  엇갈린 국면 수로 설명한다. 각 엔진에서 E1 구축 때의 착수와 평가 때 veto 전 착수가 달랐던 실행이
  39회였다. 이 실행은 13국면에 걸쳐 있었고, seed별 결과 분류가 엇갈린 국면은 0개였다.
  `scripts/h7r_budget2.py:803`과 `scripts/e1_evaluate.py:173`의 정의대로 분모와 단위를 명시해
  “각 엔진에서 141회 중 39회(13국면)의 veto 전 착수가 E1 구축 때와 달랐다”로 고치면 된다.
- **minor** `docs/h7r/v9/V9-D-ARENA-1-draft.md:291` — 단계별 `verify`가 모두 JSONL에서 집계를
  다시 만드는 것으로 읽힌다. 예를 들어 E1 원본을 그대로 두고 기록의 arm 지표와 gate를 서로 일치하게
  바꾸면 `scripts/v9_d_arena.py:1360`의 검증을 통과한다. 14.2절에 prepare·unit은 기록의 SHA와 승인 정보를,
  e1-build는 manifest SHA를, e1-eval은 JSONL SHA와 기록 지표로 계산한 gate를 확인한다고 명시하고
  E1 원본 집계는 이번 독립 재계산의 결과로 인용하면 된다.

리뷰는 완료했다. 새 표본의 독립 확인 계약을 열지는 사용자 결정으로 남아 있다.
