# 3-에이전트 운영 가이드 (Orca + WSL, Claude · Codex · Antigravity)

- 작성일: 2026-12-06. 대상: 이 저장소를 Claude Code, OpenAI Codex, Google Antigravity가 함께 개발할 때.
- 규칙의 원본은 루트 `AGENTS.md` 하나다. 이 문서는 사용자용 설명과 설정 절차다. 둘이 다르면 `AGENTS.md`가 맞다.

## 0. 요약

- **역할 분담:** Claude = 리드(계약·실험 도구·통합), Antigravity = 독립 검토(코드·계약 초안)·자료 조사·결과 분석·한국어 문서, Codex = 검토·테스트·측정 도구.
  - 코드와 계약 초안 리뷰는 Antigravity와 Codex 중 사용자가 그때그때 고른 쪽이 한다(2026-12-23 사용자 결정).
- **세 에이전트가 같은 규칙을 읽는 구조:**
  - Codex와 Antigravity는 `AGENTS.md`를 자동으로 읽는다.
  - Claude Code는 `CLAUDE.md`가 `AGENTS.md`를 불러온다(import).
  - 역할별 내용은 `docs/agents/roles/`에 있다. Antigravity는 `.agents/rules/antigravity-role.md`도 자동으로 읽는다.
- **충돌을 막는 장치:**
  - 에이전트마다 별도 worktree와 `agent/<이름>/<작업>` 브랜치를 쓴다.
  - 작업마다 파일 하나(`docs/agents/tasks/T-*.md`)에 쓰기 범위를 적는다.
  - 고정 파일은 `scripts/agents_pinned.py`로 검사한다.
  - `feat/*`로의 병합은 Claude만, 리뷰 통과(Antigravity 또는 Codex)와 사용자 승인 뒤에 한다.
- **가장 중요한 금지 하나:** 실험 러너가 도는 동안 `feat/*` 브랜치에 푸시하지 않는다. 러너는 단계 기록을 푸시하는데, 브랜치가 움직이면 그 푸시가 거부되고 러너가 멈춘다.

## 1. 연결 구성 (Orca + WSL)

### 1.1 권장 배치

| 위치 | 용도 | 누가 |
|---|---|---|
| `~/renju-h6` (WSL Ubuntu) | 메인 checkout. 실험 러너, `runs/`(데이터·모델·결과), `.venv` | 사용자와 러너만. 에이전트는 수정·checkout·커밋 금지 |
| `~/renju-wt/claude` | Claude worktree | Claude Code |
| `~/renju-wt/codex` | Codex worktree | Codex CLI |
| `~/renju-wt/antigravity` | Antigravity worktree | Antigravity |

- worktree는 반드시 **WSL의 ext4 안**(`~/...`)에 둔다. `/mnt/c` 아래나 Windows 쪽 `\\wsl$\...` 경로에서 Windows git을 쓰지 않는다.
  - 느리기도 하지만, CRLF가 한 파일이라도 섞이면 동결 SHA-256 잠금이 깨진다(`.gitattributes`가 LF를 강제하지만, Windows 쪽 도구가 우회할 수 있다).
- 에이전트 CLI(`claude`, `codex`)는 WSL 안에 설치하고, Orca의 터미널을 WSL 셸로 연다.
  - Orca(stablyai/orca)는 터미널에서 도는 CLI 에이전트를 worktree별로 실행한다.
  - WSL 폴더를 직접 다루는 동작은 공식 자료에서 확인하지 못했다. 아래 1.3의 점검으로 직접 확인한다. Windows 사용자는 최신 RC를 쓰라는 안내가 있다.
- Antigravity는 WSL 원격 모드나 Antigravity CLI(WSL 안)로 `~/renju-wt/antigravity`를 연다.
  - Windows와 WSL은 각자 다른 `~/.gemini` 설정을 쓴다. 규칙 파일은 저장소 안(`AGENTS.md`, `.agents/rules/`)에 있으므로 어느 쪽이든 같다.

### 1.2 worktree 만들기 (Orca가 직접 만들면 기본 폴더만 `~/renju-wt`로)

```bash
cd ~/renju-h6 && git fetch origin
```

```bash
git -C ~/renju-h6 worktree add -b agent/codex/T-001-selfplay-profiling ~/renju-wt/codex origin/feat/v9
```

```bash
git -C ~/renju-h6 worktree add -b agent/antigravity/T-002-selfplay-scale-research ~/renju-wt/antigravity origin/feat/v9
```

```bash
git -C ~/renju-h6 worktree add -b agent/claude/T-003-d-arena-result ~/renju-wt/claude origin/feat/v9
```

- `git worktree add`는 메인 checkout의 HEAD와 작업 파일을 바꾸지 않으므로 러너가 도는 중에도 해도 된다.
- 각 worktree에서 한 번 실행한다(가상환경 공유, 네이티브 코어 빌드):

```bash
source ~/renju-h6/.venv/bin/activate && (cd src && python -m rt30.vcfcore.build --if-stale)
```

### 1.3 연결 점검 (worktree마다)

```bash
git config core.autocrlf; git ls-files --eol | grep -c 'w/crlf'; git status --short | head
```

- `core.autocrlf`는 비어 있거나 `false` / `input`이어야 하고, CRLF 파일 수는 0, `git status`는 깨끗해야 한다.
- 고정 파일 검사기가 동작하는지 확인한다:

```bash
python scripts/agents_pinned.py AGENTS.md scripts/v9_d_arena.py
```

  `free AGENTS.md`와 `PINNED scripts/v9_d_arena.py`가 나오면 정상이다.

## 2. 에이전트별 권장 모델

**결정 (사용자, 2026-12-06):**

| 에이전트 | 도구 | 모델 | 설정 |
|---|---|---|---|
| Claude | Claude Code (WSL) | Claude Opus 5.5 | effort high |
| Codex | Codex CLI (WSL) | **GPT-6.2 Sol** | reasoning effort **high** (리뷰·도구 작업 모두) |
| Antigravity | Antigravity | **Gemini 4 Neon** | thinking level **high** |

- Antigravity는 Claude Opus 5.5도 제공하지만, 세 번째 모델 계열이라는 점이 이 역할의 가치라 Gemini를 쓴다.
- **딥리서치(여러 출처의 논문·웹·엔진 소스·렌주 자료 조사)는 항상 Antigravity가 Gemini 4 Neon high로 한다**(사용자 결정, 2026-12-06). Claude나 Codex가 필요를 먼저 발견해도 직접 하지 않고 Antigravity 작업을 연다.
- 모델을 바꿀 때는 이 표와 해당 역할 파일(`docs/agents/roles/*.md`)의 Model 절을 함께 고친다(Claude, 사용자 OK).
- 설정 메뉴 이름(reasoning effort, thinking level)은 도구 버전에 따라 다를 수 있다. 각 도구에서 가장 높은 쪽이 아니라 "high"를 고른다.
- 왜 이렇게 나누나: 실험 코드의 실수는 데스크톱 몇 시간을 날린다(V9-D-ARENA-1의 arena verify 버그는 다른 모델의 리뷰가 실행 전에 잡았다). 그래서 구현과 검토를 **서로 다른 모델 계열**이 맡는다.

## 3. 역할과 지금 배정된 작업

| 에이전트 | 맡는 일 | 하지 않는 일 |
|---|---|---|
| Claude | 계약 초안·승인 기록(사용자 승인만 기록), 승인된 계약의 실험 도구, 결과 문서, 브랜치 통합, 규칙 파일 관리 | 혼자만 검토한 실험 코드를 실행에 넘기기, 넓은 자료 조사 |
| Codex | 사용자가 고르면 실행 전 독립 리뷰, 테스트, 계약 밖 측정·분석 도구 | 고정 파일·Claude의 실험 코드 직접 수정, 계약 승인, 병합 |
| Antigravity | 사용자가 고르면 실행 전 독립 리뷰(계약 초안, 러너의 실제 순서·재개·SHA·fail-closed), 출처가 붙은 조사 노트, 결과 분석(읽기 전용), 한국어 계획 문서, 브라우저 작업 | `src/`·`scripts/`·`tests/` 수정(작업에 적힌 분석 스크립트·리뷰 시험 제외), 검토한 코드 직접 수정, GPU·엔진 실행 |

| 작업 | 담당 | 상태 | 내용 |
|---|---|---|---|
| `T-001` | Codex | open | S400 자가대국 cProfile 도구와 정상상태 처리량 스윕 도구(구현·단위 테스트만, 실행은 아레나 뒤) |
| `T-002` | Antigravity | open | 조사 노트 `SELFPLAY-SCALE-1`: 세대당 판수와 value 과적합, 조기 중단 문턱, GPU 묶음 추론의 정확 일치 여부 |
| `T-003` | Claude | blocked | D 아레나 결과 검증·문서화와 다음 단계 제안(데스크톱 실행이 끝난 뒤) |

## 4. 작업 규칙 요약 (모든 에이전트)

1. 작업 전에 `AGENTS.md`, 자기 역할 파일, 자기 작업 파일을 읽는다. 작업 파일이 없으면 시작하지 않는다.
2. 자기 worktree와 `agent/<이름>/<작업>` 브랜치에서만 일하고, 그 브랜치만 푸시한다.
3. 파일을 고치기 전에 `python scripts/agents_pinned.py <파일>`을 실행한다. PINNED는 작업 파일에 사용자 승인이 적혀 있을 때만 고친다.
4. 작업 파일의 쓰기 범위 밖은 고치지 않는다. 필요하면 Log에 적고 멈춘다.
5. 푸시·GPU·긴 작업 전에 러너가 도는지 확인한다(`AGENTS.md` 2.2).
6. 계약 승인은 사용자만 한다. 단계 실행·단계 기록·stage-logs는 러너만 쓴다.
7. 커밋은 영어, 트레일러 `Agent: <이름>`. 문서와 사용자 답변은 한국어.
8. 테스트와 ruff를 실제로 돌리고 출력을 작업 파일에 적는다.
9. 끝나면 작업 파일에 상태·커밋·검증·남은 질문을 적는다. 리뷰는 심각도, `파일:줄`, 실패 시나리오 형식으로 쓴다.
10. 다른 에이전트의 커밋을 되돌리지 않는다. 의견이 갈리면 작업 파일에 양쪽을 적고 사용자가 정한다.

## 5. 한 작업의 흐름

1. 사용자나 Claude가 `docs/agents/tasks/T-NNN-*.md`를 만든다(`TEMPLATE.md`).
2. 담당 에이전트가 자기 worktree에서 구현하고, 자기 브랜치에 커밋·푸시한다.
3. 코드와 계약 초안은 사용자가 고른 리뷰어(Antigravity 또는 Codex)가, 그 밖의 문서는 Claude가 리뷰를 작업 파일에 남긴다. 실험 코드는 둘 중 하나의 리뷰 없이 실행하지 않는다.
4. 사용자가 OK하면, 러너가 쉬는 때에 Claude가 기준 브랜치(예: `feat/v9`)로 병합하고 테스트를 다시 돌린다.
5. 실험이면 사용자가 메인 checkout(`~/renju-h6`)에서 러너를 실행한다.

## 6. 주의할 위험

| 위험 | 막는 방법 |
|---|---|
| 러너 실행 중 `feat/*` 푸시로 러너가 멈춤 | 2.2의 확인, 병합은 러너가 쉴 때 Claude만 |
| CRLF로 동결 SHA 깨짐 | WSL ext4 worktree, Windows git 금지, 1.3 점검 |
| GPU 경합으로 아레나 시간·결과 왜곡 | 러너 실행 중 GPU 사용 금지, 무거운 테스트 금지 |
| 공유 `runs/` 오염 | `~/renju-h6/runs`는 읽기만, 자기 출력은 worktree의 `runs/agents/<이름>/` |
| 고정 소스 변경으로 실험 SHA 무효화 | `agents_pinned.py`, 작업 파일 쓰기 범위 |
| Antigravity가 규칙 파일을 놓침(포럼에 보고 사례 있음) | 핵심 금지를 `.agents/rules/antigravity-role.md`에 짧게 다시 적어 둠, 작업 지시 때 "AGENTS.md와 역할 파일을 먼저 읽어라"를 함께 줌 |

## 7. 파일 지도

| 파일 | 내용 | 누가 읽나 |
|---|---|---|
| `AGENTS.md` | 공통 규칙 원본(프로젝트 규칙 + 협업 규칙) | 셋 다 |
| `CLAUDE.md` | `AGENTS.md`와 Claude 역할 파일을 불러옴 | Claude Code |
| `docs/agents/roles/claude.md` · `codex.md` · `antigravity.md` | 역할별 담당·금지·습관 | 각 에이전트 |
| `.agents/rules/antigravity-role.md` | Antigravity 자동 규칙(역할 지정과 핵심 금지 5개) | Antigravity |
| `docs/agents/tasks/` | 작업 파일(`TEMPLATE.md`, `T-*.md`) | 셋 다 |
| `scripts/agents_pinned.py` | 고정 파일 검사기 | 셋 다 |

## 8. 출처 (모델·도구 정보, 2026-12-06 조회)

- Orca: [github.com/stablyai/orca](https://github.com/stablyai/orca), [Better Stack 소개](https://betterstack.com/community/guides/ai/orca-ai/)
- Antigravity 규칙 파일: [antigravity.google/docs/rules](https://antigravity.google/docs/rules?tab=ide)
- Antigravity 모델: [antigravity.google/docs/models](https://antigravity.google/docs/models?authuser=0), [Google Cloud 블로그](https://cloud.google.com/blog/products/ai-machine-learning/claude-opus-55-and-claude-sonnet-55-available-in-antigravity)
- Antigravity와 WSL: [codeagentswarm 가이드](https://www.codeagentswarm.com/en/guides/antigravity-cli-on-windows), [DEV Community](https://dev.to/gde/resolving-wsl-friction-with-google-antigravity-the-agy-20-and-agy-ide-edition-59im)
- Codex 모델(외부 정리, 공식 아님): [modelgrep](https://modelgrep.com/best-models-for/codex-cli), [standardcompute](https://standardcompute.com/best-ai-model/for/codex-cli)
