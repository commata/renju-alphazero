# RENJU-TACTICS-1: 인간 렌주 전술 개념 조사와 MCTS-v9 적용 검토

- 작성일: 2026-12-05 (원문 재검증 보강: 2026-12-05, 기준 커밋 `4308cd2`)
- 브랜치: `claude/upbeat-bell-8qncr7` (초안 `2743c8c` → 원문 보강 `4308cd2` 위)
- 목적: v9가 논문·렌주 자료·강의 영상의 인간 전술 개념을 참고하도록, 개념 정의와 엔진 적용 지점을 조사한다. 이 조사를 쓰는 계획은 `docs/h7r/v9/V9-TACTICS-1-draft.md`다.
- 해석 원칙:
  - 이 문서는 **조사 보고서**이며, 어떤 측정·학습·대국도 실행하지 않았다.
  - **네트워크 확인 경과:** 최초 조사 세션에서는 GitHub과 로컬 저장소 외 도메인이 막혀 [요약]에 머물렀으나, 후속 원문 확인 세션에서 **`renju.net`, `renjusha.net`, `gomocup.org`, `namu.wiki`, `arxiv.org`(HTML/초록), `baike.baidu.com`, `youtube.com`(테스터훈 오목 장인 초대석 4편 스크립트·스냅샷)** 본문을 직접 열람해 대조·정정했다. 여전히 PDF/원문을 직접 열지 못한 항목(`Allis 1993` 전문, `Winands 2008` 전문, `東海連珠会` PDF, `rifchina 9114`, `百度百科 追下取胜` 등)은 [요약]·[미검증]으로 유지한다.
  - 모든 주장에는 확인 수준을 붙였다: **[원문]** 직접 읽음, **[요약]** 검색 요약에서만 확인, **[미검증]** 출처 미확인. [요약]·[미검증] 수치와 정의는 **가설**이며, 사양으로 고정하기 전에 원문을 다시 확인해야 한다(§결론의 목록).
  - 영상·문제집은 개념 이름·URL·타임스탬프만 기록한다. 내려받기·자동 수집·학습 데이터 사용은 하지 않는다.

---

## 요약

인간 렌주 이론은 한국어·일본어·중국어·영어 자료 모두에서 같은 개념 사다리를 쓴다. 오목(5) > 열린 4 > 4 > 열린 3(연속·띈 3) > 닫힌 3 > 2가 기본이고, 그 위에 결합형 4-3·4-4·3-3이 있다. 렌주에서는 이 사다리가 흑에게만 **재귀적**이다. "3"인지 여부가 "다음 수로 금수가 아닌 열린 4를 만들 수 있는가"로 정해지기 때문이다. 여기서 실전 결론 두 가지가 나온다. 흑은 사실상 4-3으로만 이기고, 백에게는 흑의 금수점을 이용하는 전술 계열(抓禁·ハメ手·금수 함정) 전체가 따로 있다. 공격 이론의 핵심은 VCF(연속 4)와 VCT(연속 위협)다. 중국·일본 자료는 VCT의 "3"을 **"다음에 VCF를 노리는 조용한 수"(做杀, フクミ手)까지** 넓혀 정의한다. 이 정의는 TB-V3의 VCT1/VCT2 검사기가 찾는 "조용한 수 + VCF"와 정확히 같은 대상이다. 그래서 MCTS-v9의 가장 확실한 개선은 신경망 쪽이 아니라 탐색 쪽에 있다. 순서대로 세 가지다. 첫째, 위협 수준에 따라 후보 생성기를 바꾸고 방어점과 내 VCF 반격을 휴리스틱 20개와 별도로 강제 포함한다(Rapfi 소스 코드로 확인). 둘째, 증명 상태를 3값(승 증명/패 증명/UNKNOWN)으로 트리에 보존하고 UNKNOWN을 SAFE로 올리지 않는다(MCTS-Solver). 셋째, 인간 개념을 이름 붙은 시험 범주로 만들고, 정답은 솔버로 자동 검증한다. 신경망 보조 특징·보조 헤드·개념 probe는 근거가 바둑·체스에서 온 2차 레버이므로 단일 변수 실험으로만 들여야 한다. 일러둘 점이 있다. 최초 조사에서는 외부 도메인이 막혀 검색 요약에 의존했으나, 후속 원문 재검증에서 `renju.net`·`renjusha.net`·`gomocup.org`·`namu.wiki`·`arxiv.org`·`baike.baidu.com`·`youtube.com`(테스터훈 오목 장인 초대석 4편 스크립트·스냅샷) 본문을 직접 확인해 승격·정정했다. 여전히 직접 열람하지 못한 PDF와 2차 자료는 `[요약]`·`[미검증]`으로 표시해 구분했다.

## 근거는 세 층위이며, 핵심 규칙·논문·용어집은 원문으로 승격했다

최초 조사 세션에서는 GitHub과 로컬 저장소만 열렸으나, 후속 원문 재검증에서 **`renju.net`(RIF 9.2/9.3, Taraguchi-10), `renjusha.net`(眠三·禁手·含み手·見せ手·夏止め·達四·棒四), `gomocup.org`(RAPFI·ALPHAGOMOKU 릴리스 노트), `namu.wiki`(오목), `arxiv.org`(Rapfi `2503.13178v1` HTML, KataGo `1902.10565v5` HTML Table 2, `2504.14636` 초록), `baike.baidu.com`(VCT, 抓禁手), `youtube.com`(테스터훈 오목 장인 초대석 4편 `Yqs2AjPtqwg`·`5CrCM_Gw960`·`sN7tk2M3YXs`·`YKHEwhFotMU` 스크립트·스냅샷 직접 확인)**를 직접 열람해 대조했다. 여전히 본문을 직접 읽지 못한 항목은 **[요약]**·**[미검증]**으로 구분해 남긴다. 설계 문서에서는 **[요약] 등급의 수치나 정의를 확정 사양으로 쓰기 전에 원문을 다시 확인해야 한다.**

| 표기 | 의미 | 해당하는 주요 근거 |
|---|---|---|
| **[원문]** | 원문 또는 소스 코드를 직접 읽음 | Rapfi `search/mcts/search.cpp`, `search/movepick.cpp`; quintet PR #132; 저장소의 `src/analysis/threats.py`, `mcts_v8.py`, `puct_value_v1.py`, `tactical_labels.py`, `src/search/threat_patterns.py`, `threat_planning.py`, `src/renju/rules.py`, `docs/rules.md`, `docs/h6-value.md`; **원문 재검증 추가:** `renju.net`(RIF 규칙 3조·9.2·9.3, Taraguchi-10), `renjusha.net`(眠三·禁手·含み手·見せ手·夏止め·達四·棒四), `gomocup.org`(ALPHAGOMOKU·RAPFI), `namu.wiki`(오목), `arxiv.org`(Rapfi `2503.13178v1` HTML, KataGo `1902.10565v5` HTML Table 2, `2504.14636` 초록), `baike.baidu.com`(VCT, 抓禁手), `youtube.com`(테스터훈 오목 장인 초대석 4편 `Yqs2AjPtqwg`·`5CrCM_Gw960`·`sN7tk2M3YXs`·`YKHEwhFotMU` 스크립트·스냅샷 직접 확인) |
| **[요약]** | 검색 결과 스니펫·요약에서 확인, 본문은 미열람 | CSDN·百度百科 `追下取胜`·`onegreen`·`587.renju.org.tw`·`rifchina 9114`, 東海連珠会 PDF, `venture-net`, `ljrenju`, `renju.se`, Allis 1993/1994, Winands 2008, Lanctot 2014, Doe/Kowalski PN-MCTS, Nagai/Kishimoto df-pn, Wu PCN(ICLR 2022), McGrath 2022, Jenner 2024, 기타 강의 영상 제목·설명 |
| **[미검증]** | 출처를 찾지 못한 배경 지식 | "칼·꽃 모양" / "호구형" 정의, 일부 일본어 용어(止め四 등) |

## 렌주의 "3"은 재귀적으로 정의되고, 흑의 승리 수단은 4-3으로 좁아진다

### 위협 모양 용어는 네 언어가 1:1로 대응한다

모양 사다리와 이름은 언어권마다 거의 똑같다. 중국 용어집은 冲四(막힌 4)를 "무시하면 바로 지므로" **绝对先手(절대 선수)**라 부르고, 活三과 做杀(VCF를 노리는 수)를 그보다 한 단계 약한 선수로 분류한다 ([CSDN 五子棋术语](https://blog.csdn.net/cnlht/article/details/45824679)) [요약]. 일본 日本連珠社 원문은 닫힌 3(`眠三`)을 "片方が止められている三のこと。剣先とも言う(한쪽이 막힌 3, 剣先이라고도 함)"로, 열린 4(`達四`)를 "棒四のこと(양 끝이 막히지 않은 4연)"로 정의한다 ([日本連珠社 眠三](https://renjusha.net/words/posts/%E7%9C%A0%E4%B8%89/), [達四](https://renjusha.net/words/posts/%E9%81%94%E5%9B%9B/), [棒四](https://renjusha.net/words/posts/%E6%A3%92%E5%9B%9B/)) [원문]. 東海連珠会 자료는 剣先을 "眠三이 4를 만들 수 있는 자리"로 설명한다 ([東海連珠会 連珠の基礎](https://tokai-renjukai.pya.jp/siryo/RenjuKiso/RenjuKiso-1-2.pdf)) [요약]. 한국어 나무위키 원문은 3목을 "한 수를 두면 열린 4를 만들 수 있는 상태"로 정의하고, 띈 3이 포함된 3-3도 렌주 금수이며 `거짓 금수`(열린 4 연장점이 금수이거나 장목이 되어 3-3/4-4가 성립하지 않는 경우)가 있음을 설명한다 ([나무위키 오목 §3.1·§3.3](https://namu.wiki/w/%EC%98%A4%EB%AA%A9)) [원문].

| 개념 | 한국어 | 일본어 | 중국어 | 영어 | 엔진 판정 정의 |
|---|---|---|---|---|---|
| 오목 | 오목/5목 | 五連 | 连五 | five | 정확히 5연. 흑의 6연 이상은 장목 금수 |
| 열린 4 | 열린 4 | 達四(棒四) [원문] | 活四 | straight four | 서로 다른 5목 완성점이 2개 |
| 4 | 닫힌/막힌 4 | 四 | 冲四 | four | 5목 완성점이 정확히 1개 |
| 열린 3 | 열린 3 | 三/活三 | 活三 | open three | 한 수로 (합법적인) 열린 4가 됨 |
| 띈 3 | 띈 3 | 飛び三 | 跳三 | split three | 열린 3의 하위형, 내부에 빈칸 |
| 닫힌 3 | 닫힌 3 | 眠三(剣先) [원문] | 眠三 | closed three | 한 수로 4만 됨 |
| 4-3 | 사삼 | 四三 | 四三胜 | four-three | 한 수로 4와 열린 3을 동시에 만듦 |
| 4-4 / 3-3 / 장목 | 사사/삼삼/장목 | 四々/三々/長連 [원문] | 双四/双三/长连 | double four/three, overline | 흑에게 금수. 백에게는 승리 수단 |

표의 용어는 [日本連珠社 禁手](https://renjusha.net/words/posts/%E7%A6%81%E6%89%8B/)·[眠三](https://renjusha.net/words/posts/%E7%9C%A0%E4%B8%89/)·[達四](https://renjusha.net/words/posts/%E9%81%94%E5%9B%9B/), [나무위키 오목](https://namu.wiki/w/%EC%98%A4%EB%AA%A9) [원문]과 [CSDN](https://blog.csdn.net/cnlht/article/details/45824679), [ja.wikipedia 五目並べ](https://ja.wikipedia.org/wiki/%E4%BA%94%E7%9B%AE%E4%B8%A6%E3%81%B9) [요약]에서 확인했다. 조사 질문에 있던 "칼·꽃 모양"은 출처로 확인되지 않았다. 확인된 "칼"은 일본어 剣先 하나뿐이다. "花"는 개국 이름 花月에만 나오며, 그런 이름의 전술 모양은 찾지 못했다 [미검증]. 한국어 영상에서 쓰는 **기역자(ㄱ)·니은자(ㄴ)·L자·삿갓 모양**은 테스터훈 장인초대석 영상 1·2편(`Yqs2AjPtqwg` `10:52~11:15`, `11:00` 스냅샷 1-3-5 도해; `5CrCM_Gw960` `02:51~03:08`, `05:34~06:21`)에서 "한 수로 공격권 1~3개를 동시에 만드는 3돌 꺾임·삼각 기본 공격 모양"으로 직접 확인됐다 [원문(영상 스크립트·스냅샷)]. 반면 "호구형"은 여전히 정의를 확인하지 못했다 ([YouTube 필승법 재생목록](https://www.youtube.com/playlist?list=PLUt-nb2qnyBOGzAXVjvW-0Om1O7zp_dM4)) [미검증].

### RIF의 재귀 정의 때문에 3-3 판정은 다음 수의 합법성에 달려 있다

RIF 공식 규칙 원문 3조는 `THREE`를 "돌 하나를 더해(동시에 5를 만들지 않으면서) straight four가 되는 3연"으로, `DOUBLE-THREE`를 "한 교차점에 돌을 두어 동시에 둘 이상의 three가 만나는 것"으로 정의한다. **9.2조**는 흑이 동시에 5목을 만들지 않고 (a) 장목, (b) 4-4, (c) 3-3(단, 9.3조 예외 존재)을 두면 백 승리로 정한다. **9.3조**는 흑의 3-3이 허용되는 두 조건을 명시한다: (a) 그 교차점에 돌을 마음속으로 둔 뒤, 열린 4로 연장할 때 장목이나 4-4가 되지 않고 열린 4가 될 수 있는 3이 최대 1개뿐인 경우; (b) 열린 4로 연장할 때 다시 금지된 3-3이 생기지 않고 열린 4가 될 수 있는 3이 최대 1개뿐인 경우이며, 연장점에서 생기는 3-3 역시 9.3조 (a)와 같은 방식으로 **재귀적으로** 검사한다("etc.") ([RenjuNet RIF rules](https://www.renju.net/rifrules/)) [원문]. Nosovsky & Sokolsky의 입문서는 닫힌 4로만 갈 수 있는 "pseudothree(가짜 3)"를 진짜 3과 구분한다 ([Renju for Beginners PDF](https://renju.se/rif/nosovsky/renjuforbeginners.pdf)) [요약]. 이 재귀 판정은 이미 저장소의 규칙 엔진에 구현되어 있다. `rules.py`는 "3을 검사할 때 그 열린 4 연장점의 합법성을 재귀적으로 요구"한다 ([src/renju/rules.py](../../../src/renju/rules.py)). `docs/rules.md`도 3-3을 "RIF 9.3 예외 조건을 적용한 뒤에도 둘 이상이 유효한 three"로 정의한다 ([docs/rules.md](../../../docs/rules.md)) [원문]. 따라서 v9 과제는 규칙을 새로 짜는 일이 아니다. **이 재귀 판정을 전술 특징·시험 세트·후보 생성기에 일관되게 노출하는 일**이다.

### 백의 금수 함정은 흑의 4-3과 대칭을 이루는 두 번째 승리 체계다

한국어·중국어 자료는 4-3을 렌주에서 흑의 사실상 유일한 승리 수단으로 본다 ([나무위키 오목](https://namu.wiki/w/%EC%98%A4%EB%AA%A9) [원문], [CSDN](https://blog.csdn.net/cnlht/article/details/45824679) [요약]). 일본어 입문 영상들도 "흑의 승리 방법은 四三뿐"이라고 가르친다 ([連珠講座 初級編](https://www.youtube.com/watch?v=1cog3oye6Lk)) [요약]. 백 쪽에는 흑을 금수점으로 몰아 이기는 **抓禁手(追下取胜)**가 있다. **百度百科 `抓禁手` 원문**은 抓禁手의 본질을 "백이 冲四(连冲四·跳冲四/嵌五)·活三(连活三·跳活三) 등 직접 선수로 흑이 원하는 기형을 두도록 강제하는 것"으로 정의하고, 흑이 반드시 두어야 하는 점(**必落点**)과 그렇지 않은 점(**非必落点**)을 모양별(连活三, 跳活三, 连冲四, 2·2형 跳冲四, 1·3형 跳冲四)로 구분한다 ([百度百科 抓禁手](https://baike.baidu.com/item/%E6%8A%93%E7%A6%81%E6%89%8B/9436852)) [원문]. *(정정: 기존 초안에서 `抓禁手` 문서에 귀속시켰던 **一子双禁**(한 수로 금수점 두 개 만들기)·**一杀一禁**(4-3식 공격과 금수 함정 결합) 용어는 `抓禁手/9436852` 본문에는 나오지 않으며, `追下取胜` 및 타 중국·대만 자료의 요약 출처에 속한다.)* ([百度百科 追下取胜](https://baike.baidu.com/item/%E8%BF%BD%E4%B8%8B%E5%8F%96%E8%83%9C/9439627), [onegreen 抓禁手](http://g.onegreen.net/wzq/HTML/80709.html), [台灣 連珠基本戰術](https://587.renju.org.tw/teach/teach020.htm)) [요약]. 같은 자료들은 금수점 하나에 집착하면 흑이 피해 가므로 한 금수점을 미끼로 다른 금수점을 노리라고 경고한다. 東海連珠会는 방어 쪽 대칭형도 정리한다. 흑의 3을 장목 줄에 넣어 3이 아니게 만들거나, 열린 4가 될 점을 4-4 금수점으로 바꿔 막는 방법이다 ([東海連珠会 連珠の基礎](https://tokai-renjukai.pya.jp/siryo/RenjuKiso/RenjuKiso-1-2.pdf)) [요약]. 반면 중국 rifchina 글의 "백은 흑의 금수점에 두는 것이 최선의 방어"라는 문장은 반대 뜻(흑이 선수로 백을 금수점에 두게 유도해 해금하는 전술 vs 백이 금수점을 선점)으로도 읽혀 본문 미열람 상태라 **해석이 모호**하다 ([rifchina 防守](http://www.rifchina.com/wap/wap.php?action=article&id=9114)) [요약].

엔진에는 이미 가장 단순한 형태의 금수 함정 판정이 들어 있다. 저장소의 `threats.py`는 VCF 판정에서 "유일한 방어점이 흑 금수점"인 경우를 별도 분기로 처리하고, `threat_planning.py`의 `white_defense_profile`/`forbidden_defense_attacks`는 백의 1수 4에 대해 흑의 차단점이 금수인지 검사한다. `tactical_labels.py`의 `forced_loss`도 같은 조건을 라벨에 포함한다 ([src/analysis/threats.py](../../../src/analysis/threats.py), [src/search/threat_planning.py](../../../src/search/threat_planning.py), [src/analysis/tactical_labels.py](../../../src/analysis/tactical_labels.py)) [원문]. Rapfi도 같은 규칙을 둔다. 주석에 "For renju, if black's defence move is a forbidden point, black loses in two steps"라고 적혀 있다 ([Rapfi search.cpp](https://raw.githubusercontent.com/dhbloo/rapfi/master/Rapfi/search/mcts/search.cpp)) [원문]. 남은 공백은 한 수 더 깊은 함정이다. 다수 `必落点` 연쇄(活三→冲四 금수 유도), 一子双禁, 一杀一禁, 그리고 "흑의 열린 4 점을 금수점으로 만들어 3을 무력화"하는 수(FORBIDDEN_DEFUSE)가 이에 해당한다. 실제로 아래 §영상에서 직접 확인한 **중국 서버 Taraguchi-10 고수 대전(`YKHEwhFotMU`) 백 4연승이 모두 이 유형의 금수 전술**이었다(1국 `07:44~09:19` 띈4로 4-3 각을 4-4 금수화한 뒤 6목 금수 유도; 2국 `15:12~21:35` 띈4 금수화 유일 방어 후 4-4 금수 유도; 3국 `21:54~24:12` 양쪽 4-4 금수 봉쇄; 4국 `24:18~30:38` 6목+3-3 이중 금수 유도). 또한 `5CrCM_Gw960` 4국(`12:22~14:15`, `13:52` 스냅샷)에서도 Yixin(흑)을 연속 4→3-3 금수 유도로 39수 만에 기권시켜, 금수 함정·금수 무력화가 이론이 아니라 실전 백 승리의 주력 수단임을 확인했다 [원문(영상 스크립트·스냅샷)].

## 공격은 "조용한 수 + VCF"를 중심으로, 방어는 막을 점 선택을 중심으로 돌아간다

### 인간의 VCT 정의는 엔진의 VCT1/VCT2와 같은 대상을 가리킨다

VCF는 네 언어 모두에서 "절대 선수인 4를 연속해 5에 이르는 승리"로 정의된다. 일본어로는 四追い(勝ち), 중국어로는 连续冲四다 ([나무위키 오목 §3.6](https://namu.wiki/w/%EC%98%A4%EB%AA%A9) [원문], [CSDN](https://blog.csdn.net/cnlht/article/details/45824679) [요약]). **百度百科 `VCT` 원문**은 VCT를 "活三·冲四·**做杀** 등 연속 선수 공격으로 승리하는 전술"로 정의하며, **做杀**을 "미리 4-3살·4-4살 등 종결 기형을 배치해 다중 위협점을 만드는 것"으로 풀이한다 ([百度百科 VCT](https://baike.baidu.com/item/VCT/7535318)) [원문]. **日本連珠社 용어집 원문**은 조용한 공격 수 두 가지를 명확히 구분한다: **`含み手`（ふくみて）**는 "追い手의 하나로, 그 이후가 四追い(VCF) 승리가 되는 수"이고, **`見せ手`（みせて）**는 "追い手의 하나로, 四三의 초점을 만들어 상대가 막지 않으면 승리가 되는 수"다 ([日本連珠社 含み手](https://renjusha.net/words/columns/%E3%81%AF%E8%A1%8C/page/3/), [見せ手](https://renjusha.net/words/posts/%e8%a6%8b%e3%81%9b%e6%89%8b/)) [원문]. *(정정: 기존 초안의 "四追い 1회 뒤 다음 수가 四三" 정의는 venture-net 요약의 협소한 설명이며, 日本連珠社 원문 정의는 4-3 초점을 직접 예고하는 수다.)* **나무위키 원문 §3.6**은 방어 우선순위를 "내 턴에 VCF가 있는지 → 상대 턴에 VCF가 있는지 → 내 턴에 VCT가 있는지 → 상대 턴에 VCT가 있는지"로 정리하고, 상대에게 VCF가 있고 나에게 VCF나 5목이 없으면 **반드시 그 VCF를 막아야 한다**고 명시한다 ([나무위키 오목 §3.6](https://namu.wiki/w/%EC%98%A4%EB%AA%A9)) [원문].

이 정의들은 TB-V3의 검사 용어와 바로 대응한다. 저장소의 `threats.py`는 UNSAFE 증거로 `('threat', move)`를 남긴다. 상대의 조용한 수 하나 뒤에 내 모든 응수가 깊이 d−1에서 UNSAFE라는 뜻이다. `mcts_v8.py`는 SAFE를 "그 예산 안에서 VCF도, 조용한 수 + VCF 승리도 상대에게 없음"으로 정의한다 ([src/analysis/threats.py](../../../src/analysis/threats.py), [src/analysis/mcts_v8.py](../../../src/analysis/mcts_v8.py)) [원문]. 반면 루트 planner([src/search/threat_planning.py](../../../src/search/threat_planning.py))의 `future_setups`는 다음 수에 `43`/`33`/`44`가 생기는 `見せ手` 계열만 검사하고(`setups=6` 상한, AI 흑 차례에는 상대 백 미호출), 다음 수 VCF를 예고하는 `含み手`는 planner 단계에서 직접 탐지하지 않는다 [원문]. 따라서 **깊이 1 VCT(VCT1) 위협 = `含み手`/做杀**이고, `見せ手`는 그중 다음 수가 4-3인 특수한 경우이며, VCT2는 `含み手` 두 번의 연쇄다. 이 대응은 설계 문서에서 인간 용어로 엔진 상태를 설명할 때 그대로 쓸 수 있다. 일본 격언 두 개도 시험 범주가 된다. "**四ノビは勝ちを消す**(불필요한 4는 승리를 지운다)"와 "**ミセ手は勝ちを生む**"는 坂田吾郎의 1996년 입문서 격언 목록에 있다고 알려져 있다 ([piecodesign 상품 페이지](https://piecodesign.theshop.jp/items/66635274)) [요약, 책 미열람]. 앞의 격언은 "4를 먼저 두면 공격 자원이 사라져 승리를 놓치는 국면"이라는, 탐욕적 강제수 정책에 대한 음성 시험이 된다. 河村九段의 초급 강좌는 공격 원칙을 "삼은 넓은 쪽으로 끌어라"로 요약한다 ([京都連珠会 初級講座 第2回](https://www.kyogo.org/contents/kouza/river01/river01_02.html)) [요약].

### 방어 이론은 2~3개 차단점 중 어느 것을 고르느냐의 문제다

중국 교재는 "연속 활삼에는 방어점이 2개, 띈 활삼에는 3개"라고 하고, 띈 3에는 보통 가운데가 강하지만 끝이 나을 때도 있다고 한다 ([励精连珠教室](https://www.ljrenju.com/croom/kjjj/r1.htm), [rifchina 技巧图解](http://www.rifchina.com/43/8326.html)) [요약]. 같은 자료들의 원칙은 세 가지다. 상대가 4-3을 만들 수 있는 쪽을 막는다(방향성). 자기 공격에 유리한 점을 고른다. 단순 차단으로 지는 국면에서는 4나 3으로 선수를 되찾아 방어한다(以攻代守/先手防守). 이 마지막 방법은 실제 후속 수가 있을 때만 쓰라고 한다 ([CSDN 攻防技巧](https://blog.csdn.net/woshigaoyuan/article/details/13995907), [百度经验](https://jingyan.baidu.com/article/03b2f78caaf8875ea337ae44.html)) [요약]. 일본어 용어로는 삼연의 양 끝에서 한 칸씩 띄워 막는 **`夏止め`（なつどめ）**(중국어 变相阻止)가 있다 ([日本連珠社 夏止め](https://renjusha.net/words/posts/%E5%A4%8F%E6%AD%A2%E3%82%81/)) [원문]. 나무위키 원문은 백의 대표적 방어 진형으로 **날일진**(나이트 간격 포위 격자)을 소개하며, 균형 개국에서 상대에게 강한 선수가 없을 때 의도적으로 선수를 양보해 급소·세력을 잡는 행마를 설명한다 ([나무위키 오목 §3.4·§5.1](https://namu.wiki/w/%EC%98%A4%EB%AA%A9)) [원문]. renju.se의 실력 향상 글은 두 차단점 중 반격 4가 딸린 쪽을 습관적으로 고르면 역효과가 날 수 있고, VCF 위협에도 같은 주의가 필요하다고 경고한다 ([renju.se How to improve](https://renju.se/rif/improve.htm)) [요약]. 일본어 「連珠講座 中級編」은 방어의 목표를 "수번을 주지 않기, 바깥쪽을 빼앗기지 않기, 詰み를 남기지 않기"로 정리한다고 검색 요약에 나온다 ([YouTube 連珠の打ち方 中級編](https://www.youtube.com/watch?v=8De7CUunAsM)) [요약]. 그러나 "깊이 N 너머에서 이미 진 국면을 사람이 어떻게 판단하는가"를 다룬 자료나 강의는 어느 언어에서도 찾지 못했다. 이 판단은 인간 이론이 아니라 솔버 증명이 맡아야 할 영역이다.

## 26주형과 개국 규칙은 5수째 평가 문제로 수렴한다

렌주 개국은 3수까지의 배치 **26주형**에서 시작한다. 백 2수가 중앙 돌에 직교로 붙는 직접주형 13개와 대각으로 붙는 간접주형 13개다 ([RenjuNet 26 Renju Openings](https://www.renju.net/openings/), [나무위키 26주형](https://namu.wiki/w/26%EC%A3%BC%ED%98%95)) [요약]. 평가는 출처마다 다르다. 영어 위키백과는 1D 寒星, 4D 花月, 6D 雨月을 "sure black win", 3D 疎星을 "대체로 균형 또는 백 약간 우세"로 적는다 ([Wikipedia Renju opening pattern](https://en.wikipedia.org/wiki/Renju_opening_pattern)). 반면 renju.in 표는 寒星을 "흑 우세", 雨月을 "Black advantage"로 적는다 ([renju.in Дебюты](http://renju.in/en/pravila/debyuty/)) [요약, **출처 충돌**]. 浦月(Ura-getsu)과 雨月(Ugetsu, D6)은 서로 다른 주형이므로 섞지 말아야 한다. 개국 규칙 없는 자유 렌주는 2001년 Wágner & Virág가 선수 필승을 보였고, 현대 개국 규칙 아래 렌주는 미해결이다 ([ICGA Go-moku family](https://icga.org/icga/games/go-moku), [ResearchGate Solving Renju](https://www.researchgate.net/publication/220174458_Solving_Renju)) [요약].

세계선수권 개국 규칙은 RIF 규칙(1996-2008) → Yamaguchi(2009-2015) → Soosõrv-8(2017-2023) → **Taraguchi-10**으로 바뀌었다. Taraguchi-10의 시작 연도는 위키백과 안에서도 2024와 2025가 엇갈리며, RenjuNet 규칙 페이지에는 채택 연도가 적혀 있지 않다 ([Wikipedia Renju](https://en.wikipedia.org/wiki/Renju), [Wikipedia Soosõrv rule](https://en.wikipedia.org/wiki/Soos%C3%B5rv_opening_rule)) [요약, **충돌**]. **정사각형 크기 충돌은 RenjuNet 원문으로 해소됐다**: **Taraguchi-10 원문**은 1수 중앙(교환 가능) → 2수 **3×3** 중앙 정사각형(교환 가능) → 3수 **5×5**(교환 가능) → 4수 **7×7**로 매 수 정사각형이 넓어지며, 4수 뒤 선택 1(교환 후 흑 5수 **9×9**, 교환 후 백 6수 자유) 또는 선택 2(흑이 판 전체에서 대칭 아닌 **5수 후보 10개** 제시, 백이 1개 선택 후 6수 자유)로 진행한다 ([RenjuNet Taraguchi-10 Rule](https://www.renju.net/rule/25/)) [원문]. Soosõrv-8에서는 백이 4수를 둔 뒤 5수 후보 개수(최대 8)를 선언한다. 어느 규칙이든 흑이 후보를 내고 백이 가장 약한 것을 고르는 구조다. 그래서 인간 개국 이론의 실질은 **5수째 후보 평가**이고, 엔진 시험으로 옮기면 "강자가 매기는 순서대로 5수 후보를 순위화하는가"가 된다.

## MCTS-v9에는 탐색 쪽 반영이 가장 확실하고, 신경망 쪽은 단일 변수 실험으로 들여야 한다

아래 대응표는 인간 개념을 v9의 여섯 구성요소에 연결한 것이다. "근거"는 해당 기법을 실제로 쓰거나 측정한 출처이고, 확인 수준을 함께 적었다. 모든 v9 변경은 CLAUDE.md 규칙대로 **새 엔진 버전 단계**여야 한다. `tb_v3.py`, fast5 소스, `threats.py`, `mcts_v8.py` 등 동결 파일은 수정하지 않고 새 모듈로 감싸거나 복제한다.

| 인간 개념 | v9 반영 위치 | 구체 형태 | 근거(확인 수준) |
|---|---|---|---|
| 4·열린 4·4-3 위협에는 정해진 응수가 있음 | 후보 생성 | 위협 수준별 생성기 전환, 방어점과 내 VCF 반격을 20개 밖에서 강제 포함 | Rapfi movepick [원문] |
| フクミ手/做杀 = VCF 위협도 선수 | 안전성 검사·확장 | VCT 공격수 집합에 "VCF 위협 수"를 명시적으로 포함, dependency 기반 확장 | 百度百科 VCT [원문], 日本連珠社 [원문], Allis TSS [요약] |
| 반드시 막아야 할 VCF | 안전성 검사 | 증명 3값을 트리 노드에 보존, UNKNOWN을 SAFE로 승격하지 않음 | MCTS-Solver [요약], Rapfi bound [원문], h6 D2 [원문] |
| 금수 함정·금수 방어 | 검사·특징·시험 | 必落点 연쇄·一子双禁/一杀一禁/FORBIDDEN_DEFUSE 판정, 흑 금수점 평면 | 百度百科 抓禁手 [원문], 追下取胜·東海連珠会 [요약]; Rapfi 주석 [원문] |
| 방어점 유형 선택 | 시험·보조 헤드 | END/GAP/FAR(夏止め)/COUNTER_FOUR/COUNTER_VCF/FORBIDDEN_DEFUSE 라벨 | 日本連珠社 夏止め [원문], ljrenju·rifchina·renju.se [요약] |
| 위협 모양 사다리 | 신경망 입력·보조 헤드·probe | 색별·등급별 위협 평면, 금수 지도, VCF 존재 head, 층별 선형 probe | KataGo Table 2 [원문], McGrath 2022 [요약] |
| 26주형·5수 후보 | 시험·자기대국 시작점 | 주형별 상태 라벨(출처 병기), 5수 후보 순위화 시험 | Wikipedia, renju.in [요약, 충돌] |

### 후보 생성: 위협이 있는 국면에서는 휴리스틱 20개를 신뢰하지 않는다

Rapfi의 move picker는 이 저장소에서 원문으로 확인한 가장 구체적인 설계다. 루트에서 상대에게 5 위협(A_FIVE)이 있으면 `DEFEND_FIVE`만 생성한다. 내가 열린 4를 가지면 `WINNING`을 생성한다. 상대가 열린 4를 가지면 `DEFEND_FOUR | ALL`에 `generateVCFMoves`(내 연속 4 반격)를 더한다. 상대가 4-3(C_BLOCK4_FLEX3)을 가지면 전용 방어 생성기를 쓰고, 그것이 비면 `ALL`로 물러난다. VCF·방어 생성기는 "rule-correct variant", 즉 룰별 금수를 정확히 반영한 버전을 쓴다 ([Rapfi movepick.cpp](https://raw.githubusercontent.com/dhbloo/rapfi/master/Rapfi/search/movepick.cpp)) [원문]. 이것은 인간 이론의 "4는 절대 선수, 4-3은 반드시 대응, 단순 차단으로 지면 반격 4로 선수 회복(以攻代守)"을 그대로 코드로 옮긴 형태다.

TB-V3의 구조적 약점은 policy가 휴리스틱 루트 후보 20개 **안에서만** 재가중한다는 점이다(`root_policy_extra = 0`, `mcts_v8.py` [원문]). 그래서 v9에는 "강제 포함 집합"이 필요하다. 상대 5 위협 차단점, 상대 열린 4·4-3·열린 3의 모든 합법 차단점(띈 3의 가운데와 夏止め 점 포함), 내 VCF 반격 4, 상대 VCF/VCT 증명 수순에 등장한 모든 칸(Wu & Lin의 relevance zone 원리, [NYCU IR RZOP](https://ir.lib.nycu.edu.tw/bitstream/11536/32262/1/000295471600004.pdf) [요약]), 그리고 필요 시 policy 상위 후보(`root_policy_extra`)를 20개와 별도로 넣는다. 흑일 때는 금수인 차단점을 빼고, 백일 때는 FORBIDDEN_DEFUSE 점을 더한다. Hex 3-head 논문은 H-search 같은 전술 가지치기가 특정 국면에서 과도한 가지치기를 일으킬 수 있다고 경고한다 ([OpenReview 3HNN](https://openreview.net/pdf?id=BJxvH1BtDS)) [요약]. 따라서 후보를 강제 집합**으로 제한**하는 것보다 **추가**하는 쪽이 기본값이어야 한다. **arXiv 2504.14636 초록 원문**(*When Search Teaches Style*, Ruitong Li et al.)은 9×9 오목과 19×19 바둑에서 "soft reweighting이 hard action restriction만큼 가르친다(합법 수 가지치기가 메커니즘이 아님)"고 보고하며, 동시에 테스트 시 루트 전술 prior를 끄면 잔여 강제 방어율이 오목에서 13.8%→26.3%로 오르지만 prior를 다시 켰을 때(~100%)와의 **온라인 의존 격차가 73.7%p**나 남고(분포 내 +17.3%p vs 구조적으로 새로운 방어 +1.3%p), 따라서 신경망 내재화에만 기대지 않고 **탐색 시점의 전술 prior·솔버 유지가 필수적**임을 시사한다 ([arXiv:2504.14636](https://arxiv.org/abs/2504.14636)) [원문(초록)].

### 안전성 검사: UNKNOWN은 "어려운 수"가 대부분이지만, "안전한 수"로 승격해서는 안 된다

과제 설명에 따르면 TB-V3는 UNKNOWN을 SAFE처럼 통과시킨다. 저장소의 `mcts_v8.py`에도 `root_vct_mode="veto"`에서는 "proven loss(UNSAFE)만 수를 바꾼다"고 적혀 있으며, `_vct2_veto`는 자식마다 `SelectiveSolver`를 새로 생성해 VCT 전치표(TT)를 공유하지 않는다. 또한 `puct_value_v1.py`의 `backup()`은 `exact_leaf`가 `+1/-1`을 돌려줘도 증명 상태를 보존하지 않고 단순 평균 `value_sum / visits`에 희석한다 ([src/analysis/mcts_v8.py](../../../src/analysis/mcts_v8.py), [src/analysis/puct_value_v1.py](../../../src/analysis/puct_value_v1.py)) [원문]. 이 근사의 실제 비용은 저장소에 측정 기록이 있다. H6-5D D2는 표준 예산에서 UNKNOWN이었던 90수를 세 상한 모두 10배(4M 노드)로 다시 검사했다. 결과는 **SAFE 64(71.1%), UNSAFE 1(1.1%), 여전히 UNKNOWN 25(27.8%)**였다. 다만 value 후보 엔진의 수만 따로 보면 **55수 중 23수(41.8%)가 4M에서도 미해결**이었고, 남은 25개의 병목은 호출 수가 아니라 노드 폭발이었다 ([docs/h6-value.md, H6-5D 결과](../../../docs/h6-value.md)) [원문]. 즉 UNKNOWN을 통과시키는 근사는 대개 맞지만, 탐색이 증명하기 어려운 수 쪽으로 집중할수록 확인 불가 영역이 커진다.

외부 근거도 같은 방향을 가리킨다. quintet 리뷰 노트는 "`defender_vcf_depth` is hard-coded to 2"와 "`VCTLAZY`'s resolver can end paths early with `End::Unknown`"을 지적한다. TB-V3와 같은 종류의 근사다 ([quintet PR #132](https://github.com/renju-note/quintet/pull/132)) [원문]. MCTS-Solver는 증명된 승/패($\pm\infty$)를 minimax 규칙으로 역전파하고 증명된 노드를 더 탐색하지 않는다. Lines of Action에서 순수 MCTS 대비 65% 승률을 보고했다 ([Winands et al. 2008](https://staff.ru.is/yngvi/pdf/WinandsBS08.pdf)) [요약]. 후속 연구인 **Implicit Minimax Backups**(Lanctot et al. 2014)는 이 기능을 "오버헤드가 무시할 만해서" 모든 실험에서 켰고, 평균 $Q$와 암묵적 minimax 값 $v^\tau$를 혼합($\hat{Q}_{IM} = (1-\alpha)Q + \alpha v^\tau$)해 좁은 전술 함정이 평균값에 묻히는 현상을 완화했다 ([Implicit Minimax Backups](https://dke.maastrichtuniversity.nl/m.winands/documents/implicit_minimax_CIG2014.pdf)) [요약]. **PN-MCTS**(Doe et al. 2022 / Kowalski et al. 2024, IEEE ToG)는 증명/반증 수(pn/dn)를 PUCT 선택식에 결합해 미해결 전술 분기에 방문을 집중한다 [요약]. Rapfi MCTS는 신경망 평가 **전에** 즉승 검사와 VCF 탐색을 돌린다. 결과가 나오면 노드를 terminal로 고정하고, bound를 위로 전파하며, 최종 선택에서 "Downweight non-proven mate moves"를 한다 ([Rapfi search.cpp](https://raw.githubusercontent.com/dhbloo/rapfi/master/Rapfi/search/mcts/search.cpp)) [원문].

v9 설계로 정리하면 다음과 같다. 노드마다 PROVEN_WIN / PROVEN_LOSS / UNKNOWN을 보존하고, PROVEN_LOSS는 선택에서 빼며, 방문 수가 비슷하면 증명된 SAFE를 우선한다(필요 시 Implicit Minimax 혼합이나 LCB를 별도 단일 변수로 비교). UNKNOWN 루트 후보는 MoHex처럼 방문 임계값을 넘었을 때만 선택적으로 심화한다. MoHex 저자들은 virtual connection·inferior cell 엔진 없이는 MoHex가 "꽤 약하다"고 썼다 ([MoHex 2.0](https://webdocs.cs.ualberta.ca/~mmueller/ps/2013/2013-CG-Mohex2.0.pdf)) [요약]. 심화에 쓸 독립 수단으로는 TSS의 dependency 규칙(gain/cost/rest square 기반, 자식 위협이 부모의 rest square에 의존)과 **df-pn**(Nagai 2002; Kishimoto & Müller의 TT/GHI 처리)이 있다 ([Allis et al. 1993](https://www.researchgate.net/publication/2252447_Go-Moku_and_Threat-Space_Search), [Dependency-Based Search for Connect6](https://www.researchgate.net/publication/300449826_Dependency-Based_Search_for_Connect6)) [요약]. 이를 DBS의 combination 단계 및 공유 VCT 전치표(TT)와 함께 쓴다. h6 D2에서 남은 UNKNOWN의 병목이 노드 폭발이었으므로, 예산을 늘리는 것보다 **방문 노드를 줄이는 정리**(dependency, relevance zone, transposition, df-pn)가 맞는 처방이다. 단 h6 문서가 정리했듯 이런 변경은 같은 예산에서 SAFE/UNKNOWN 결과를 바꾸므로 정확한 가속이 아니라 **엔진 변경**이다 ([docs/h6-value.md](../../../docs/h6-value.md)) [원문].

### 탐색 확장: 리프 VCF는 Rapfi와 ALPHAGOMOKU가 이미 택한 경로다

Rapfi는 리프에서 VCF만 돌리고 VCT는 리프에서 돌리지 않는다. **Rapfi 논문 원문 Appendix A.4**도 "각 리프 노드에서 체스의 quiescence search와 유사하게, 수비자에게 단일 응수만 허용하는 공격수만 보는 VCF 탐색을 적용해 순수 평가 모델이 못 찾는 숨겨진 전술 경로를 찾는다"고 명시한다 ([Rapfi search.cpp](https://raw.githubusercontent.com/dhbloo/rapfi/master/Rapfi/search/mcts/search.cpp), [Rapfi arXiv 2503.13178v1 HTML](https://arxiv.org/html/2503.13178v1)) [원문]. **Gomocup 다운로드 페이지 원문**의 릴리스 노트에 따르면 AlphaGo Zero식 엔진 `ALPHAGOMOKU(MK)`는 `2021 (5.0)`에서 탐색에 VCF 솔버를 넣었고, `2022 (5.3)`에서 Monte Carlo Graph Search + VCF 최적화를, `2023 (5.6.0)`에서 렌주 지원과 함께 VCF 솔버를 alpha-beta 탐색으로 업그레이드했다 ([Gomocup download](https://gomocup.org/download-gomoku-ai/)) [원문]. v9의 확장 정책도 이렇게 나뉜다. 리프에서는 값싼 VCF와 금수 함정(흑의 유일 차단점이 금수)만 terminal로 고정한다. VCT1/VCT2는 방문 임계값이나 불확실성 게이트를 통과한 노드에만 쓴다. Rapfi 논문 Table 3은 MixNet 내부 블록 ablation이고 VCF 단독 Elo ablation은 포함하지 않으므로, 리프 VCF의 이득은 v9 자체의 아레나 측정이 유일한 판정 근거가 된다.

### 신경망 보조 특징·헤드: value net 보조 헤드가 가장 싼 단일 변수 실험이다

**KataGo 논문 원문(arXiv:1902.10565v5 HTML, Section 5.2 Table 2)**은 약 2일 실행(2.5G equiv 20b×256c 쿼리, Main Run 기준선 Elo `1329`, factor `1.00x`)에서 각 구성요소를 제거했을 때 동등 기력 도달에 필요한 **학습 시간 증가 배수**를 보고한다: **Aux Owner and Score Targets 제거 시 Elo `1139` (`1.65x`)**, **Game-specific Features and Opts 제거 시 Elo `1168` (`1.55x`)**, Global Pooling `1153` (`1.60x`), Playout Cap Randomization `1242` (`1.37x`), Auxiliary Policy Targets `1255` (`1.30x`), Forced Playouts & Policy Target Pruning `1276` (`1.25x`), 총 곱 약 `9.1x` ([KataGo arXiv 1902.10565v5 HTML](https://arxiv.org/html/1902.10565v5)) [원문]. 보조 head는 self-play 추론에 쓰이지 않으므로 런타임 비용이 거의 없다. 오목에서는 **Rapfi 논문 원문(arXiv:2503.13178v1 HTML)**이 길이 11 선형 패턴 `N = 397,488`개 코드북과 증분 갱신(`4 × 11` 방향 특징) 기반 `MixNet`으로 Botzone 520개 중 1위·GomoCup 2024 우승·CPU 환경에서 KataGomo 대비 약 +400 Elo를 보고하며(Table 1: `MixNet Small` 47,575 MCTS playouts/s vs `ResNet 4b64f` 1,064; Table 3: `dynamic conv`·`value group` 제거 시 각각 −143/−82 Elo 하락) ([Rapfi arXiv 2503.13178v1 HTML](https://arxiv.org/html/2503.13178v1)) [원문]. 그러나 CNN에 "열린 3/4 평면만 추가"한 단일 변수 ablation은 오목 문헌에서 찾지 못했다. 장기적으로는 15×15 오목 솔버용 **Proof Cost Network(PCN)**(Wu et al., ICLR 2022)처럼 증명 비용을 별도 헤드로 예측하는 방향도 참고할 수 있다 [요약].

TB-V3의 64ch 4-block policy net은 수용영역이 좁다. 그래서 5목 라인 전체, 이중 위협, 재귀 금수 판정을 스스로 합성하기 어렵다. 규칙 엔진이 이미 정확히 계산하는 값을 입력 평면으로 공급하는 것은 KataGo ladder 특징과 같은 논리다. 실험 순서는 세 단계가 적절하다. 먼저 value net에 VCF 존재(이진), moves-to-win, 흑 금수점 지도, 위협 등급 지도를 보조 head로 붙인다. 모두 솔버·규칙 엔진이 노이즈 없이 무료로 라벨을 준다. 다음으로 흑 금수점 평면 1장, 그다음 색×등급 위협 평면 8장을 입력으로 넣는다. 저장소의 `tactical_labels.py`가 이미 `immediate_win`·`forced_loss`·`must_block`·`vcf`·`vct_attack`·`must_defend_vct` 등 증명 기반 라벨을 정의하고 있어 라벨 생성기로 재사용할 수 있다 ([src/analysis/tactical_labels.py](../../../src/analysis/tactical_labels.py)) [원문]. 과거에 visit target으로 policy를 학습하면 반복해서 약해졌다. 따라서 퍼즐·전술 손실은 main policy가 아니라 **별도 보조 head**("VCF 시작점", "방어점 유형")로 격리해야 한다. CLAUDE.md에 따라 이 학습은 `feat/h7-c1` 학습 라인에서 `make_tb_v3_net_agent`를 통해서만 수행한다. 웹·벤치마크·canonical은 동결된 H3/H6 모델을 유지한다.

### 개념 진단: 선형 probe는 회귀 게이트로 쓰되 강도 지표로 쓰지 않는다

McGrath et al.(PNAS 2022)은 AlphaZero 활성에서 체스 개념을 선형 probe로 층별·학습 단계별로 읽어냈다 ([PNAS](https://www.pnas.org/doi/10.1073/pnas.2206625119)) [요약]. Jenner et al.(NeurIPS 2024)은 Leela 활성에서 단순 probe가 2수 뒤 최선수를 특정 퍼즐 국면 집합에서 **92%** 정확도로 예측한다고 보고했다 ([NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/37d9f19150fce07bced2a81fc87d47a6-Abstract-Conference.html)) [요약]. 렌주에 옮기면 진단 대상은 각 점의 금수 여부(재귀 3-3 포함), 위협 등급, 국면 단위 "내 VCF 존재"·"상대 VCF 존재(반드시 방어)"·"상대 VCT1 위협(フクミ手) 존재"가 된다. 새 체크포인트는 "기존보다 probe 정확도가 떨어지지 않음"을 통과해야 받아들인다. 다만 probe 정확도는 개념이 표현되어 있다는 증거일 뿐 사용된다는 증거가 아니다. probe가 대국 강도를 예측한다는 정량 근거도 찾지 못했다. 그래서 probe는 "표현 붕괴 탐지"용 회귀 게이트로만 쓴다. 과거 visit-target 학습이 약해진 원인이 전술 표현 붕괴였는지를 사후에 진단하는 데에도 쓸 수 있다(가설).

### 전술 시험 세트: 인간 범주로 묶고, 정답은 솔버로 다시 검증한다

체스 경험상 유일 정답 테스트 해결률은 대국 강도와 반드시 상관하지 않는다 ([CPW Playing Strength](https://www.ChessProgramming.org/Playing_Strength)) [요약]. 주제별 STS가 상위 엔진 약 10개에서 CCRL/CEGT 순위와 잘 맞았다는 보고는 포럼 일화 수준이다 ([TalkChess](https://talkchess.com/viewtopic.php?p=307947)) [요약]. 따라서 시험 세트는 대국 점수와 반드시 보정해야 한다. 여러 체크포인트와 1×/8× 예산에서 개념 지표와 대국 점수의 순위 상관을 구하고, 상관이 확인된 범주만 게이트로 채택한다.

| 범주 | 인간 출처 개념 | 정답 생성 | 지표 |
|---|---|---|---|
| S1 모양 판정 | pseudothree, 띈 3 3-3, RIF 9.3 "가짜 3-3" | `rules.py` 재귀 판정 | 금수 판정 정확도(probe·특징 검증용) |
| S2 4-3 만들기 | "두 수 4-3", 四三で勝とう, 43각 | VCF/VCT1 솔버, 흑은 금수 재검증 | top-1/top-k, 해결까지 노드 수 |
| S3 VCF·VCT | 四追い, VCT(做杀 포함) | 솔버 증명 수순 | 해결률, 메이트 거리 |
| S4 ミセ手/フクミ手 | 조용한 공격 수 | "수 뒤 VCF 존재 & 수 자체는 4 아님" | top-k, rescue rate |
| S5 四ノビ 음성 시험 | 四ノビは勝ちを消す | 조기 4 뒤 승리 소멸을 솔버로 확인 | blunder rate |
| S6 금수 함정(백) | 抓禁, 一子双禁, 一杀一禁 | 백 VCF에서 흑 유일 응수가 금수 | 해결률 |
| S7 방어점 유형 | 끝/가운데/夏止め/반격 4/반격 VCF/금수 무력화 | 각 후보 뒤 상대 VCF/VCT1 재검사 | 방어 정확도, 반격 4 역효과 국면 |
| S8 UNKNOWN 해소 | (엔진 고유) | h6 D2의 90수 + 4M 재검사 상태 | UNSAFE 회피율, 시간 |
| S9 개국 | 26주형, 5수 후보 10개 | 출처 병기 라벨, 강한 엔진 대조 | 순위 상관 |

모든 수입 문제는 RIF 금수 규칙 아래 솔버로 다시 검증해야 한다. 많은 중국·일본 "五目並べ" 문제와 한국어 "두 수 4-3" 영상은 금수 표기가 없어 자유룰일 수 있다. 오염을 막는 방법은 이렇다. 국면은 실제 대국에서 추출하고, 학습·튜닝에 쓰지 않는 봉인 세트로 둔다. 범주 이름(3수/5수 詰連珠, 四追い, フクミ手, ネライ手)은 東海連珠会가 소개한 NRS 문제집 분류를 **라벨 체계로만** 빌린다 ([東海連珠会 連珠資料](https://tokai-renjukai.pya.jp/siryo/RenjuSiryo.html)) [요약]. 東海連珠会의 3단계 6×6 VCF/VCT 문제는 모양 논리 시험에는 쓸 만하다. 하지만 6×6판이라 전판 탐색 시험은 되지 못한다 ([6x6-Board Renju Problems](https://tokai-renjukai.pya.jp/JirTa2/6x6E.html)) [요약].

## 영상과 문제집은 개념 목록과 범주 이름까지만 쓰고, 국면은 직접 만들어야 한다

영상 쪽은 YouTube 웹 플레이어와 내장 `스크립트 표시` 패널로 직접 확인하되, 약관에 따라 미디어 내려받기·자막 전문 복제·학습 데이터 자동 수집은 하지 않고 관찰된 플랫폼·룰셋·타임스탬프·전술 개념과 스냅샷 검증 사실만 기록한다. 사용자 요청으로 직접 확인한 한국어 실전 영상은 **[테스터훈 오목 장인 초대석](https://youtube.com/playlist?list=PLB99u-hks5rbCNcPfUFkvfEHSXLb77aLU)**(채널: 테스터훈 TesterHoon, 출연: 오목 장인 이종빈 `종빈`) 재생목록의 핵심 **4편**이다 [원문(영상 스크립트·스냅샷 직접 확인)]. *(재생목록의 4번 영상 `0r17Hx-9zWQ` "화월주형"은 아직 메타데이터만 확인, 6번은 아시안게임 관련 무관 쇼츠 `0:41`.)*

### 직접 확인한 장인초대석 4편 요약표

| 편 | 영상 (업로드일 · 길이) | 플랫폼 / 상대 | 확인된 룰셋 | 대국 구성 · 결과 | 스냅샷·스크립트 핵심 확인 전술 (v9 대응) |
|---|---|---|---|---|---|
| **1** | [`Yqs2AjPtqwg`](https://www.youtube.com/watch?v=Yqs2AjPtqwg) (2022-12-17 · `12:51`) | 한게임 오목 (`역천괴` 8위→4위) vs 랭커들 | 15×15 렌주 기반(흑 3-3/4-4/장목 금수, 백 자유) | 실전 4국(백 2승, 흑 1기권승·1승) + 후반 강의 | 막으면서 공격(`01:14`), 백 쌍삼(`02:14`), 날일진 역습(`07:11`), 양수 4-3/4-4(`10:28`), **기역자·니은자·L자·삿갓** 도해(`10:52`), 4연속 VCF 퍼즐(`11:37`) |
| **2** | [`5CrCM_Gw960`](https://www.youtube.com/watch?v=5CrCM_Gw960) (2023-01-14 · `15:08`) | **Yixin `0.6.69`** 데스크톱 AI (제목상 "알파고/알파오") | 15×15 렌주룰(A–O/1–15, 스왑 없음, `VCT`/`VC2`/`Defend` 탑재) | 4국: 종빈 흑 2승(27수·21수), 백 1무(190수)·1승(39수) | 화월(`02:15`)·포월(`06:06`) 무적수 + 삿갓·기역자 동시 구축, 날일진+L자 수비→**190수 판 채우기(장목/공간 고갈)**(`11:34`), **연속 4→3-3 금수 유도**(`12:22~14:15`, `FT-1`) |
| **3** | [`sN7tk2M3YXs`](https://www.youtube.com/watch?v=sN7tk2M3YXs) (2024-07-12 · `28:10`) | 중국 렌주 서버 vs 중국 고수들 | 15×15 렌주룰 + 최신 수순별 스왑 오프닝 룰(흑 4-4 금수 명시) | 4국 전승(흑 3승, 백 1승; 4국 시간패 승) | 변칙 4·5수 스왑 심리전(`03:37`, `09:39`), 띈3 방어 트릭(`11:36`), **15수+ VCF→4-3**(`12:32`), 사각형 수비(`17:50`), 반전 방어+유일수(`18:50`), **7연속 4 VCF**(`21:14`), **4-4 금수 유도 방어**(`24:32`) |
| **4** | [`YKHEwhFotMU`](https://www.youtube.com/watch?v=YKHEwhFotMU) (2026-05-30 · `31:25`) | **`Renju Atlas v1.1.7`** 소개 + 중국 서버 (`JongBin 1426` vs `听闻`, `xx 1224`) | 15×15 렌주룰 + **`Taraguchi-10 20+10 Rated`** (백 6목 이상 승) | 4국 전판 **백 승** (vs `听闻` 2승, vs `xx` 2승) | 26주형 직접 소성·장성(`01:00~02:46`), **4-3 각→4-4 금수 무력화**(`07:44`, `FT-DEF`), **6목 금수 유도**(`08:41`), 간접 유일 방어+4-4 금수화(`15:12`), **양쪽 4-4 금수 봉쇄**(`21:54`, `FT-2`), **6목+3-3 이중 금수**(`29:25`, `FT-2`) |

### 편별 스크립트 · 스냅샷 검증 상세

1. **영상 1 — [`Yqs2AjPtqwg`](https://www.youtube.com/watch?v=Yqs2AjPtqwg)** *(총 84 스크립트 세그먼트 + 5개 스냅샷 확인)*
   - **스냅샷 확인:** 한게임 오목 15×15 UI(`현재 N수`, 제한시간 30초). `01:24`(7수, 편집 자막 `"막으면서 공격"`), `07:11`(94수 중후반, `"중요한 거는 공격을 막는게 중요해요"`), `10:28`(34수, 4국 흑 `역천괴` 1608P vs 백 `건아` 1505P, 양수 착점 미리보기 `"아 어딜 막든 상관 없어요"`), `11:00`(강의용 1-3-5 수순 보드, 중앙 **기역자/니은자** 기본 형태 `"이게 아주 강력한..."`), `11:46~11:57`(64수 실전형 보드 위 흑 4연속 VCF 퍼즐).
   - **전술 요약:** `01:14~01:31` 방어와 공격 동시 형성(가불기), `01:48~02:14`·`02:54` 백의 3-3(쌍삼) 전법, `03:25~03:35` 흑선 유리 vs 금수 제약 대비, `07:11~07:41` 날일진 기반 역습 전환, `07:56~08:03` 흑 적극 공세·백 수비 기조, `10:18~10:44` 양수(어딜 막든 4-3/4-4), `10:52~11:15` 기본 강력 공격 모양(**기역자·니은자·L자·삿갓**), `11:37~12:06` 4연속 강제수(VCF) 풀이.

2. **영상 2 — [`5CrCM_Gw960`](https://www.youtube.com/watch?v=5CrCM_Gw960)** *(총 112 스크립트 세그먼트 + 5개 스냅샷 확인)*
   - **스냅샷 확인:** Windows 데스크톱 **`Yixin` (`0.6.69`)** UI(15×15 A–O/1–15 보드, 좌측 `VCT`/`VC2`/`Defend` 툴바, 우측 `DEPTH`/`TIME`/`NODE`/`EVALUATION` 로그). `02:15`(1국 4수 `1-H8, 2-H9, 3-I9, 4-G7` **화월**, `NODE: 3M`, `EVALUATION: -121`, `"100% 무조건 이기는 무적수"`), `04:53`(1국 18수 구간, `EVALUATION: -10000 :-(`, `"이번에도 여기다 4를 칠 거예요"`), `06:06`(2국 6수 `1-H8, 2-I9, 3-I7, 4-G9, 5-J7, 6-H10` **포월**, `NODE: 10M`, `EVALUATION: -30`, `"승률 45%"`), `11:34`(3국 **190수** 전판 충만, `NODE: 9M`, `EVALUATION: -50`, 무승부 전개), `13:52`(4국 **39수** F3 착점 직후 `DEPTH: 2-2`, `EVALUATION: -10000 :-(`, 흑 Yixin 3-3 금수 함정 패배 인정).
   - **전술·AI 관찰 요약:** 흑 1·2국에서 **화월**(삿갓 2개 동시 형성→연속 4→4-3, 27수 승)과 **포월**(삿갓+기역자 동시 구축, 21수 승) 무적수로 Yixin 10M 노드 계산을 즉시 붕괴. `06:38`에 패배를 인지한 AI가 의미 없는 4(스팸 체크)를 던지는 경향을 지적. 백 3국(`07:10~11:57`)은 AI 흑의 우월/운월 무적수에 **날일진 + L자**와 `08:41~09:21` 4-3 함정 유일수 방어로 맞서 **190수 판 채우기(장목 금수·공간 고갈 유도)** 무승부 달성. 백 4국(`11:57~14:15`)은 의도적으로 AI의 4를 유도한 뒤 연속 4로 **흑의 유일 방어점을 3-3 금수 자리로 강제(`FT-1`)**해 39수 승.

3. **영상 3 — [`sN7tk2M3YXs`](https://www.youtube.com/watch?v=sN7tk2M3YXs)** *(총 214 스크립트 세그먼트 + 6개 스냅샷 확인)*
   - **스냅샷 확인:** 중국 렌주 온라인 서버 15×15 보드(대나무·수묵 배경, 좌측 `New game`/`Swap`/`Draw`/`Undo`/`Resign`, 하단 기보 탐색 버튼, 우측 영문·중문 로그 `Swapped` 등). `02:33`(서버 UI·스왑 로그), `03:46`(1국 4수 착점 `"그중에서 4수가 정말 중요해요"`), `09:07`(1국 승리 직전 가로 4열 붉은 강조 `"무조건 막아야지 어떡할 거야"`), `16:43`(3국 초반 `"백돌이 두는 자리는 여기가 정답이긴 해요"`), `21:30`(3국 7연속 VCF 중 상단 가로 띈4 붉은 강조 `"띈 4를 칩니다"`).
   - **전술 요약:** `00:25~02:08`·`04:55~05:49` 최신 국제대회 수순별 스왑 룰(1~5수 스왑 공방)과 `02:09~02:33`·`03:37~04:25`·`09:39~10:42` 변칙 4·5수("사파 픽")로 상대 장고·스왑 심리전 유도. `07:06~08:11` 넓은 포석 양면 수비/공격, `08:59~09:14` 맞4 연타→4-3, `11:36~11:52` 띈3 맞대응 방어 트릭, `12:32~14:35` 띈4 압박→15수+ VCF→4-3(2국 백 승), `17:50~18:10` 백 사각형 수비, `18:50~19:35` 정석 반대쪽 방어 함정과 흑 유일수, `21:14~21:55` **7연속 4 VCF**(`4→띈4→4→띈4→4→4→4`, 3국 흑 승), `24:32~26:42` 상대 백의 집요한 **4-4 금수 유도**를 흑이 정밀 회피한 뒤 양쪽 4-3 압박으로 시간패 승(4국).

4. **영상 4 — [`YKHEwhFotMU`](https://www.youtube.com/watch?v=YKHEwhFotMU)** *(총 322 스크립트 세그먼트 + 5개 스냅샷 확인)*
   - **스냅샷 확인:** `00:00`(4국 선공개 — 중국 서버 헤더 **`#135678 Taraguchi-10 20+10 Rated`**, 우측 패널 `Opening Rule: Taraguchi-10`, `Time Delay: 00:00:10`, `Time for Game: 00:20:00`, `Time per Move: 00:03:00`, `Opening: (3,4,5) (1,2)`, `JongBin 1426` 백 vs `xx 1224` 흑, 좌측 `Pass` 버튼 추가), `01:00`·`01:51`(웹 **`Renju Atlas`** `renjuatlas.com/ko`, `v1.1.7`, 2수 직접/간접 선택과 `유성(d13)` 등 26주형 유불리 화면), `08:57`(1국 vs `听闻` 3회 스왑 로그 + 중앙 상단 6목 금수 형성), `21:24`(2국 vs `听闻` 종료 직전 상단 14행 교차점에 붉은 화살표로 흑 4-4 금수 지점 표시, `"3 3 이렇게 하나씩 있죠"`).
   - **전술 요약:** `00:53~02:46` `Renju Atlas`로 26주형("성"=직접 일직선 계열, "월"=간접 대각선 계열)과 초보 균형 주형 `소성`·`장성` 소개. 실전 4국(전판 백 승)은 고수 Taraguchi-10 대전에서 **금수 전술의 전체 스펙트럼**을 보여 준다:
     - 1국(`03:14~09:24` vs `听闻`): 소성/장성 정석 비틀기(`04:51`), 흑 사각형 형태 주의(`05:58`), 대각선 커트·"죽음의 H 모양"(`06:35`, `08:32`), **`07:44~08:11` 띈4로 흑의 4-3 각을 4-4 금수로 변환해 무력화(`FT-DEF`/`DF-FD`)**, `08:41~09:19` 띈4·4 연타로 **6목(장목) 금수 유도 승**.
     - 2국(`09:25~21:41` vs `听闻`): `11:25~11:43` 4→띈4 선점 후 방어(`DF-CF`), `15:12~16:58` 띈4로 흑 4-3/4-4를 4-4 금수화한 뒤 간접 유일 방어로 생존, `19:17~19:29` 백 장목(6목+) 승리 규칙 설명, `20:48~21:35` `띈3→띈4→띈4`로 **4-4 금수 유도 승**.
     - 3국(`21:44~24:17` vs `xx`): 협개월 신형 트릭(`21:54~22:52`) 후 `23:22~24:12` `3→띈3→유도수→띈4→띈4→4`로 **어딜 막든 4-4 금수(`FT-2` 양쪽 금수 봉쇄)** 완승.
     - 4국(`24:18~30:40` vs `xx`): 장성 30수 정석전(`26:29`) 뒤 `27:27~27:59` 6목·4-4 금수 강제 수비, `29:25~30:38` `4→3→4→3→띈4`로 **6목 + 3-3 이중 금수 유도(`FT-2`)** 완승.

- **v9 설계 시사점 (4편 종합):** ① **Taraguchi-10** 실전에서는 초반 5수 스왑과 비틀기(`소성`·`장성`·`협개월`)가 핵심이며, ② 실전 백의 주력 승리 수단은 단순 4-3이 아니라 **띈4를 이용한 4-3 무력화(`FT-DEF`)**, **6목·4-4·3-3 단일/이중 금수 유도(`FT-1`/`FT-2`)**, 그리고 190수 장목/공간 고갈 수비다. ③ 7연속 4 VCF(`sN7tk2M3YXs`), 띈3/반전 유일 방어(`DF-GAP`/`DF-CF`), 기역자·삿갓 동시 형성(`AT-VCT1` 전단계 모양)은 S2–S7 시험 범주와 직결된다.

그 외 확인된 교육 지향 시리즈는 일본어 「連珠きほんのき」 STEP1~3(剣先 → 四三 → 珠型交替打ち → ソーソロフ8 순서, [STEP1-7](https://www.youtube.com/watch?v=3x17nr8-EkA), [STEP3-1](https://www.youtube.com/watch?v=nSt7bGCdJcQ)), 「連珠講座」 초심자~중급편, 그리고 B站 「连珠之魂」의 兰志仁 「五子棋课堂」이다. 兰志仁 시리즈는 규칙 → VCT/VCF 용어 → 基本杀型 → 정석 → 八卦阵 방어진 파훼 순으로 구성된다 ([小知识课堂7](https://www.bilibili.com/video/av13807668/), [八卦阵](https://www.bilibili.com/video/BV1eJ411e7nM/)) [요약]. 한국어 쪽에서 강사 경력이 확인되는 채널은 대한오목협회 공인 6단이 운영한다고 소개된 "오목랭커" 정도다 ([오목랭커](https://www.youtube.com/channel/UCfDzm0_ha0fVi3355WdVKaA)) [요약]. 나머지는 "두 수 4-3" 문제풀이형 영상이 대부분이고 채널명과 룰셋을 확인하지 못했다. 언어와 관계없이 교육 순서는 규칙 → 기본 모양 → 4-3 → VCF → VCT → 주형·정석 → 방어 → AI 복기로 거의 같다. 위 시험 범주 S1~S9의 순서도 이를 따른 것이다.

이용 범위는 YouTube 약관이 정한다. 약관은 사전 서면 허가 없이 로봇·스크레이퍼 등 자동화 수단으로 서비스에 접근하는 것을 금지한다. 서비스가 명시적으로 허용하거나 권리자가 허락한 경우 외의 다운로드·복제·배포도 금지한다 ([YouTube Terms](https://www.youtube.com/terms), [YouTube Terms (CA)](https://www.youtube.com/static?gl=CA&template=terms)) [요약, 지역판·보관판 기준]. API 정책도 API를 통한 콘텐츠 다운로드를 금지한다 ([YouTube API Developer Policies](https://developers.google.com/youtube/terms/developer-policies?authuser=7)) [요약]. 그러므로 적절한 범위는 다음과 같다. 사람이 영상을 보고 제목·URL·타임스탬프·다루는 개념을 기록한다. 영상 속 문제 국면은 손으로 좌표를 다시 입력하고 출처를 적은 뒤 솔버로 검증해 회귀 시험에 쓴다. 영상·자막·썸네일 자동 수집, 프레임에서 기보 자동 추출, 해설 문장 복제, 수집물의 학습 데이터 사용은 부적절하다. 坂田吾郎의 책과 NRS 詰連珠 문제집도 저작물이다. 문제를 통째로 옮기기보다 범주 이름과 개념 정의만 인용하고, 실제 국면은 자기 대국에서 추출해 솔버로 라벨링하는 것이 안전하다. Renju Puzzles(RenjuNet 대회 기보에서 자동 생성, [renju-puzzles](https://renju-puzzles.readthedocs.io/))와 東海連珠会 문제의 라이선스는 확인하지 못했다. CLAUDE.md 규칙대로 RenjuNet 유래 데이터는 `data/`·`runs/` 밖에 커밋하지 않는다. 손으로 옮긴 영상 국면도 같은 방식으로 다루는 것이 일관된다. 한국 저작권법상 기보·국면 자체의 저작물성은 이번 조사 범위 밖이었으므로, 이 절은 법률 판단이 아니라 실무 지침이다.

## 결론

이 조사가 바꾼 가장 큰 이해는 이것이다. 인간 렌주 이론의 "조용한 위협"(フクミ手·做杀·ミセ手)은 TB-V3가 VCT1/VCT2라는 이름으로 이미 찾고 있는 대상이다. 따라서 v9의 과제는 새 개념을 배우게 하는 것이 아니라, **이미 계산하는 개념이 후보 집합과 트리에서 버려지지 않게 하는 것**이다. 휴리스틱 20개 밖의 차단점, 깊이 밖의 조합 위협, UNKNOWN으로 끝난 검사가 지금 개념이 새는 세 지점이다. 각각 강제 포함 집합, dependency·relevance zone 기반 심화, 3값 증명 상태로 막을 수 있다. h6 D2 기록은 UNKNOWN 대부분이 "어려운 SAFE"였지만 탐색이 집중할수록 미해결이 41.8%까지 늘어난다는 점을 보여 준다. 그러므로 v9의 첫 측정은 "UNKNOWN 비율과 그 해소 결과"를 아레나 점수와 함께 기록하는 것이어야 한다.

두 번째 시사점은 근거의 비대칭이다. 탐색 쪽 처방은 Rapfi 소스·논문(Appendix A.4), `ALPHAGOMOKU` 릴리스 노트, RIF 9.2/9.3·日本連珠社·百度百科 원문, `arXiv:2504.14636`(온라인 의존 격차 73.7%p), 그리고 이 저장소의 측정(`h6 D2`, `puct_value_v1.py`, `threat_planning.py`)이라는 **[원문]** 근거를 확보했다. 반면 신경망 쪽 처방(위협 평면, 보조 헤드, probe)은 KataGo Table 2 원문(`1.65x` / `1.55x`)이 바둑 기준으로는 확인됐지만 오목·렌주 단일 변수 ablation은 여전히 확인되지 않았다. 설계 문서는 이 차이를 우선순위에 반영해야 한다. 아직 [요약]으로 남은 원문(Allis 1993 전문, Winands 2008 전문, 東海連珠会 PDF, 百度百科 追下取胜, rifchina 9114)은 사양 확정 전에 확인해야 하며, 그 전까지 해당 수치는 가설로 다룬다.
