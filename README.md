# DimTune

**고차원 데이터 분석의 진입장벽을 낮추는 강화학습 기반 차원 축소 자동 튜닝**

비전문가도 고차원 데이터를 손쉽게 분석할 수 있도록, (데이터셋 × 기법 × 파라미터) 사전 계산 캐시로부터 **오프라인 강화학습(CQL)** 으로 전이 가능한 튜닝 정책을 학습하고, **LLM으로 자연어 의도를 품질 지표 가중치로 변환**하여 의도에 맞는 차원 축소를 자동 수행하는 시스템입니다.

> 팀 DimforAll · 참빛설계 문제해결형 과제

## 핵심 아이디어

1. **사전 계산 캐시 = 오프라인 RL 데이터셋**: 그리드 위 (기법, 파라미터) 조합의 임베딩·품질 지표를 캐싱하면, 실환경 상호작용 없이 대량의 (s, a, r, s′) 전이를 합성할 수 있습니다.
2. **의도 조건부 정책**: 상태에 지표 가중치 w를 포함하고 학습 시 무작위화 → 하나의 정책이 임의 의도에 대응합니다.
3. **전이**: 데이터셋 메타피처를 상태에 넣어 학습하므로, 새 데이터셋에서는 재탐색 없이 몇 스텝 만에 좋은 설정에 도달합니다 (BO 대비 sample efficiency 비교).
4. **안전한 LLM 활용**: LLM은 정의된 지표들의 **가중치만** 산출 — 검증 가능하고, 실패 시 규칙 기반/슬라이더 폴백.

## 저장소 구조

```
docs/            PLAN.md(실행 계획) · DESIGN.md(기술 설계) · RELATED_WORK.md(관련 연구)
src/dimtune/
  data/          데이터셋 로더(sklearn 내장 + OpenML 카탈로그 18종) + 전처리
  dr/            PCA·UMAP·t-SNE·PaCMAP 통합 래퍼 + 이산 탐색 공간 (112설정)
  metrics/       Trustworthiness·Continuity·KNN 정확도·거리 상관 + 의도 가중 보상
  cache/         (dataset, method, params) → 임베딩+지표 캐시
  rl/            메타피처·상태 표현 / 그리드 튜닝 환경 / 이산 CQL 에이전트 / 롤아웃·하이브리드
  intent/        자연어 의도 → 지표 가중치 (LLM + 규칙 기반 폴백)
  baselines/     랜덤 서치 · Optuna TPE(BO) (+ RL warm-start 하이브리드)
  viz/           결과 시각화: 모델 비교 · 데이터 분석 · 군집 설명
    assets/      viz.js·viz.css(패널 렌더링, 스튜디오·리포트 공용) + studio.*(조작 UI)
api/             FastAPI ML 서버 — 스튜디오 페이지(/) + /intent, /analyze, /report, /api/*
scripts/         precompute → train_cql → evaluate_transfer → visualize 파이프라인
tests/           pytest 스모크 테스트
```

## 시작하기

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[full,api,dev]"     # 또는: pip install -r requirements.txt
pytest                                # 스모크 테스트
```

### 파이프라인 실행

```bash
# 0) OpenML 데이터셋 18종 다운로드 (의료·센서·이미지·음성·텍스트, 로컬 캐시됨)
python scripts/fetch_datasets.py
python scripts/fetch_datasets.py --names har usps isolet   # 일부만

# 1) 그리드 사전 계산 (캐시 채우기) — sklearn 내장·OpenML 이름 혼용 가능
python scripts/precompute.py --datasets digits wine breast_cancer
python scripts/precompute.py --datasets har usps satimage texture

# 2) 캐시로부터 CQL 오프라인 학습
python scripts/train_cql.py --datasets digits breast_cancer --updates 5000

# 3) 학습 미사용 데이터셋에서 전이 성능 평가 (vs BO, 랜덤) — best-so-far 곡선까지 기록
python scripts/evaluate_transfer.py --holdout wine --budget 20

# 3-1) 전체 LODO 평가: 9종을 차례로 홀드아웃 + 의도 4종 (논문용 본 실험)
python scripts/evaluate_lodo.py                      # → experiments/lodo_results_v2.json
python scripts/summarize_lodo.py --in experiments/lodo_results_v2.json --out experiments/LODO_REPORT_v2.md
#      v1 근사 재현(ablation): --train-start pca --eval-start pca --reward-norm none --step-cost 0 --no-interaction

# 3-2) 메타피처 ablation: φ(X)를 0으로 만든 정책과 비교 (전이의 출처 검증)
python scripts/ablate_metafeatures.py --holdouts wine satimage har

# 4) 스튜디오 실행 → 브라우저에서 http://localhost:8000
uvicorn api.main:app --reload

# 5) (또는) 결과 리포트를 파일 하나로 생성
python scripts/visualize.py --dataset wine --intent "군집이 잘 보이게 해줘"
```

## 결과 시각화

같은 패널을 두 가지 방식으로 봅니다. **화면은 하나이고, 렌더링 코드도 하나입니다**
(`src/dimtune/viz/assets/viz.js` · `viz.css` — 스튜디오는 HTTP로 불러오고, 리포트는
같은 파일을 인라인합니다). 배경은 흰색 단일 테마입니다.

### 1) 스튜디오 — 한 페이지에서 조작

```bash
uvicorn api.main:app --reload    # → http://localhost:8000
```

화면은 4구역 구조입니다.

```
┌────────────────── 상단 바: 데이터 요약 · RL 예측 한 줄 · 진행률 ──────────────────┐
│ A 모델 입력          │  B 차원 축소 결과 (크게)            │ D 로컬 탐색          │
│  데이터 (내장/CSV)   │   선택된 설정의 임베딩 산점도        │  D1 결과 상세        │
│  의도 → 가중치 w     │   기본/핵심–주변 보기 · 색 기준      │   담은 설정 카드     │
│  비교 범위 · RL 예측 │   드래그 확대 · 호버 · 군집 라벨     │   + 정책 선호도       │
│  [분석 실행]         │  ── 후보 설정 필름스트립 ──          │  D2 설정 매트릭스    │
│ C 설정 평가          │   클릭 = 위 그림 전환 · ＋담기 = D로 │   공유 파라미터 upset │
│  지표별 분포 히스토그램│   RL 예측 = 빨간 테두리 + 배지      │  D3 파라미터 분포     │
│  (드래그 = 범위 필터) │  ── RL 탐색 경로 (번호 칩) ──       │   히스토그램          │
└─────────────────────┴────────────────────────────────────┴──────────────────────┘
```

**A 모델 입력** — 실행 전에 정하는 값: 데이터셋(내장/OpenML/CSV 업로드), 자연어 의도
(→ 지표 가중치 w, 슬라이더로 직접 조절도 가능), 비교할 기법과 기법당 후보 수,
**RL 예측** 사용 여부. **차원축소 파라미터 조정**에서 그리드 위 설정을 직접 추가할 수도 있습니다.

**B 차원 축소 결과** — 선택된 설정의 임베딩이 크게 그려집니다 (군집/실제 라벨/이웃
보존율 색 기준, 핵심–주변 보기, 드래그 확대). 실행 직후에는 **RL 정책이 예측한
설정**이 먼저 보입니다. 그림 아래 **후보 필름스트립**은 모든 후보를 보상순으로
나열합니다 — 모두 같은 점을 같은 색으로 그린 실제 임베딩이라 달라지는 건 배치뿐이고,
테두리 색은 기법입니다. 셀을 클릭하면 위 그림이 그 설정으로 바뀌고, **＋담기**를
누르면 로컬 탐색(D)에 담깁니다. 학습된 CQL 정책이 있으면:

- **빨간 테두리 + "RL 예측" 배지** — 정책이 현재 의도 w에 대해 예측한 설정
- **RL 탐색 경로** — 정책이 그 결론에 도달하기까지의 그리드 워크가 번호 달린 칩으로
  나열되고, 칩을 누르면 그 단계의 설정을 볼 수 있습니다
- 다른 설정을 보는 중이면 예측으로 돌아가는 안내 바가 뜨고, 가중치 슬라이더를
  움직이면 예측이 **자동으로 다시 계산**됩니다 (디바운스)

**C 설정 평가** — 후보들이 보상 R과 4개 지표에서 어떻게 분포하는지 (2열 히스토그램,
값 눈금과 개수 축 포함).
**드래그하면 그 범위의 설정만** 스트립에 남고(나머지는 흐려짐), 클릭하면 해제됩니다.

> 화면은 **세 열 모두 스크롤 없이** 한눈에 들어오도록 맞춰져 있습니다. 조작하는
> 것(입력·버튼·필터)과 읽는 것(그림·수치)만 남기고 안내 문장은 두지 않았습니다 —
> 설명이 필요한 해설은 **자세히 오버레이**와 정적 리포트 쪽에 있습니다
> (`viz.js`는 두 곳이 공유하므로, 스튜디오에서만 CSS로 가립니다).
>
> 양쪽 레일(A·C / D)은 섀시 색을 깔고 가운데 열만 흰 작업면으로 두어, 조작부와
> 결과를 색으로 가릅니다. 남는 높이는 각 열의 주인공이 흡수합니다 — C의 히스토그램,
> 가운데 산점도, D1의 설정 트레이. 바닥에 빈 공간이 남지 않습니다.

**D 로컬 탐색** — ＋담기로 담은 설정이 모이는 곳. 실행 직후 **RL 예측 · 보상 최대 ·
차순위**가 자동으로 담겨 3개로 시작합니다 — D2 매트릭스는 설정이 2개 이상이어야
의미가 생기므로, 첫 실행마다 비어 있으면 고장난 것처럼 읽히기 때문입니다:

| 구역 | 내용 |
|---|---|
| **D1 결과 상세** | 설정 카드(4장까지 스크롤 없이): 썸네일 · 보상 R · 지표 4종 · **정책 선호도**(상태 가치 V) 막대 |
| **D2 설정 매트릭스** | 담긴 설정들이 어떤 (기법·파라미터 값)을 공유하는지 점-선 매트릭스 |
| **D3 파라미터 분포** | 필터 통과 후보 전체에서 파라미터 값별 개수, 담긴 설정은 진하게 |

D1의 **자세히 (군집 설명)** 버튼은 전체 분석 스택(군집별 대표 변수 · 핵심–주변 보기 ·
모델 비교 · 데이터 분석)을 오버레이로 엽니다 — 정적 리포트와 같은 렌더링 코드입니다.

가중치 재계산은 서버의 `weighted_reward`와 같은 공식이어야 하므로, 두 구현이
어긋나지 않는지 테스트로 고정해 두었습니다 (`tests/test_viz.py::test_reward_parity_with_javascript`).

### 2) 리포트 — 파일 하나로 저장·공유

```bash
# sklearn 내장 · OpenML 카탈로그 이름
python scripts/visualize.py --dataset digits --intent "군집이 잘 보이게 해줘"

# 내 CSV — 컬럼명이 그대로 군집 설명의 변수명이 됩니다
python scripts/visualize.py --csv mydata.csv --label-column target

# 학습된 CQL 정책이 추천을 고르게 하고, 전이 실험을 탐색 효율 패널로 붙이기
python scripts/visualize.py --dataset wine \
    --policy models/cql_policy.pt --transfer transfer_wine.json
```

서버 없이 열리는 단일 HTML이라 그대로 메일·슬랙으로 보내도 됩니다.

### 패널 구성 (두 방식 공통)

| 섹션 | 답하는 질문 | 형태 |
|---|---|---|
| 추천 결과 | 어떤 기법·파라미터가 왜 뽑혔나 | 보상 R 히어로 + 지표 4종 타일 + 의도 가중치 |
| **모델 비교** | 후보들이 어느 지표에서 갈리나 | 지표별 점 그래프(스몰 멀티플) + 후보별 임베딩 썸네일 + 전체 표 |
| 탐색 효율 | RL이 BO·랜덤보다 몇 스텝 빨리 도달하나 | best-so-far 곡선 (`--transfer` 있을 때만) |
| **군집 설명** | 저 덩어리는 *무엇*이고, *믿어도 되나* | 대화형 산점도(군집/실제 라벨/이웃 보존율) + **핵심–주변 보기** + 군집별 대표 변수 카드 |
| **데이터 분석** | 이 결과를 어디까지 믿을까 | 샘플·차원·95% 분산 차원·ARI, 클래스 분포, 지표 해설 |

설명 가능성의 핵심은 두 가지입니다.

- **군집별 대표 변수** — 각 덩어리의 원본 변수 평균을 전체 평균과 비교해 표준편차
  단위 효과크기로 보여줍니다 (예: wine C0 = `proline +1.06`, `flavanoids +0.93`).
  발산형 색(파랑=평균 이하, 빨강=평균 이상)으로 부호를 인코딩합니다.
- **이웃 보존율(per-point)** — 원본에서의 k-최근접 이웃 중 투영 후에도 이웃으로
  남은 비율입니다. Trustworthiness·Continuity가 전체 평균으로 뭉개는 정보를
  점 단위로 분해해, *그림의 어디가 거짓말인지*를 색으로 드러냅니다. 절반 이상을
  잃은 점이 25%를 넘으면 경고 박스가 뜹니다.
- **군집 핵심도(per-point)** — 원본 공간에서 자기 군집 중심까지의 거리를 가장 가까운
  다른 군집 중심까지의 거리와 비교한 값입니다 (실루엣과 같은 발상, 중심 기반이라
  O(n·k·d)). 0.5가 경계이고, 그 아래는 원본에서 다른 군집에 더 가까운 점입니다.
  핵심–주변 보기의 크기·투명도가 이 값이고, 30%를 넘으면 경고합니다.
  고차원에서 거리가 몰리므로 인코딩은 관측 범위로 늘려 쓰고 그 범위를 범례에 적습니다.

시각화 규칙(색·형태)은 `src/dimtune/viz/palette.py`에 한 곳으로 모아 두었고,
범주형 8색은 흰 배경(`#ffffff`) 기준으로 색각 이상 분리도까지 검증한 값입니다.
색만으로 정보를 전달하지 않도록 모든 차트에 직접 라벨과 **표 보기**가 함께 있습니다.
기법은 어느 패널에서나 자기 색을 유지하고, 썸네일 색 기준은 세션 내내 고정이라
후보를 옮겨 다녀도 색이 다시 칠해지지 않습니다.

### API 예시

```bash
curl -X POST localhost:8000/intent -H 'Content-Type: application/json' \
     -d '{"text": "군집이 잘 보이게 해줘"}'
# → {"weights": {"trustworthiness": ..., "knn_accuracy": ..., ...}}

curl -X POST localhost:8000/analyze \
     -F file=@mydata.csv -F intent_text="군집이 잘 보이게" -F label_column=target
# → 기법·파라미터·품질 지표·2D 임베딩 반환

curl -X POST localhost:8000/report \
     -F file=@mydata.csv -F intent_text="군집이 잘 보이게" -F label_column=target \
     -o report.html
# → /analyze와 같은 튜닝 결과를 HTML 리포트 파일로 반환
```

스튜디오가 쓰는 JSON API (`GET /docs`에서 직접 호출해볼 수 있습니다):

| 엔드포인트 | 역할 |
|---|---|
| `GET /api/catalog` | 데이터셋 목록 · 탐색 그리드 · 색 토큰 · 정책 존재 여부 |
| `POST /api/session` | 데이터셋 선택/업로드 → 세션 id (전처리된 데이터가 서버에 상주) |
| `POST /api/candidates` | 이번 실행에서 비교할 (기법, 파라미터) 목록 |
| `POST /api/evaluate` | 설정 1개 → 지표 · 보상 · 썸네일 |
| `POST /api/explain` | 설정 1개 → 산점도 · 군집 설명 |
| `POST /api/recommend` | 학습된 CQL 정책의 선택 |
| `POST /api/policy` | RL 예측 묶음: 정책의 그리드 탐색 궤적 + 예측 설정 + 후보별 선호도 (1 − V(s)). `mode="hybrid"`면 RL warm-start → BO |

세션은 인메모리이고 최근 8개만 유지합니다 — 단일 노드 ML 서버 전제입니다.

## 로드맵

- [x] 1단계: 데이터 파이프라인 · DR 래퍼 · 품질 지표 · 캐싱 (본 코드)
- [x] 1단계: OpenML 고차원 데이터셋 18종 카탈로그 + 로더 (`scripts/fetch_datasets.py`)
- [x] 2단계(골격): 상태·행동·보상 설계, CQL 에이전트, BO 베이스라인
- [x] 결과 시각화: 스튜디오 페이지(`/`) + 단일 HTML 리포트(`scripts/visualize.py`, `/report`)
- [x] 2단계(실험 1차): 9개 데이터셋 전체 그리드 사전 계산(46설정×9), no-op 마스킹 행동으로
      CQL 학습(16,000 전이 · 30,000 업데이트), wine 홀드아웃 전이 평가 (`transfer_wine.json`)
      — ⚠️ 이때 보고한 "RL 4스텝 vs BO 11스텝"은 **단일 홀드아웃·균등 가중치 1건**이며
      전체 LODO에서는 재현되지 않습니다 (아래 항목과 `experiments/FINDINGS.md` 참고)
- [x] 스튜디오 개편: PromptAid류 4구역(모델 입력 / 설정 브라우저 / 설정 평가 / 로컬 탐색),
      RL 예측·탐색 경로·정책 선호도 표시, `/api/policy`
- [x] **2단계(M2 본 실험): 전체 LODO 전이 평가** (`scripts/evaluate_lodo.py`) — 9개
      데이터셋을 차례로 홀드아웃(정책은 매번 나머지 8개로 재학습 · 학습 시드 3개),
      의도 4종(uniform·cluster·local·global) × 탐색 시드 5개로 RL · 하이브리드 ·
      BO(TPE) · 랜덤 비교. 결과 (`experiments/FINDINGS.md`):
      - **RL의 이점은 k=2–3회 평가 구간에 국한** (정규화 품질 0.847 vs BO 0.816 ·
        랜덤 0.798). k=10 이상에서는 BO·랜덤이 추월 (k=20: RL 0.908 vs BO 0.976)
      - 원인: 46설정 그리드에서 예산 20회면 랜덤이 전체의 43%를 훑어 **sample
        efficiency 비교 자체가 성립하지 않음** → 그리드 확장이 후속 과제 1순위
      - **하이브리드(RL warm-start → BO)가 전 구간 우세** (k=3 0.845 · k=20 0.956)
        — 설계 문서가 "리스크 폴백"으로 적어둔 모드를 기본 모드로 승격해야 함
      - RL 실패는 `global`(거리 상관) 의도에 집중 — 정책이 "global이면 PCA 유지"를
        학습해 저차원 3종에선 즉시 최적이지만 고차원 4종에선 크게 미달
      - G2: PCA 기본값 대비 **+9.76%** (최대 +50.1%, mnist/cluster), 3기법 기본값 중
        최선 대비 +0.44% — 기준선 정의에 따라 결론이 갈리므로 양쪽 모두 보고
- [x] **메타피처 ablation** (`scripts/ablate_metafeatures.py`) — φ(X)를 0으로 만든 정책과
      동일 조건에서 36개 쌍대 비교(9 홀드아웃 × 의도 4종). **메타피처가 이기지 못함**
      (AUC 평균 −0.023, 10승 8무 18패) → 현재의 이점은 전이가 아니라 "의도별 좋은
      기본값 암기"에 가까움. PLAN §4가 지목한 리스크가 실제로 발생 (학습 시드 1개 기준)
- [x] 예산 구간 재분석 (`scripts/analyze_budget.py`) — 저장된 곡선에서 k=1·2·3·5·10·20
      시점 정규화 품질을 뽑아 주장 가능한 구간을 특정 → `experiments/BUDGET_SWEEP.md`
- [x] **RL v2 코드 개정** (`docs/DESIGN.md` §9-10) — 아래 후속 과제 ①~④ + 보상 설계 결함을
      한 번에 수정. 각 수정은 `scripts/train_cql.py` 플래그로 개별 ablation 가능:
      그리드 46 → 112설정(PaCMAP 추가) · STAY를 COMMIT(종료) 행동으로 복원 · 보상을
      best-so-far 개선 − 평가 비용으로 교체(v1 보상은 누적 시 마지막 위치 R_T가 섞여
      potential-based 불변성이 깨져 있었음) · 데이터셋별 그리드 min–max 보상 정규화 ·
      φ(X) 고정 스케일링 + w⊗φ 상호작용 항 · 무작위 시작 · 하이브리드 공용 구현
      (`dimtune.rl.rollout`, `/api/policy` `mode="hybrid"`).
      **v2 LODO 재실험은 아직** — 9종 데이터셋의 112설정 사전 계산이 선행되어야 함
- [ ] **2단계(후속) — M2 결과가 지목한 순서대로** (코드는 v2에 반영, 실험 검증 대기):
      ① 탐색 그리드 확장(46 → 100+설정: UMAP 6×5 전체 · t-SNE 5×3 · PaCMAP 추가)
      — 현재 그리드로는 어떤 탐색기도 차별화되지 않으므로 모든 후속 비교의 전제
      ② 하이브리드를 기본 추천 경로로 승격 (스튜디오 "RL 예측" → RL warm-start BO)
      ③ `global` 의도 실패 수정 (w ⊗ φ 상호작용 항 또는 의도별 정책 헤드)
      ④ 시작 설정 무작위화 — 항상 PCA 출발이 k=1 품질을 0.303에 고정시키고
      정책을 PCA 근방으로 편향시킴
- [ ] 3단계: LLM 의도 추출 고도화, React 이식(스튜디오 패널 → 컴포넌트, 산점도 → deck.gl), Spring Boot 통합
- [ ] 4단계: 비전문가 사용자 평가, 논문 작성

자세한 일정·설계 근거는 [docs/PLAN.md](docs/PLAN.md), [docs/DESIGN.md](docs/DESIGN.md) 참고.

## License

MIT
