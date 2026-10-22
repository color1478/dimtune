# 관련 연구 조사 (RELATED_WORK)

논문 서론·관련 연구 절 작성의 뼈대가 되도록, DimTune의 세 축(① DR 하이퍼파라미터 자동화, ② 오프라인 RL 기반 튜닝·전이, ③ 품질 지표와 LLM 의도 변환)별로 정리한다.

---

## 1. 차원 축소 하이퍼파라미터의 중요성과 자동화 시도

- **파라미터 민감성**: t-SNE·UMAP 결과는 perplexity, n_neighbors 등에 크게 좌우되며, 잘못된 선택은 허위 군집·구조 왜곡을 낳는다. Hu et al. (PSB 2019)은 "파라미터 튜닝이 DR의 핵심 단계"임을 유전체 데이터에서 실증했다. [논문](https://psb.stanford.edu/psb-online/proceedings/psb19/hu_q.pdf)
- **t-SNE 자동화 가이드**: Gove et al. (Visual Informatics 2022)은 t-SNE 하이퍼파라미터 자동 선택과 대안 기본값을 제안 — 단일 기법 내 자동화라는 한계. [논문](https://www.sciencedirect.com/science/article/pii/S2468502X22000201)
- **노이즈 하 파라미터 보정**: PLOS Comp Bio (2024)는 노이즈 존재 시 DR 하이퍼파라미터 보정 문제를 다룸. [논문](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1012427)
- **차별점**: 기존 연구는 (a) 단일 기법에 국한되거나 (b) 데이터셋마다 탐색을 처음부터 반복. DimTune은 **기법 선택까지 포함**하고 **데이터셋 간 전이**를 목표로 한다.

## 2. 하이퍼파라미터 최적화(HPO)와 전이

- **BO의 한계와 warm-start**: Feurer et al. (AAAI 2015)의 메타러닝 기반 BO 초기화는 "과거 데이터셋 경험을 새 데이터셋에 전이"하는 고전적 접근 — 메타피처 유사도로 초기점을 고른다. DimTune의 문제의식(재탐색 비효율)과 같은 지점에서 출발하나, 정책 자체를 학습하지는 않는다. [논문](https://ceur-ws.org/Vol-1201/paper-03.pdf)
- **RL 기반 HPO**: Hyp-RL (Jomaa et al., 2019)은 HPO를 순차 의사결정으로 정식화하고 Q-learning으로 정책을 학습 — DimTune의 직접적 선행 연구. 단, 일반 분류기 HPO 대상이며 온라인 학습 기반. [논문](https://www.ismll.uni-hildesheim.de/pub/pdfs/jomaa2019b-ecml.pdf)
- **차별점**: DimTune은 (a) DR 특화 품질 지표를 보상으로, (b) **사전 계산 캐시로부터 완전 오프라인 학습(CQL)**, (c) 의도 조건부(goal-conditioned) 정책이라는 세 가지에서 새롭다.

## 3. 오프라인 RL: CQL

- **CQL** (Kumar et al., NeurIPS 2020): 데이터 분포 밖 행동의 Q 과대평가를 로그섬 페널티로 억제, 오프라인 데이터만으로 안정적 정책 학습. DimTune은 이산 행동 CQL을 채택 — 캐시 그리드 밖 외삽 위험을 구조적으로 차단하는 근거가 된다. [논문](https://arxiv.org/abs/2006.04779) · [프로젝트](https://sites.google.com/view/cql-offline-rl)
- **오프라인 RL의 하이퍼파라미터 선택 문제** (Paine et al., 2020): 오프라인 정책 선택·평가(OPE) 방법론 — DimTune에서 CQL 자체의 검증(FQE, held-out 데이터셋)에 참고. [논문](https://ar5iv.labs.arxiv.org/html/2007.09055)
- **오프라인 데이터로 RL 하이퍼파라미터 튜닝** (Sakhadeo et al., 2022): 실환경 배포 전 오프라인 튜닝이라는 문제의식 공유. [논문](https://openreview.net/pdf?id=AiOUi3440V)

## 4. DR 품질 지표

- **Trustworthiness/Continuity** (Venna & Kaski): 거짓 이웃/사라진 이웃 기반의 국소 품질 쌍대 지표 — 보상의 핵심 성분.
- **ZADU** (Jeon et al., IEEE VIS 2023): DR 신뢰성 지표를 총망라한 파이썬 라이브러리(국내 SNU HCIL). 지표 구현 검증·확장(Steadiness/Cohesiveness 등 군집 수준 지표)에 활용 가능. [논문](https://arxiv.org/abs/2308.00282)
- **지표 선택 편향 문제** (2025): 단일 지표 최적화의 편향을 지적하는 최신 논의 — DimTune의 "복수 지표 가중합" 설계의 정당화 근거. [논문](https://arxiv.org/pdf/2507.02225)

## 5. LLM과 보상 설계

- **LLM 기반 보상 설계**: 자연어로부터 보상 함수를 생성·조정하는 연구가 2024–25년 활발 (동적 피드백 기반 보상 설계 프레임워크 등). DimTune은 보상 함수 자체 생성이 아니라 **정의된 지표들의 가중치만 LLM이 산출**하는 제한된(따라서 안전한) 설계 — 해석 가능성과 검증 용이성이 장점. [논문](https://www.sciencedirect.com/science/article/abs/pii/S0950705125011104) · [survey](https://arxiv.org/html/2509.16679v1)

## 6. 포지셔닝 요약

| 접근 | 기법 선택 | 데이터셋 전이 | 오프라인 학습 | 사용자 의도 반영 |
|------|:---:|:---:|:---:|:---:|
| 그리드/랜덤/BO (Optuna 등) | △ | ✗ | ✗ | ✗ |
| 메타러닝 warm-start BO | △ | ○ (초기점만) | △ | ✗ |
| Hyp-RL | ✗ | ○ | ✗ (온라인) | ✗ |
| t-SNE 자동화 (Gove 등) | ✗ (단일 기법) | ✗ | — | ✗ |
| **DimTune** | **○** | **○ (정책 전이)** | **○ (CQL+캐시)** | **○ (LLM→가중치)** |

> 논문 주장 포인트: "사전 계산 캐시를 오프라인 RL 데이터셋으로 재해석하여, 의도 조건부 튜닝 정책을 데이터셋 간 전이 가능한 형태로 학습한 최초의 DR 자동 튜닝 시스템"
