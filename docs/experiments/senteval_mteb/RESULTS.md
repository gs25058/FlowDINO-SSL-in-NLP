# SentEval·MTEB 외부 평가: FlowDINO vs SimCSE

기록: 2026-11-26 16:10 KST. SentEval·MTEB 측정 완료. 2026-11-27 C1 추가. 2026-11-30 C1·C2 mask(seed 101) 추가.
원본 수치는 Git 추적 대상이 아닌 `results/analysis/senteval_20261125/`, `results/analysis/mteb_20261125/`에 있고,
실행 스냅샷·로그·SHA-256은 `results/experiments/senteval_20261125/`, `results/experiments/mteb_20261125/`에 있다.

## 평가 대상

| 이름 | 체크포인트 | 임베딩 |
|---|---|---|
| **C2** (현재 최선 FlowDINO) | `results/experiments/late_schedule_20261117/checkpoints/vproto_late_schedule_20261117_confirm_C2_t35_s{101,102,103}/best.pt` (step 2250 전후) | backbone masked mean |
| **C1** | `results/experiments/late_schedule_20261117/checkpoints/vproto_late_schedule_20261117_confirm_C1_t30_s{101,102,103}/best.pt` (step 3999 / 2250 / 2500) | backbone masked mean |
| SimCSE 재현 | `checkpoints/dense20261021_simcse_s{42,43}/best.pt` (STS-B dev 선택, 공식 방식) | CLS, MLP 이전 (`cls_before_pooler`) |
| dense FlowDINO (참고) | `checkpoints/dense20261021_flowdino_s{42,43}/last.pt` (R18 control, 논문 그림용 재실행) | backbone masked mean |
| 공식 SimCSE (검증용) | `princeton-nlp/unsup-simcse-bert-base-uncased` | CLS, MLP 이전 |

- C2는 vocab head 동결 + step 773 teacher 동결 + 짧은 sharpening 완화 조건이다(`late_schedule_20261117` C2 trial 35).
  C2의 `last.pt`는 남아 있지 않아 `best.pt`를 쓴다. 기존 STS7 기록에서 best−last는 0.18pp다.
- C1은 vocab head 학습 + step 1450 sharpening 완화(u 0.78) + step 3694 teacher 동결 조건이다(C1 trial 30).
  C1도 `best.pt`만 남아 있다(STS7 best 68.77 / 69.64 / 69.68, best−last 0.25pp).
- C2의 vocab head는 이 브랜치의 `DinoTextModel`로 만들 수 없어, `flowdino_backbone` 경로로 backbone만 불러온다.
  임베딩은 head와 무관하다. dense FlowDINO에서 두 경로의 임베딩 차이는 0.0, C2 s101 STS-B dev 재계산은
  0.785723(저장값 0.785713)이다.
- SimCSE last 체크포인트와 공식 SimCSE의 SentEval은 사용자 결정으로 제외했다(공식 수치는 논문에 있음).

## 방법

- **SentEval** ([scripts/eval_senteval.py](../../../scripts/eval_senteval.py)): SimCSE repo `evaluation.py`와 같은 절차.
  `test` 모드(kfold 10, adam, tenacity 5, epoch_size 4), STS12–16은 "all" Spearman, STS-B·SICK-R은 test Spearman,
  전이 과제는 test 정확도. 데이터는 SimCSE가 배포한 `senteval.tar`. fp32, 길이 제한은 BERT 최대 512.
  Python 3.11에서 사라진 `inspect.getargspec`은 `getfullargspec`으로 대체한다(SentEval은 `[0]`만 읽는다).
- **검증:** 공식 SimCSE STS가 논문과 소수점 둘째 자리까지 같다
  (68.40 / 82.41 / 74.38 / 80.91 / 78.56 / 76.85 / 72.23, 평균 76.25).
- **MTEB** ([scripts/eval_mteb.py](../../../scripts/eval_mteb.py)): mteb 2.27.22, 별도 환경
  `/src/gs25058/scratch/mteb_env`(프로젝트와 같은 torch 2.5.1, transformers 5.15.1). 군집화 4개(v_measure),
  쌍 분류 3개(max_ap). 주 결과는 L2 정규화(`norm`), 비정규화(`raw`)는 민감도 확인용이다.
  MTEB 논문의 SimCSE 수치는 sentence-transformers 기본 mean pooling으로 측정된 것이라 직접 비교 기준이 아니다
  (공식 SimCSE CLS로 TwitterSemEval2015 cosine AP 61.93, 논문 60.21).

## SentEval STS (×100)

| 모델 | STS12 | STS13 | STS14 | STS15 | STS16 | STS-B | SICK-R | **평균** | 시드별 평균 |
|---|---|---|---|---|---|---|---|---|---|
| **C2** | 62.96 | 75.48 | 63.39 | 74.75 | 71.91 | 72.60 | 64.84 | **69.42** | 69.29 / 69.52 / 69.44 |
| **C1** | 62.65 | 76.08 | 63.90 | 75.01 | 71.79 | 71.97 | 63.56 | **69.28** | 68.68 / 69.56 / 69.60 |
| SimCSE 재현 | 64.61 | 78.75 | 70.90 | 78.90 | 77.87 | 75.21 | 69.37 | **73.66** | 73.73 / 73.59 |
| dense FlowDINO | 58.55 | 71.85 | 57.89 | 69.89 | 70.40 | 67.00 | 64.02 | 65.66 | 65.62 / 65.69 |
| C2 − SimCSE | −1.65 | −3.27 | −7.51 | −4.15 | −5.96 | −2.61 | −4.53 | **−4.24** | |
| C1 − SimCSE | −1.96 | −2.67 | −7.00 | −3.89 | −6.08 | −3.24 | −5.81 | **−4.38** | |

C2 평균 69.42는 프로젝트 STS7 기록(last 69.31, best 69.50)과 일치한다. 평가 코드가 달라도 같은 값을 낸다.
C1 평균 69.28도 STS7 기록(best 69.36)과 일치한다.

## SentEval 전이 과제 (test 정확도)

| 모델 | MR | CR | SUBJ | MPQA | SST2 | TREC | MRPC | **평균** | 시드별 평균 |
|---|---|---|---|---|---|---|---|---|---|
| **C2** | 79.87 | 84.86 | 94.23 | 88.79 | 84.31 | 88.80 | 72.64 | **84.79** | 85.05 / 84.46 / 84.85 |
| **C1** | 79.15 | 84.58 | 94.00 | 89.08 | 84.13 | 86.80 | 72.04 | **84.25** | 84.07 / 84.60 / 84.10 |
| SimCSE 재현 | 80.97 | 86.54 | 94.66 | 88.65 | 85.23 | 89.40 | 72.23 | **85.38** | 86.03 / 84.74 |
| dense FlowDINO | 75.72 | 81.87 | 91.57 | 88.34 | 81.33 | 80.70 | 71.31 | 81.55 | 81.40 / 81.69 |
| C2 − SimCSE | −1.10 | −1.68 | −0.43 | +0.14 | −0.92 | −0.60 | +0.41 | **−0.59** | |
| C1 − SimCSE | −1.82 | −1.96 | −0.66 | +0.43 | −1.10 | −2.60 | −0.19 | **−1.13** | |

## MTEB (L2 정규화, ×100)

| 모델 | Reddit | StackExchange | 20News | ArxivS2S | **군집화 평균** | Sprint | TwitterSemEval | TwitterURL | **쌍 분류 평균** |
|---|---|---|---|---|---|---|---|---|---|
| **C2** (3시드) | 38.86 | 49.23 | 28.64 | 27.34 | **36.02** | 64.01 | 52.82 | 75.81 | **64.21** |
| **C1** (3시드) | 40.47 | 49.02 | 31.86 | 26.75 | **37.03** | 67.19 | 50.92 | 76.43 | **64.84** |
| SimCSE 재현 (2시드) | 33.78 | 46.79 | 27.07 | 26.39 | **33.51** | 79.78 | 59.59 | 81.56 | **73.64** |
| 공식 SimCSE | 35.46 | 46.45 | 27.36 | 25.67 | 33.74 | 75.69 | 61.93 | 81.79 | 73.14 |
| dense FlowDINO (2시드) | 35.49 | 44.35 | 30.48 | 26.01 | 34.08 | 49.77 | 48.53 | 72.66 | 56.98 |
| C2 − SimCSE 재현 | +5.08 | +2.44 | +1.57 | +0.95 | **+2.51** | −15.77 | −6.77 | −5.75 | **−9.43** |
| C1 − SimCSE 재현 | +6.69 | +2.23 | +4.79 | +0.36 | **+3.52** | −12.59 | −8.67 | −5.13 | **−8.80** |

- 시드별 군집화 평균: C2 36.30 / 35.60 / 36.16, C1 36.60 / 37.30 / 37.18, SimCSE 33.68 / 33.34, dense 34.38 / 33.78.
- 시드별 쌍 분류 평균: C2 64.68 / 63.43 / 64.54, C1 65.19 / 63.96 / 65.37, SimCSE 71.75 / 75.54, dense 55.82 / 58.15.
  SimCSE Sprint는 시드 간 74.51 / 85.05로 차이가 크다.
- SimCSE 재현과 공식 SimCSE는 군집화(33.51 vs 33.74)와 쌍 분류(73.64 vs 73.14)가 거의 같다.

## MTEB (비정규화, 민감도 확인)

| 모델 | 군집화 평균 | 쌍 분류 평균 | Sprint |
|---|---|---|---|
| **C2** | 35.41 | 66.83 | 70.24 |
| **C1** | 35.88 | 67.91 | 74.72 |
| SimCSE 재현 | 32.95 | 74.21 | 81.53 |
| 공식 SimCSE | 33.51 | 74.36 | 79.35 |
| dense FlowDINO | 33.40 | 57.43 | 50.82 |
| C2 − SimCSE 재현 | +2.46 | −7.38 | −11.29 |

- 군집화 순위와 차이는 정규화 여부와 무관하다.
- 비정규화에서는 max_ap가 내적·유클리드 AP도 고르므로 쌍 분류가 오른다. cosine AP는 정규화와 같다.
  상승 폭은 C2(+2.6)가 SimCSE(+0.6)보다 커서 쌍 분류 차이가 −9.4에서 −7.4로 준다.

## 해석

1. **STS는 SimCSE가 4.2점 앞선다.** 차이는 STS14·STS16에서 크고 STS12·STS-B에서 작다.
2. **전이 과제는 거의 같다(−0.6점).** MPQA·MRPC는 C2가 앞선다.
3. **군집화는 C2가 4개 과제 모두에서 앞선다(+2.5점).** 분류기 없이 임베딩 공간을 k-means로 묶는 평가다.
4. **쌍 분류는 SimCSE가 크게 앞선다(−9.4점).** 중복 질문(Sprint)에서 차이가 가장 크다.
   SimCSE의 대조 학습이 "같은 의미 쌍"을 가깝게 모으는 데 직접 최적화되어 있다는 점과 맞는 결과이지만, 원인은 검증하지 않았다.
5. C2는 dense FlowDINO보다 STS +3.8, 전이 +3.2, 군집화 +1.9, 쌍 분류 +7.2점이다. 이 비교의 FlowDINO 기준은 C2로 둔다.
   dense FlowDINO도 군집화는 SimCSE보다 약간 높다(34.08 vs 33.51). 군집화 우위는 FlowDINO 계열 공통이고, C2에서 더 커진다.
6. **C1과 C2는 거의 같다.** C1은 STS −0.14, 전이 −0.54(TREC −2.0이 대부분), 군집화 +1.01, 쌍 분류 +0.63이다.
   C1의 군집화 우위는 Reddit(+1.6)과 20News(+3.2)에서 온다. SimCSE와의 차이 구조(군집화 우위, STS·쌍 분류 열세)는 같다.
7. 시드 수가 2–3개라 통계적 유의성을 주장하지 않는다.

## 추가: 프로토타입 마스크 (C1·C2 mask, seed 101)

`exp/vocab-prototype-dino`의 target shaping 실험(`results/experiments/target_shaping_20261126`)에서 teacher target의
특수 토큰·서브워드(`##`)·구두점·불용어 7,161개를 뺀 `mask` 변형을 같은 방법으로 평가했다. 체크포인트는 사전 등록 지표대로
`last.pt`(step 3999). 기준은 같은 seed의 C1·C2 s101(`best.pt`; C1은 step 3999, C2는 step 2250)이다.

| 모델 (seed 101) | STS 평균 | 전이 평균 | MTEB 군집화 | MTEB 쌍 분류 |
|---|---|---|---|---|
| C1 기준 | 68.68 | 84.07 | 36.60 | 65.19 |
| C1 mask | 68.99 (+0.31) | 84.19 (+0.12) | 37.11 (+0.52) | 64.55 (−0.65) |
| C2 기준 | 69.29 | 85.05 | 36.30 | 64.68 |
| C2 mask | 69.64 (+0.35) | 84.49 (−0.56) | 37.83 (+1.53) | 63.89 (−0.79) |
| SimCSE 재현 (2시드) | 73.66 | 85.38 | 33.51 | 73.64 |

- STS는 두 조건 모두 +0.3(STS13 최대, C2 +1.90). 전이는 C1 그대로, C2 −0.56(MRPC −1.56, TREC −0.80).
- 군집화는 두 조건 모두 오른다(C2 20News +4.66). 비정규화에서도 +1.20 / +1.20으로 같은 방향이다.
- 쌍 분류는 두 조건 모두 −0.7~−0.8(Sprint −1.3~−1.7). SimCSE와의 차이는 줄지 않는다.
- 변화폭 대부분은 3시드 최대−최소 범위(STS 0.9, 군집화 0.7, 쌍 분류 1.4)와 비슷하다. C2 군집화 +1.53만 범위를 넘지만 1시드다.
  C2는 기준(`best.pt`)과 mask(`last.pt`)의 체크포인트 시점도 다르다.
- 마스크는 대표 단어 지배 Δ를 거의 바꾸지 않았고(C2 0.125 → 0.116), 쌍 분류 약점도 그대로다.
