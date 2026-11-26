# STS 오차 진단: FlowDINO C2 vs SimCSE

기록: 2026-11-26. 학습 없는 분석이다. 스크립트 [scripts/analyze_sts_errors.py](../../../scripts/analyze_sts_errors.py),
원본 `results/analysis/sts_error_analysis_20261126/`(summary.json, 쌍별 오차 npz), 스냅샷·로그 `results/experiments/sts_error_analysis_20261126/`.

## 설정

- 모델: C2 s101/s102/s103 (`late_schedule_20261117` confirm C2 t35 `best.pt`), SimCSE 재현 s42/s43 (`best.pt`).
  임베딩은 [SentEval·MTEB 평가](../senteval_mteb/RESULTS.md)와 같다(C2 backbone mean, SimCSE CLS).
- 데이터: 프로젝트 STS7 test(`src/evaluate.STS_SUITE`)와 STS-B dev. C2 s101 cosine STS7 = 69.38로 기존 기록과 같다.
- 쌍별 오차: 데이터셋마다 `rank(예측)/n − rank(정답)/n`. +는 유사도 과대평가, −는 과소평가다.
- 프로토타입: C2 s101 **teacher**의 `argmax(teacher_logits − center)`(DINO target의 최빈 단어). 모든 모델에 같은 분할을 쓴다.
  STS7 쌍의 27–45%가 top-1이 같다. 흔한 top-1은 dog, guitar, bulb, obama, syria 같은 주제어다.
- 같은 top-1 쌍은 정답 점수가 높은 편(백분위 평균 0.61–0.69)이라, 정답 5분위 안에서 비교한다.

## 1. 군집 내부 오차

| | 같은 top-1 | 다른 top-1 | 5분위 통제 (같은 − 다른) |
|---|---|---|---|
| C2 \|오차\| (7과제 평균) | 0.181 | 0.164 | −0.023 |
| SimCSE \|오차\| | 0.162 | 0.157 | −0.020 |

정답 분포를 통제하면 같은 top-1 쌍이 두 모델 모두에서 오히려 쉽다. 원래 기준("같은 쌍에서 오차가 크다")만으로는 성립하지 않는다.

그러나 **부호 있는 오차를 SimCSE와 비교하면** 패턴이 분명하다(7과제 평균, 3시드·2시드 평균):

| 정답 5분위 | 같은 top-1: C2 / SimCSE (Δ) | 다른 top-1: C2 / SimCSE (Δ) |
|---|---|---|
| Q1 (가장 다름) | +0.327 / +0.212 (**+0.115**) | +0.055 / +0.062 (−0.007) |
| Q2 | +0.296 / +0.190 (**+0.107**) | +0.049 / +0.056 (−0.007) |
| Q3 | +0.183 / +0.112 (+0.071) | −0.065 / −0.036 (−0.029) |
| Q4 | +0.045 / +0.003 (+0.042) | −0.170 / −0.120 (−0.050) |
| Q5 (가장 비슷) | −0.066 / −0.070 (+0.004) | −0.233 / −0.169 (**−0.063**) |

- C2는 teacher top-1이 같은 쌍을 SimCSE보다 **더 비슷하게**, 다른 쌍을 **덜 비슷하게** 본다. 모든 정답 구간에서 방향이 같다.
- 즉 C2의 유사도는 "teacher가 같은 주제 단어를 고르는가"에 SimCSE보다 강하게 좌우된다.
  군집 **안쪽의 세부 차이를 압축**하고, 군집 **경계를 넘는 패러프레이즈를 떼어 놓는다.**
- MTEB에서 군집화는 C2가 앞서고(+2.5) 쌍 분류는 뒤지는(−9.4) 결과와 같은 방향이다.

C2가 SimCSE보다 과대평가한 예(같은 top-1, 낮은 정답):

| 정답 | top-1 | 문장 쌍 |
|---|---|---|
| 1.0 | gdp | Taiwan's economy grows 2.27% … / China's economic growth rebounds to 7.8% … |
| 1.0 | visa | Vietnamese citizens need a visa to visit the USA. / Nepalese citizens require a visa to visit the UK. |
| 3.0 | podium | A man is speaking on a podium / There is no man speaking on a podium |
| 3.0 | ##oot | A man is riding a scooter / A man is not riding a scooter |

과소평가한 예(다른 top-1, 높은 정답): "firing a shotgun / firing a gun"(4.7), "rowing down a river / row a canoe"(4.0),
"performing stunts / performing a trick on a green bicycle"(4.7). 핵심 단어 하나가 바뀌면 다른 군집으로 떨어진다.

## 2. 어휘 겹침

| 지표 (7과제 평균) | C2 | SimCSE |
|---|---|---|
| Spearman(단어 Jaccard, 부호 오차) | +0.138 | +0.189 |
| 겹침 적은 패러프레이즈 (정답 상위 25%, Jaccard < 중앙값) | −0.277 | −0.266 |
| 겹침 많은 패러프레이즈 | −0.096 | −0.073 |
| 겹침 많은 비패러프레이즈 (정답 하위 25%, Jaccard ≥ 중앙값) | +0.186 | +0.185 |

두 모델 모두 겹침이 적은 패러프레이즈를 과소평가하고 겹침이 많은 비패러프레이즈를 과대평가한다. 정도는 거의 같고,
Jaccard–오차 상관은 SimCSE가 더 크다. **표면 어휘 의존은 두 모델에 공통이며 C2–SimCSE 차이를 설명하지 않는다.**
C2의 약점은 단어 겹침 전체가 아니라, 위에서 본 "teacher가 고르는 대표 단어" 하나에 집중되어 있다.

## 3. norm 활용

| STS7 test (×100) | cosine | dot | −L2 | −L1 | dev 선택 |
|---|---|---|---|---|---|
| C2 s101 / s102 / s103 | 69.38 / 69.58 / 69.52 | 61.13 / 61.31 / 59.95 | 69.04 / 68.77 / 69.38 | 69.04 / 68.78 / 69.34 | cosine (3/3) |
| SimCSE s42 / s43 | 73.77 / 73.67 | 60.79 / 64.55 | 74.02 / 72.94 | 73.98 / 72.91 | cosine (2/2) |

- STS-B dev에서 모든 시드가 cosine을 고른다. 내적은 8–9점 떨어지고 −L2/−L1은 cosine과 같거나 조금 낮다.
- norm 곱과 정답의 Spearman은 C2 0.03–0.08로 거의 0이다. **norm에는 STS 정보가 없다.**
- MTEB 쌍 분류의 비정규화 +2.6은 max_ap가 여러 유사도 중 최댓값을 고르는 효과였고, STS로 옮겨지지 않는다.
  학습 없이 얻는 개선은 없다.

## 판정

| 실험 | 판정 | 다음 단계 |
|---|---|---|
| 군집 내부 오차 | 원래 기준은 불성립. 대신 C2가 SimCSE보다 teacher 프로토타입 일치에 과도하게 좌우됨(군집 안 압축, 군집 사이 분리) | 군집 안쪽 정렬과 경계 문제 쪽(2단계 A·B)을 우선한다 |
| 어휘 겹침 | 두 모델에 공통. 차이의 원인 아님 | 2단계 C·D는 우선순위를 낮춘다 |
| norm 활용 | 개선 없음 | 종료 |

제약: 프로토타입은 C2 s101 teacher 하나로 정의했다. 시드 2–3개이며 통계 검정은 하지 않았다.
